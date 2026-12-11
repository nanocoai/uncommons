// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Loopback server for the real-model chat page (`inkling-chat-app.ts`): chat with the published Inkling 2 Mini
// (thinkingmachines/Inkling-2-Mini @ fcd43a4) in Chrome WebGPU.
// Usage: bun run inference/generate/inkling-chat-app-server.ts [--port 4330] [--fcd43a4-dir <dir>]
// With --fcd43a4-dir, the page streams that local copy (model-00001-of-00001.safetensors, config.json,
// hf_quant_config.json, tokenizer.json) over HTTP 206 instead of downloading 19 GB from Hugging Face.

import fs from "node:fs";
import { join } from "node:path";

const args = process.argv.slice(2);
const argVal = (flag: string, def: string) => {
	const i = args.indexOf(flag);
	return i >= 0 && args[i + 1] ? args[i + 1]! : def;
};
const PORT = Number(argVal("--port", "4330"));
if (!Number.isInteger(PORT) || PORT < 1 || PORT > 65535) throw new RangeError(`Invalid --port ${PORT}`);
const FCD_DIR = argVal("--fcd43a4-dir", "");
const LOCAL_FILES: Record<string, { name: string; type: string }> = {
	"/fcd43a4/model.safetensors": { name: "model-00001-of-00001.safetensors", type: "application/octet-stream" },
	"/fcd43a4/config.json": { name: "config.json", type: "application/json; charset=utf-8" },
	"/fcd43a4/hf_quant_config.json": { name: "hf_quant_config.json", type: "application/json; charset=utf-8" },
	"/fcd43a4/tokenizer.json": { name: "tokenizer.json", type: "application/json; charset=utf-8" },
};
if (FCD_DIR) {
	for (const { name } of Object.values(LOCAL_FILES)) {
		if (!fs.existsSync(join(FCD_DIR, name))) throw new Error(`--fcd43a4-dir is missing ${name}`);
	}
}
const MAX_RESULT_BYTES = 256 * 1024;
const ALLOWED_ORIGINS = new Set([`http://127.0.0.1:${PORT}`, `http://localhost:${PORT}`]);

const built = await Bun.build({
	entrypoints: [join(import.meta.dir, "inkling-chat-app.ts")],
	target: "browser",
	format: "esm",
});
if (!built.success) throw new Error(built.logs.map((log) => log.message).join("\n"));
const appJs = await built.outputs[0]!.text();

const HTML = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inkling 2 Mini · chat in your browser</title>
<style>
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; font: 15px/1.5 ui-sans-serif, system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3;
  display: flex; flex-direction: column; height: 100vh; }
header { padding: 14px 20px 10px; border-bottom: 1px solid #21262d; }
h1 { font-size: 17px; margin: 0; font-weight: 600; }
h1 span { color: #8b949e; font-weight: 400; }
.status { font-size: 12.5px; color: #8b949e; margin-top: 4px; }
.status.fail { color: #f85149; }
#progress { height: 4px; background: #21262d; border-radius: 2px; margin-top: 8px; overflow: hidden; }
#progress-bar { height: 100%; width: 0; background: #2f81f7; transition: width .2s; }
#transcript { flex: 1; overflow-y: auto; padding: 18px 20px; display: flex; flex-direction: column; gap: 14px; }
.msg { max-width: 780px; padding: 10px 14px; border-radius: 12px; white-space: pre-wrap; overflow-wrap: anywhere; }
.msg.user { align-self: flex-end; background: #1f6feb; color: #fff; }
.msg.bot { align-self: flex-start; background: #161b22; border: 1px solid #30363d; }
.thinking { color: #8b949e; font-size: 13.5px; margin-bottom: 6px; }
.thinking summary { cursor: pointer; }
.stats { margin-top: 8px; font-size: 12px; color: #7d8590; font-variant-numeric: tabular-nums; }
footer { border-top: 1px solid #21262d; padding: 12px 20px 16px; }
.row { display: flex; gap: 8px; align-items: flex-end; }
textarea { flex: 1; resize: none; height: 46px; padding: 11px 12px; border-radius: 10px; border: 1px solid #30363d;
  background: #0d1117; color: inherit; font: inherit; }
button, select { height: 40px; padding: 0 14px; border-radius: 9px; border: 1px solid #30363d; background: #21262d;
  color: inherit; font: inherit; font-size: 14px; cursor: pointer; }
button.primary { background: #238636; border-color: #2ea043; }
button:disabled { opacity: .45; cursor: default; }
.meta { display: flex; gap: 10px; align-items: center; margin-top: 8px; font-size: 12.5px; color: #8b949e; }
#live { margin-left: auto; font-variant-numeric: tabular-nums; color: #3fb950; font-weight: 600; }
</style></head><body>
<header>
  <h1>Inkling 2 Mini <span>· running on your GPU with WebGPU</span></h1>
  <div id="status" class="status">Press Load to stream the 18.9 GB checkpoint into WebGPU.</div>
  <div id="progress" hidden><div id="progress-bar"></div></div>
</header>
<div id="transcript"></div>
<footer>
  <div class="row">
    <textarea id="input" placeholder="Message Inkling 2 Mini" disabled></textarea>
    <button id="send" class="primary" disabled>Send</button>
    <button id="stop" disabled>Stop</button>
  </div>
  <div class="meta">
    <button id="load">Load</button>
    <label>Thinking <select id="effort">
      <option value="none">off</option><option value="minimal">minimal</option><option value="low">low</option>
      <option value="medium">medium</option><option value="high">high</option></select></label>
    <button id="reset" disabled>New chat</button>
    <span id="live"></span>
  </div>
</footer>
<script type="module" src="./app.js"></script>
</body></html>`;

/** HTTP 206 slices of a local file, without reading it into memory. */
function serveLocalFile(req: Request, path: string, type: string): Response {
	const file = Bun.file(path);
	const total = file.size;
	const base = { "content-type": type, "accept-ranges": "bytes", "cache-control": "no-store" };
	if (req.method === "HEAD") return new Response(null, { headers: { ...base, "content-length": String(total) } });
	const range = req.headers.get("range");
	if (!range) return new Response(file, { headers: { ...base, "content-length": String(total) } });
	const m = /^bytes=(\d+)-(\d*)$/.exec(range);
	const start = m ? Number(m[1]) : NaN;
	const end = m ? (m[2] ? Math.min(Number(m[2]), total - 1) : total - 1) : NaN;
	if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || start > end || start >= total) {
		return new Response("Range Not Satisfiable", { status: 416, headers: { "content-range": `bytes */${total}` } });
	}
	return new Response(file.slice(start, end + 1), {
		status: 206,
		headers: { ...base, "content-range": `bytes ${start}-${end}/${total}`, "content-length": String(end - start + 1) },
	});
}

let latestResult: string | null = null;

Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	maxRequestBodySize: MAX_RESULT_BYTES,
	async fetch(req) {
		const p = new URL(req.url).pathname;
		if (req.method === "GET" && (p === "/" || p === "/index.html")) {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" } });
		}
		if (req.method === "GET" && p === "/app.js") {
			return new Response(appJs, { headers: { "content-type": "text/javascript; charset=utf-8", "cache-control": "no-store" } });
		}
		if (req.method === "GET" && p === "/favicon.ico") return new Response(null, { status: 204 });
		if (req.method === "GET" && p === "/api/config") return Response.json({ local: FCD_DIR !== "" });
		if ((req.method === "GET" || req.method === "HEAD") && Object.hasOwn(LOCAL_FILES, p)) {
			if (!FCD_DIR) return new Response("Start the server with --fcd43a4-dir to serve a local checkpoint", { status: 404 });
			const { name, type } = LOCAL_FILES[p]!;
			return serveLocalFile(req, join(FCD_DIR, name), type);
		}
		if (p === "/api/result") {
			if (req.method === "GET") {
				return new Response(latestResult ?? "null", { headers: { "content-type": "application/json; charset=utf-8" } });
			}
			if (req.method === "POST") {
				const origin = req.headers.get("origin");
				if (origin !== null && !ALLOWED_ORIGINS.has(origin)) return new Response("Forbidden", { status: 403 });
				const declared = Number(req.headers.get("content-length") ?? "0");
				if (!Number.isFinite(declared) || declared > MAX_RESULT_BYTES) return new Response("Too large", { status: 413 });
				const raw = await req.text();
				if (raw.length > MAX_RESULT_BYTES) return new Response("Too large", { status: 413 });
				try {
					const value: unknown = JSON.parse(raw);
					if (value === null || typeof value !== "object" || Array.isArray(value)) throw new TypeError("not an object");
				} catch {
					return new Response("Invalid report", { status: 400 });
				}
				latestResult = raw;
				return new Response("ok");
			}
		}
		return new Response("Not found", { status: 404 });
	},
});
console.log(`INKLING_CHAT_APP_READY:${PORT}${FCD_DIR ? " (local fcd43a4)" : ""}`);
