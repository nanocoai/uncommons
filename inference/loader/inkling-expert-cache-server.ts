// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Local Bun verification server for `inkling-expert-cache-bench.ts`.
// Usage: bun run inference/loader/inkling-expert-cache-server.ts [--port 4356] [--out <file>]

import fs from "node:fs";
import { dirname, join } from "node:path";
import { OPFS_EXPERT_WORKER_SOURCE } from "./inkling-expert-cache.ts";

const args = process.argv.slice(2);
const argVal = (flag: string, def: string) => {
	const i = args.indexOf(flag);
	return i >= 0 && args[i + 1] ? args[i + 1]! : def;
};
const PORT = Number(argVal("--port", "4356"));
if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) {
	throw new RangeError(`Invalid --port ${PORT}; expected integer in 0..65535`);
}
const OUT_PATH = argVal("--out", "");
const DIR = dirname(import.meta.path);
const MAX_DONE_BYTES = 1024 * 1024;

const built = await Bun.build({
	entrypoints: [join(DIR, "inkling-expert-cache-bench.ts")],
	target: "browser",
	format: "esm",
});
if (!built.success) {
	console.error("inkling-expert-cache-bench.ts build failed:", built.logs);
	process.exit(1);
}
const appJs = await built.outputs[0]!.text();

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Track B (2b.2b) — <=9.5 GiB Expert GPU Cache + Worker OPFS Prefetcher</title>
<style>
:root { color-scheme: dark; --bg:#0d1117; --card:#161b22; --bd:#30363d; --fg:#e6edf3; --mut:#8b949e; --ok:#3fb950; --bad:#f85149; }
* { box-sizing:border-box; }
body { margin:0; padding:10px 14px; background:var(--bg); color:var(--fg); font:12.5px/1.32 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
h1 { margin:0 0 3px; font-size:15.5px; }
.sub { color:var(--mut); margin-bottom:8px; font-size:11.3px; }
.sub.fail { color:var(--bad); }
.cards { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:8px; margin-bottom:8px; }
.card { background:var(--card); border:1px solid var(--bd); border-radius:8px; padding:7px 9px; }
.label { font-size:10px; color:var(--mut); text-transform:uppercase; letter-spacing:.04em; }
.val { font-size:16px; font-weight:700; margin:2px 0; }
.detail { font-size:10.3px; color:var(--mut); }
.ok { color:var(--ok); font-weight:600; }
.fail { color:var(--bad); font-weight:600; }
.grid2 { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; margin-bottom:8px; }
.table-wrap { overflow-x:auto; border:1px solid var(--bd); border-radius:8px; }
table { width:100%; border-collapse:collapse; font-size:11px; background:var(--card); }
th,td { padding:3.5px 7px; border-bottom:1px solid var(--bd); text-align:left; white-space:nowrap; }
th { color:var(--mut); font-weight:600; background:#12171f; }
tr:last-child td { border-bottom:none; }
.checks { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:3px 8px; margin-bottom:6px; }
.chk { display:flex; align-items:center; gap:6px; background:var(--card); border:1px solid var(--bd); border-radius:5px; padding:2.5px 7px; font-size:10.3px; min-width:0; }
.chk-name { font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:44%; }
.chk-detail { color:var(--mut); flex:1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.foot { color:var(--mut); font-size:10.3px; }
@media (max-width: 640px) { body { padding:10px; } .cards, .grid2, .checks { grid-template-columns:1fr; } }
</style>
</head>
<body>
<div id="app">Running <=9.5 GiB Expert Cache + Worker OPFS verification...</div>
<script type="module" src="./app.js"></script>
</body>
</html>`;

async function readBoundedUtf8(req: Request, maxBytes: number): Promise<string | null> {
	const cl = req.headers.get("content-length");
	if (cl !== null && (!/^\d+$/.test(cl) || Number(cl) > maxBytes)) return null;
	if (!req.body) return "";
	const reader = req.body.getReader();
	const chunks: Uint8Array[] = [];
	let total = 0;
	try {
		while (true) {
			const { done, value } = await reader.read();
			if (done) break;
			if (!value) continue;
			total += value.byteLength;
			if (total > maxBytes) {
				await reader.cancel().catch(() => {});
				return null;
			}
			chunks.push(value);
		}
	} finally {
		reader.releaseLock();
	}
	const merged = new Uint8Array(total);
	let off = 0;
	for (const c of chunks) {
		merged.set(c, off);
		off += c.byteLength;
	}
	return new TextDecoder().decode(merged);
}

let lastResult: unknown =
	OUT_PATH && fs.existsSync(OUT_PATH) ? JSON.parse(fs.readFileSync(OUT_PATH, "utf8")) : null;

const srv = Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	async fetch(req) {
		const url = new URL(req.url);
		if (url.pathname === "/favicon.ico") return new Response(null, { status: 204 });
		if (url.pathname === "/" || url.pathname === "/index.html") {
			return new Response(HTML, {
				headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" },
			});
		}
		if (url.pathname === "/app.js") {
			return new Response(appJs, {
				headers: { "content-type": "application/javascript; charset=utf-8", "cache-control": "no-store" },
			});
		}
		if (url.pathname === "/opfs-worker.js") {
			return new Response(OPFS_EXPERT_WORKER_SOURCE, {
				headers: {
					"content-type": "application/javascript; charset=utf-8",
					"cache-control": "no-store",
					"cross-origin-resource-policy": "same-origin",
				},
			});
		}
		if (url.pathname === "/done" && req.method === "POST") {
			const raw = await readBoundedUtf8(req, MAX_DONE_BYTES);
			if (raw === null) return new Response("Payload Too Large", { status: 413 });
			let parsed: unknown;
			try {
				parsed = JSON.parse(raw);
			} catch {
				return new Response("Invalid JSON", { status: 400 });
			}
			if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
				return new Response("Expected JSON object", { status: 400 });
			}
			lastResult = parsed;
			if (OUT_PATH) fs.writeFileSync(OUT_PATH, JSON.stringify(parsed, null, 2));
			const r = parsed as { ok?: boolean; passed?: number; total?: number; gpuErrors?: unknown[] };
			console.log(`EXPERT_CACHE_DONE ok=${r.ok} checks=${r.passed ?? "?"}/${r.total ?? "?"} gpuErrors=${r.gpuErrors?.length ?? "?"}`);
			return new Response(JSON.stringify({ ok: true }), { headers: { "content-type": "application/json" } });
		}
		if (url.pathname === "/result") {
			return new Response(JSON.stringify(lastResult), {
				headers: { "content-type": "application/json", "cache-control": "no-store" },
			});
		}
		return new Response("Not Found", { status: 404 });
	},
});

console.log(`EXPERT_CACHE_SERVER_READY:${srv.port}`);
