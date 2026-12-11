// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Local Bun verification server for `inkling-kstep-dense-quant-bench.ts`.
// Usage: bun run inference/webgpu/inkling-kstep-dense-quant-server.ts [--port 4264] [--out <file>]

import fs from "node:fs";
import { dirname, join } from "node:path";

const args = process.argv.slice(2);
const argVal = (flag: string, def: string) => {
	const i = args.indexOf(flag);
	return i >= 0 && args[i + 1] ? args[i + 1]! : def;
};
const PORT = Number(argVal("--port", "4264"));
if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) {
	throw new RangeError(`Invalid --port ${PORT}; expected integer in 0..65535`);
}
const OUT_PATH = argVal("--out", "");
const DIR = dirname(import.meta.path);
const MAX_DONE_BYTES = 1024 * 1024;

const built = await Bun.build({
	entrypoints: [join(DIR, "inkling-kstep-dense-quant-bench.ts")],
	target: "browser",
	format: "esm",
});
if (!built.success) {
	console.error("inkling-kstep-dense-quant-bench.ts build failed:", built.logs);
	process.exit(1);
}
const appJs = await built.outputs[0]!.text();

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inkling 2 Mini — Batched K=1..8 Q8_G64 / Q6_G64 Dense & 200K LM-Head</title>
<style>
:root { color-scheme: dark; --bg:#0d1117; --card:#161b22; --bd:#30363d; --fg:#e6edf3; --mut:#8b949e; --ok:#3fb950; --bad:#f85149; }
* { box-sizing:border-box; }
body { margin:0; padding:12px 16px; background:var(--bg); color:var(--fg); font:13px/1.35 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
h1 { margin:0 0 4px; font-size:17px; }
.sub { color:var(--mut); margin-bottom:10px; font-size:12px; }
.sub.fail { color:var(--bad); }
.cards { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:8px; margin-bottom:10px; }
.card { background:var(--card); border:1px solid var(--bd); border-radius:8px; padding:8px 10px; }
.label { font-size:10.5px; color:var(--mut); text-transform:uppercase; letter-spacing:.04em; }
.val { font-size:18px; font-weight:700; margin:2px 0; }
.detail { font-size:11px; color:var(--mut); }
.ok { color:var(--ok); font-weight:600; }
.fail { color:var(--bad); font-weight:600; }
.table-wrap { overflow-x:auto; margin-bottom:10px; border:1px solid var(--bd); border-radius:8px; }
table { width:100%; border-collapse:collapse; font-size:11.8px; background:var(--card); }
th,td { padding:4.5px 7px; border-bottom:1px solid var(--bd); text-align:left; white-space:nowrap; }
th { color:var(--mut); font-weight:600; background:#12171f; }
tr:last-child td { border-bottom:none; }
.parity-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:4px 8px; margin-bottom:8px; }
.parity-item { display:flex; align-items:center; gap:6px; background:var(--card); border:1px solid var(--bd); border-radius:6px; padding:4px 8px; font-size:11px; min-width:0; }
.parity-name { font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:44%; }
.parity-detail { color:var(--mut); flex:1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.foot { color:var(--mut); font-size:11px; }
@media (max-width: 560px) {
	body { padding:10px; }
	.cards { grid-template-columns:repeat(2,minmax(0,1fr)); }
	.parity-grid { grid-template-columns:1fr; }
	.val { font-size:15px; }
	th,td { padding:5px 6px; font-size:11px; }
}
</style>
</head>
<body>
<div id="app">Loading...</div>
<script type="module" src="./app.js"></script>
</body>
</html>`;

async function readBoundedUtf8(req: Request, maxBytes: number): Promise<string | null> {
	const cl = req.headers.get("content-length");
	if (cl !== null && Number(cl) > maxBytes) return null;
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

let lastResult: unknown = null;

const srv = Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	async fetch(req) {
		const url = new URL(req.url);
		if (url.pathname === "/favicon.ico") return new Response(null, { status: 204 });
		if (url.pathname === "/" || url.pathname === "/index.html") {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" } });
		}
		if (url.pathname === "/app.js") {
			return new Response(appJs, { headers: { "content-type": "application/javascript; charset=utf-8", "cache-control": "no-store" } });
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
			const r = parsed as { ok?: boolean; parityPassed?: number; parityTotal?: number; gpuErrors?: unknown[] };
			console.log(
				`KSTEP_DQ_DONE ok=${r.ok} parity=${r.parityPassed ?? "?"}/${r.parityTotal ?? "?"} gpuErrors=${r.gpuErrors?.length ?? "?"}`,
			);
			return new Response(JSON.stringify({ ok: true }), { headers: { "content-type": "application/json" } });
		}
		if (url.pathname === "/result") {
			return new Response(JSON.stringify(lastResult), { headers: { "content-type": "application/json", "cache-control": "no-store" } });
		}
		return new Response("Not Found", { status: 404 });
	},
});

console.log(`KSTEP_DQ_SERVER_READY:${srv.port}`);
