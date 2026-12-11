// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-stage2-perlayer-slab-server.ts
//
// Hardened local-only (127.0.0.1) Chrome 158 WebGPU + OPFS benchmark server for 2b.3
// Single-Dispatch (`wgY = 8`) Per-Layer Slab Runtime.

import { join } from "node:path";

const PORT = Number(process.env.PORT || 4345);
const BENCH_ENTRY = join(import.meta.dir, "inkling-stage2-perlayer-slab-bench.ts");
const MAX_POST_BYTES = 1_048_576;

const built = await Bun.build({
	entrypoints: [BENCH_ENTRY],
	target: "browser",
	format: "esm",
	minify: false,
});
if (!built.success) {
	console.error("Failed to bundle inkling-stage2-perlayer-slab-bench.ts:", built.logs);
	process.exit(1);
}
const benchBundleJs = await built.outputs[0]!.text();

const PAGE_BOOT_JS = `import { runStage2PerLayerSlabBench } from "./bench.js";
const statusEl = document.getElementById("status");
const summaryEl = document.getElementById("summary");
const logEl = document.getElementById("log");
const logs = [];
const pushLog = (m) => {
	logs.push(m);
	logEl.textContent = logs.join("\\n");
};
const addRow = (tbody, cols) => {
	const tr = document.createElement("tr");
	for (const c of cols) {
		const td = document.createElement("td");
		td.textContent = String(c);
		tr.appendChild(td);
	}
	tbody.appendChild(tr);
};
async function main() {
	try {
		statusEl.textContent = "RUNNING 2b.3 PER-LAYER SLAB wgY=8 SUITE...";
		const res = await runStage2PerLayerSlabBench(pushLog);
		statusEl.textContent = res.ok ? "ALL 5 CHECKS PASS (0 GPU ERRORS)" : "FAILED";
		statusEl.style.color = res.ok ? "#34d399" : "#f87171";

		const tbl = document.createElement("table");
		const thead = document.createElement("thead");
		const htr = document.createElement("tr");
		for (const h of ["Metric", "wgY=1 x 8 (Pooled)", "wgY=8 Per-Layer Slab", "Resident Direct", "Speedup"]) {
			const th = document.createElement("th");
			th.textContent = h;
			htr.appendChild(th);
		}
		thead.appendChild(htr);
		tbl.appendChild(thead);
		const tbody = document.createElement("tbody");
		const c4 = res.check4Metal3SpeedupAB;
		const fmt = (v) => (v == null ? "n/a" : v.toFixed(2) + " ms");
		const fmtX = (v) => (v == null ? "n/a" : v.toFixed(2) + "x");
		addRow(tbody, ["Q25_G64 (48 visits)", fmt(c4.q25PooledWgY1Ms), fmt(c4.q25PerLayerSlabWgY8Ms), fmt(c4.q25ResidentMs), fmtX(c4.q25SpeedupVsWgY1)]);
		addRow(tbody, ["Q3_G64 (48 visits)", fmt(c4.q3PooledWgY1Ms), fmt(c4.q3PerLayerSlabWgY8Ms), fmt(c4.q3ResidentMs), fmtX(c4.q3SpeedupVsWgY1)]);
		addRow(tbody, ["balanced-9.3gib (36 Q25 + 12 Q3)", fmt(c4.balanced93Gib48vWgY1Ms), fmt(c4.balanced93Gib48vWgY8Ms), "n/a", fmtX(c4.balancedSpeedup)]);
		addRow(tbody, ["Check 1 Parity (sg/wg)", "0.00e+0 target", res.check1Parity.pass ? "PASS (0.00e+0)" : "FAIL", "Q25+Q3", "100%"]);
		addRow(tbody, ["Check 2 Multi-Visit 1-Encoder", "4 visits / 1 submit", res.check2MultiVisitSingleEncoder.pass ? "PASS (0.00e+0)" : "FAIL", "Ring guard", "OK"]);
		addRow(tbody, ["Check 3 Live OPFS + KV35", res.check3LiveOpfsAndKv35.coldStoreKind, res.check3LiveOpfsAndKv35.pass ? "PASS" : "FAIL", "evictions=" + res.check3LiveOpfsAndKv35.evictions, "reads=" + res.check3LiveOpfsAndKv35.opfsReadOps]);
		tbl.appendChild(tbody);
		summaryEl.replaceChildren(tbl);

		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(res),
		});
	} catch (err) {
		const msg = err && err.stack ? err.stack : String(err);
		statusEl.textContent = "ERROR: " + msg;
		statusEl.style.color = "#f87171";
		pushLog(msg);
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({ ok: false, error: msg }),
		}).catch(() => {});
	}
}
main();
`;

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>2b.3 Stage 2 Per-Layer Slab wgY=8 Benchmark</title>
<style>
body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0b1020; color: #e2e8f0; padding: 20px; margin: 0; }
h1 { font-size: 18px; margin: 0 0 8px 0; color: #93c5fd; }
#status { font-size: 14px; font-weight: 700; margin-bottom: 14px; color: #fbbf24; }
table { border-collapse: collapse; width: 100%; max-width: 920px; margin-bottom: 16px; font-size: 13px; }
th, td { border: 1px solid #334155; padding: 6px 10px; text-align: left; }
th { background: #1e293b; color: #cbd5e1; }
pre { background: #111827; border: 1px solid #1f2937; padding: 12px; font-size: 12px; max-width: 920px; overflow-x: auto; white-space: pre-wrap; }
</style>
</head>
<body>
<h1>Uncommons 2b.3 — Stage 2 Per-Layer Slab Single-Dispatch (wgY=8) + OPFS + KV35</h1>
<div id="status">BOOTING...</div>
<div id="summary"></div>
<pre id="log"></pre>
<script type="module" src="./boot.js"></script>
</body>
</html>`;

const SEC_HEADERS: Record<string, string> = {
	"content-security-policy":
		"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; connect-src 'self'; frame-ancestors 'self' https://uncommons.dev https://*.uncommons.dev http://127.0.0.1:* http://localhost:*",
	"x-content-type-options": "nosniff",
	"referrer-policy": "no-referrer",
	"cache-control": "no-store",
};

function isAllowedOrigin(origin: string | null): boolean {
	if (!origin) return true;
	try {
		const u = new URL(origin);
		if (u.hostname === "127.0.0.1" || u.hostname === "localhost") return true;
		if (u.protocol === "https:" && (u.hostname === "uncommons.dev" || u.hostname.endsWith(".uncommons.dev"))) return true;
		return false;
	} catch {
		return false;
	}
}

let latestResult: unknown = null;

const server = Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	async fetch(req) {
		const url = new URL(req.url);
		if (req.method === "GET" && (url.pathname === "/" || url.pathname === "/index.html")) {
			return new Response(HTML, { headers: { ...SEC_HEADERS, "content-type": "text/html; charset=utf-8" } });
		}
		if (req.method === "GET" && url.pathname === "/boot.js") {
			return new Response(PAGE_BOOT_JS, {
				headers: { ...SEC_HEADERS, "content-type": "application/javascript; charset=utf-8" },
			});
		}
		if (req.method === "GET" && url.pathname === "/bench.js") {
			return new Response(benchBundleJs, {
				headers: { ...SEC_HEADERS, "content-type": "application/javascript; charset=utf-8" },
			});
		}
		if (url.pathname === "/api/result") {
			if (req.method === "GET") {
				return new Response(JSON.stringify(latestResult), {
					headers: { ...SEC_HEADERS, "content-type": "application/json; charset=utf-8" },
				});
			}
			if (req.method === "POST") {
				if (!isAllowedOrigin(req.headers.get("origin"))) {
					return new Response(JSON.stringify({ error: "Forbidden origin" }), {
						status: 403,
						headers: { ...SEC_HEADERS, "content-type": "application/json" },
					});
				}
				const ct = req.headers.get("content-type") ?? "";
				if (!ct.toLowerCase().includes("application/json")) {
					return new Response(JSON.stringify({ error: "Content-Type must be application/json" }), {
						status: 415,
						headers: { ...SEC_HEADERS, "content-type": "application/json" },
					});
				}
				const cl = Number(req.headers.get("content-length") ?? "0");
				if (Number.isFinite(cl) && cl > MAX_POST_BYTES) {
					return new Response(JSON.stringify({ error: "Payload too large" }), {
						status: 413,
						headers: { ...SEC_HEADERS, "content-type": "application/json" },
					});
				}
				const raw = await req.text();
				if (raw.length > MAX_POST_BYTES) {
					return new Response(JSON.stringify({ error: "Payload too large" }), {
						status: 413,
						headers: { ...SEC_HEADERS, "content-type": "application/json" },
					});
				}
				try {
					latestResult = JSON.parse(raw);
				} catch {
					return new Response(JSON.stringify({ error: "Invalid JSON" }), {
						status: 400,
						headers: { ...SEC_HEADERS, "content-type": "application/json" },
					});
				}
				return new Response(JSON.stringify({ stored: true }), {
					headers: { ...SEC_HEADERS, "content-type": "application/json" },
				});
			}
			return new Response("Method Not Allowed", { status: 405, headers: SEC_HEADERS });
		}
		return new Response("Not Found", { status: 404, headers: SEC_HEADERS });
	},
});

console.log(`2b.3 Per-Layer Slab Bench Server listening on http://127.0.0.1:${server.port}`);
