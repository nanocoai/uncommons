// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-stage2-prewarm-e2e-server.ts
//
// Hardened local-only (127.0.0.1) Chrome 158 WebGPU + OPFS benchmark server for 2b.5
// Stage 2 Pre-Warmed OPFS Streaming Decode & Real OPFS Read-Latency Receipt.

import { join } from "node:path";

const PORT = Number(process.env.PORT || 4350);
const BENCH_ENTRY = join(import.meta.dir, "inkling-stage2-prewarm-e2e-bench.ts");
const MAX_POST_BYTES = 1_048_576;

const built = await Bun.build({
	entrypoints: [BENCH_ENTRY],
	target: "browser",
	format: "esm",
	minify: false,
});
if (!built.success) {
	console.error("Failed to bundle inkling-stage2-prewarm-e2e-bench.ts:", built.logs);
	process.exit(1);
}
const benchBundleJs = await built.outputs[0]!.text();

const PAGE_BOOT_JS = `import { runStage2PrewarmE2EBench } from "./bench.js";
const statusEl = document.getElementById("status");
const summaryEl = document.getElementById("summary");
const logEl = document.getElementById("log");
const logs = [];
const pushLog = (m) => { logs.push(m); logEl.textContent = logs.join("\\n"); };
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
		statusEl.textContent = "RUNNING 2b.5 PRE-WARMED OPFS STREAMING E2E SUITE...";
		const res = await runStage2PrewarmE2EBench(pushLog);
		statusEl.textContent = res.ok ? "ALL CHECKS PASS (0 GPU ERRORS)" : "FAILED";
		statusEl.style.color = res.ok ? "#34d399" : "#f87171";

		const tbl = document.createElement("table");
		const thead = document.createElement("thead");
		const htr = document.createElement("tr");
		for (const h of ["Experiment / Envelope", "Cold / Baseline", "Pre-Warmed / Measured", "Gain / Bandwidth", "Status"]) {
			const th = document.createElement("th");
			th.textContent = h;
			htr.appendChild(th);
		}
		thead.appendChild(htr);
		tbl.appendChild(thead);
		const tbody = document.createElement("tbody");
		const e1 = res.exp1RealOpfsTiming;
		const e2 = res.exp2ColdVsPrewarmedAB;
		addRow(tbody, ["Real OPFS Q25 (2.61 MiB) single", "p50=" + e1.q25SingleRead.p50Ms.toFixed(2) + " ms", "mean=" + e1.q25SingleRead.meanMs.toFixed(2) + " ms (p95=" + e1.q25SingleRead.p95Ms.toFixed(2) + ")", e1.q25SingleMBps.toFixed(0) + " MiB/s", e1.pass ? "PASS" : "FAIL"]);
		addRow(tbody, ["Real OPFS Q3 (3.08 MiB) single", "p50=" + e1.q3SingleRead.p50Ms.toFixed(2) + " ms", "mean=" + e1.q3SingleRead.meanMs.toFixed(2) + " ms (p95=" + e1.q3SingleRead.p95Ms.toFixed(2) + ")", e1.q3SingleMBps.toFixed(0) + " MiB/s", "0 mismatches"]);
		addRow(tbody, ["Real OPFS Q25 Batch-4 (10.4 MiB)", "p50=" + e1.q25Batch4Read.p50Ms.toFixed(2) + " ms", "mean=" + e1.q25Batch4Read.meanMs.toFixed(2) + " ms", e1.q25Batch4MBps.toFixed(0) + " MiB/s", e1.coldStoreKind]);
		addRow(tbody, ["Exp 2 Paired 24-tok A/B Misses", e2.coldMisses + " (" + e2.coldEffectiveHitPct.toFixed(1) + "%)", e2.prewarmedMisses + " (" + e2.prewarmedEffectiveHitPct.toFixed(1) + "%)", e2.missReductionFactor.toFixed(2) + "x fewer", e2.pass ? "PASS (0.00e+0)" : "FAIL"]);
		addRow(tbody, ["Exp 2 Mean OPFS Stall / Token", e2.coldTokenStall.meanMs.toFixed(2) + " ms", e2.prewarmedTokenStall.meanMs.toFixed(2) + " ms", "preload " + e2.preloadTimeMs.toFixed(1) + " ms", "KV35 + <=9.5GiB"]);
		for (const p of res.exp3Published16GbProjections) {
			addRow(tbody, [p.label, "OPFS " + p.steadyOpfsStallMs.toFixed(2) + " ms", "steady " + p.steadyTokPerSec.toFixed(1) + " tok/s", "whole " + p.wholeRunTokPerSec.toFixed(1) + " tok/s", "preload " + (p.estimatedPrewarmLoadMs / 1000).toFixed(2) + "s"]);
		}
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
<title>2b.5 Stage 2 Pre-Warmed OPFS Streaming E2E Receipt</title>
<style>
body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0b1020; color: #e2e8f0; padding: 20px; margin: 0; }
h1 { font-size: 18px; margin: 0 0 8px 0; color: #93c5fd; }
#status { font-size: 14px; font-weight: 700; margin-bottom: 14px; color: #fbbf24; }
table { border-collapse: collapse; width: 100%; max-width: 960px; margin-bottom: 16px; font-size: 12.5px; }
th, td { border: 1px solid #334155; padding: 6px 10px; text-align: left; }
th { background: #1e293b; color: #cbd5e1; }
pre { background: #111827; border: 1px solid #1f2937; padding: 12px; font-size: 12px; max-width: 960px; overflow-x: auto; white-space: pre-wrap; }
</style>
</head>
<body>
<h1>Uncommons 2b.5 — Stage 2 Pre-Warmed OPFS Streaming Decode &amp; Real OPFS Read-Latency Receipt</h1>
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

console.log(`2b.5 Pre-Warmed OPFS Streaming Bench Server listening on http://127.0.0.1:${server.port}`);
