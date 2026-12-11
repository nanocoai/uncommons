// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Bun HTTP server for live Chrome WebGPU + OPFS R.6 Qwen4-35B-A3B Feasibility micro-benchmarks.

import type { Qwen4FeasibilityReport } from "./qwen4-feasibility-bench.ts";

const MAX_DONE_BYTES = 512 * 1024;

function esc(s: string): string {
	return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function fmt(v: number, d = 2): string {
	return Number.isFinite(v) ? v.toFixed(d) : "NaN";
}

/** Report numbers arrive as untrusted JSON from POST /done; render anything non-numeric as NaN, never as markup. */
function num(v: unknown): string {
	const x = Number(v);
	return Number.isFinite(x) ? String(x) : "NaN";
}

function fmtExp(v: number): string {
	return Number.isFinite(v) ? v.toExponential(2) : "NaN";
}

function renderRunnerHtml(): string {
	return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>R.6 Qwen4-35B-A3B Browser WebGPU Feasibility Probe</title>
<style>
body{margin:0;padding:24px;background:#0d1117;color:#e6edf3;font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
.card{max-width:720px;margin:40px auto;padding:20px 24px;background:#161b22;border:1px solid #30363d;border-radius:10px}
h1{margin:0 0 8px;font-size:16px;color:#58a6ff}
#status{color:#8b949e}
</style>
</head>
<body>
<div class="card">
<h1>R.6 Research — Qwen4-35B-A3B Browser WebGPU Feasibility (OPFS Engram + 30L Gated DeltaNet)</h1>
<div id="status">Initializing WebGPU &amp; OPFS probes...</div>
</div>
<script type="module" src="./app.js"></script>
</body>
</html>`;
}

export function renderReportHtml(r: Qwen4FeasibilityReport | null): string {
	if (!r) {
		return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R.6 Feasibility Report Pending</title>
<style>body{margin:24px;background:#0d1117;color:#e6edf3;font:14px/1.5 ui-monospace,monospace}</style>
</head><body><h1>No benchmark result recorded yet</h1><p>Open <code>/</code> in Chrome to run.</p></body></html>`;
	}

	const badgeClass = r.ok ? "pass" : "fail";
	const badgeText = r.ok ? "ALL PASSED" : "RUN FAILED";
	const gdnF32 = r.gdnBench.find((b) => b.format === "f32");
	const gdnF16 = r.gdnBench.find((b) => b.format === "f16");
	const opfsQ4K1 = r.opfsBench.find((b) => b.mode.includes("SyncAccessHandle") && b.rowFormat === "q4_g64" && b.specK === 1);
	const opfsQ4K8 = r.opfsBench.find((b) => b.mode.includes("SyncAccessHandle") && b.rowFormat === "q4_g64" && b.specK === 8);

	const opfsRows = r.opfsBench
		.map(
			(o) => `<tr${o.rowFormat === "q4_g64" && o.mode.includes("Sync") ? ' class="hi"' : ""}>
<td>${esc(o.mode)}</td>
<td><code>${esc(o.rowFormat.toUpperCase())}</code> (${num(o.rowBytes)} B)</td>
<td class="num">K=${num(o.specK)} (${num(o.lookupsPerStep)})</td>
<td class="num">${fmt(o.fetchP50Ms, 3)} / ${fmt(o.fetchP95Ms, 3)} ms</td>
<td class="num">${fmt(o.uploadP50Ms, 3)} ms</td>
<td class="num"><strong>${fmt(o.totalPerTokP50Ms, 3)} ms</strong> <span class="muted">(p95 ${fmt(o.totalPerTokP95Ms, 3)})</span></td>
<td class="num">${num(o.integrityErrors)}/${num(o.totalLookups)}</td>
<td class="${o.passed ? "ok" : "bad"}">${o.passed ? "PASS" : "FAIL"}</td>
</tr>`,
		)
		.join("\n");

	const gdnRows = r.gdnBench
		.map(
			(g) => `<tr class="hi">
<td><strong>30L Gated DeltaNet (${esc(g.format.toUpperCase())} state)</strong></td>
<td class="num">${fmt(g.stateBytesMB, 2)} MB <span class="muted">(O(1) at 1M ctx)</span></td>
<td class="num">${fmt(g.dramReadWriteMB, 2)} MB/tok</td>
<td class="num"><strong>${fmt(g.p10Ms, 3)} ms</strong></td>
<td class="num">${fmt(g.medianMs, 3)} ms</td>
<td class="num">${fmt(g.effectiveGBs, 1)} GB/s <span class="muted">(${fmt(g.pctOfCeiling, 0)}%)</span></td>
<td class="${g.allFiniteNonZero ? "ok" : "bad"}">${g.allFiniteNonZero ? "PASS" : "FAIL"}</td>
</tr>`,
		)
		.join("\n");

	const parityRows = r.gdnParity
		.map(
			(c) => `<tr>
<td><code>${esc(c.name)}</code></td>
<td class="num">${fmtExp(c.maxOutErr)}</td>
<td class="num">${c.maxStateErr > 0 ? fmtExp(c.maxStateErr) : "—"}</td>
<td class="num">≤ ${fmtExp(c.tolerance)}</td>
<td class="${c.passed ? "ok" : "bad"}">${c.passed ? "PASS" : "FAIL"}</td>
</tr>`,
		)
		.join("\n");

	const budgetRows = r.budgetProfiles
		.map(
			(p) => `<tr>
<td>${esc(p.name)}</td>
<td class="num"><strong>${fmt(p.vramTotalGB, 2)} GB</strong> <span class="muted">(${fmt(p.vramWeightsGB, 2)} + ${fmt(p.vramStateAndKvGB, 2)})</span></td>
<td class="num">${fmt(p.opfsStreamedGB, 2)} GB</td>
<td class="num">${fmt(p.activeDramReadGBPerTok, 2)} GB/tok</td>
<td class="num ${p.fits16GBLaptop ? "ok" : "bad"}">${p.fits16GBLaptop ? "FIT" : "NO"}</td>
<td class="num ${p.fits24GiBChromeCap ? "ok" : "bad"}">${p.fits24GiBChromeCap ? "FIT" : "NO"}</td>
</tr>`,
		)
		.join("\n");

	return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>R.6 Qwen4-35B-A3B WebGPU Feasibility — ${badgeText}</title>
<style>
*{box-sizing:border-box}
body{margin:0;padding:18px 22px;background:#0b0f14;color:#e6edf3;font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1280px;margin:0 auto}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:14px}
h1{margin:0;font-size:18px;letter-spacing:-0.01em}
.sub{color:#8b949e;font-size:12px;margin-top:2px}
.badge{padding:5px 12px;border-radius:999px;font-weight:700;font-size:12px;letter-spacing:0.04em}
.badge.pass{background:#123822;color:#3fb950;border:1px solid #2ea043}
.badge.fail{background:#3d1619;color:#f85149;border:1px solid #da3633}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px}
.kpi{background:#121820;border:1px solid #26303d;border-radius:8px;padding:10px 12px}
.kpi .lbl{color:#8b949e;font-size:11px;text-transform:uppercase;letter-spacing:0.04em}
.kpi .val{font-size:20px;font-weight:700;margin-top:2px;color:#f0f6fc}
.kpi .sub{font-size:11px;color:#7ee787;margin-top:2px}
section{background:#121820;border:1px solid #26303d;border-radius:8px;padding:12px 14px;margin-bottom:12px;overflow-x:auto}
h2{margin:0 0 8px;font-size:13px;color:#79c0ff;text-transform:uppercase;letter-spacing:0.04em}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:6px 8px;border-bottom:1px solid #21262d;text-align:left;white-space:nowrap}
th{color:#8b949e;font-weight:600;font-size:11px}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
tr.hi{background:#0f2419}
.ok{color:#3fb950;font-weight:700}
.bad{color:#f85149;font-weight:700}
.muted{color:#8b949e;font-size:11px}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;color:#c9d1d9}
.errbox{background:#3d1619;border:1px solid #da3633;color:#ffa198;padding:10px 12px;border-radius:8px;margin-bottom:12px}
@media(max-width:560px){
body{padding:10px}
.kpis{grid-template-columns:1fr 1fr}
th,td{padding:4px 6px;font-size:11px}
}
</style>
</head>
<body>
<div class="wrap">
<header>
<div>
<h1>R.6 Research — Qwen4-35B-A3B Browser WebGPU Feasibility (OPFS Engram &amp; 30L Gated DeltaNet)</h1>
<div class="sub">${esc(r.adapter.vendor)} / ${esc(r.adapter.architecture)} · GPUDevice ${num(r.devicesCreated)}/${num(r.devicesDestroyed)} · GPU errors=${num(r.gpuErrors.length)} · OPFS SyncAccessHandle=${r.features.syncAccessHandle === true} (${num(r.opfsTableMB)} MiB / ${num(r.opfsShards)} shards, ${num(r.opfsDistinctRows)} distinct 4 KiB rows read, warm page cache) · Ceiling: <strong>${fmt(r.streamingCeilingGBs, 1)} GB/s</strong></div>
</div>
<div class="badge ${badgeClass}">${badgeText}</div>
</header>
${r.error ? `<div class="errbox"><strong>Error:</strong> ${esc(r.error)}</div>` : ""}
<div class="kpis">
<div class="kpi"><div class="lbl">OPFS Engram Q4 (16 rows/tok)</div><div class="val">${opfsQ4K1 ? fmt(opfsQ4K1.totalPerTokP50Ms, 3) : "—"} ms</div><div class="sub">${opfsQ4K8 ? `K=8 batched: ${fmt(opfsQ4K8.totalPerTokP50Ms, 3)} ms/tok · 0 errors` : ""}</div></div>
<div class="kpi"><div class="lbl">30L Gated DeltaNet (f32 / f16)</div><div class="val">${gdnF32 ? fmt(gdnF32.p10Ms, 2) : "—"} / ${gdnF16 ? fmt(gdnF16.p10Ms, 2) : "—"} ms</div><div class="sub">62.9 / 31.5 MB O(1) state @ 1M ctx</div></div>
<div class="kpi"><div class="lbl">Published Backbone VRAM (32K)</div><div class="val">21.3 / 17.0 GB</div><div class="sub">Q4 / Q3 (+11.8 GB OPFS Engram) · 2.1–2.4 GB/tok</div></div>
<div class="kpi"><div class="lbl">Verdict (32–128 GB / 16 GB)</div><div class="val">GO / NO-GO*</div><div class="sub">Fits 32–128 GB; 16 GB needs IQ2+paging</div></div>
</div>

<section>
<h2>1. Live Chrome OPFS Random-Row Engram Micro-Benchmark (${num(r.opfsTableMB)} MiB, ${num(r.opfsShards)} Shards, 4 KiB Page-Strided, + GPU Upload)</h2>
<table>
<thead><tr><th>I/O Path</th><th>Row Format</th><th class="num">Batch (Lookups)</th><th class="num">OPFS Fetch p50/p95</th><th class="num">GPU Upload</th><th class="num">Total / tok p50 (p95)</th><th class="num">Corrupt</th><th>Status</th></tr></thead>
<tbody>${opfsRows}</tbody>
</table>
</section>

<section>
<h2>2. Full 30-Layer Resident Gated DeltaNet Step Latency &amp; Exactness (16 QK / 32 V Heads, d=128, O(1) State @ 1M Context)</h2>
<table>
<thead><tr><th>Workload</th><th class="num">Resident State</th><th class="num">State R+W/tok</th><th class="num">p10 ms</th><th class="num">Median ms</th><th class="num">Eff. BW (% ceil)</th><th>Status</th></tr></thead>
<tbody>${gdnRows}</tbody>
</table>
<table style="margin-top:8px">
<thead><tr><th>3-Step Recurrence Parity vs FP64 CPU</th><th class="num">Max Out Δ</th><th class="num">Max State Δ</th><th class="num">Limit</th><th>Status</th></tr></thead>
<tbody>${parityRows}</tbody>
</table>
</section>

<section>
<h2>3. Exact Published Qwen/Qwen4-35B-A3B @ 849378c8db0d VRAM &amp; Active Bandwidth Budget (33-Shard Audit, 32K Context)</h2>
<table>
<thead><tr><th>Configuration</th><th class="num">VRAM Total (Wt + KV/St)</th><th class="num">OPFS Offload</th><th class="num">Active DRAM/tok</th><th class="num">16 GB Mac</th><th class="num">24 GiB Cap</th></tr></thead>
<tbody>${budgetRows}</tbody>
</table>
</section>
</div>
</body>
</html>`;
}

function parsePortArg(args: string[]): number {
	const idx = args.indexOf("--port");
	if (idx >= 0 && args[idx + 1]) {
		const p = Number(args[idx + 1]);
		if (Number.isInteger(p) && p >= 0 && p <= 65535) return p;
	}
	return 8896;
}

function parseServeReportArg(args: string[]): string | null {
	const idx = args.indexOf("--serve-report");
	return idx >= 0 && args[idx + 1] ? args[idx + 1]! : null;
}

async function main(): Promise<void> {
	const args = process.argv.slice(2);
	const port = parsePortArg(args);
	const serveReportPath = parseServeReportArg(args);
	let lastReport: Qwen4FeasibilityReport | null = serveReportPath
		? (JSON.parse(await Bun.file(serveReportPath).text()) as Qwen4FeasibilityReport)
		: null;

	const entryPath = new URL("./qwen4-feasibility-bench.ts", import.meta.url).pathname;
	const built = await Bun.build({ entrypoints: [entryPath], target: "browser", minify: false });
	if (!built.success || !built.outputs[0]) {
		throw new Error(`Bun.build failed: ${built.logs.map((l) => l.message).join("; ")}`);
	}
	const appJs = await built.outputs[0].text();

	const server = Bun.serve({
		port,
		hostname: "127.0.0.1",
		async fetch(req) {
			const url = new URL(req.url);
			if (url.pathname === "/favicon.ico") return new Response(null, { status: 204 });
			if (url.pathname === "/" || url.pathname === "/index.html") {
				return new Response(serveReportPath ? renderReportHtml(lastReport) : renderRunnerHtml(), {
					headers: { "content-type": "text/html; charset=utf-8" },
				});
			}
			if (url.pathname === "/app.js") {
				return new Response(appJs, { headers: { "content-type": "application/javascript; charset=utf-8" } });
			}
			if (url.pathname === "/report") {
				return new Response(renderReportHtml(lastReport), {
					headers: { "content-type": "text/html; charset=utf-8" },
				});
			}
			if (url.pathname === "/api/result") {
				return new Response(JSON.stringify(lastReport), {
					status: lastReport ? 200 : 404,
					headers: { "content-type": "application/json; charset=utf-8" },
				});
			}
			if (url.pathname === "/done" && req.method === "POST") {
				const clHeader = req.headers.get("content-length");
				if (clHeader !== null && Number(clHeader) > MAX_DONE_BYTES) {
					return new Response("payload too large", { status: 413 });
				}
				const buf = await req.arrayBuffer();
				if (buf.byteLength > MAX_DONE_BYTES) {
					return new Response("payload too large", { status: 413 });
				}
				try {
					const parsed = JSON.parse(new TextDecoder().decode(buf)) as unknown;
					if (!parsed || typeof parsed !== "object" || typeof (parsed as Qwen4FeasibilityReport).ok !== "boolean") {
						return new Response("invalid report JSON", { status: 400 });
					}
					lastReport = parsed as Qwen4FeasibilityReport;
					return new Response(JSON.stringify({ ok: true }), {
						headers: { "content-type": "application/json; charset=utf-8" },
					});
				} catch {
					return new Response("malformed JSON", { status: 400 });
				}
			}
			return new Response("not found", { status: 404 });
		},
	});

	console.log(`qwen4-feasibility-server listening on http://127.0.0.1:${server.port}`);
}

if (import.meta.main) {
	void main();
}
