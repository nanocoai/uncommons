// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Local Bun HTTP server for live Chrome paired A/B verification & GPU-timestamp benchmarking
// of fused Inkling 2 Mini depth-mix vs deployed bf16-dense.ts.
// Usage: bun run inference/webgpu/inkling-depth-mix-server.ts [--port 4245] [--out <file>]

import { dirname, join } from "node:path";

const args = process.argv.slice(2);
const argVal = (flag: string, def: string) => {
	const i = args.indexOf(flag);
	return i >= 0 && args[i + 1] ? args[i + 1]! : def;
};
const PORT = Number(argVal("--port", "4245"));
if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) {
	throw new RangeError(`Invalid --port ${PORT}; expected integer in 0..65535`);
}
const OUT_PATH = argVal("--out", "");
const DIR = dirname(import.meta.path);
const MAX_DONE_BYTES = 1024 * 1024;

const built = await Bun.build({
	entrypoints: [join(DIR, "inkling-depth-mix-bench.ts")],
	target: "browser",
	format: "esm",
});
if (!built.success) {
	console.error("inkling-depth-mix-bench.ts build failed:", built.logs);
	process.exit(1);
}
const appJs = await built.outputs[0]!.text();

const esc = (s: unknown) =>
	String(s ?? "")
		.replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\uFFFD]/g, "·")
		.replace(/&/g, "&amp;")
		.replace(/</g, "&lt;")
		.replace(/>/g, "&gt;")
		.replace(/"/g, "&quot;");

const fmtNum = (v: unknown, fallback = "N/A") => {
	const n = typeof v === "number" ? v : Number(v);
	return Number.isFinite(n) ? String(n) : fallback;
};

const fmtExp = (v: unknown) => {
	const n = typeof v === "number" ? v : Number(v);
	return Number.isFinite(n) ? n.toExponential(2) : "N/A";
};

const SHARED_CSS = `
  *, *::before, *::after { box-sizing: border-box; }
  body { margin: 0 auto; max-width: 1120px; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: #0a0f1d; color: #e2e8f0; padding: 20px 24px; overflow-x: hidden; }
  h1 { margin: 0 0 6px; font-size: 20px; line-height: 1.25; }
  .sub { color: #94a3b8; font-size: 13px; line-height: 1.45; margin-bottom: 16px; word-break: break-word; }
  .sub.fail { color: #fca5a5; }
  .banner-fail { background: #3b0d14; border: 1px solid #ef4444; color: #fecaca; border-radius: 8px; padding: 10px 12px; margin-bottom: 14px; font-size: 12.5px; word-break: break-word; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 12px 14px; min-width: 0; }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; }
  .val { font-size: 20px; font-weight: 700; margin-top: 4px; color: #f8fafc; word-break: break-word; }
  .val.ok { color: #4ade80; }
  .val.fail { color: #f87171; }
  .detail { font-size: 11px; color: #94a3b8; margin-top: 3px; line-height: 1.35; word-break: break-word; }
  h2 { font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: #93c5fd; margin: 16px 0 8px; }
  .table-wrap { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; border-radius: 8px; border: 1px solid #1f2937; background: #111827; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 7px 10px; border-bottom: 1px solid #1f2937; text-align: left; vertical-align: top; }
  th { background: #172033; color: #cbd5e1; font-weight: 600; font-size: 11.5px; }
  .foot { margin-top: 12px; font-size: 11px; color: #64748b; line-height: 1.45; }
  @media (max-width: 560px) {
    body { padding: 12px; }
    h1 { font-size: 17px; }
    .sub { font-size: 12px; }
    .cards { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    .card { padding: 10px; }
    .val { font-size: 16px; }
    th, td { padding: 6px 8px; font-size: 11.5px; }
  }
`;

const INDEX_HTML = `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>2.2 — Fused Inkling 2 Mini Depth-Mix Paired A/B</title>
<style>${SHARED_CSS}</style>
</head><body>
<div id="app"></div>
<script type="module" src="./app.js"></script>
</body></html>`;

let lastResult: any = null;

function renderReport(r: any): string {
	if (!r) {
		return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><link rel="icon" href="data:,"><title>2.2 Depth-Mix Report — Pending</title><style>${SHARED_CSS}</style></head><body><h1>2.2 — Fused Single-Pass Inkling 2 Mini Depth-Mix</h1><div class="sub">No run captured yet. Open <code>/?auto=1</code> in Chrome first.</div></body></html>`;
	}
	const gpuErrs = Array.isArray(r.gpuErrors) ? r.gpuErrors.length : 0;
	const created = fmtNum(r.gpuLifecycle?.devicesCreated);
	const destroyed = fmtNum(r.gpuLifecycle?.devicesDestroyed);
	const passed = r.correctness?.passed;
	const total = r.correctness?.total;
	const parityOk = Number.isFinite(passed) && Number.isFinite(total) && total > 0 && passed === total;
	const parityLabel = Number.isFinite(passed) && Number.isFinite(total) ? `${passed}/${total} ${parityOk ? "PASS" : "FAIL"}` : "MISSING";
	const runOk = r.ok === true && !r.error && parityOk && gpuErrs === 0 &&
		r.gpuLifecycle?.devicesCreated > 0 && r.gpuLifecycle.devicesCreated === r.gpuLifecycle.devicesDestroyed &&
		Array.isArray(r.benchmarks) && r.benchmarks.length === 2 && r.benchmarks.every((b: any) => b?.pass === true);
	const failBanner = !runOk
		? `<div class="banner-fail"><b>RUN FAILED:</b> ${esc(r.error || `Verification failed (ok=${r.ok}, parity=${parityLabel}, gpuErrors=${gpuErrs})`)}</div>`
		: "";

	const rowsHtml = Array.isArray(r.benchmarks)
		? r.benchmarks
				.map(
					(b: any) =>
						`<tr><td>${esc(b.name)}</td><td>${esc(fmtNum(b.baselineDispatches))} → <b>${esc(fmtNum(b.fusedDispatches))}</b></td><td>${esc(fmtNum(b.baselineMedianMs))} ms (min ${esc(fmtNum(b.baselineMinMs))})</td><td><b>${esc(fmtNum(b.fusedMedianMs))} ms</b> (min ${esc(fmtNum(b.fusedMinMs))})</td><td><b>${esc(fmtNum(b.speedup))}×</b> (-${esc(fmtNum(b.msSaved))} ms)</td><td>${b.pass === true ? `PASS (${esc(fmtNum(b.outputChecked))}, Δ=${esc(fmtExp(b.maxAbsErr))})` : "FAIL"}</td></tr>`,
				)
				.join("")
		: `<tr><td colspan="6">Benchmark telemetry missing</td></tr>`;

	return `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>2.2 — Fused Inkling 2 Mini Depth-Mix Report</title>
<style>${SHARED_CSS}</style>
</head><body>
  <h1>2.2 — Fused Single-Pass Inkling 2 Mini Depth-Mix (Cached AttnRes + SConv + RMSNorm)</h1>
  <div class="sub ${runOk ? "" : "fail"}">${r.adapter ? `${esc(r.adapter.vendor)} / ${esc(r.adapter.architecture)} · subgroups=${esc(r.adapter.subgroups)} · timestamps=${esc(r.adapter.timestampQuery)}` : "Adapter unavailable"} · GPU devices=${esc(created)}/${esc(destroyed)} · GPU errors=${gpuErrs}</div>
  ${failBanner}
  <div class="cards">
    <div class="card"><div class="label">Exactness (SG + WG)</div><div class="val ${parityOk ? "ok" : "fail"}">${esc(parityLabel)}</div><div class="detail">worst max|gpu-cpu| = ${esc(fmtExp(r.correctness?.worstMaxAbsErr))}</div></div>
    <div class="card"><div class="label">120-Dispatch AttnRes</div><div class="val ${runOk ? "ok" : "fail"}">${r.summary ? `${esc(fmtNum(r.summary.attnRes120FusedMs))} ms` : "N/A"}</div><div class="detail">vs ${esc(fmtNum(r.summary?.attnRes120BaseMs))} ms (${esc(fmtNum(r.summary?.attnRes120Speedup))}× faster)</div></div>
    <div class="card"><div class="label">48-Visit SConv+AttnRes</div><div class="val ${runOk ? "ok" : "fail"}">${r.summary ? `${esc(fmtNum(r.summary.full48FusedMs))} ms` : "N/A"}</div><div class="detail">vs ${esc(fmtNum(r.summary?.full48BaseMs))} ms (${esc(fmtNum(r.benchmarks?.[1]?.baselineDispatches))} → ${esc(fmtNum(r.benchmarks?.[1]?.fusedDispatches))} disp)</div></div>
    <div class="card"><div class="label">Component Speedup</div><div class="val ${runOk ? "ok" : "fail"}">${r.summary ? `${esc(fmtNum(r.summary.full48Speedup))}×` : "N/A"}</div><div class="detail">saves ${esc(fmtNum(r.summary?.full48MsSaved))} ms/token (within FP32 tolerance)</div></div>
  </div>
  <h2>Paired Interleaved GPU-Timestamp A/B vs Deployed bf16-dense.ts (H=2304)</h2>
  <div class="table-wrap"><table><thead><tr><th>Workload</th><th>Dispatches</th><th>bf16-dense.ts</th><th>Fused depth-mix</th><th>Speedup</th><th>Output / State Parity</th></tr></thead><tbody>${rowsHtml}</tbody></table></div>
  <div class="foot">${esc(r.note || "")}</div>
</body></html>`;
}

const server = Bun.serve({
	port: PORT,
	hostname: "127.0.0.1",
	maxRequestBodySize: MAX_DONE_BYTES,
	async fetch(req) {
		const url = new URL(req.url);
		const p = url.pathname.replace(/\/+$/, "") || "/";
		if (req.method === "GET" && (p === "/" || p === "/index.html")) {
			return new Response(INDEX_HTML, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (req.method === "GET" && p === "/favicon.ico") {
			return new Response(null, { status: 204 });
		}
		if (req.method === "GET" && p === "/app.js") {
			return new Response(appJs, { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (req.method === "POST" && p === "/done") {
			try {
				const rawText = await req.text();
				if (new TextEncoder().encode(rawText).byteLength > MAX_DONE_BYTES) {
					return new Response(JSON.stringify({ error: "Payload too large" }), { status: 413, headers: { "content-type": "application/json" } });
				}
				const parsed = JSON.parse(rawText);
				if (!parsed || typeof parsed !== "object" || Array.isArray(parsed) || typeof parsed.ok !== "boolean" ||
					(parsed.benchmarks !== undefined && (!Array.isArray(parsed.benchmarks) || parsed.benchmarks.some((b: any) => !b || typeof b !== "object" || Array.isArray(b)))) ||
					(parsed.gpuErrors !== undefined && (!Array.isArray(parsed.gpuErrors) || parsed.gpuErrors.some((s: any) => typeof s !== "string")))) {
					return new Response(JSON.stringify({ error: "Invalid result payload" }), { status: 400, headers: { "content-type": "application/json" } });
				}
				lastResult = parsed;
				if (OUT_PATH) await Bun.write(OUT_PATH, JSON.stringify(lastResult, null, 2));
				console.log(`DEPTH_MIX_DONE ok=${lastResult.ok} parity=${lastResult.correctness?.passed}/${lastResult.correctness?.total} attnRes120=${lastResult.summary?.attnRes120BaseMs}->${lastResult.summary?.attnRes120FusedMs}ms full48=${lastResult.summary?.full48BaseMs}->${lastResult.summary?.full48FusedMs}ms (${lastResult.summary?.full48Speedup}x) devices=${lastResult.gpuLifecycle?.devicesCreated}/${lastResult.gpuLifecycle?.devicesDestroyed} gpuErrors=${lastResult.gpuErrors?.length ?? 0}`);
				return new Response("ok");
			} catch {
				return new Response(JSON.stringify({ error: "Malformed JSON" }), { status: 400, headers: { "content-type": "application/json" } });
			}
		}
		if (req.method === "GET" && p === "/result") {
			if (!lastResult) return new Response(JSON.stringify({ error: "No run recorded yet" }), { status: 404, headers: { "content-type": "application/json" } });
			return new Response(JSON.stringify(lastResult, null, 2), { headers: { "content-type": "application/json" } });
		}
		if (req.method === "GET" && p === "/report") {
			return new Response(renderReport(lastResult), { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		return new Response("Not found", { status: 404 });
	},
});

console.log(`DEPTH_MIX_SERVER_READY:${server.port}`);
