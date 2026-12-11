// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Local Bun server for the fused Inkling 2 Mini WebGPU ops exactness & 48-visit decode floor benchmark.
// Usage: bun run inference/webgpu/inkling-ops-server.ts [--port 4186] [--out /tmp/inkling-ops-result.json]

import { dirname, join } from "node:path";

const args = process.argv.slice(2);
const argVal = (flag: string, def: string) => {
	const i = args.indexOf(flag);
	return i >= 0 && args[i + 1] ? args[i + 1]! : def;
};
const PORT = Number(argVal("--port", "4186"));
const OUT_PATH = argVal("--out", "");
const DIR = dirname(import.meta.path);

const build = await Bun.build({
	entrypoints: [join(DIR, "inkling-ops-bench.ts")],
	target: "browser",
	format: "esm",
});
if (!build.success) {
	console.error("Build failed:", build.logs);
	process.exit(1);
}
const benchJs = await build.outputs[0]!.text();

const esc = (s: unknown) =>
	String(s ?? "")
		.replace(/&/g, "&amp;")
		.replace(/</g, "&lt;")
		.replace(/>/g, "&gt;")
		.replace(/"/g, "&quot;");

let lastResult: any = null;

function renderReport(r: any): string {
	if (!r) {
		return `<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><body style="font-family:system-ui;background:#0b1020;color:#e2e8f0;padding:24px">No benchmark run captured yet. Open <code>/</code> in Chrome first.</body>`;
	}
	const ex = r.exactness ?? { passed: 0, total: 0, maxAbsErr: 0 };
	const el = r.elementwise;
	const fd = r.fullDecode;
	const contexts = Array.isArray(fd?.contexts) ? fd.contexts.filter((c: any) => c && Number.isFinite(c.ctx) && c.unfused && c.fusedF32Router && c.fusedF16Router) : [];
	const errorCount = (r.gpuErrors ?? []).length;
	const passed = r.ok === true && ex.total > 0 && ex.passed === ex.total && errorCount === 0;
	const ctxRows = contexts
		.map((c: any) => `<tr>
			<td><b>${esc(c.ctx === 1024 ? "1K" : c.ctx === 4096 ? "4K" : c.ctx === 16384 ? "16K" : c.ctx === 32768 ? "32K" : c.ctx)}</b></td>
			<td>${esc(c.trafficGB)} GB</td>
			<td>${esc(c.unfused.bestMs)} ms (${esc(c.unfused.stepsPerSecBest)} steps/s)</td>
			<td><b>${esc(c.fusedF32Router.bestMs)} ms (${esc(c.fusedF32Router.stepsPerSecBest)} steps/s)</b></td>
			<td style="color:#4ade80"><b>${esc(c.fusedF16Router.bestMs)} ms (${esc(c.fusedF16Router.stepsPerSecBest)} steps/s)</b></td>
			<td>${esc(c.fusedF16Router.speedupVsUnfused)}×</td>
			<td>${esc(c.fusedF16Router.logicalGBps)} GB/s</td>
			<td>${c.validatedFiniteNonZero ? "PASS" : "FAIL"}</td>
		</tr>`)
		.join("");

	const breakRows = (Array.isArray(el?.breakdown) ? el.breakdown : [])
		.map((b: any) => `<tr><td>${esc(b.name)}</td><td>${esc(b.calls)}</td><td>${esc(b.bestMs)} ms</td><td>${esc(b.medianMs)} ms</td><td>${esc(b.usPerCallBest)} µs</td></tr>`)
		.join("");

	const c1k = contexts.find((c: any) => c.ctx === 1024);
	const c32k = contexts.find((c: any) => c.ctx === 32768);

	return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fused WebGPU synthetic workload</title>
<style>
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: #0a0f1d; color: #e2e8f0; padding: 20px 24px; }
  h1 { margin: 0 0 4px; font-size: 20px; letter-spacing: -0.01em; }
  .sub { color: #94a3b8; font-size: 13px; margin-bottom: 16px; }
  .cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px; }
  .card { background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 12px 14px; }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; }
  .val { font-size: 22px; font-weight: 700; margin-top: 4px; color: #f8fafc; }
  .val.ok { color: #4ade80; }
  .val.bad, .error { color: #fca5a5; }
  .detail { font-size: 11px; color: #94a3b8; margin-top: 2px; }
  h2 { font-size: 14px; text-transform: uppercase; letter-spacing: 0.05em; color: #93c5fd; margin: 16px 0 8px; }
  table { width: 100%; border-collapse: collapse; background: #111827; border-radius: 8px; overflow: hidden; font-size: 12.5px; }
  th, td { padding: 7px 10px; border-bottom: 1px solid #1f2937; text-align: left; }
  th { background: #172033; color: #cbd5e1; font-weight: 600; font-size: 11.5px; }
  .foot { margin-top: 12px; font-size: 11px; color: #64748b; }
  .scope { font-size: 13px; line-height: 1.5; color: #cbd5e1; margin: 12px 0 16px; }
  .table-scroll { overflow-x: auto; max-width: 100%; }
  td, th { white-space: nowrap; }
  @media (max-width: 700px) { body { padding: 16px; } .cards { grid-template-columns: repeat(2, minmax(0,1fr)); } .card { min-width: 0; padding: 10px; } .val { font-size: 20px; overflow-wrap: anywhere; } }
</style>
</head>
<body>
  <h1>Fused WebGPU ops — synthetic 48-visit workload</h1>
  <div class="sub">Hardware: ${esc(r.adapter?.vendor)} / ${esc(r.adapter?.architecture)} · subgroups=${esc(r.adapter?.subgroups)} · GPU timestamps=${esc(r.adapter?.timestamps)} · GPU errors=${esc((r.gpuErrors ?? []).length)}</div>
  <p class="scope">Shape-matched Q4 scaffold primitives with a shared expert bank and seeded KV history. These timings measure synthetic steps; trained-model graph parity, token feedback, weight streaming and host costs remain outside this workload.</p>
  ${r.error ? `<p class="error">${esc(r.error)}</p>` : ""}
  <div class="cards">
    <div class="card">
      <div class="label">Exactness Parity</div>
      <div class="val ${passed ? "ok" : "bad"}">${esc(ex.passed)} / ${esc(ex.total)} ${passed ? "PASS" : "FAIL"}</div>
      <div class="detail">max Δ ${esc(Number(ex.maxAbsErr ?? 0).toExponential(2))} · ${esc(errorCount)} GPU errors</div>
    </div>
    <div class="card">
      <div class="label">48-Visit Non-Matmul Fusion</div>
      <div class="val">${el?.fusedF16Router ? `${esc(el.fusedF16Router.speedupBest)}×` : "—"}</div>
      <div class="detail">${el?.fusedF16Router ? `${esc(el.unfused.bestMs)} → ${esc(el.fusedF16Router.bestMs)} ms (${esc(el.unfused.dispatches)} → ${esc(el.fusedF16Router.dispatches)} dispatches)` : "Not measured in this run"}</div>
    </div>
    <div class="card">
      <div class="label">Synthetic steps @ 1K ctx · best</div>
      <div class="val">${esc(c1k?.fusedF16Router?.stepsPerSecBest ?? "—")} steps/s</div>
      <div class="detail">${c1k ? `${esc(c1k.fusedF16Router.bestMs)} ms/step (${esc(c1k.fusedF16Router.dispatches)} dispatches)` : "Not measured in this run"}</div>
    </div>
    <div class="card">
      <div class="label">Synthetic steps @ 32K ctx · best</div>
      <div class="val">${esc(c32k?.fusedF16Router?.stepsPerSecBest ?? "—")} steps/s</div>
      <div class="detail">${c32k ? `${esc(c32k.fusedF16Router.bestMs)} ms/step · ${esc(c32k.fusedF16Router.logicalGBps)} logical GB/s` : "Not measured in this run"}</div>
    </div>
  </div>

  <h2>Repeated synthetic 48-visit workload · GPU compute time</h2>
  <div class="table-scroll"><table>
    <thead><tr><th>Context</th><th>Logical traffic</th><th>Unfused</th><th>Fused f32-Router</th><th>Fused f16-Router</th><th>Speedup</th><th>Logical GB/s</th><th>All outputs / f32 parity</th></tr></thead>
    <tbody>${ctxRows}</tbody>
  </table></div>

  <h2>Isolated primitive breakdown · 48 synthetic visits</h2>
  <div class="table-scroll"><table>
    <thead><tr><th>Fused Kernel</th><th>Calls / Sweep</th><th>Best Total</th><th>Median Total</th><th>µs / Call</th></tr></thead>
    <tbody>${breakRows}</tbody>
  </table></div>

  <div class="foot">Matrix dimensions: H=2304, 24Q/8KV×128, E=128 top-8 inter=1152, padded vocabulary201024. The scaffold uses SiLU/sigmoid control, raw-softmax routing and RoPE; the published model's message controllers, learned attention and mixed expert formats still require integration. Logical bandwidth includes reused/cached data.</div>
</body>
</html>`;
}

const INDEX_HTML = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Fused WebGPU scaffold benchmark</title></head>
<body style="font-family:monospace;background:#0a0f1d;color:#e2e8f0;padding:16px">
<div id="status">Loading inkling-ops-bench.js...</div>
<pre id="out" style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px"></pre>
<script type="module" src="./bench.js"></script>
</body></html>`;

const server = Bun.serve({
	port: PORT,
	async fetch(req) {
		const url = new URL(req.url);
		const p = url.pathname.replace(/\/+$/, "") || "/";
		if (req.method === "GET" && p === "/favicon.ico") return new Response(null, { status: 204 });
		if (req.method === "GET" && (p === "/" || p === "/index.html")) {
			return new Response(INDEX_HTML, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (req.method === "GET" && p === "/bench.js") {
			return new Response(benchJs, { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (req.method === "POST" && p === "/done") {
			try {
				const parsed = JSON.parse(await req.text());
          if (!parsed || typeof parsed !== "object" || Array.isArray(parsed) || typeof parsed.ok !== "boolean") {
					return new Response(JSON.stringify({ error: "Invalid result payload" }), { status: 400, headers: { "content-type": "application/json" } });
				}
				lastResult = parsed;
				if (OUT_PATH) await Bun.write(OUT_PATH, JSON.stringify(lastResult, null, 2));
				console.log(`BENCH_DONE ok=${lastResult.ok} exactness=${lastResult.exactness?.passed}/${lastResult.exactness?.total} gpuErrors=${lastResult.gpuErrors?.length ?? 0}`);
				return new Response("ok");
			} catch {
				return new Response(JSON.stringify({ error: "Malformed JSON" }), { status: 400, headers: { "content-type": "application/json" } });
			}
		}
		if (req.method === "GET" && p === "/result") {
			if (!lastResult) return new Response(JSON.stringify({ error: "No result recorded yet" }), { status: 404, headers: { "content-type": "application/json" } });
			return new Response(JSON.stringify(lastResult, null, 2), { headers: { "content-type": "application/json" } });
		}
		if (req.method === "GET" && p === "/report") {
			return new Response(renderReport(lastResult), { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		return new Response("Not found", { status: 404 });
	},
});

console.log(`INKLING_OPS_SERVER_READY:${server.port}`);
