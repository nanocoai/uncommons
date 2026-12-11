// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Serves the R.5 WebGPU batched Q4G64 verify & prefill GEMM benchmark:
//   bun inference/webgpu/prefill-server.ts [port] [outDir]
// Open http://127.0.0.1:4181/?reps=5 in Chrome (or `commons-host open-preview 4181 "/?reps=5"`).
// POST /result saves prefill-result.json; GET /report renders a 30-second visual proof dashboard.
import path from "node:path";
import { mkdir } from "node:fs/promises";

interface MatrixRow {
	shape: string;
	kernel: string;
	tokens: number;
	bestMs: number;
	medianMs: number;
	weightGBps: number;
	tflops: number;
	tokPerSec: number;
}

interface InklingRow {
	regime: "verify" | "prefill";
	kernel: string;
	routing: string;
	tokens: number;
	meanUnionExperts: number;
	avgToksPerExpert?: number;
	weightGB: number;
	bestMs: number;
	medianMs: number;
	weightGBps: number;
	tflops: number;
	tokPerSec: number;
	medianTokPerSec: number;
}

interface PrefillReport {
	error?: string;
	env?: { vendor?: string; architecture?: string; subgroups?: boolean; shaderF16?: boolean; gpuTimestamps?: boolean; reps?: number };
	passed?: boolean;
	f32MaxErr?: number;
	f16MaxErr?: number;
	correctness?: { passed: boolean; precision: string; maxAbsErr: number }[];
	matrixSweep?: MatrixRow[];
	bestStagedR?: number;
	inklingSteps?: InklingRow[];
	gpuErrors?: string[];
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
	value !== null && typeof value === "object" && !Array.isArray(value);
const hasNumbers = (row: Record<string, unknown>, fields: string[]) =>
	fields.every((field) => Number.isFinite(row[field]));

function isPrefillReport(value: unknown): value is PrefillReport {
	if (!isRecord(value)) return false;
	const { error, env, passed, f32MaxErr, f16MaxErr, correctness, matrixSweep, inklingSteps, gpuErrors } = value;
	if (error !== undefined && typeof error !== "string") return false;
	if (error === undefined && (!isRecord(env) || typeof passed !== "boolean" || !Array.isArray(correctness))) return false;
	if (env !== undefined && !isRecord(env)) return false;
	if (passed !== undefined && typeof passed !== "boolean") return false;
	if (f32MaxErr !== undefined && !Number.isFinite(f32MaxErr)) return false;
	if (f16MaxErr !== undefined && !Number.isFinite(f16MaxErr)) return false;
	if (correctness !== undefined && !Array.isArray(correctness)) return false;
	if (gpuErrors !== undefined && !Array.isArray(gpuErrors)) return false;
	if (matrixSweep !== undefined && !(Array.isArray(matrixSweep) && matrixSweep.every((row) =>
		isRecord(row) && typeof row.kernel === "string" && hasNumbers(row, ["tokens", "tflops"])))) return false;
	if (inklingSteps !== undefined && !(Array.isArray(inklingSteps) && inklingSteps.every((row) =>
		isRecord(row) && (row.regime === "verify" || row.regime === "prefill") &&
		typeof row.kernel === "string" && typeof row.routing === "string" &&
		hasNumbers(row, ["tokens", "meanUnionExperts", "weightGB", "bestMs", "medianMs", "weightGBps", "tflops", "tokPerSec"]) &&
		(row.avgToksPerExpert === undefined || Number.isFinite(row.avgToksPerExpert))))) return false;
	return true;
}

const dir = import.meta.dir;
const port = Number(process.argv[2] ?? 4181);
const outDir = path.resolve(process.argv[3] ?? "prefill-out");

const page = `<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R.5 WebGPU Q4G64 Prefill &amp; Verify GEMM</title>
<style>body{font:13px ui-monospace,monospace;margin:16px;background:#0d1117;color:#e6edf3}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>
<h1 style="font-size:15px">R.5 WebGPU Q4G64 Prefill &amp; Verify GEMM (T = 1..128)</h1>
<pre id="out"></pre><script type="module" src="prefill.js"></script>`;

const esc = (v: unknown) => String(v ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

function renderSvgChart(matrix: MatrixRow[]): string {
	const W = 540, H = 190, padL = 48, padR = 14, padT = 16, padB = 28;
	const plotW = W - padL - padR, plotH = H - padT - padB;
	const ts = [1, 2, 4, 5, 8, 9, 16, 32, 64, 128];
	const xAt = (t: number) => padL + (ts.indexOf(t) / (ts.length - 1)) * plotW;
	const maxTf = Math.max(1, ...matrix.map((m) => m.tflops)) * 1.12;
	const yAt = (tf: number) => padT + plotH - (tf / maxTf) * plotH;

	const seriesDefs = [
		{ key: "2.3b_verify_R2", label: "2.3b verify (unstaged)", color: "#f85149" },
		{ key: "stagedVerify_f32_R2", label: "stagedVerify f32 R2", color: "#79c0ff" },
		{ key: "stagedVerify_f16_R2", label: "stagedVerify f16 BK1024", color: "#58a6ff" },
		{ key: "tiledGemm_M64_f32", label: "tiledGemm M64 f32", color: "#d29922" },
		{ key: "tiledGemm_M64_f16", label: "tiledGemm M64 f16", color: "#3fb950" },
	];

	const grid = [0, 0.25, 0.5, 0.75, 1]
		.map((f) => {
			const val = maxTf * f;
			const y = yAt(val).toFixed(1);
			return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#21262d"/><text x="${padL - 6}" y="${Number(y) + 3}" text-anchor="end" fill="#8b949e" font-size="9">${val.toFixed(1)}</text>`;
		})
		.join("");

	const xTicks = ts
		.map((t) => `<text x="${xAt(t).toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#8b949e" font-size="9">T=${t}</text>`)
		.join("");

	const lines = seriesDefs
		.map((s) => {
			const pts = matrix.filter((m) => m.kernel === s.key && ts.includes(m.tokens)).sort((a, b) => a.tokens - b.tokens);
			if (pts.length === 0) return "";
			const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xAt(p.tokens).toFixed(1)},${yAt(p.tflops).toFixed(1)}`).join(" ");
			const dots = pts.map((p) => `<circle cx="${xAt(p.tokens).toFixed(1)}" cy="${yAt(p.tflops).toFixed(1)}" r="2.8" fill="${s.color}"/>`).join("");
			return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2"/>${dots}`;
		})
		.join("");

	const legend = seriesDefs
		.filter((s) => matrix.some((m) => m.kernel === s.key))
		.map((s) => `<span style="margin-right:10px;white-space:nowrap"><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${s.color};margin-right:4px"></span>${esc(s.label)}</span>`)
		.join("");

	return `<div style="margin:10px 0 6px;font-size:11px;color:#c9d1d9;display:flex;flex-wrap:wrap;gap:4px">${legend}</div>
<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:560px;height:auto;background:#161b22;border:1px solid #30363d;border-radius:8px">
${grid}${xTicks}${lines}
<text x="12" y="${padT + plotH / 2}" transform="rotate(-90 12 ${padT + plotH / 2})" text-anchor="middle" fill="#8b949e" font-size="9">TFLOP/s</text>
</svg>`;
}

function renderReportHtml(r: PrefillReport): string {
	const ink = r.inklingSteps ?? [];
	const matrix = r.matrixSweep ?? [];
	const verifyRows = ink.filter((x) => x.regime === "verify");
	const prefillRows = ink.filter((x) => x.regime === "prefill");
	const baseOf = (kernel: string, routing: string) => verifyRows.find((x) => x.kernel === kernel && x.routing === routing && x.tokens === 1)?.bestMs ?? NaN;

	const bestT9Unstaged = verifyRows.find((x) => x.kernel === "2.3b_verify_R2" && x.routing === "same" && x.tokens === 9);
	const bestT9Staged = verifyRows.find((x) => x.kernel.startsWith("stagedVerify") && x.routing === "same" && x.tokens === 9);
	const verifySpeedup = bestT9Unstaged && bestT9Staged ? (bestT9Unstaged.bestMs / bestT9Staged.bestMs).toFixed(2) : "—";
	const p16Pure = prefillRows.find((x) => x.kernel.startsWith("pureTiled") && x.tokens === 16);
	const p16Hyb = prefillRows.find((x) => x.kernel.startsWith("hybridPrefill") && x.tokens === 16);
	const hybridGain = p16Pure && p16Hyb ? (p16Pure.bestMs / p16Hyb.bestMs).toFixed(2) : "—";
	const peakPrefill = prefillRows.reduce<InklingRow | undefined>((a, b) => (!a || b.tokPerSec > a.tokPerSec ? b : a), undefined);
	const peakMatTf = matrix.reduce<MatrixRow | undefined>((a, b) => (!a || b.tflops > a.tflops ? b : a), undefined);

	const card = (label: string, val: string, sub: string) =>
		`<div class="card"><div class="lbl">${esc(label)}</div><div class="val">${esc(val)}</div><div class="sub">${esc(sub)}</div></div>`;

	return `<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R.5 WebGPU Q4G64 Prefill &amp; Verify Report</title>
<style>
*{box-sizing:border-box}body{font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0;padding:14px;background:#0d1117;color:#e6edf3;max-width:980px}
h1{font-size:17px;margin:0 0 4px}h2{font-size:14px;margin:16px 0 6px;color:#79c0ff}.meta{font-size:12px;color:#8b949e;margin-bottom:12px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:8px;margin-bottom:12px}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px}.lbl{font-size:11px;color:#8b949e}.val{font-size:19px;font-weight:700;color:#3fb950;margin:2px 0}.sub{font-size:11px;color:#c9d1d9}
.tbl-wrap{overflow-x:auto;border:1px solid #30363d;border-radius:8px;background:#161b22}
table{width:100%;border-collapse:collapse;font:12px ui-monospace,monospace}th,td{padding:5px 8px;text-align:right;border-bottom:1px solid #21262d;white-space:nowrap}
th{color:#8b949e;background:#161b22;font-weight:600}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
.scope{margin-top:12px;padding:8px 10px;border-left:3px solid #d29922;background:#161b22;font-size:12px;color:#c9d1d9}
</style>
<h1>R.5 WebGPU Q4G64 Verify &amp; Prefill GEMM — Inkling 2 Mini Shapes</h1>
<div class="meta">${esc(r.env?.vendor)} ${esc(r.env?.architecture)} · subgroups=${esc(r.env?.subgroups)} · shader-f16=${esc(r.env?.shaderF16)} · GPU timestamps=${esc(r.env?.gpuTimestamps)} · ${esc(r.correctness?.length ?? 0)} checks ${r.passed ? "PASSED" : "FAILED"} (f32 max ${esc((r.f32MaxErr ?? 0).toExponential(2))}${r.env?.shaderF16 ? `, f16 max ${(r.f16MaxErr ?? 0).toExponential(2)}` : ""}) · ${esc(r.gpuErrors?.length ?? 0)} GPU errors</div>
${r.error ? `<p>${esc(r.error)}</p>` : ""}
<div class="cards">
${card("Verify T=9 Same-Route", `${verifySpeedup}x`, bestT9Unstaged && bestT9Staged ? `${bestT9Unstaged.bestMs.toFixed(1)} -> ${bestT9Staged.bestMs.toFixed(1)} ms vs 2.3b` : "N/A")}
${card("Hybrid MoE Prefill (T=16)", `${hybridGain}x`, p16Pure && p16Hyb ? `${p16Pure.bestMs.toFixed(0)} -> ${p16Hyb.bestMs.toFixed(0)} ms vs pure tiled` : "N/A")}
${card("48-Visit Peak Prefill", peakPrefill ? `${peakPrefill.tokPerSec} tok/s` : "—", peakPrefill ? `${peakPrefill.kernel} T=${peakPrefill.tokens} · ${peakPrefill.tflops} TF/s` : "N/A")}
${card("Dense QKV Peak Compute", peakMatTf ? `${peakMatTf.tflops} TF/s` : "—", peakMatTf ? `${peakMatTf.kernel} @ T=${peakMatTf.tokens}` : "N/A")}
</div>
<h2>1. Isolated QKV Matrix Crossover (24 x 5120x2304 Q4G64, Interleaved GPU Timestamps)</h2>
${renderSvgChart(matrix)}
<h2>2. Full 48-Visit Inkling 2 Mini Verify Regime (2.3b Unstaged vs Workgroup-Staged X)</h2>
<div class="tbl-wrap"><table><tr><th>kernel</th><th>routing</th><th>T</th><th>experts</th><th>GB</th><th>best ms</th><th>x T=1</th><th>GB/s</th><th>TFLOP/s</th></tr>
${verifyRows.map((x) => `<tr><td>${esc(x.kernel)}</td><td>${esc(x.routing)}</td><td>${x.tokens}</td><td>${x.meanUnionExperts}</td><td>${x.weightGB}</td><td>${x.bestMs.toFixed(2)}</td><td>${(x.bestMs / baseOf(x.kernel, x.routing)).toFixed(2)}x</td><td>${x.weightGBps}</td><td>${x.tflops}</td></tr>`).join("")}
</table></div>
<h2>3. Full 48-Visit Inkling 2 Mini Prefill Regime (Pure Tiled vs Routing-Aware Hybrid, Random Routing)</h2>
<div class="tbl-wrap"><table><tr><th>kernel</th><th>T</th><th>experts</th><th>tok/exp</th><th>GB</th><th>best ms</th><th>med ms</th><th>prefill tok/s</th><th>TFLOP/s</th><th>ms / 1K tok</th></tr>
${prefillRows.map((x) => `<tr><td>${esc(x.kernel)}</td><td>${x.tokens}</td><td>${x.meanUnionExperts}</td><td>${x.avgToksPerExpert ?? "—"}</td><td>${x.weightGB}</td><td>${x.bestMs.toFixed(1)}</td><td>${x.medianMs.toFixed(1)}</td><td><b>${x.tokPerSec}</b></td><td>${x.tflops}</td><td>${((x.bestMs / x.tokens) * 1000).toFixed(0)}</td></tr>`).join("")}
</table></div>
<div class="scope"><b>Explicit Scope:</b> Real Chrome Apple Metal WebGPU kernels on valid finite synthetic Q4G64 weights at Inkling 2 Mini text shapes (48 visits + LM head on final prefill token; attention, norms, RoPE, router, and conv4 excluded). Real Inkling coding expert-activation histograms and native MLX neural-accelerator prefill comparisons require live checkpoint hardware runs.</div>`;
}

Bun.serve({
	port,
	hostname: "127.0.0.1",
	maxRequestBodySize: 8_000_000,
	async fetch(req) {
		const { pathname } = new URL(req.url);
		if (pathname === "/favicon.ico") return new Response(null, { status: 204 });
		if (pathname === "/") return new Response(page, { headers: { "content-type": "text/html; charset=utf-8" } });
		if (pathname === "/prefill.js") {
			const built = await Bun.build({ entrypoints: [path.join(dir, "prefill-bench.ts")], target: "browser", format: "esm" });
			if (!built.success) return new Response(built.logs.map(String).join("\n"), { status: 500 });
			return new Response(await built.outputs[0]!.text(), { headers: { "content-type": "text/javascript", "cache-control": "no-store" } });
		}
		if (pathname === "/report") {
			const file = Bun.file(path.join(outDir, "prefill-result.json"));
			if (!(await file.exists())) return new Response("No result yet", { status: 404 });
			const r: unknown = await file.json();
			if (!isPrefillReport(r)) return new Response("Invalid saved result", { status: 422 });
			return new Response(renderReportHtml(r), { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (pathname === "/result" && req.method === "POST") {
			let parsed: unknown;
			try { parsed = await req.json(); } catch { return new Response("Invalid JSON", { status: 400 }); }
			if (!isPrefillReport(parsed)) return new Response("Invalid benchmark result", { status: 400 });
			await mkdir(outDir, { recursive: true });
			await Bun.write(path.join(outDir, "prefill-result.json"), JSON.stringify(parsed, null, 2) + "\n");
			console.log(`result written to ${outDir}/prefill-result.json`);
			return new Response("ok");
		}
		return new Response("Not found", { status: 404 });
	},
});
console.log(`R.5 WebGPU prefill benchmark: http://127.0.0.1:${port}/ (results -> ${outDir})`);
