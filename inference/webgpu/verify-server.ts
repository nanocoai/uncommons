// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Serves the multi-token verify benchmark: `bun inference/webgpu/verify-server.ts [port] [outDir]`, then open
// http://127.0.0.1:4179/ in Chrome (WebGPU; in the OS: `commons-host open-preview 4179`). The page POSTs its
// result here; it is written to outDir/verify-result.json, plus browser-costs-{same,random}.json in the
// calibration format of training/dspark/benchmark.py --browser-costs. GET /report renders the last result as a table.
import path from "node:path";
import { mkdir } from "node:fs/promises";

type Report = {
	env?: { vendor?: string; architecture?: string };
	passed?: boolean;
	correctness?: { maxAbsErr: number }[];
	verify?: { steps: { mode: string; tokens: number; meanUnionExperts: number; weightGB: number; bestMs: number }[] };
};

const dir = import.meta.dir;
const port = Number(process.argv[2] ?? 4179);
const outDir = path.resolve(process.argv[3] ?? "verify-out");
const page = `<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Q4G64 multi-token verify</title>
<style>body{font:13px ui-monospace,monospace;margin:16px;background:#111;color:#ddd}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>
<h1 style="font-size:15px">Speculative verify cost, T = K+1 tokens per step</h1><pre id="out"></pre><script type="module" src="verify.js"></script>`;

Bun.serve({
	port,
	hostname: "127.0.0.1",
	async fetch(req) {
		const { pathname } = new URL(req.url);
		if (pathname === "/favicon.ico") return new Response(null, { status: 204 });
		if (pathname === "/") return new Response(page, { headers: { "content-type": "text/html; charset=utf-8" } });
		if (pathname === "/verify.js") {
			const built = await Bun.build({ entrypoints: [path.join(dir, "verify-bench.ts")], target: "browser", format: "esm" });
			if (!built.success) return new Response(built.logs.map(String).join("\n"), { status: 500 });
			return new Response(await built.outputs[0]!.text(), { headers: { "content-type": "text/javascript", "cache-control": "no-store" } });
		}
		if (pathname === "/report") {
			const file = Bun.file(path.join(outDir, "verify-result.json"));
			if (!(await file.exists())) return new Response("No result yet", { status: 404 });
			const r = (await file.json()) as Report;
			const esc = (v: unknown) => String(v).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
			const row = (cells: unknown[]) => `<tr>${cells.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`;
			const steps = r.verify?.steps ?? [];
			const base = (mode: string) => steps.find((s) => s.mode === mode && s.tokens === 1)?.bestMs ?? NaN;
			const html = `<!doctype html><meta charset="utf-8"><title>Verify cost report</title>
<style>body{font:13px ui-monospace,monospace;margin:16px;background:#111;color:#ddd}td,th{padding:2px 10px;text-align:right}th{color:#9cf}</style>
<h1 style="font-size:15px">Inkling 2 Mini verify step, T = K+1 tokens (${esc(r.env?.vendor)} ${esc(r.env?.architecture)})</h1>
<p>correctness: ${r.passed ? "PASSED" : "FAILED"}, ${esc(r.correctness?.length ?? 0)} checks, max |gpu-ref| ${esc(Math.max(...(r.correctness ?? []).map((c) => c.maxAbsErr)).toExponential(2))}</p>
<table><tr><th>routing</th><th>T</th><th>experts/visit</th><th>weight GB</th><th>best ms</th><th>× T=1</th></tr>
${steps.map((s) => row([s.mode, s.tokens, s.meanUnionExperts, s.weightGB, s.bestMs, (s.bestMs / base(s.mode)).toFixed(2)])).join("\n")}</table>`;
			return new Response(html, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (pathname === "/result" && req.method === "POST") {
			const body = await req.text();
			if (body.length > 4_000_000) return new Response("Too large", { status: 413 });
			const result = JSON.parse(body) as { calibration?: Record<string, unknown> };
			await mkdir(outDir, { recursive: true });
			await Bun.write(path.join(outDir, "verify-result.json"), JSON.stringify(result, null, 2) + "\n");
			for (const [mode, costs] of Object.entries(result.calibration ?? {})) {
				if (mode === "same" || mode === "random") await Bun.write(path.join(outDir, `browser-costs-${mode}.json`), JSON.stringify(costs, null, 2) + "\n");
			}
			console.log(`result written to ${outDir}`);
			return new Response("ok");
		}
		return new Response("Not found", { status: 404 });
	},
});
console.log(`Multi-token verify benchmark: http://127.0.0.1:${port}/ (results -> ${outDir})`);
