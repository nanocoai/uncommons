// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
import { fetchSafetensorsHeader, type ParsedSafetensorsHeader } from "../loader/safetensors.ts";
import type { DenseQuantBenchReport } from "./inkling-dense-quant-bench.ts";
const INKLING_SAFETENSORS_URL =
 "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/model-00001-of-00001.safetensors";
const ALLOWED_REAL_WEIGHTS: Record<string, string> = {
 wq: "model.llm.layers.0.attn.wq_du.weight",
 unembed: "model.llm.unembed.weight",
};
const MAX_DONE_BYTES = 512 * 1024;
function esc(s: string): string {
 return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function fmtNum(v: number, digits = 2): string {
 return Number.isFinite(v) ? v.toFixed(digits) : "NaN";
}
function fmtExp(v: number): string {
 return Number.isFinite(v) ? v.toExponential(2) : "NaN";
}
function validReport(value: unknown): value is DenseQuantBenchReport {
 const r = value as any, finite = (v: unknown) => typeof v === "number" && Number.isFinite(v), count = (v: unknown) => finite(v) && Number.isSafeInteger(v) && Number(v) >= 0;
 const numbers = (obj: any, keys: string[]) => obj && keys.every(k => finite(obj[k]));
 if (!r || Array.isArray(r) || typeof r.ok !== "boolean" || typeof r.timestamp !== "string" || !r.adapter || ["vendor","architecture","device","description"].some(k => typeof r.adapter[k] !== "string") || typeof r.features?.subgroups !== "boolean" || typeof r.features?.timestampQuery !== "boolean" || !numbers(r.limits,["maxBufferSizeMB","maxStorageBindingMB"]) || ![0,1].includes(r.devicesCreated) || r.devicesDestroyed !== r.devicesCreated || !Array.isArray(r.gpuErrors) || !r.gpuErrors.every((e: unknown) => typeof e === "string") || !numbers(r,["streamingCeilingGBs","streamingBytesMB"]) || !count(r.abRounds) || !count(r.abWarmup) || !numbers(r.abPairParity,["q8R4vsR2MaxDiff","q6R4vsR2MaxDiff"]) || (r.error !== undefined && typeof r.error !== "string")) return false;
 if (!Array.isArray(r.parityChecks) || r.parityChecks.some((c: any) => !c || typeof c.name !== "string" || typeof c.detail !== "string" || typeof c.passed !== "boolean" || !numbers(c,["maxAbsErr","tolerance"]))) return false;
 if (!Array.isArray(r.realWeights) || r.realWeights.some((w: any) => !w || typeof w.key !== "string" || typeof w.tensorName !== "string" || !["rows","fullRows","cols","fileOffset"].every(k => count(w[k])) || !numbers(w,["q8MetaDiffs","q8MaxCodeDiff","q8GpuMatvecErr","q8WeightRelRms","q8OutRelRms","q8OutCosine","q6MetaDiffs","q6MaxCodeDiff","q6GpuMatvecErr","q6WeightRelRms","q6OutRelRms","q6OutCosine"]) || ["argmaxMatchQ8","argmaxMatchQ6","passed"].some(k => typeof w[k] !== "boolean"))) return false;
 if (!Array.isArray(r.quantThroughput) || r.quantThroughput.some((q: any) => !q || !["q8","q6"].includes(q.format) || typeof q.passed !== "boolean" || !numbers(q,["srcBytes","dstBytes","compressionRatio","gpuMs","srcGBs","estFull212GBMs","boundaryRowErr"]))) return false;
 if (!Array.isArray(r.abBench) || r.abBench.some((b: any) => !b || typeof b.label !== "string" || !["bf16","q8","q6","hybrid"].includes(b.format) || typeof b.allFiniteNonZero !== "boolean" || !count(b.dispatches) || !numbers(b,["rowsPerSubgroup","attnReadGB","lmHeadReadGB","totalReadGB","attnP10Ms","attnMedianMs","lmHeadP10Ms","lmHeadMedianMs","totalP10Ms","totalMedianMs","totalGBs","pctOfCeiling","speedupVsBf16","attnSpeedupVsBf16","lmHeadSpeedupVsBf16","logitCosineVsBf16"]))) return false;
 return !r.ok || (!r.error && r.gpuErrors.length === 0 && r.devicesCreated === 1 && r.features.timestampQuery && r.parityChecks.length === 20 && r.parityChecks.every((c: any) => c.passed) && r.realWeights.length === 2 && r.realWeights.every((w: any) => w.passed) && r.quantThroughput.length === 2 && r.quantThroughput.every((q: any) => q.passed) && r.abBench.length === 6 && r.abBench.every((b: any) => b.allFiniteNonZero && b.totalP10Ms > 0));
}
function renderRunnerHtml(): string {
 return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inkling 2 Mini Q8/Q6 Dense Quantization Benchmark</title><style>
body{margin:0;padding:24px;background:#0d1117;color:#e6edf3;font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
.card{max-width:720px;margin:40px auto;padding:20px 24px;background:#161b22;border:1px solid #30363d;border-radius:10px}
h1{margin:0 0 8px;font-size:16px;color:#58a6ff}
#status{color:#8b949e}
</style></head><body><div class="card"><h1>Inkling 2 Mini — On-the-Fly GPU Q8_G64 / Q6_G64 Dense Quantization &amp; Fused MatVec</h1><div id="status">Initializing WebGPU harness...</div></div><script type="module" src="./app.js"></script></body></html>`;
}
export function renderReportHtml(r: DenseQuantBenchReport | null): string {
 if (!r) {
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dense Quant Report Pending</title><style>body{margin:24px;background:#0d1117;color:#e6edf3;font:14px/1.5 ui-monospace,monospace}</style></head><body><h1>No benchmark result recorded yet</h1><p>Open <code>/</code> in Chrome to run.</p></body></html>`;
 }
 const badgeClass = r.ok ? "pass" : "fail";
 const badgeText = r.ok ? "ALL PASSED" : "RUN FAILED";
 const parityPass = r.parityChecks.filter((c) => c.passed).length;
 const realPass = r.realWeights.filter((w) => w.passed).length;
 const quantPass = r.quantThroughput.filter((q) => q.passed).length;
 const bf = r.abBench[0];
 const bestQ8 = r.abBench.filter((b) => b.format === "q8").sort((a, b) => a.totalP10Ms - b.totalP10Ms)[0];
 const bestQ6 = r.abBench.filter((b) => b.format === "q6").sort((a, b) => a.totalP10Ms - b.totalP10Ms)[0];
 const abRows = r.abBench
  .map((b) => {
   const cls = b.format === "bf16" ? "" : b.speedupVsBf16 >= 1.5 ? ' class="hi"' : "";
   return `<tr${cls}><td>${esc(b.label)}</td><td class="num">${b.dispatches}</td><td class="num">${fmtNum(b.totalReadGB, 3)} GB</td><td class="num">${fmtNum(b.attnP10Ms, 2)} ms</td><td class="num">${fmtNum(b.lmHeadP10Ms, 2)} ms</td><td class="num"><strong>${fmtNum(b.totalP10Ms, 2)} ms</strong> <span class="muted">(med ${fmtNum(b.totalMedianMs, 2)})</span></td><td class="num">${fmtNum(b.totalGBs, 1)} GB/s <span class="muted">(${fmtNum(b.pctOfCeiling, 0)}%)</span></td><td class="num"><strong>${fmtNum(b.speedupVsBf16, 2)}x</strong></td><td class="num">${fmtNum(b.logitCosineVsBf16, 5)}</td></tr>`;
  })
  .join("\n");
 const realRows = r.realWeights
  .map(
   (w) => `<tr><td><code>${esc(w.tensorName)}</code> <span class="muted">(${w.rows}/${w.fullRows}×${w.cols})</span></td><td class="num">${w.q8MetaDiffs}/${w.q8MaxCodeDiff}</td><td class="num">${fmtExp(w.q8GpuMatvecErr)}</td><td class="num">${fmtNum(w.q8OutCosine, 6)} <span class="muted">(RMS ${fmtNum(w.q8OutRelRms * 100, 3)}%)</span></td><td class="num">${fmtExp(w.q6GpuMatvecErr)}</td><td class="num">${fmtNum(w.q6OutCosine, 6)} <span class="muted">(RMS ${fmtNum(w.q6OutRelRms * 100, 3)}%)</span></td><td class="num">${w.argmaxMatchQ8 ? "✓" : "✗"} / ${w.argmaxMatchQ6 ? "✓" : "✗"}</td><td class="${w.passed ? "ok" : "bad"}">${w.passed ? "PASS" : "FAIL"}</td></tr>`,
  )
  .join("\n");
 const quantRows = r.quantThroughput
  .map(
   (q) => `<tr><td><strong>${esc(q.format.toUpperCase())}_G64</strong></td><td class="num">${fmtNum(q.srcBytes / 1e6, 1)} MB → ${fmtNum(q.dstBytes / 1e6, 1)} MB (${fmtNum(q.compressionRatio, 2)}x)</td><td class="num">${fmtNum(q.gpuMs, 2)} ms</td><td class="num">${fmtNum(q.srcGBs, 1)} GB/s</td><td class="num">${fmtNum(q.estFull212GBMs, 1)} ms</td><td class="num">${q.boundaryRowErr}</td><td class="${q.passed ? "ok" : "bad"}">${q.passed ? "PASS" : "FAIL"}</td></tr>`,
  )
  .join("\n");
 const parityRows = r.parityChecks
  .map(
   (c) => `<tr><td><code>${esc(c.name)}</code></td><td class="num">${c.tolerance >= 1 ? String(c.maxAbsErr) : fmtExp(c.maxAbsErr)}</td><td class="num">≤ ${c.tolerance >= 1 ? String(c.tolerance) : fmtExp(c.tolerance)}</td><td>${esc(c.detail)}</td><td class="${c.passed ? "ok" : "bad"}">${c.passed ? "PASS" : "FAIL"}</td></tr>`,
  )
  .join("\n");
 return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inkling 2 Mini Q8/Q6 Dense Quantization — ${badgeText}</title><style>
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
</style></head><body><div class="wrap"><header><div><h1>Inkling 2 Mini — On-the-Fly GPU Q8_G64 / Q6_G64 Dense Projections &amp; Fused MatVec</h1><div class="sub">${esc(r.adapter.vendor)} / ${esc(r.adapter.architecture)} · subgroups=${r.features.subgroups} · timestamps=${r.features.timestampQuery} · GPUDevice ${r.devicesCreated}/${r.devicesDestroyed} · GPU errors=${r.gpuErrors.length} · Same-page streaming ceiling: <strong>${fmtNum(r.streamingCeilingGBs, 1)} GB/s</strong> (${r.streamingBytesMB} MiB)</div></div><div class="badge ${badgeClass}">${badgeText}</div></header>
${r.error ? `<div class="errbox"><strong>Error:</strong> ${esc(r.error)}</div>` : ""}
<div class="kpis"><div class="kpi"><div class="lbl">48-Visit Dense + lm_head (BF16)</div><div class="val">${bf ? fmtNum(bf.totalP10Ms, 2) : "—"} ms</div><div class="sub">${bf ? `${bf.dispatches} dispatches · ${fmtNum(bf.totalReadGB, 2)} GB · ${fmtNum(bf.totalGBs, 0)} GB/s` : ""}</div></div><div class="kpi"><div class="lbl">Best Q8_G64 Fused (1.88x smaller)</div><div class="val">${bestQ8 ? fmtNum(bestQ8.totalP10Ms, 2) : "—"} ms</div><div class="sub">${bestQ8 ? `${fmtNum(bestQ8.speedupVsBf16, 2)}x faster · ${fmtNum(bestQ8.totalGBs, 0)} GB/s (${fmtNum(bestQ8.pctOfCeiling, 0)}%)` : ""}</div></div><div class="kpi"><div class="lbl">Best Q6_G64 Fused (2.46x smaller)</div><div class="val">${bestQ6 ? fmtNum(bestQ6.totalP10Ms, 2) : "—"} ms</div><div class="sub">${bestQ6 ? `${fmtNum(bestQ6.speedupVsBf16, 2)}x faster · ${fmtNum(bestQ6.totalGBs, 0)} GB/s (${fmtNum(bestQ6.pctOfCeiling, 0)}%)` : ""}</div></div><div class="kpi"><div class="lbl">Verification Suites</div><div class="val">${parityPass}/${r.parityChecks.length} · ${realPass}/${r.realWeights.length} · ${quantPass}/${r.quantThroughput.length}</div><div class="sub">Synthetic · Live fcd43a4 · 200K-row Quant</div></div></div><section><h2>1. Sustained Interleaved 48-Visit Real-Shape Dense A/B (24 Resident Physical Layers + 200,058×2304 lm_head, ${r.abRounds} measured / ${r.abWarmup} warmup)</h2><table><thead><tr><th>Variant</th><th class="num">Dispatches</th><th class="num">DRAM/tok</th><th class="num">48v Attn p10</th><th class="num">lm_head p10</th><th class="num">Total p10 (med)</th><th class="num">Eff. BW (% ceil)</th><th class="num">Speedup</th><th class="num">200K Cos</th></tr></thead><tbody>${abRows}</tbody></table></section><section><h2>2. Live Published Inkling-2-Mini @ fcd43a4 Real BF16 Weights (HTTP 206 -> GPU Quantize -> MatVec Fidelity)</h2><table><thead><tr><th>Published Tensor</th><th class="num">Q8 Meta/Code Δ</th><th class="num">Q8 GPU Err</th><th class="num">Q8 vs BF16 Cos</th><th class="num">Q6 GPU Err</th><th class="num">Q6 vs BF16 Cos</th><th class="num">Top-1 (Q8/Q6)</th><th>Status</th></tr></thead><tbody>${realRows}</tbody></table></section><section><h2>3. On-the-Fly GPU BF16 -> Q8/Q6 Quantization Throughput (Full 200,058×2304 lm_head = 921.9 MB, 2D y/z Grid)</h2><table><thead><tr><th>Format</th><th class="num">Size Reduction</th><th class="num">922 MB GPU Time</th><th class="num">Src Throughput</th><th class="num">Est. All 2.21 GB Dense</th><th class="num">200K Boundary Δ</th><th>Status</th></tr></thead><tbody>${quantRows}</tbody></table></section><section><h2>4. Exactness &amp; Edge-Case Parity Matrix (Subgroup + Workgroup, R2 + R4, Tail Rows, Fused Offsets, Add &amp; Softcap)</h2><table><thead><tr><th>Check</th><th class="num">Worst Δ</th><th class="num">Limit</th><th>Detail</th><th>Status</th></tr></thead><tbody>${parityRows}</tbody></table></section></div></body></html>`;
}
function parsePortArg(args: string[]): number {
 const idx = args.indexOf("--port");
 if (idx >= 0 && args[idx + 1]) {
  const p = Number(args[idx + 1]);
  if (Number.isInteger(p) && p >= 0 && p <= 65535) return p;
 }
 return 8894;
}
function parseServeReportArg(args: string[]): string | null {
 const idx = args.indexOf("--serve-report");
 return idx >= 0 && args[idx + 1] ? args[idx + 1]! : null;
}
let cachedHeader: ParsedSafetensorsHeader | null = null;
async function getInklingHeader(): Promise<ParsedSafetensorsHeader> {
 if (!cachedHeader) {
  cachedHeader = await fetchSafetensorsHeader(INKLING_SAFETENSORS_URL);
 }
 return cachedHeader;
}
async function fetchRealWeightSlice(key: string, maxRowsRaw: string | null): Promise<Response> {
 const tensorName = ALLOWED_REAL_WEIGHTS[key];
 if (!tensorName) return new Response("unknown real weight key", { status: 400 });
 const maxRows = maxRowsRaw ? Number(maxRowsRaw) : 512;
 if (!Number.isInteger(maxRows) || maxRows < 1 || maxRows > 3072) {
  return new Response("maxRows must be an integer in [1, 3072]", { status: 400 });
 }
 const header = await getInklingHeader();
 const entry = header.tensors.get(tensorName);
 if (!entry || entry.dtype !== "BF16" || entry.shape.length !== 2) {
  return new Response(`tensor ${tensorName} invalid or missing`, { status: 500 });
 }
 const fullRows = entry.shape[0]!;
 const cols = entry.shape[1]!;
 const rows = Math.min(fullRows, maxRows);
 const byteLength = rows * cols * 2;
 const start = entry.fileOffset;
 const end = start + byteLength - 1;
 const resp = await fetch(INKLING_SAFETENSORS_URL, { headers: { Range: `bytes=${start}-${end}` } });
 let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
 const ab = new ArrayBuffer(byteLength);
 try {
  const cr = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(resp.headers.get("content-range") ?? ""), cl = resp.headers.get("content-length");
  if (resp.status !== 206 || !cr || Number(cr[1]) !== start || Number(cr[2]) !== end || !Number.isSafeInteger(Number(cr[3])) || Number(cr[3]) !== header.totalFileBytes || (cl !== null && (!/^\d+$/.test(cl) || Number(cl) !== byteLength)) || !resp.body) throw new Error("Invalid upstream weight interval");
  reader = resp.body.getReader(); const out = new Uint8Array(ab); let received = 0;
  while (true) { const next = await reader.read(); if (next.done) break; if (next.value.byteLength > byteLength - received) throw new Error("Oversized weight body"); out.set(next.value, received); received += next.value.byteLength; }
  if (received !== byteLength) throw new Error("Truncated weight body");
 } catch {
  if (reader) await reader.cancel().catch(() => {}); else await resp.body?.cancel().catch(() => {});
  return new Response("Invalid upstream weight range", { status: 502 });
 } finally { reader?.releaseLock(); }
 return new Response(ab, {
  status: 200,
  headers: {
   "content-type": "application/octet-stream",
   "X-Tensor-Name": tensorName,
   "X-Tensor-Rows": String(rows),
   "X-Tensor-Full-Rows": String(fullRows),
   "X-Tensor-Cols": String(cols),
   "X-Tensor-File-Offset": String(entry.fileOffset),
  },
 });
}
async function main(): Promise<void> {
 const args = process.argv.slice(2);
 const port = parsePortArg(args);
 const serveReportPath = parseServeReportArg(args);
 let lastReport: DenseQuantBenchReport | null = null;
 if (serveReportPath) {
  lastReport = JSON.parse(await Bun.file(serveReportPath).text()) as DenseQuantBenchReport;
 }
 const entryPath = new URL("./inkling-dense-quant-bench.ts", import.meta.url).pathname;
 const built = await Bun.build({ entrypoints: [entryPath], target: "browser", minify: false });
 if (!built.success || !built.outputs[0]) {
  throw new Error(`Bun.build failed: ${built.logs.map((l) => l.message).join("; ")}`);
 }
 const appJs = await built.outputs[0].text();
 const server = Bun.serve({
  port,
  hostname: "127.0.0.1",
  maxRequestBodySize: MAX_DONE_BYTES,
  async fetch(req) {
   const url = new URL(req.url);
   if (url.pathname === "/favicon.ico") return new Response(null, { status: 204 });
   if (url.pathname === "/" || url.pathname === "/index.html") {
    if (serveReportPath) {
     return new Response(renderReportHtml(lastReport), {
      headers: { "content-type": "text/html; charset=utf-8" },
     });
    }
    return new Response(renderRunnerHtml(), {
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
   if (url.pathname === "/api/real-weight" && req.method === "GET") {
    try {
     return await fetchRealWeightSlice(url.searchParams.get("name") ?? "", url.searchParams.get("maxRows"));
    } catch (err) {
     return new Response(err instanceof Error ? err.message : String(err), { status: 502 });
    }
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
     const parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(buf)) as unknown;
     if (!validReport(parsed)) {
      return new Response("invalid report JSON", { status: 400 });
     }
     lastReport = parsed as DenseQuantBenchReport;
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
 console.log(`inkling-dense-quant-server listening on http://127.0.0.1:${server.port}`);
}
if (import.meta.main) {
 void main();
}
