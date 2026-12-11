// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Local Bun HTTP 206 Range server for live Chrome WebGPU verification of `InklingRealEngine`:
//   - Serves an 822-tensor 24-physical -> 48-logical-visit published-format `.safetensors` fixture
//     over strict RFC 9110 HTTP 206 Partial Content (`Range: bytes=start-end`) so `InklingRealEngine.fromUrl`
//     is exercised end-to-end through the real zero-conversion streaming loader.
//   - Serves 3 CPU-reference `capture.safetensors` goldens (f16/stored_bf16, q8/stored_bf16, f16/float32).
//   - Serves the real pinned `thinkingmachines/Inkling-2-Mini @ fcd43a4` 148 KB header + config + quant metadata
//     (fetched via HTTP 206 Range from Hugging Face or loaded from `--fcd43a4-dir`).
// Usage: bun run inference/runtime/inkling-real-server.ts [--port 4252] [--out <file>] [--fcd43a4-dir <dir>]

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import { dirname, join } from "node:path";
import {
	buildSyntheticInklingCheckpoint,
	InklingRealCpuReference,
	type InklingStressCoverage,
} from "./inkling-real-reference.ts";
import { INKLING_PARITY_48_CONFIG } from "./inkling-real-types.ts";

const args = process.argv.slice(2);
const argVal = (flag: string, def: string) => {
	const i = args.indexOf(flag);
	return i >= 0 && args[i + 1] ? args[i + 1]! : def;
};
const PORT = Number(argVal("--port", "4252"));
if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) {
	throw new RangeError(`Invalid --port ${PORT}; expected integer in 0..65535`);
}
const OUT_PATH = argVal("--out", "");
const FCD_DIR = argVal("--fcd43a4-dir", "");
const DIR = dirname(import.meta.path);
const MAX_DONE_BYTES = 1024 * 1024;
const HF_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9";
const HF_BASE = `https://huggingface.co/thinkingmachines/Inkling-2-Mini`;

const built = await Bun.build({
	entrypoints: [join(DIR, "inkling-real-bench.ts")],
	target: "browser",
	format: "esm",
});
if (!built.success) {
	console.error("inkling-real-bench.ts build failed:", built.logs);
	process.exit(1);
}
const appJs = await built.outputs[0]!.text();
const fullBuilt = await Bun.build({
	entrypoints: [join(DIR, "inkling-real-full-bench.ts")],
	target: "browser",
	format: "esm",
});
if (!fullBuilt.success) throw new Error(fullBuilt.logs.map((log) => log.message).join("\n"));
const fullJs = await fullBuilt.outputs[0]!.text();

// Pre-build 822-tensor 48-visit parity checkpoint + 3 capture.safetensors goldens once on boot
const tBoot = performance.now();
const ckpt = buildSyntheticInklingCheckpoint(INKLING_PARITY_48_CONFIG, 20260417);
const promptTokens = [3, 17, 42, 108];
const ref = new InklingRealCpuReference(ckpt.safetensorsBytes, ckpt.config, ckpt.hfQuantConfigJson, {
	kvPrecision: "f16",
	messageGateDownPolicy: "stored_bf16",
	maxGlobalPositions: 32,
});
const capF16Bf16 = ref.buildNativeCaptureFixture(promptTokens, 3);
ref.setPolicy("q8", "stored_bf16");
const capQ8Bf16 = ref.buildNativeCaptureFixture(promptTokens, 3);
ref.setPolicy("f16", "float32");
const capF16F32 = ref.buildNativeCaptureFixture(promptTokens, 3);
const configJsonText = JSON.stringify(ckpt.configJson);
const quantJsonText = JSON.stringify(ckpt.hfQuantConfigJson);
console.log(
	`INKLING_REAL_FIXTURES_READY tensors=${ckpt.tensorCount} bytes=${ckpt.safetensorsBytes.byteLength} bootMs=${(performance.now() - tBoot).toFixed(0)}`,
);

function buildStressFixture() {
	const config = INKLING_PARITY_48_CONFIG;
	const checkpoint = buildSyntheticInklingCheckpoint(config, 20260417, "stress");
	const ref = new InklingRealCpuReference(checkpoint.safetensorsBytes, config, checkpoint.hfQuantConfigJson, {
		kvPrecision: "f16", messageGateDownPolicy: "stored_bf16",
	});
	const coverage: InklingStressCoverage = {
		queryNorm: 0, keyNorm: 0, relativeNorm: 0, nvfp4Gate: 0, nvfp4Up: 0,
		mxfp8Gate: 0, mxfp8Up: 0, sigmoidDifference: 0, rawLogit: 0,
	};
	const capture = ref.buildNativeCaptureFixture(promptTokens, 3, coverage);
	if (!(coverage.queryNorm > config.qkL2ClipThreshold && coverage.keyNorm > config.qkL2ClipThreshold &&
		coverage.relativeNorm > config.relL2ClipThreshold && coverage.nvfp4Gate > config.mlpGateSoftcap &&
		coverage.mxfp8Gate > config.mlpGateSoftcap && coverage.nvfp4Up > config.mlpUpSoftcap &&
		coverage.mxfp8Up > config.mlpUpSoftcap && coverage.sigmoidDifference > 0.01 &&
		coverage.rawLogit > config.finalLogitSoftcapping)) {
		throw new Error(`The stress fixture missed one or more activation thresholds: ${JSON.stringify(coverage)}`);
	}
	return { checkpoint, capture, coverage };
}

const stressFixture = buildStressFixture();

interface FcdMetaPayload {
	source: string;
	configJson: unknown;
	hfQuantConfigJson: unknown;
	headerJsonText: string;
	headerByteLength: number;
	totalFileBytes: number;
}
let cachedFcdMeta: FcdMetaPayload | null = null;

async function getFcd43a4Meta(): Promise<FcdMetaPayload> {
	if (cachedFcdMeta) return cachedFcdMeta;
	if (FCD_DIR && fs.existsSync(join(FCD_DIR, "header.bin"))) {
		const configJson = JSON.parse(fs.readFileSync(join(FCD_DIR, "config.json"), "utf8"));
		const hfQuantConfigJson = JSON.parse(fs.readFileSync(join(FCD_DIR, "hf_quant_config.json"), "utf8"));
		const raw = new Uint8Array(fs.readFileSync(join(FCD_DIR, "header.bin")));
		const headerByteLength = Number(new DataView(raw.buffer, raw.byteOffset, 8).getBigUint64(0, true));
		const headerJsonText = new TextDecoder().decode(raw.subarray(8, 8 + headerByteLength));
		cachedFcdMeta = {
			source: `pinned local fcd43a4 (${FCD_DIR})`,
			configJson,
			hfQuantConfigJson,
			headerJsonText,
			headerByteLength,
			totalFileBytes: 19526019168,
		};
		return cachedFcdMeta;
	}
	const [cfgRes, qRes, headRes] = await Promise.all([
		fetch(`${HF_BASE}/raw/${HF_REV}/config.json`),
		fetch(`${HF_BASE}/raw/${HF_REV}/hf_quant_config.json`),
		fetch(`${HF_BASE}/resolve/${HF_REV}/model-00001-of-00001.safetensors`, {
			headers: { Range: "bytes=0-200000" },
		}),
	]);
	if (!cfgRes.ok || !qRes.ok || headRes.status !== 206) {
		throw new Error(`Failed to fetch pinned fcd43a4 metadata (HTTP ${cfgRes.status}/${qRes.status}/${headRes.status})`);
	}
	const cr = headRes.headers.get("content-range") || "";
	const m = cr.match(/\/(\d+)$/);
	const totalFileBytes = m ? Number(m[1]) : 19526019168;
	const raw = new Uint8Array(await headRes.arrayBuffer());
	const headerByteLength = Number(new DataView(raw.buffer, raw.byteOffset, 8).getBigUint64(0, true));
	const headerJsonText = new TextDecoder().decode(raw.subarray(8, 8 + headerByteLength));
	cachedFcdMeta = {
		source: `live HTTP 206 thinkingmachines/Inkling-2-Mini@${HF_REV.slice(0, 7)}`,
		configJson: await cfgRes.json(),
		hfQuantConfigJson: await qRes.json(),
		headerJsonText,
		headerByteLength,
		totalFileBytes,
	};
	return cachedFcdMeta;
}

/** Pinned local fcd43a4 checkpoint for `/full?source=local` (HTTP 206 slices without loading the whole file into JavaScript memory). */
const LOCAL_MODEL = FCD_DIR ? join(FCD_DIR, "model-00001-of-00001.safetensors") : "";
function serveLocalModelFile(req: Request, path: string): Response {
	const file = Bun.file(path);
	const total = file.size;
	const base = { "content-type": "application/octet-stream", "accept-ranges": "bytes", "cache-control": "no-store" };
	if (req.method === "HEAD") return new Response(null, { headers: { ...base, "content-length": String(total) } });
	const range = req.headers.get("range");
	if (!range) return new Response(file, { headers: { ...base, "content-length": String(total) } });
	const m = range.match(/^bytes=(\d+)-(\d*)$/);
	const start = m ? Number(m[1]) : NaN;
	const end = m ? (m[2] ? Math.min(Number(m[2]), total - 1) : total - 1) : NaN;
	if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || start > end || start >= total) {
		return new Response("Range Not Satisfiable", { status: 416, headers: { "content-range": `bytes */${total}` } });
	}
	return new Response(file.slice(start, end + 1), {
		status: 206,
		headers: { ...base, "content-range": `bytes ${start}-${end}/${total}`, "content-length": String(end - start + 1) },
	});
}

function serveRangeBytes(req: Request, data: Uint8Array): Response {
	const total = data.byteLength;
	const range = req.headers.get("range");
	if (range) {
		const m = range.match(/^bytes=(\d+)-(\d*)$/);
		if (!m) {
			return new Response("Invalid Range", {
				status: 416,
				headers: { "content-range": `bytes */${total}` },
			});
		}
		const start = Number(m[1]);
		const end = m[2] ? Math.min(Number(m[2]), total - 1) : total - 1;
		if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || start > end || start >= total) {
			return new Response("Range Not Satisfiable", {
				status: 416,
				headers: { "content-range": `bytes */${total}` },
			});
		}
		const slice = data.subarray(start, end + 1);
		const ab = new ArrayBuffer(slice.byteLength);
		new Uint8Array(ab).set(slice);
		return new Response(ab, {
			status: 206,
			headers: {
				"content-type": "application/octet-stream",
				"accept-ranges": "bytes",
				"content-range": `bytes ${start}-${end}/${total}`,
				"content-length": String(ab.byteLength),
				"cache-control": "no-store",
			},
		});
	}
	const ab = new ArrayBuffer(total);
	new Uint8Array(ab).set(data);
	return new Response(ab, {
		status: 200,
		headers: {
			"content-type": "application/octet-stream",
			"accept-ranges": "bytes",
			"content-length": String(total),
			"cache-control": "no-store",
		},
	});
}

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
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 12px 14px; min-width: 0; }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; }
  .val { font-size: 20px; font-weight: 700; margin-top: 4px; color: #f8fafc; word-break: break-word; }
  .val.ok { color: #4ade80; }
  .val.fail { color: #f87171; }
  .detail { font-size: 11px; color: #94a3b8; margin-top: 3px; line-height: 1.35; word-break: break-word; }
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
<title>2.2e — Real Inkling 2 Mini 48-Visit WebGPU Engine</title>
<style>${SHARED_CSS}</style>
</head><body>
<div id="app"></div>
<script type="module" src="./app.js"></script>
</body></html>`;

const FULL_HTML = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inkling 2 Mini full checkpoint benchmark</title><style>${SHARED_CSS}
pre { white-space: pre-wrap; overflow-wrap: anywhere; }
</style></head><body>
<h1>Inkling 2 Mini full checkpoint benchmark</h1>
<button type="button">Load 18.89 GB and measure decode</button>
<pre aria-live="polite"></pre>
<script type="module" src="./full.js"></script>
</body></html>`;

let fullResult: Record<string, unknown> | null = null;
let lastResult: Record<string, unknown> | null = null;

/**
 * macOS power state sampled when a full-checkpoint result is accepted. A finish-only
 * sample does not establish that the mode stayed constant during the run.
 * `powerMode`: 0 automatic, 1 low power, 2 high power. Null fields when unavailable (other OS, sandbox, no pmset).
 */
function hostPowerState(): { powerMode: number | null; source: "ac" | "battery" | null } {
	if (process.platform !== "darwin") return { powerMode: null, source: null };
	const run = (args: string[]) => {
		const r = spawnSync("/usr/bin/pmset", args, { encoding: "utf8", timeout: 2000 });
		return r.status === 0 && typeof r.stdout === "string" ? r.stdout : "";
	};
	const mode = /^\s*powermode\s+(\d+)\s*$/m.exec(run(["-g"]));
	const batt = run(["-g", "batt"]);
	return {
		powerMode: mode ? Number(mode[1]) : null,
		source: /'AC Power'/.test(batt) ? "ac" : /'Battery Power'/.test(batt) ? "battery" : null,
	};
}

function renderReport(r: Record<string, unknown> | null): string {
	if (!r) {
		return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><link rel="icon" href="data:,"><title>2.2e Real Engine Report — Pending</title><style>${SHARED_CSS}</style></head><body><h1>2.2e — Real Published Inkling 2 Mini 48-Visit WebGPU Engine</h1><div class="sub">No run captured yet. Open <code>/?auto=1</code> in Chrome first.</div></body></html>`;
	}
	const ok = r.ok === true;
	const adapter = (r.adapter ?? null) as Record<string, unknown> | null;
	const pub = (r.publishedHeaderCheck ?? null) as Record<string, unknown> | null;
	const summary = (r.summary ?? null) as Record<string, unknown> | null;
	const life = (r.gpuLifecycle ?? null) as Record<string, unknown> | null;
	const gpuErrs = Array.isArray(r.gpuErrors) ? r.gpuErrors.length : 0;
	const suites = Array.isArray(r.suites) ? (r.suites as Array<Record<string, unknown>>) : [];
	const failBanner = !ok || r.error
		? `<div class="banner-fail"><b>RUN FAILED:</b> ${esc(r.error || `Verification failed (ok=${r.ok}, gpuErrors=${gpuErrs})`)}</div>`
		: "";
	const rowsHtml = suites.length > 0
		? suites
				.map(
					(s) =>
						`<tr><td>${esc(s.name)}</td><td>${esc(fmtNum(s.exactGreedyTokens))}/${esc(fmtNum(s.totalGreedyTokens))}</td><td>${esc(fmtExp(s.worstLogitMaxAbsErr))}</td><td>${esc(fmtExp(s.worstTapMaxAbsErr))}</td><td>${esc(fmtNum(s.medianGpuMs))} ms</td><td><b>${s.pass === true ? "PASS" : "FAIL"}</b></td></tr>`,
				)
				.join("")
		: `<tr><td colspan="6">No suite results captured</td></tr>`;

	return `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>2.2e — Real Inkling 2 Mini 48-Visit WebGPU Engine Report</title>
<style>${SHARED_CSS}</style>
</head><body>
  <h1>2.2e — Real Published Inkling 2 Mini Zero-Conversion 48-Visit WebGPU Engine</h1>
  <div class="sub ${ok ? "" : "fail"}">${adapter ? `${esc(adapter.vendor)} / ${esc(adapter.architecture)} · subgroups=${esc(adapter.subgroups)} · timestamps=${esc(adapter.timestampQuery)}` : "Adapter unavailable"} · GPU devices=${esc(fmtNum(life?.devicesCreated))}/${esc(fmtNum(life?.devicesDestroyed))} · GPU errors=${gpuErrs}</div>
  ${failBanner}
  <div class="cards">
    <div class="card"><div class="label">Published fcd43a4 Map</div><div class="val ${pub?.ok ? "ok" : "fail"}">${esc(fmtNum(pub?.matchedLlmTensors))}/${esc(fmtNum(pub?.expectedLlmTensors))}</div><div class="detail">${esc(pub?.detail || "")}</div></div>
    <div class="card"><div class="label">48-Visit E2E Suites</div><div class="val ${ok ? "ok" : "fail"}">${esc(fmtNum(summary?.suitesPassed))}/${esc(fmtNum(summary?.suitesTotal))} ${ok ? "PASS" : "FAIL"}</div><div class="detail">HTTP 206 multi-bank streaming · f16 + Q8 KV</div></div>
    <div class="card"><div class="label">Greedy Token Match</div><div class="val ${ok ? "ok" : "fail"}">${esc(fmtNum(summary?.totalGreedyMatched))}/${esc(fmtNum(summary?.totalGreedyChecked))}</div><div class="detail">exact argmax across sliding window & log scale</div></div>
    <div class="card"><div class="label">Worst Logit / Tap Δ</div><div class="val ${ok ? "ok" : "fail"}">${esc(fmtExp(summary?.worstLogitMaxAbsErr))}</div><div class="detail">4 capture taps [5,23,41,48] maxΔ=${esc(fmtExp(summary?.worstTapMaxAbsErr))}</div></div>
  </div>
  <div class="table-wrap"><table><thead><tr><th>48-Visit WebGPU E2E Suite</th><th>Greedy</th><th>Logit maxΔ</th><th>4-Tap maxΔ</th><th>48v Step</th><th>Status</th></tr></thead><tbody>${rowsHtml}</tbody></table></div>
  <div class="foot">${esc(r.note || "")}</div>
</body></html>`;
}

const server = Bun.serve({
	port: PORT,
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
		if (req.method === "GET" && p === "/full") {
			return new Response(FULL_HTML, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (req.method === "GET" && p === "/full.js") {
			return new Response(fullJs, { headers: { "content-type": "text/javascript; charset=utf-8" } });
		}
		if ((req.method === "GET" || req.method === "HEAD") && p.startsWith("/fcd43a4/")) {
			if (!FCD_DIR) return new Response("Start the server with --fcd43a4-dir to serve a local checkpoint", { status: 404 });
			if (p === "/fcd43a4/model.safetensors" && fs.existsSync(LOCAL_MODEL)) return serveLocalModelFile(req, LOCAL_MODEL);
			if (p === "/fcd43a4/config.json" || p === "/fcd43a4/hf_quant_config.json") {
				const file = join(FCD_DIR, p.slice("/fcd43a4/".length));
				if (fs.existsSync(file)) return new Response(Bun.file(file), { headers: { "content-type": "application/json; charset=utf-8" } });
			}
			return new Response("Not found", { status: 404 });
		}
		if (p === "/full-result") {
			if (req.method === "GET") return Response.json(fullResult);
			if (req.method === "POST") {
				if (Number(req.headers.get("content-length")) > 65536) return new Response("Report too large", { status: 413 });
				let result: Record<string, unknown>;
				try {
					const raw = await req.text();
					if (raw.length > 65536) return new Response("Report too large", { status: 413 });
					const value: unknown = JSON.parse(raw);
					if (value === null || typeof value !== "object" || Array.isArray(value)) throw new TypeError("Invalid report");
					result = value as Record<string, unknown>;
				} catch {
					return new Response("Invalid report", { status: 400 });
				}
				if (typeof result.runId !== "string" ||
					(result.state !== "loading" && result.state !== "complete" && result.state !== "failed")) {
					return new Response("Invalid report", { status: 400 });
				}
				const startsRun = result.state === "loading" && result.bytes === 0;
				if (startsRun || (fullResult?.runId === result.runId && fullResult?.state === "loading")) {
					if (result.state !== "loading" || Number(result.bytes) >= Number(fullResult?.bytes ?? 0) || startsRun) {
						delete result.hostPower; // Host metadata must not come from the browser.
						if (result.state !== "loading") result.hostPower = hostPowerState();
						fullResult = result;
					}
				}
				return new Response("ok");
			}
		}
		if (req.method === "GET" && p === "/app.js") {
			return new Response(appJs, { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (req.method === "GET" && p.startsWith("/fixture/stress/")) {
			const fixture = stressFixture;
			if (p === "/fixture/stress/model.safetensors") return serveRangeBytes(req, fixture.checkpoint.safetensorsBytes);
			if (p === "/fixture/stress/capture.safetensors") return serveRangeBytes(req, fixture.capture);
			if (p === "/fixture/stress/coverage.json") return Response.json(fixture.coverage);
			return new Response("Not found", { status: 404 });
		}
		if (req.method === "GET" && p === "/fixture/model.safetensors") {
			return serveRangeBytes(req, ckpt.safetensorsBytes);
		}
		if (req.method === "GET" && p === "/fixture/config.json") {
			return new Response(configJsonText, { headers: { "content-type": "application/json; charset=utf-8" } });
		}
		if (req.method === "GET" && p === "/fixture/hf_quant_config.json") {
			return new Response(quantJsonText, { headers: { "content-type": "application/json; charset=utf-8" } });
		}
		if (req.method === "GET" && p === "/fixture/capture-f16-bf16.safetensors") {
			return serveRangeBytes(req, capF16Bf16);
		}
		if (req.method === "GET" && p === "/fixture/capture-q8-bf16.safetensors") {
			return serveRangeBytes(req, capQ8Bf16);
		}
		if (req.method === "GET" && p === "/fixture/capture-f16-f32.safetensors") {
			return serveRangeBytes(req, capF16F32);
		}
		if (req.method === "GET" && p === "/fixture/fcd43a4-meta") {
			try {
				const meta = await getFcd43a4Meta();
				return new Response(JSON.stringify(meta), { headers: { "content-type": "application/json; charset=utf-8" } });
			} catch (err) {
				return new Response(JSON.stringify({ error: err instanceof Error ? err.message : String(err) }), {
					status: 502,
					headers: { "content-type": "application/json" },
				});
			}
		}
		if (req.method === "POST" && p === "/done") {
			try {
				const rawBytes = new Uint8Array(await req.arrayBuffer());
				if (rawBytes.byteLength > MAX_DONE_BYTES) {
					return new Response(JSON.stringify({ error: "Payload too large" }), {
						status: 413,
						headers: { "content-type": "application/json" },
					});
				}
				const parsed = JSON.parse(new TextDecoder().decode(rawBytes));
				if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
					return new Response(JSON.stringify({ error: "Invalid result payload" }), {
						status: 400,
						headers: { "content-type": "application/json" },
					});
				}
				lastResult = parsed as Record<string, unknown>;
				if (OUT_PATH) await Bun.write(OUT_PATH, JSON.stringify(lastResult, null, 2));
				const sum = (lastResult.summary ?? {}) as Record<string, unknown>;
				const life = (lastResult.gpuLifecycle ?? {}) as Record<string, unknown>;
				console.log(
					`INKLING_REAL_DONE ok=${lastResult.ok} suites=${sum.suitesPassed}/${sum.suitesTotal} greedy=${sum.totalGreedyMatched}/${sum.totalGreedyChecked} logitErr=${sum.worstLogitMaxAbsErr} tapErr=${sum.worstTapMaxAbsErr} devices=${life.devicesCreated}/${life.devicesDestroyed} gpuErrors=${Array.isArray(lastResult.gpuErrors) ? lastResult.gpuErrors.length : 0}`,
				);
				return new Response("ok");
			} catch {
				return new Response(JSON.stringify({ error: "Malformed JSON" }), {
					status: 400,
					headers: { "content-type": "application/json" },
				});
			}
		}
		if (req.method === "GET" && p === "/result") {
			if (!lastResult) {
				return new Response(JSON.stringify({ error: "No run recorded yet" }), {
					status: 404,
					headers: { "content-type": "application/json" },
				});
			}
			return new Response(JSON.stringify(lastResult, null, 2), {
				headers: { "content-type": "application/json" },
			});
		}
		if (req.method === "GET" && p === "/report") {
			return new Response(renderReport(lastResult), {
				headers: { "content-type": "text/html; charset=utf-8" },
			});
		}
		return new Response("Not found", { status: 404 });
	},
});

console.log(`INKLING_REAL_SERVER_READY:${server.port}`);
