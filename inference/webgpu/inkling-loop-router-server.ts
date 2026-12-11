// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Local Bun HTTP server for live Chrome verification & GPU-timestamp benchmarking of
// production Inkling 2 Mini MessageGate, cross-pass AttnRes, sigmoid+bias router, and
// streaming safetensors bank planner.
// Usage: bun run inference/webgpu/inkling-loop-router-server.ts [--port 4240] [--offline] [--out <file>]

import { dirname, join } from "node:path";
import {
	encodeF32ToBf16,
	fetchSafetensorsHeader,
	fetchSafetensorsTensor,
	parseInklingQuantConfig,
	planSafetensorsGpuBanks,
} from "../loader/safetensors.ts";

const args = process.argv.slice(2);
const argVal = (flag: string, def: string) => {
	const i = args.indexOf(flag);
	return i >= 0 && args[i + 1] ? args[i + 1]! : def;
};
const PORT = Number(argVal("--port", "4240"));
if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) {
	throw new RangeError(`Invalid --port ${PORT}; expected integer in 0..65535`);
}
const OFFLINE = args.includes("--offline");
const OUT_PATH = argVal("--out", "");
const DIR = dirname(import.meta.path);
const MAX_DONE_BYTES = 1024 * 1024;

const HF_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9";
const HF_SAFETENSORS_URL = `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/${HF_REV}/model-00001-of-00001.safetensors`;
const HF_QUANT_URL = `https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/${HF_REV}/hf_quant_config.json`;

const H = 2304;
const R = 64;
const E = 128;

const REAL_TENSOR_MAP: [string, string, string, number[]][] = [
	["router_w", "model.llm.layers.0.mlp.gate.weight", "BF16", [E, H]],
	["router_bias", "model.llm.layers.0.mlp.gate.bias", "F32", [E]],
	["cross_pass_q", "model.llm.middle_cycle_cross_pass_queries", "F32", [24, H]],
	["cross_pass_kv", "model.llm.middle_cycle_cross_pass_kv_queries", "F32", [24, H]],
	["l6_attn_down", "model.llm.layers.6.controllers.attn.down_weight", "BF16", [R, 2 * H]],
	["l6_attn_forget", "model.llm.layers.6.controllers.attn.forget_weight", "BF16", [H, R]],
	["l6_attn_gain", "model.llm.layers.6.controllers.attn.gain_weight", "BF16", [H, R]],
	["l6_k_down", "model.llm.layers.6.controllers.k.down_weight", "BF16", [R, 2 * H]],
	["l6_k_forget", "model.llm.layers.6.controllers.k.forget_weight", "BF16", [H, R]],
	["l6_k_gain", "model.llm.layers.6.controllers.k.gain_weight", "BF16", [H, R]],
	["l6_v_down", "model.llm.layers.6.controllers.v.down_weight", "BF16", [R, 2 * H]],
	["l6_v_forget", "model.llm.layers.6.controllers.v.forget_weight", "BF16", [H, R]],
	["l6_v_gain", "model.llm.layers.6.controllers.v.gain_weight", "BF16", [H, R]],
	["l6_mlp_down", "model.llm.layers.6.controllers.mlp.down_weight", "BF16", [R, 2 * H]],
	["l6_mlp_forget", "model.llm.layers.6.controllers.mlp.forget_weight", "BF16", [H, R]],
	["l6_mlp_gain", "model.llm.layers.6.controllers.mlp.gain_weight", "BF16", [H, R]],
	["l6_attn_norm", "model.llm.layers.6.attn_norm.weight", "BF16", [H]],
	["l6_mlp_norm", "model.llm.layers.6.mlp_norm.weight", "BF16", [H]],
	["l17_q_norm", "model.llm.layers.17.q_input_norm.weight", "BF16", [H]],
	["l17_k_norm", "model.llm.layers.17.k_input_norm.weight", "BF16", [H]],
	["l17_v_norm", "model.llm.layers.17.v_input_norm.weight", "BF16", [H]],
];

function seededF32(len: number, seed: number, scale: number): Float32Array {
	const out = new Float32Array(len);
	let s = seed >>> 0;
	for (let i = 0; i < len; i++) {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		out[i] = ((s / 0xffffffff) * 2 - 1) * scale;
	}
	return out;
}

async function prepareWeightsBundle(): Promise<{ manifestJson: string; blob: Uint8Array; sourceLabel: string }> {
	if (!OFFLINE) {
		try {
			const [header, qRes] = await Promise.all([
				fetchSafetensorsHeader(HF_SAFETENSORS_URL),
				fetch(HF_QUANT_URL),
			]);
			if (!qRes.ok) throw new Error(`hf_quant_config.json HTTP ${qRes.status}`);
			const modes = parseInklingQuantConfig(await qRes.json());
			let nvfp4Layers = 0;
			let mxfp8Layers = 0;
			for (const m of modes.values()) {
				if (m === "nvfp4") nvfp4Layers++;
				else if (m === "mxfp8") mxfp8Layers++;
			}
			const plan4G = planSafetensorsGpuBanks(header, {
				includePrefixes: ["model.llm."],
				maxBufferBytes: 4 * 1024 * 1024 * 1024,
			});
			const plan1G = planSafetensorsGpuBanks(header, {
				includePrefixes: ["model.llm."],
				maxBufferBytes: 1024 * 1024 * 1024,
			});

			const fetched = await Promise.all(
				REAL_TENSOR_MAP.map(async ([alias, name]) => {
					const r = await fetchSafetensorsTensor(HF_SAFETENSORS_URL, header, name);
					return { alias, entry: r.entry, bytes: r.bytes };
				}),
			);
			const totalBytes = fetched.reduce((s, f) => s + f.bytes.byteLength, 0);
			const blob = new Uint8Array(totalBytes);
			const slices: Record<string, { offset: number; byteLength: number; dtype: string; shape: number[] }> = {};
			let off = 0;
			for (const f of fetched) {
				blob.set(f.bytes, off);
				slices[f.alias] = { offset: off, byteLength: f.bytes.byteLength, dtype: f.entry.dtype, shape: f.entry.shape };
				off += f.bytes.byteLength;
			}
			const manifest = {
				weightSource: "huggingface_fcd43a4",
				checkpointSummary: {
					revision: HF_REV.slice(0, 7),
					headerBytes: header.headerByteLength,
					totalTensors: header.tensors.size,
					llmTensors: plan4G.includedCount,
					llmBytesGB: +(plan4G.includedBytes / 1e9).toFixed(3),
					visionTensorsSkipped: plan4G.skippedCount,
					visionBytesGB: +(plan4G.skippedBytes / 1e9).toFixed(3),
					banksAt4GiB: plan4G.banks.length,
					banksAt1GiB: plan1G.banks.length,
					nvfp4Layers,
					mxfp8Layers,
				},
				slices,
			};
			return {
				manifestJson: JSON.stringify(manifest),
				blob,
				sourceLabel: `Real Inkling-2-Mini @ ${HF_REV.slice(0, 7)} (${(totalBytes / 1e6).toFixed(2)} MB fetched, ${plan4G.includedCount} LLM tensors = ${(plan4G.includedBytes / 1e9).toFixed(3)} GB planned across ${plan4G.banks.length}x4GiB banks)`,
			};
		} catch (err) {
			console.warn("Falling back to offline synthetic weights:", err);
		}
	}

	// Deterministic offline fallback with exact Inkling 2 Mini tensor shapes & dtypes
	const parts: { alias: string; dtype: string; shape: number[]; bytes: Uint8Array }[] = [];
	let seed = 0x2026_4000;
	for (const [alias, _name, dtype, shape] of REAL_TENSOR_MAP) {
		const numel = shape.reduce((a, b) => a * b, 1);
		const isNorm = alias.endsWith("_norm");
		const scale = isNorm ? 0.15 : alias === "router_bias" ? 0.05 : 0.08;
		const f32 = seededF32(numel, seed++, scale);
		if (isNorm) for (let i = 0; i < numel; i++) f32[i] = 1.0 + f32[i]!;
		const bytes = dtype === "BF16" ? encodeF32ToBf16(f32) : new Uint8Array(f32.buffer.slice(0));
		parts.push({ alias, dtype, shape, bytes });
	}
	const totalBytes = parts.reduce((s, p) => s + p.bytes.byteLength, 0);
	const blob = new Uint8Array(totalBytes);
	const slices: Record<string, { offset: number; byteLength: number; dtype: string; shape: number[] }> = {};
	let off = 0;
	for (const p of parts) {
		blob.set(p.bytes, off);
		slices[p.alias] = { offset: off, byteLength: p.bytes.byteLength, dtype: p.dtype, shape: p.shape };
		off += p.bytes.byteLength;
	}
	const manifest = {
		weightSource: "synthetic_fallback",
		checkpointSummary: {
			revision: "offline",
			headerBytes: 0,
			totalTensors: 0,
			llmTensors: 0,
			llmBytesGB: 0,
			visionTensorsSkipped: 0,
			visionBytesGB: 0,
			banksAt4GiB: 0,
			banksAt1GiB: 0,
			nvfp4Layers: 20,
			mxfp8Layers: 4,
		},
		slices,
	};
	return {
		manifestJson: JSON.stringify(manifest),
		blob,
		sourceLabel: `Offline synthetic Inkling-shape tensors (${(totalBytes / 1e6).toFixed(2)} MB)`,
	};
}

const [weightsBundle, built] = await Promise.all([
	prepareWeightsBundle(),
	Bun.build({ entrypoints: [join(DIR, "inkling-loop-router-bench.ts")], target: "browser", format: "esm" }),
]);
if (!built.success) {
	console.error("inkling-loop-router-bench.ts build failed:", built.logs);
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
  .val.warn { color: #fbbf24; }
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
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>2.2 — Production Inkling 2 Mini MessageGate &amp; Sigmoid Router</title>
<style>${SHARED_CSS}</style>
</head>
<body>
<div id="app"></div>
<script type="module" src="./app.js"></script>
</body>
</html>`;

let lastResult: any = null;

function renderReport(r: any): string {
	if (!r) {
		return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><link rel="icon" href="data:,"><title>2.2 Loop/Router Report — Pending</title><style>${SHARED_CSS}</style></head><body><h1>2.2 — Production Inkling 2 Mini MessageGate &amp; Sigmoid Router</h1><div class="sub">No run captured yet. Open <code>/?auto=1</code> in Chrome first.</div></body></html>`;
	}
	const gpuErrs = Array.isArray(r.gpuErrors) ? r.gpuErrors.length : 0;
	const created = fmtNum(r.gpuLifecycle?.devicesCreated);
	const destroyed = fmtNum(r.gpuLifecycle?.devicesDestroyed);
	const passed = r.correctness?.passed;
	const total = r.correctness?.total;
	const parityOk = Number.isFinite(passed) && Number.isFinite(total) && total > 0 && passed === total;
	const parityLabel = Number.isFinite(passed) && Number.isFinite(total) ? `${passed}/${total} ${parityOk ? "PASS" : "FAIL"}` : "MISSING";
	const failBanner = !r.ok || r.error
		? `<div class="banner-fail"><b>RUN FAILED:</b> ${esc(r.error || `Verification failed (ok=${r.ok}, parity=${parityLabel}, gpuErrors=${gpuErrs})`)}</div>`
		: "";

	const timingRows = Array.isArray(r.timings)
		? r.timings
				.map(
					(t: any) =>
						`<tr><td>${esc(t.name)}</td><td>${esc(fmtNum(t.dispatches))}</td><td>${esc(fmtNum(t.activeMB))} MB</td><td><b>${esc(fmtNum(t.medianMs))} ms</b> (min ${esc(fmtNum(t.minMs))})</td><td>${esc(fmtNum(t.gbPerSec))} GB/s</td><td>${t.allFiniteNonZero ? `OK (${esc(fmtNum(t.outputChecked))})` : "FAIL"}</td></tr>`,
				)
				.join("")
		: `<tr><td colspan="6">Timing telemetry missing</td></tr>`;

	const cs = r.checkpointSummary;
	const bankLine = cs && cs.llmTensors > 0
		? `${esc(cs.llmTensors)} LLM tensors (${esc(cs.llmBytesGB)} GB, skipped ${esc(cs.visionTensorsSkipped)} vision = ${esc(cs.visionBytesGB)} GB) → ${esc(cs.banksAt4GiB)}×4GiB / ${esc(cs.banksAt1GiB)}×1GiB banks · ${esc(cs.nvfp4Layers)} NVFP4 + ${esc(cs.mxfp8Layers)} MXFP8 layers`
		: "Offline synthetic Inkling-shape tensors";

	const bestMgVal =
		Number.isFinite(r.summary?.msgGateSplit24Ms) && Number.isFinite(r.summary?.msgGateFused24Ms)
			? Math.min(r.summary.msgGateSplit24Ms, r.summary.msgGateFused24Ms)
			: null;

	return `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>2.2 — Production Inkling 2 Mini MessageGate &amp; Sigmoid Router Report</title>
<style>${SHARED_CSS}</style>
</head>
<body>
  <h1>2.2 — Production Inkling 2 Mini MessageGate, Cross-Pass AttnRes &amp; Sigmoid Router</h1>
  <div class="sub ${r.ok ? "" : "fail"}">${r.adapter ? `${esc(r.adapter.vendor)} / ${esc(r.adapter.architecture)} · subgroups=${esc(r.adapter.subgroups)} · timestamps=${esc(r.adapter.timestampQuery)}` : "Adapter unavailable"} · source=${esc(r.weightSource || "unknown")} · GPU devices=${esc(created)}/${esc(destroyed)} · GPU errors=${gpuErrs}</div>
  ${failBanner}
  <div class="cards">
    <div class="card"><div class="label">Exactness (SG + WG)</div><div class="val ${parityOk ? "ok" : "fail"}">${esc(parityLabel)}</div><div class="detail">worst max|gpu-cpu| = ${esc(fmtExp(r.correctness?.worstMaxAbsErr))}</div></div>
    <div class="card"><div class="label">48-Visit BF16 Router</div><div class="val ${r.ok ? "ok" : "fail"}">${r.summary ? `${esc(fmtNum(r.summary.router48Ms))} ms` : "N/A"}</div><div class="detail">E=128 top-8 sigmoid+bias · 28.3 MB active</div></div>
    <div class="card"><div class="label">24×4 MessageGate + Norm</div><div class="val ${r.ok ? "ok" : "fail"}">${bestMgVal !== null ? `${esc(fmtNum(bestMgVal))} ms` : "N/A"}</div><div class="detail">split=${esc(fmtNum(r.summary?.msgGateSplit24Ms))} ms vs fused=${esc(fmtNum(r.summary?.msgGateFused24Ms))} ms</div></div>
    <div class="card"><div class="label">Component Sweep Total</div><div class="val ${r.ok ? "ok" : "fail"}">${r.summary ? `${esc(fmtNum(r.summary.totalBestMs))} ms` : "N/A"}</div><div class="detail">2-pass AttnRes=${esc(fmtNum(r.summary?.crossPass2Ms))} ms · ${esc(fmtNum(r.summary?.totalActiveMB))} logical MB</div></div>
  </div>
  <h2>Published Checkpoint Bank Plan (Zero-Conversion Safetensors Range Loader)</h2>
  <div class="sub">${bankLine}</div>
  <h2>48-Visit Component GPU Timestamps (H=2304, R=64, E=128 top-8)</h2>
  <div class="table-wrap"><table><thead><tr><th>Workload</th><th>Dispatches</th><th>Logical MB</th><th>GPU Time</th><th>Logical GB/s</th><th>Full-Output Check</th></tr></thead><tbody>${timingRows}</tbody></table></div>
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
		if (req.method === "GET" && p === "/weights/manifest.json") {
			return new Response(weightsBundle.manifestJson, { headers: { "content-type": "application/json" } });
		}
		if (req.method === "GET" && p === "/weights/real.bin") {
			const ab = new ArrayBuffer(weightsBundle.blob.byteLength);
			new Uint8Array(ab).set(weightsBundle.blob);
			return new Response(ab, { headers: { "content-type": "application/octet-stream" } });
		}
		if (req.method === "POST" && p === "/done") {
			try {
				const rawText = await req.text();
				if (new TextEncoder().encode(rawText).byteLength > MAX_DONE_BYTES) {
					return new Response(JSON.stringify({ error: "Payload too large" }), { status: 413, headers: { "content-type": "application/json" } });
				}
				const parsed = JSON.parse(rawText);
				if (!parsed || typeof parsed !== "object" || Array.isArray(parsed) || typeof parsed.ok !== "boolean" || (parsed.timings != null && (!Array.isArray(parsed.timings) || parsed.timings.some((t: unknown) => !t || typeof t !== "object")))) {
					return new Response(JSON.stringify({ error: "Invalid result payload" }), { status: 400, headers: { "content-type": "application/json" } });
				}
				lastResult = parsed;
				if (OUT_PATH) await Bun.write(OUT_PATH, JSON.stringify(lastResult, null, 2));
				console.log(`LOOP_ROUTER_DONE ok=${lastResult.ok} parity=${lastResult.correctness?.passed}/${lastResult.correctness?.total} router48=${lastResult.summary?.router48Ms}ms cp2=${lastResult.summary?.crossPass2Ms}ms mgSplit=${lastResult.summary?.msgGateSplit24Ms}ms mgFused=${lastResult.summary?.msgGateFused24Ms}ms devices=${lastResult.gpuLifecycle?.devicesCreated}/${lastResult.gpuLifecycle?.devicesDestroyed} gpuErrors=${lastResult.gpuErrors?.length ?? 0}`);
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

console.log(`LOOP_ROUTER_SERVER_READY:${server.port} (${weightsBundle.sourceLabel})`);

