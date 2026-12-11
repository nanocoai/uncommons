// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Local Bun HTTP 206 Range server for 2.2e end-to-end Chrome WebGPU Q4G64 generation & benchmark.
// Supports either:
//   --export <dir>          Real 2.3a/2.3c exported Q4G64 checkpoint directory (manifest.json, shard.json,
//                           weights.bin, optional tokenizer.json & golden.json)
//   --fixture compact|medium Built-in deterministic Q4G64 Looped-MoE fixture + ByteLevel BPE tokenizer + golden.json
// Usage: bun run inference/generate/server.ts [--port 4230] [--export <dir>] [--fixture compact|medium] [--out <file>]

import { createHash } from "node:crypto";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import type { WeightShard } from "../loader/weights.ts";
import {
	CpuQ4LoopedMoeReference,
	DEFAULT_Q4_INKLING_CONFIG,
	packSyntheticQ4Checkpoint,
	type Q4CheckpointManifest,
	type Q4LoopedMoeConfig,
} from "../runtime/q4-layout.ts";
import { argmax } from "../runtime/reference.ts";
import { buildFixtureTokenizerJson, ByteLevelBpeTokenizer, type HfTokenizerJson } from "./tokenizer.ts";
import type { GoldenReference } from "./session.ts";

const args = process.argv.slice(2);
const argVal = (flag: string, def: string) => {
	const i = args.indexOf(flag);
	return i >= 0 && args[i + 1] ? args[i + 1]! : def;
};
const PORT = Number(argVal("--port", "4230"));
if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) {
	throw new RangeError(`Invalid --port ${PORT}; expected integer in 0..65535`);
}
const EXPORT_DIR = argVal("--export", "");
const FIXTURE = argVal("--fixture", "compact");
if (!EXPORT_DIR && FIXTURE !== "compact" && FIXTURE !== "medium") {
	throw new RangeError(`Invalid --fixture "${FIXTURE}"; expected "compact" or "medium"`);
}
const OUT_PATH = argVal("--out", "");
const DIR = dirname(import.meta.path);
const MAX_DONE_BYTES = 1024 * 1024;

const sha256Hex = (bytes: Uint8Array | string) => createHash("sha256").update(bytes).digest("hex");

function buildChunkedShard(bytes: Uint8Array, chunkBytes: number): WeightShard {
	const sha256: string[] = [];
	for (let off = 0; off < bytes.byteLength; off += chunkBytes) {
		sha256.push(sha256Hex(bytes.subarray(off, Math.min(bytes.byteLength, off + chunkBytes))));
	}
	return { url: "./weights.bin", byteLength: bytes.byteLength, chunkBytes, sha256 };
}

interface ServedBundle {
	meta: {
		mode: "export" | "fixture";
		fixtureName?: string;
		label: string;
		defaultPrompt: string;
		defaultSteps: number;
		hasRealTokenizer: boolean;
		hasGolden: boolean;
	};
	manifestJson: string;
	shardJson: string;
	tokenizerJson: string;
	goldenJson: string | null;
	weightBytes: Uint8Array;
}

function loadExportBundle(dir: string): ServedBundle {
	const manifestText = readFileSync(join(dir, "manifest.json"), "utf8");
	const manifest = JSON.parse(manifestText) as Q4CheckpointManifest;
	const weightsPath = join(dir, "weights.bin");
	if (!existsSync(weightsPath)) throw new Error(`Missing weights.bin in ${dir}`);
	const weightBytes = Uint8Array.from(readFileSync(weightsPath));
	const shardPath = join(dir, "shard.json");
	let shard: WeightShard;
	if (existsSync(shardPath)) {
		const raw = JSON.parse(readFileSync(shardPath, "utf8")) as WeightShard;
		shard = { ...raw, url: "./weights.bin" };
	} else {
		shard = buildChunkedShard(weightBytes, 4 * 1024 * 1024);
	}
	const tokPath = join(dir, "tokenizer.json");
	const hasRealTokenizer = existsSync(tokPath);
	const tokJson: HfTokenizerJson = hasRealTokenizer
		? JSON.parse(readFileSync(tokPath, "utf8"))
		: buildFixtureTokenizerJson(Math.max(260, manifest.config.vocabSize));
	const goldenPath = join(dir, "golden.json");
	const goldenJson = existsSync(goldenPath) ? readFileSync(goldenPath, "utf8") : null;
	return {
		meta: {
			mode: "export",
			label: `Exported Q4G64 (${statSync(weightsPath).size} B)`,
			defaultPrompt: "Explain why looped MoE models need per-visit KV caches:",
			defaultSteps: 24,
			hasRealTokenizer,
			hasGolden: goldenJson !== null,
		},
		manifestJson: manifestText,
		shardJson: JSON.stringify(shard),
		tokenizerJson: JSON.stringify(tokJson),
		goldenJson,
		weightBytes,
	};
}

function buildFixtureBundle(kind: "compact" | "medium"): ServedBundle {
	const cfg: Q4LoopedMoeConfig =
		kind === "compact"
			? {
					...DEFAULT_Q4_INKLING_CONFIG,
					vocabSize: 512,
					hiddenSize: 128,
					numHeads: 4,
					numKvHeads: 2,
					headDim: 32,
					physicalLayers: 24,
					loopCount: 3,
					numExperts: 8,
					topK: 2,
					expertIntermediateSize: 64,
					maxSeqLen: 64,
					bufferSegmentBytes: 1024 * 1024,
			  }
			: {
					...DEFAULT_Q4_INKLING_CONFIG,
					vocabSize: 512,
					hiddenSize: 256,
					numHeads: 4,
					numKvHeads: 2,
					headDim: 64,
					physicalLayers: 24,
					loopCount: 3,
					numExperts: 8,
					topK: 2,
					expertIntermediateSize: 128,
					maxSeqLen: 64,
					bufferSegmentBytes: 4 * 1024 * 1024,
			  };

	const { bytes, manifest } = packSyntheticQ4Checkpoint(cfg, 0x22e0_2026);
	const chunkBytes = kind === "compact" ? 512 * 1024 : 2 * 1024 * 1024;
	const shard = buildChunkedShard(bytes, chunkBytes);
	const tokObj = buildFixtureTokenizerJson(cfg.vocabSize);
	const tok = new ByteLevelBpeTokenizer(tokObj);
	const defaultPrompt = "Inkling WebGPU 40 tok/s:";
	const promptIds = tok.encode(defaultPrompt).slice(0, 8);

	// Exact CPU golden capture (matches training/export/golden.ts schema!)
	const ref = new CpuQ4LoopedMoeReference(bytes, manifest);
	const steps = promptIds.map((inputToken, pos) => {
		const { logits, dsparkTaps } = ref.forwardToken(inputToken, pos);
		return {
			pos,
			inputToken,
			argmax: argmax(logits),
			logits: Array.from(logits),
			dsparkTaps: Array.from(dsparkTaps),
		};
	});
	// Autonomous greedy continuation golden (8 tokens from seedToken)
	ref.resetState();
	const seedToken = promptIds[0]!;
	const greedyTokens: number[] = [];
	let cur = seedToken;
	for (let s = 0; s < 8; s++) {
		cur = argmax(ref.forwardToken(cur, s).logits);
		greedyTokens.push(cur);
	}
	const golden: GoldenReference = {
		version: 1,
		source: "cpu_q4_reference",
		shard_sha256: sha256Hex(bytes),
		manifest_sha256: sha256Hex(JSON.stringify(manifest)),
		steps,
		greedyContinuation: { seedToken, startPos: 0, tokens: greedyTokens },
	};

	return {
		meta: {
			mode: "fixture",
			fixtureName: kind,
			label: `Q4G64 Fixture (${kind}, ${(bytes.byteLength / 1048576).toFixed(1)} MiB)`,
			defaultPrompt,
			defaultSteps: 24,
			hasRealTokenizer: false,
			hasGolden: true,
		},
		manifestJson: JSON.stringify(manifest),
		shardJson: JSON.stringify(shard),
		tokenizerJson: JSON.stringify(tokObj),
		goldenJson: JSON.stringify(golden),
		weightBytes: bytes,
	};
}

const bundle = EXPORT_DIR ? loadExportBundle(EXPORT_DIR) : buildFixtureBundle(FIXTURE as "compact" | "medium");
const built = await Bun.build({
	entrypoints: [join(DIR, "app.ts")],
	target: "browser",
	format: "esm",
});
if (!built.success) {
	console.error("app.ts build failed:", built.logs);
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

const fmtNum = (v: unknown, fallback = "N/A"): string => {
	const n = typeof v === "number" ? v : Number(v);
	return Number.isFinite(n) ? String(n) : fallback;
};

const fmtMiB = (bytes: unknown): string => {
	const n = typeof bytes === "number" ? bytes : Number(bytes);
	return Number.isFinite(n) ? `${(n / 1048576).toFixed(2)} MiB` : "N/A";
};

const fmtExp = (v: unknown): string => {
	const n = typeof v === "number" ? v : Number(v);
	return Number.isFinite(n) ? n.toExponential(2) : "N/A";
};

const SHARED_CSS = `
  *, *::before, *::after { box-sizing: border-box; }
  body { margin: 0 auto; max-width: 1120px; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: #0a0f1d; color: #e2e8f0; padding: 20px 24px; overflow-x: hidden; }
  h1 { margin: 0 0 6px; font-size: 20px; line-height: 1.25; letter-spacing: -0.01em; }
  .sub { color: #94a3b8; font-size: 13px; line-height: 1.45; margin-bottom: 16px; word-break: break-word; }
  .sub.fail { color: #fca5a5; }
  .banner-fail { background: #3b0d14; border: 1px solid #ef4444; color: #fecaca; border-radius: 8px; padding: 10px 12px; margin-bottom: 14px; font-size: 12.5px; line-height: 1.4; word-break: break-word; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 12px 14px; min-width: 0; }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; }
  .val { font-size: 20px; font-weight: 700; margin-top: 4px; color: #f8fafc; word-break: break-word; }
  .val.ok { color: #4ade80; }
  .val.fail { color: #f87171; }
  .val.warn { color: #fbbf24; }
  .detail { font-size: 11px; color: #94a3b8; margin-top: 3px; line-height: 1.35; word-break: break-word; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; align-items: center; }
  .prompt-in { flex: 1 1 200px; min-width: 0; max-width: 100%; background: #111827; border: 1px solid #334155; color: #f8fafc; border-radius: 8px; padding: 8px 10px; font-size: 13px; }
  .steps-in { width: 68px; background: #111827; border: 1px solid #334155; color: #f8fafc; border-radius: 8px; padding: 8px; font-size: 13px; }
  .btn { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 8px; padding: 8px 12px; font-size: 12.5px; cursor: pointer; white-space: nowrap; }
  .btn.primary { background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600; }
  h2 { font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: #93c5fd; margin: 14px 0 8px; }
  .stream { background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 10px 12px; font-family: ui-monospace, monospace; font-size: 12px; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 140px; overflow: auto; }
  .table-wrap { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; border-radius: 8px; border: 1px solid #1f2937; background: #111827; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid #1f2937; text-align: left; vertical-align: top; }
  th { background: #172033; color: #cbd5e1; font-weight: 600; font-size: 11.5px; }
  .foot { margin-top: 12px; font-size: 11px; color: #64748b; line-height: 1.45; }
  @media (max-width: 560px) {
    body { padding: 12px; }
    h1 { font-size: 17px; }
    .sub { font-size: 12px; }
    .cards { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    .card { padding: 10px; }
    .val { font-size: 16px; }
    .btn { padding: 7px 10px; font-size: 12px; }
    th, td { padding: 6px 8px; font-size: 11.5px; }
  }
`;

const INDEX_HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>2.2e — End-to-End Chrome WebGPU Q4G64 Generation</title>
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
		return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><link rel="icon" href="data:,"><title>2.2e Report — Pending</title><style>${SHARED_CSS}</style></head><body><h1>2.2e — End-to-End Chrome WebGPU Q4G64 Generation Report</h1><div class="sub">No run captured yet. Open <code>/?auto=1</code> in Chrome first.</div></body></html>`;
	}

	const gpuErrCount = Array.isArray(r.gpuErrors) ? r.gpuErrors.length : 0;
	const created = fmtNum(r.gpuLifecycle?.devicesCreated);
	const destroyed = fmtNum(r.gpuLifecycle?.devicesDestroyed);
	const leaked =
		Number.isFinite(r.gpuLifecycle?.devicesCreated) && Number.isFinite(r.gpuLifecycle?.devicesDestroyed)
			? Math.max(0, r.gpuLifecycle.devicesCreated - r.gpuLifecycle.devicesDestroyed)
			: null;

	const parityObj = r.parity ?? null;
	const parityLabel = !parityObj
		? r.ok === false ? "NOT VERIFIED" : "NO GOLDEN"
		: `${fmtNum(parityObj.tokenMatches, "0")}/${fmtNum(parityObj.stepsChecked, "0")} ${parityObj.pass ? "PASS" : "FAIL"}`;
	const parityClass = !parityObj ? r.ok === false ? "fail" : "warn" : parityObj.pass ? "ok" : "fail";
	const opfsLabel = r.load
		? r.load.opfsCacheHit
			? "100% OPFS HIT"
			: r.load.opfsAvailable
				? "OPFS MISS"
				: "OPFS N/A"
		: "MISSING";
	const tokClass = r.ok && r.generation?.steadyMatchesStream ? "ok" : r.ok === false ? "fail" : "";

	const failBanner = !r.ok || r.error
		? `<div class="banner-fail"><b>RUN FAILED:</b> ${esc(r.error || `Verification failed (ok=${r.ok}, gpuErrors=${gpuErrCount}, opfs=${opfsLabel}, parity=${parityLabel})`)}</div>`
		: "";

	const rows = [
		[
			"OPFS Cold Load (HTTP 206 + SHA-256)",
			r.load ? `${fmtNum(r.load.coldLoadMs)} ms` : "MISSING",
			r.load
				? `${fmtMiB(r.load.shardBytes)} · ${fmtNum(r.load.chunkCount)} chunks · cached=${fmtNum(r.load.coldCachedBytes)} B`
				: "Cold load telemetry missing",
		],
		[
			"OPFS Warm Reload (0 network bytes)",
			r.load ? `${fmtNum(r.load.warmLoadMs)} ms` : "MISSING",
			r.load ? `cached=${fmtMiB(r.load.warmCachedBytes)} (${opfsLabel})` : "Warm reload telemetry missing",
		],
		[
			"Tracked WebGPU Buffer Allocation",
			r.vram ? `${fmtNum(r.vram.peakVramMiB)} MiB (${fmtNum(r.vram.peakVramGB)} GB)` : "MISSING",
			r.vram
				? `Q4=${fmtMiB(r.vram.weightBytes)} · KV=${fmtMiB(r.vram.kvBytes)} · Conv=${fmtMiB(r.vram.convBytes)} · Act=${fmtMiB(r.vram.activationBytes)}`
				: "VRAM telemetry missing",
		],
		[
			"Reference Golden Parity",
			parityObj ? (parityObj.pass ? "PASS" : "FAIL") : r.ok === false ? "NOT VERIFIED" : "NOT ATTACHED",
			parityObj
				? `teacher-forced ${fmtNum(parityObj.tokenMatches)}/${fmtNum(parityObj.stepsChecked)} · max logit Δ ${fmtExp(parityObj.maxLogitErr)} · ${parityObj.tapStepsChecked ? `tap Δ ${fmtExp(parityObj.maxTapErr)} (${fmtNum(parityObj.tapStepsChecked)} steps)` : "taps not attached"} · ${parityObj.greedyTotal ? `greedy ${fmtNum(parityObj.greedyMatches)}/${fmtNum(parityObj.greedyTotal)}` : "greedy not attached"}`
				: r.ok === false ? "Reference check did not complete" : "No golden.json attached",
		],
		[
			"End-to-End Prompt Prefill + First Token",
			r.generation ? `${fmtNum(r.generation.ttftMs)} ms` : "MISSING",
			r.generation ? `${fmtNum(r.generation.promptIds?.length)} BPE prompt tokens → first generated token` : "Generation telemetry missing",
		],
		[
			"Steady Autoregressive Decode",
			r.generation ? `${fmtNum(r.generation.steadyTokPerSec)} tok/s` : "MISSING",
			r.generation
				? `${fmtNum(r.generation.decodeSteps)} tok · steady median ${fmtNum(r.generation.steadyMedianMsPerTok)} ms/tok · stream ${fmtNum(r.generation.streamTokPerSec)} tok/s · exact match=${esc(r.generation.steadyMatchesStream)}`
				: "Decode telemetry missing",
		],
		[
			"GPU Device Lifecycle",
			`${esc(created)} created / ${esc(destroyed)} destroyed`,
			`leaked=${leaked === null ? "N/A" : esc(leaked)} · GPU errors=${gpuErrCount}`,
		],
	]
		.map(([k, v, d]) => `<tr><td>${k}</td><td><b>${v}</b></td><td>${d}</td></tr>`)
		.join("");

	const topoSummary = r.topology
		? `H=${esc(r.topology.hiddenSize)}, Q=${esc(r.topology.queryWidth)}, ${esc(r.topology.visits)} visits, E=${esc(r.topology.numExperts)} top-${esc(r.topology.topK)}`
		: "topology unavailable";
	const adapterSummary = r.adapter
		? `${esc(r.adapter.vendor)} / ${esc(r.adapter.architecture)} · reduce=${esc(r.adapter.reduce)}`
		: "WebGPU adapter details not recorded";

	return `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>2.2e End-to-End WebGPU Generation Report</title>
<style>${SHARED_CSS}</style>
</head>
<body>
  <h1>2.2e — End-to-End Chrome WebGPU Q4G64 Generation &amp; OPFS Benchmark</h1>
  <div class="sub ${r.ok ? "" : "fail"}">${adapterSummary} · ${esc(r.label || "2.2e run")} · ${topoSummary} · GPU errors=${gpuErrCount} · devices=${esc(created)}/${esc(destroyed)}</div>
  ${failBanner}
  <div class="cards">
    <div class="card"><div class="label">End-to-End TTFT</div><div class="val">${r.generation ? `${esc(fmtNum(r.generation.ttftMs))} ms` : "N/A"}</div><div class="detail">${r.generation ? `${esc(fmtNum(r.generation.promptIds?.length))} BPE prompt tokens` : "missing"}</div></div>
    <div class="card"><div class="label">Steady Decode</div><div class="val ${tokClass}">${r.generation ? `${esc(fmtNum(r.generation.steadyTokPerSec))} tok/s` : "N/A"}</div><div class="detail">${r.generation ? `median ${esc(fmtNum(r.generation.steadyMedianMsPerTok))} ms/tok · stream ${esc(fmtNum(r.generation.streamTokPerSec))} tok/s` : "missing"}</div></div>
    <div class="card"><div class="label">Allocated GPU Buffers</div><div class="val">${r.vram ? `${esc(fmtNum(r.vram.peakVramMiB))} MiB` : "N/A"}</div><div class="detail">${r.vram ? `${esc(fmtNum(r.vram.shardBufferCount))} shard(s) · ${esc(fmtNum(r.vram.peakVramGB))} GB` : "missing"}</div></div>
    <div class="card"><div class="label">Parity &amp; OPFS Cache</div><div class="val ${parityClass}">${esc(parityLabel)}</div><div class="detail">${parityObj ? `max Δ ${esc(fmtExp(parityObj.maxLogitErr))}` : "no golden"} · ${esc(opfsLabel)}</div></div>
  </div>
  <h2>End-to-End Pipeline Breakdown (HTTP 206 → OPFS → WebGPU → BPE)</h2>
  <div class="table-wrap"><table><thead><tr><th>Stage / Metric</th><th>Measured</th><th>Detail</th></tr></thead><tbody>${rows}</tbody></table></div>
  <h2>Decoded Token Stream</h2>
  <div class="stream">Prompt (${esc(fmtNum(r.generation?.promptIds?.length, "0"))} BPE tok): ${esc(r.generation?.promptText ?? "(none)")}
Generated IDs (${esc(fmtNum(r.generation?.generatedIds?.length, "0"))} tok): ${esc((r.generation?.generatedIds ?? []).join(", ") || "(none)")}
Decoded UTF-8: ${esc(r.generation?.generatedText ?? "(none)")}</div>
  <div class="foot">${esc(r.note || "")}</div>
</body></html>`;
}

function serveWeightsRange(req: Request, bytes: Uint8Array): Response {
	const range = req.headers.get("range");
	if (!range) {
		return new Response(bytes as Uint8Array<ArrayBuffer>, {
			status: 200,
			headers: { "content-type": "application/octet-stream", "accept-ranges": "bytes", "content-length": String(bytes.byteLength) },
		});
	}
	const m = /^bytes=(\d+)-(\d+)$/.exec(range.trim());
	if (!m) return new Response("Invalid Range", { status: 416 });
	const start = Number(m[1]);
	const end = Number(m[2]);
	if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start > end || end >= bytes.byteLength) {
		return new Response("Range Not Satisfiable", { status: 416, headers: { "content-range": `bytes */${bytes.byteLength}` } });
	}
	const slice = bytes.subarray(start, end + 1);
	return new Response(slice as Uint8Array<ArrayBuffer>, {
		status: 206,
		headers: {
			"content-type": "application/octet-stream",
			"accept-ranges": "bytes",
			"content-range": `bytes ${start}-${end}/${bytes.byteLength}`,
			"content-length": String(slice.byteLength),
		},
	});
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
		if (req.method === "GET" && p === "/meta.json") {
			return new Response(JSON.stringify(bundle.meta), { headers: { "content-type": "application/json" } });
		}
		if (req.method === "GET" && p === "/manifest.json") {
			return new Response(bundle.manifestJson, { headers: { "content-type": "application/json" } });
		}
		if (req.method === "GET" && p === "/shard.json") {
			return new Response(bundle.shardJson, { headers: { "content-type": "application/json" } });
		}
		if (req.method === "GET" && p === "/tokenizer.json") {
			return new Response(bundle.tokenizerJson, { headers: { "content-type": "application/json" } });
		}
		if (req.method === "GET" && p === "/golden.json") {
			if (!bundle.goldenJson) return Response.json(null);
			return new Response(bundle.goldenJson, { headers: { "content-type": "application/json" } });
		}
		if (req.method === "GET" && p === "/weights.bin") {
			return serveWeightsRange(req, bundle.weightBytes);
		}
		if (req.method === "POST" && p === "/done") {
			try {
				const rawText = await req.text();
				if (new TextEncoder().encode(rawText).byteLength > MAX_DONE_BYTES) {
					return new Response(JSON.stringify({ error: "Payload too large" }), { status: 413, headers: { "content-type": "application/json" } });
				}
				const parsed = JSON.parse(rawText);
				if (!parsed || typeof parsed !== "object" || Array.isArray(parsed) || typeof parsed.ok !== "boolean" || (parsed.generation && !Array.isArray(parsed.generation.generatedIds))) {
					return new Response(JSON.stringify({ error: "Invalid result payload" }), { status: 400, headers: { "content-type": "application/json" } });
				}
				lastResult = parsed;
				if (OUT_PATH) await Bun.write(OUT_PATH, JSON.stringify(lastResult, null, 2));
				console.log(`GEN_22E_DONE ok=${lastResult.ok} parity=${lastResult.parity?.tokenMatches}/${lastResult.parity?.stepsChecked} opfsHit=${lastResult.load?.opfsCacheHit} tok_s=${lastResult.generation?.steadyTokPerSec} ttft_ms=${lastResult.generation?.ttftMs} gpuDevices=${lastResult.gpuLifecycle?.devicesCreated}/${lastResult.gpuLifecycle?.devicesDestroyed} gpuErrors=${lastResult.gpuErrors?.length ?? 0}`);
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

console.log(`GEN_22E_SERVER_READY:${server.port} (${bundle.meta.label})`);

