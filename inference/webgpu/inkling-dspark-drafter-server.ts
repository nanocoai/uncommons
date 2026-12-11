// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Standalone Bun HTTP server for the Inkling 2 Mini 3-layer DFlare/DSpark WebGPU drafter benchmark,
// including a pinned HuggingFace HTTP 206 Range probe for thinkingmachines/Inkling-2-Mini @ fcd43a4 mtp.safetensors.

import { join } from "node:path";
import { fetchSafetensorsHeader, fetchSafetensorsTensor } from "../loader/safetensors.ts";
import { validateMtpSafetensorsHeader } from "./inkling-dspark-drafter.ts";

const PORT = Number(process.env.PORT ?? 4260);
if (!Number.isInteger(PORT) || PORT < 0 || PORT > 65535) throw new RangeError("PORT must be an integer in 0..65535");
const MAX_RESULT_BYTES = 1024 * 1024;
const DIR = import.meta.dir;
const ENTRY = join(DIR, "inkling-dspark-drafter-bench.ts");
const MTP_URL =
	"https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/mtp.safetensors";

let cachedBundle: string | null = null;
let cachedHfProbe: unknown = null;
let lastResult: unknown = null;

async function buildBundle(): Promise<string> {
	if (cachedBundle) return cachedBundle;
	const res = await Bun.build({ entrypoints: [ENTRY], target: "browser", format: "esm", minify: false });
	if (!res.success) {
		throw new Error(`Bundle build failed:\n${res.logs.map((l) => l.message).join("\n")}`);
	}
	cachedBundle = await res.outputs[0]!.text();
	return cachedBundle;
}

function toBase64(bytes: Uint8Array): string {
	return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("base64");
}

async function fetchHfMtpProbe(): Promise<unknown> {
	if (cachedHfProbe) return cachedHfProbe;
	try {
		const header = await fetchSafetensorsHeader(MTP_URL);
		const validation = validateMtpSafetensorsHeader(header);
		const names = [
			"fuse_weight",
			"mask_embed",
			"layers.0.dflare_norm.weight",
			"layers.0.self_attn.q_norm.weight",
			"layers.0.self_attn.k_norm_ctx.weight",
			"markov_head.dflare_norm.weight",
		] as const;
		const tensors: Record<string, string> = {};
		let fetchedTensorBytes = 0;
		for (const name of names) {
			const { bytes } = await fetchSafetensorsTensor(MTP_URL, header, name);
			tensors[name] = toBase64(bytes);
			fetchedTensorBytes += bytes.byteLength;
		}
		cachedHfProbe = {
			ok: true,
			url: MTP_URL,
			valid: validation.valid,
			tensorCount: validation.tensorCount,
			totalBytes: validation.totalBytes,
			bankCount: validation.bankPlan.banks.length,
			bankBytes: validation.bankPlan.paddedGpuBytes,
			fetchedTensorNames: [...names],
			fetchedTensorBytes,
			missing: validation.missing,
			mismatches: validation.mismatches,
			tensors,
		};
		return cachedHfProbe;
	} catch (err) {
		return {
			ok: false,
			error: err instanceof Error ? err.message : String(err),
		};
	}
}

const HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <link rel="icon" href="data:," />
  <title>Inkling 2 Mini 3-Layer DFlare / DSpark WebGPU Drafter Bench</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    #app { min-width: 0; overflow-wrap: anywhere; }
    body { margin: 0; padding: 14px 18px; background: #0d1117; color: #c9d1d9; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  </style>
</head>
<body>
  <div id="app">Loading Inkling 2 Mini DFlare/DSpark WebGPU drafter benchmark...</div>
  <script type="module" src="./bench.js"></script>
</body>
</html>`;

const server = Bun.serve({
	port: PORT,
	hostname: "127.0.0.1",
	maxRequestBodySize: MAX_RESULT_BYTES,
	async fetch(req) {
		const url = new URL(req.url);
		if (url.pathname === "/" || url.pathname === "/index.html") {
			return new Response(HTML, { headers: { "content-type": "text/html; charset=utf-8" } });
		}
		if (url.pathname === "/favicon.ico") {
			return new Response(null, { status: 204 });
		}
		if (url.pathname === "/bench.js") {
			const js = await buildBundle();
			return new Response(js, { headers: { "content-type": "application/javascript; charset=utf-8" } });
		}
		if (url.pathname === "/api/hf-mtp-probe") {
			return Response.json(await fetchHfMtpProbe());
		}
		if (url.pathname === "/api/result") {
			if (req.method === "POST") {
				try {
					const text = await req.text();
					if (new TextEncoder().encode(text).byteLength > MAX_RESULT_BYTES) return Response.json({ error: "Result too large" }, { status: 413 });
					const r = JSON.parse(text);
					if (!r || typeof r !== "object" || Array.isArray(r) || typeof r.ok !== "boolean" ||
						(r.bench !== undefined && (!Array.isArray(r.bench) || r.bench.some((b: any) => !b || typeof b !== "object" || Array.isArray(b)))) ||
						(r.gpuErrors !== undefined && (!Array.isArray(r.gpuErrors) || r.gpuErrors.some((e: unknown) => typeof e !== "string")))) throw new Error("Invalid result");
					const finite = (x: unknown) => typeof x === "number" && Number.isFinite(x);
					if (!r.gpuLifecycle || !Number.isInteger(r.gpuLifecycle.devicesCreated) || !Number.isInteger(r.gpuLifecycle.devicesDestroyed) || !Array.isArray(r.gpuErrors)) throw new Error("Invalid lifecycle");
					if (r.error !== undefined) {
						if (r.ok !== false || typeof r.error !== "string") throw new Error("Invalid error result");
					} else if (typeof r.adapter !== "string" || typeof r.scopeNote !== "string" || typeof r.hfLiveVerified !== "boolean" || !r.checkpointProbe || typeof r.checkpointProbe.ok !== "boolean" ||
						![r.worstErr, r.checksPassed, r.checksTotal].every(finite) || !Array.isArray(r.checks) || r.checks.length !== r.checksTotal || r.checks.filter((c: any) => c?.pass === true).length !== r.checksPassed ||
						r.checks.some((c: any) => !c || typeof c.name !== "string" || typeof c.note !== "string" || typeof c.pass !== "boolean" || !finite(c.maxErr)) ||
						!Array.isArray(r.bench) || r.bench.some((b: any) => !b || typeof b.allOutputsFinite !== "boolean" || ![b.ctxLen, b.ctxWriteMs, b.drafter3LMs, b.totalMs, b.msPerDraftTok, b.drafterGbPerSec].every(finite))) throw new Error("Invalid benchmark result");
					lastResult = r;
				} catch { return Response.json({ error: "Invalid result JSON" }, { status: 400 }); }
				return Response.json({ ok: true });
			}
			return Response.json(lastResult ?? { pending: true });
		}
		return new Response("Not Found", { status: 404 });
	},
});

console.log(`DFLARE_SERVER_READY:${server.port}`);
