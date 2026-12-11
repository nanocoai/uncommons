// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-stage2-real-streamer-server.ts
//
// Hardened 127.0.0.1 HTTP 206 Range server for live Chrome 158 WebGPU + OPFS SyncAccessHandle
// verification of `2b.8` (`inkling-stage2-real-streamer.ts`) on REAL published
// `thinkingmachines/Inkling-2-Mini @ fcd43a4` expert slices & `art_102f66bada` real routing traces.
//
// Usage:
//   bun run inference/loader/inkling-stage2-real-streamer-server.ts \
//     --cache-dir <dir> [--port 4372] [--out <result.json>]

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import { dirname, join, resolve } from "node:path";

const args = process.argv.slice(2);
const argVal = (flag: string, def: string): string => {
	const i = args.indexOf(flag);
	return i >= 0 && args[i + 1] ? args[i + 1]! : def;
};

const PORT = Number(argVal("--port", "4372"));
if (!Number.isInteger(PORT) || PORT < 1024 || PORT > 65535) {
	throw new RangeError(`Invalid --port ${PORT}; expected integer in 1024..65535`);
}
const CACHE_DIR = resolve(argVal("--cache-dir", ""));
const OUT_PATH = argVal("--out", "");
const DIR = dirname(import.meta.path);
const MAX_DONE_BYTES = 1024 * 1024;
const FCD43A4_CHECKPOINT_BYTES = 19_526_019_168;

if (!CACHE_DIR || !fs.existsSync(join(CACHE_DIR, "manifest.json"))) {
	throw new Error(`--cache-dir (${CACHE_DIR}) must contain manifest.json, header.bin, and art_102f66bada.json`);
}

interface CachedTensorEntry {
	file: string;
	bytes: number;
	fileStart: number;
	sha256: string;
}
const manifest = JSON.parse(fs.readFileSync(join(CACHE_DIR, "manifest.json"), "utf8")) as Record<
	string,
	CachedTensorEntry
>;
const headerBytes = new Uint8Array(fs.readFileSync(join(CACHE_DIR, "header.bin")));
const art102JsonText = fs.readFileSync(join(CACHE_DIR, "art_102f66bada.json"), "utf8");

// Pre-index allowlisted file spans strictly by absolute safetensors fileStart..fileEnd
const cachedSpans = Object.values(manifest).map((m) => {
	if (
		!Number.isSafeInteger(m.fileStart) || m.fileStart < 0 ||
		!Number.isSafeInteger(m.bytes) || m.bytes < 1 ||
		m.fileStart > FCD43A4_CHECKPOINT_BYTES - m.bytes
	) {
		throw new RangeError(`Cached tensor outside checkpoint bounds: ${m.file}`);
	}
	const fullPath = resolve(CACHE_DIR, m.file);
	if (!fullPath.startsWith(CACHE_DIR + "/")) {
		throw new Error(`Invalid manifest path traversal: ${m.file}`);
	}
	return {
		path: fullPath,
		fileStart: m.fileStart,
		fileEnd: m.fileStart + m.bytes - 1,
		bytes: m.bytes,
		sha256: m.sha256,
	};
});

// Verify the local cache before any benchmark request is accepted. Stream one file
// at a time; the cache can be much larger than the benchmark's working set.
for (const span of cachedSpans) {
	if (typeof span.sha256 !== "string" || !/^[a-f0-9]{64}$/i.test(span.sha256)) {
		throw new Error(`Invalid cached tensor digest: ${span.path}`);
	}
	const file = Bun.file(span.path);
	if (!(await file.exists()) || file.size !== span.bytes) {
		throw new Error(`Unexpected cached tensor size: ${span.path} (expected ${span.bytes} bytes)`);
	}
	const hash = new Bun.CryptoHasher("sha256");
	for await (const chunk of file.stream()) hash.update(chunk);
	if (hash.digest("hex") !== span.sha256.toLowerCase()) {
		throw new Error(`Cached tensor SHA-256 mismatch: ${span.path}`);
	}
}

function readHostPowerState(): { lowPowerMode: number | null; source: string } {
	try {
		const res = spawnSync("pmset", ["-g"], { encoding: "utf8", timeout: 2000 });
		if (res.status === 0 && typeof res.stdout === "string") {
			const m = res.stdout.match(/lowpowermode\s+(\d+)/i) ?? res.stdout.match(/powermode\s+(\d+)/i);
			if (m) return { lowPowerMode: Number(m[1]), source: "pmset -g" };
		}
	} catch {
		// pmset unavailable on non-macOS hosts (e.g. Linux Wasm VM)
	}
	return { lowPowerMode: null, source: "linux-vm-host-unavailable" };
}
const HOST_POWER = readHostPowerState();

const built = await Bun.build({
	entrypoints: [join(DIR, "inkling-stage2-real-streamer-bench.ts")],
	target: "browser",
	format: "esm",
});
if (!built.success) {
	console.error("inkling-stage2-real-streamer-bench.ts build failed:", built.logs);
	process.exit(1);
}
const appJs = await built.outputs[0]!.text();

const HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>2b.8 — Real-Checkpoint Stage 2 OPFS Pre-Warmed Streaming Receipt</title>
<style>
  *, *::before, *::after { box-sizing: border-box; }
  body { margin: 0 auto; max-width: 1120px; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: #0a0f1d; color: #e2e8f0; padding: 18px 22px; }
  h1 { margin: 0 0 4px; font-size: 19px; }
  h2 { margin: 16px 0 6px; font-size: 14px; color: #93c5fd; text-transform: uppercase; letter-spacing: 0.05em; }
  .sub { color: #94a3b8; font-size: 12.5px; margin-bottom: 12px; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 10px; margin-bottom: 14px; }
  .card { background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 10px 12px; }
  .label { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; }
  .val { font-size: 17px; font-weight: 700; margin-top: 4px; color: #f8fafc; }
  .val.ok { color: #34d399; }
  .val.fail { color: #f87171; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; background: #111827; border: 1px solid #1f2937; border-radius: 8px; overflow: hidden; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #1f2937; }
  th { background: #162033; color: #cbd5e1; font-weight: 600; }
  .status { font-family: ui-monospace, monospace; font-size: 12px; color: #7dd3fc; margin-bottom: 10px; }
</style>
</head>
<body>
  <h1>2b.8 — Real-Checkpoint Stage 2 OPFS Pre-Warmed Expert Streaming (&lt;= 9.5 GiB)</h1>
  <div id="meta-line" class="sub">Initializing Chrome WebGPU + OPFS SyncAccessHandle on real thinkingmachines/Inkling-2-Mini @ fcd43a4 weights...</div>
  <div id="status" class="status">Booting...</div>
  <div class="cards">
    <div class="card"><div class="label">Verdict</div><div id="verdict" class="val">Running...</div></div>
    <div class="card"><div class="label">Real Experts Ingested</div><div id="card-experts" class="val">—</div></div>
    <div class="card"><div class="label">LOO Miss Reduction</div><div id="card-misses" class="val">—</div></div>
    <div class="card"><div class="label">Bit-Exact Parity (L0+12 / L20)</div><div id="card-parity" class="val">—</div></div>
    <div class="card"><div class="label">GPU Ceiling</div><div id="card-ceiling" class="val">—</div></div>
    <div class="card"><div class="label">Real 48v Metal-3 (Cool / Sust)</div><div id="card-metal3" class="val">—</div></div>
    <div class="card"><div class="label">8.5 GiB Steady (Q4 / Q3S Dense)</div><div id="card-tps" class="val">—</div></div>
  </div>
  <h2>Check 2 — Real Published fcd43a4 GPU Requantization Parity &amp; Weight Fidelity</h2>
  <table>
    <thead><tr><th>Real Path</th><th>Expert</th><th>w13 Cos</th><th>w13 SQNR (GPU vs CPU)</th><th>w2 Cos</th><th>w2 SQNR (GPU vs CPU)</th><th>Status</th></tr></thead>
    <tbody id="tbl-parity"></tbody>
  </table>
  <h2>Check 4 — Full 24-Layer 8-Trace LOO &lt;= 9.5 GiB Throughput Projections (Real OPFS + Real Metal-3)</h2>
  <table>
    <thead><tr><th>Envelope</th><th>Mode</th><th>Steady OPFS Stall</th><th>P95 / P99 Burst</th><th>Steady Latency (tok/s)</th><th>Whole-Run (tok/s)</th></tr></thead>
    <tbody id="tbl-proj"></tbody>
  </table>
  <script type="module" src="/app.js"></script>
</body>
</html>`;

const SEC_HEADERS: Record<string, string> = {
	"x-content-type-options": "nosniff",
	"cache-control": "no-store",
	"referrer-policy": "no-referrer",
	"x-frame-options": "SAMEORIGIN",
	"content-security-policy":
		"default-src 'self'; script-src 'self' 'unsafe-inline' blob:; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; connect-src 'self'",
};

let latestResult: unknown = null;

function isAllowedOrigin(req: Request, host: string): boolean {
	const origin = req.headers.get("origin");
	if (!origin) return true;
	return (
		origin === `http://${host}` ||
		origin === `http://127.0.0.1:${PORT}` ||
		origin === `http://localhost:${PORT}` ||
		origin.startsWith("https://uncommons.dev") ||
		origin.startsWith("http://localhost:")
	);
}

function serveCachedRange(req: Request): Response {
	const range = req.headers.get("range");
	if (!range) {
		return new Response("Range header required", { status: 400, headers: SEC_HEADERS });
	}
	const m = range.match(/^bytes=(\d+)-(\d+)$/);
	if (!m) {
		return new Response("Invalid Range header", { status: 416, headers: SEC_HEADERS });
	}
	const start = Number(m[1]);
	const end = Number(m[2]);
	if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start) {
		return new Response("Range Not Satisfiable", { status: 416, headers: SEC_HEADERS });
	}
	const byteLength = end - start + 1;
	if (byteLength > 32 * 1024 * 1024) {
		return new Response("Range span too large (>32 MiB)", { status: 413, headers: SEC_HEADERS });
	}

	const span = cachedSpans.find((s) => start >= s.fileStart && end <= s.fileEnd);
	if (!span) {
		return new Response("Requested range not in allowlisted fcd43a4 cache", { status: 404, headers: SEC_HEADERS });
	}

	const localOff = start - span.fileStart;
	const file = Bun.file(span.path);
	return new Response(file.slice(localOff, localOff + byteLength), {
		status: 206,
		headers: {
			...SEC_HEADERS,
			"content-type": "application/octet-stream",
			"accept-ranges": "bytes",
			"content-range": `bytes ${start}-${end}/${FCD43A4_CHECKPOINT_BYTES}`,
			"content-length": String(byteLength),
		},
	});
}

const server = Bun.serve({
	hostname: "127.0.0.1",
	port: PORT,
	async fetch(req) {
		const url = new URL(req.url);
		if (req.method === "GET" && url.pathname === "/") {
			return new Response(HTML, { headers: { ...SEC_HEADERS, "content-type": "text/html; charset=utf-8" } });
		}
		if (req.method === "GET" && url.pathname === "/app.js") {
			return new Response(appJs, {
				headers: { ...SEC_HEADERS, "content-type": "application/javascript; charset=utf-8" },
			});
		}
		if (req.method === "GET" && url.pathname === "/api/fcd43a4/header") {
			return new Response(headerBytes, {
				headers: { ...SEC_HEADERS, "content-type": "application/octet-stream" },
			});
		}
		if (req.method === "GET" && url.pathname === "/api/fcd43a4/range") {
			return serveCachedRange(req);
		}
		if (req.method === "GET" && url.pathname === "/api/art_102f66bada") {
			return new Response(art102JsonText, {
				headers: { ...SEC_HEADERS, "content-type": "application/json; charset=utf-8" },
			});
		}
		if (req.method === "GET" && url.pathname === "/api/host-power") {
			return Response.json(HOST_POWER, { headers: SEC_HEADERS });
		}
		if (req.method === "GET" && url.pathname === "/result") {
			if (latestResult === null) {
				return Response.json({ ready: false }, { status: 202, headers: SEC_HEADERS });
			}
			return Response.json(latestResult, { headers: SEC_HEADERS });
		}
		if (req.method === "POST" && url.pathname === "/done") {
			if (!isAllowedOrigin(req, url.host)) {
				return new Response("Forbidden origin", { status: 403, headers: SEC_HEADERS });
			}
			const ct = req.headers.get("content-type") ?? "";
			if (!ct.toLowerCase().includes("application/json")) {
				return new Response("Unsupported Media Type", { status: 415, headers: SEC_HEADERS });
			}
			const cl = Number(req.headers.get("content-length") ?? "0");
			if (Number.isFinite(cl) && cl > MAX_DONE_BYTES) {
				return new Response("Payload Too Large", { status: 413, headers: SEC_HEADERS });
			}
			const rawText = await req.text();
			if (rawText.length > MAX_DONE_BYTES) {
				return new Response("Payload Too Large", { status: 413, headers: SEC_HEADERS });
			}
			try {
				latestResult = JSON.parse(rawText);
			} catch {
				return new Response("Invalid JSON", { status: 400, headers: SEC_HEADERS });
			}
			if (OUT_PATH) {
				fs.writeFileSync(OUT_PATH, JSON.stringify(latestResult, null, 2));
			}
			console.log("STAGE2_REAL_STREAMER_DONE", JSON.stringify({ ok: (latestResult as { ok?: boolean })?.ok }));
			return Response.json({ saved: true }, { headers: SEC_HEADERS });
		}
		return new Response("Not Found", { status: 404, headers: SEC_HEADERS });
	},
});

console.log(`STAGE2_REAL_STREAMER_SERVER listening on http://127.0.0.1:${server.port} (spans=${cachedSpans.length})`);
