// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Browser UI and automated verification runner for 2.2e end-to-end Chrome WebGPU Q4G64 generation.
// Builds all DOM elements safely with textContent (no raw HTML injection).

import {
	clearGenerationOpfsCache,
	MAX_NEW_TOKENS,
	MAX_PROMPT_CHARS,
	Q4GenerationSession,
	type GenerationMetrics,
	type GoldenReference,
	type LoadMetrics,
	type ParityMetrics,
	type VramMetrics,
} from "./session.ts";

interface ServerMeta {
	mode: "export" | "fixture";
	fixtureName?: string;
	label: string;
	defaultPrompt: string;
	defaultSteps: number;
	hasRealTokenizer: boolean;
	hasGolden: boolean;
}

export interface GpuLifecycleMetrics {
	devicesCreated: number;
	devicesDestroyed: number;
}

export interface FullSuiteResult {
	ok: boolean;
	mode: ServerMeta["mode"];
	label: string;
	note: string;
	adapter: { vendor: string; architecture: string; subgroups: boolean; reduce: string };
	topology: {
		hiddenSize: number;
		queryWidth: number;
		numHeads: number;
		numKvHeads: number;
		headDim: number;
		physicalLayers: number;
		loopCount: number;
		visits: number;
		numExperts: number;
		topK: number;
		vocabSize: number;
		maxSeqLen: number;
	};
	load: LoadMetrics;
	vram: VramMetrics;
	parity: ParityMetrics | null;
	generation: GenerationMetrics;
	gpuLifecycle: GpuLifecycleMetrics;
	gpuErrors: string[];
	error?: string;
}

function clampSteps(raw: string | number | null | undefined, fallback: number, min = 1, max = MAX_NEW_TOKENS): number {
	if (raw === null || raw === undefined || raw === "") return fallback;
	const n = typeof raw === "number" ? raw : Number(raw);
	if (!Number.isFinite(n)) return fallback;
	return Math.max(min, Math.min(max, Math.floor(n)));
}

function clampPrompt(raw: string | null | undefined, fallback: string): string {
	const s = typeof raw === "string" && raw.length > 0 ? raw : fallback;
	return s.slice(0, MAX_PROMPT_CHARS);
}

const params = new URLSearchParams(location.search);
const AUTO = params.has("auto");
const AUTO_STEPS = clampSteps(params.get("steps"), 24, 4, MAX_NEW_TOKENS);

function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, text?: string): HTMLElementTagNameMap[K] {
	const node = document.createElement(tag);
	for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
	if (text !== undefined) node.textContent = text;
	return node;
}

const root = document.getElementById("app") ?? document.body;

const statusBanner = el("div", { class: "sub", id: "status" }, "Initializing WebGPU...");
const cardsGrid = el("div", { class: "cards" });
const kpiTtft = { val: el("div", { class: "val" }, "—"), det: el("div", { class: "detail" }, "tokenize + prefill + first token") };
const kpiToks = { val: el("div", { class: "val" }, "—"), det: el("div", { class: "detail" }, "GPU-resident steady decode") };
const kpiVram = { val: el("div", { class: "val" }, "—"), det: el("div", { class: "detail" }, "weights + KV + conv + activations") };
const kpiParity = { val: el("div", { class: "val" }, "—"), det: el("div", { class: "detail" }, "golden logits + OPFS cache") };

for (const [label, kpi] of [
	["End-to-End TTFT", kpiTtft],
	["Steady Decode", kpiToks],
	["Allocated GPU Buffers", kpiVram],
	["Parity & OPFS Cache", kpiParity],
] as const) {
	const c = el("div", { class: "card" });
	c.append(el("div", { class: "label" }, label), kpi.val, kpi.det);
	cardsGrid.append(c);
}

const promptInput = el("input", {
	type: "text",
	class: "prompt-in",
	id: "prompt-input",
	maxlength: String(MAX_PROMPT_CHARS),
	value: "Inkling WebGPU Q4 generation test:",
}) as HTMLInputElement;
const stepsInput = el("input", {
	type: "number",
	class: "steps-in",
	id: "steps-input",
	value: String(AUTO_STEPS),
	min: "1",
	max: String(MAX_NEW_TOKENS),
}) as HTMLInputElement;
const btnGen = el("button", { class: "btn primary", id: "btn-gen" }, "Generate");
const btnSuite = el("button", { class: "btn", id: "btn-suite" }, "Run OPFS + Parity Suite");
const btnClear = el("button", { class: "btn", id: "btn-clear" }, "Clear OPFS");
const btnRelease = el("button", { class: "btn", id: "btn-release" }, "Release GPU");
const controls = el("div", { class: "controls" });
controls.append(promptInput, stepsInput, btnGen, btnSuite, btnClear, btnRelease);

const streamOut = el("pre", { class: "stream", id: "stream-out" }, "(awaiting generation)");
const tableBody = el("tbody", { id: "metrics-body" });
const metricsTable = el("table");
const thead = el("thead");
const htr = el("tr");
for (const h of ["Stage / Metric", "Measured", "Detail"]) htr.append(el("th", {}, h));
thead.append(htr);
metricsTable.append(thead, tableBody);
const tableWrap = el("div", { class: "table-wrap" });
tableWrap.append(metricsTable);
const footer = el("div", { class: "foot", id: "footer-note" }, "");

root.append(
	el("h1", {}, "2.2e — End-to-End Chrome WebGPU Q4G64 Generation & Benchmark"),
	statusBanner,
	cardsGrid,
	controls,
	el("h2", {}, "Live Streaming Output (ByteLevel BPE)"),
	streamOut,
	el("h2", {}, "End-to-End Telemetry Breakdown"),
	tableWrap,
	footer,
);

function setRows(rows: [string, string, string][]) {
	tableBody.replaceChildren();
	for (const [k, v, d] of rows) {
		const tr = el("tr");
		tr.append(el("td", {}, k), el("td", {}, v), el("td", {}, d));
		tableBody.append(tr);
	}
}

let activeDevice: GPUDevice | null = null;
let activeInfo: GPUAdapterInfo | null = null;
let activeSession: Q4GenerationSession | null = null;
let serverMeta: ServerMeta | null = null;
let gpuDevicesCreated = 0;
let gpuDevicesDestroyed = 0;
const gpuErrors: string[] = [];
let running = false;
function beginRun(): boolean {
	if (running) return false;
	running = true;
	for (const control of [btnGen, btnSuite, btnClear, btnRelease, promptInput, stepsInput]) control.disabled = true;
	return true;
}
function endRun(): void {
	running = false;
	for (const control of [btnGen, btnSuite, btnClear, btnRelease, promptInput, stepsInput]) control.disabled = false;
}

function getGpuLifecycle(): GpuLifecycleMetrics {
	return { devicesCreated: gpuDevicesCreated, devicesDestroyed: gpuDevicesDestroyed };
}

function releaseGpu(): void {
	if (activeSession) {
		try {
			activeSession.destroy();
		} catch {
			/* ignore teardown error */
		}
		activeSession = null;
	}
	if (activeDevice) {
		try {
			activeDevice.destroy();
		} catch {
			/* ignore teardown error */
		}
		gpuDevicesDestroyed++;
		activeDevice = null;
	}
	activeInfo = null;
}

window.addEventListener("pagehide", releaseGpu);
window.addEventListener("beforeunload", releaseGpu);

async function ensureGpu(): Promise<{ device: GPUDevice; info: GPUAdapterInfo }> {
	if (activeDevice && activeInfo) return { device: activeDevice, info: activeInfo };
	if (!navigator.gpu) throw new Error("WebGPU is unavailable in this browser");
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter available");
	const requiredFeatures: GPUFeatureName[] = [];
	if (adapter.features.has("subgroups")) requiredFeatures.push("subgroups");
	const device = await adapter.requestDevice({
		requiredFeatures,
		requiredLimits: {
			maxBufferSize: adapter.limits.maxBufferSize,
			maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
		},
	});
	gpuDevicesCreated++;
	device.addEventListener("uncapturederror", (ev: any) => gpuErrors.push(ev.error?.message || String(ev.error)));
	activeDevice = device;
	activeInfo = adapter.info;
	return { device, info: adapter.info };
}

async function getServerMeta(): Promise<ServerMeta> {
	if (serverMeta) return serverMeta;
	const res = await fetch("./meta.json");
	if (!res.ok) throw new Error(`Failed to fetch meta.json (HTTP ${res.status})`);
	serverMeta = (await res.json()) as ServerMeta;
	return serverMeta;
}

function updateDisplay(res: {
	meta: ServerMeta;
	info: GPUAdapterInfo;
	session: Q4GenerationSession;
	load?: LoadMetrics;
	parity?: ParityMetrics | null;
	gen?: GenerationMetrics;
	lifecycle: GpuLifecycleMetrics;
}) {
	const cfg = res.session.manifest.config;
	const qDim = cfg.numHeads * cfg.headDim;
	const visits = cfg.physicalLayers / 4 + cfg.loopCount * (cfg.physicalLayers / 2) + cfg.physicalLayers / 4;
	const hasGpuErr = gpuErrors.length > 0;
	statusBanner.className = hasGpuErr ? "sub fail" : "sub";
	statusBanner.textContent =
		`${res.info.vendor} / ${res.info.architecture} · reduce=${res.session.engine.variant.reduce} · ` +
		`${res.meta.label} (H=${cfg.hiddenSize}, Q=${qDim}, E=${cfg.numExperts} top-${cfg.topK}, ${visits} visits, vocab=${cfg.vocabSize}) · ` +
		`GPU devices=${res.lifecycle.devicesCreated}/${res.lifecycle.devicesDestroyed} · GPU errors=${gpuErrors.length}`;

	kpiVram.val.textContent = `${res.session.vram.peakVramMiB} MiB`;
	kpiVram.det.textContent = `${res.session.vram.shardBufferCount} weight shard(s) · ${(res.session.vram.weightBytes / 1048576).toFixed(1)} MiB Q4 + ${(res.session.vram.kvBytes / 1048576).toFixed(1)} MiB KV`;

	if (res.gen) {
		kpiTtft.val.textContent = `${res.gen.ttftMs} ms`;
		kpiTtft.det.textContent = `${res.gen.promptIds.length} prompt tok → first token`;
		kpiToks.val.textContent = `${res.gen.steadyTokPerSec} tok/s`;
		kpiToks.val.className = res.gen.steadyMatchesStream ? "val ok" : "val fail";
		kpiToks.det.textContent = `median ${res.gen.steadyMedianMsPerTok} ms/tok · stream ${res.gen.streamTokPerSec} tok/s`;
	}
	if (res.parity !== undefined || res.load) {
		const pText = res.parity
			? `${res.parity.tokenMatches}/${res.parity.stepsChecked} ${res.parity.pass ? "PASS" : "FAIL"}`
			: "NO GOLDEN";
		const cText = res.load
			? (res.load.opfsCacheHit ? "OPFS 100% HIT" : res.load.opfsAvailable ? "OPFS MISS" : "OPFS N/A")
			: "loaded";
		const parityOk = res.parity ? res.parity.pass : true;
		const cacheOk = res.load ? res.load.opfsCacheHit : true;
		kpiParity.val.className = !parityOk || !cacheOk ? "val fail" : res.parity ? "val ok" : "val warn";
		kpiParity.val.textContent = `${pText} · ${cText}`;
		kpiParity.det.textContent = res.parity
			? `max Δ ${res.parity.maxLogitErr.toExponential(2)} · ${res.parity.greedyTotal ? `greedy ${res.parity.greedyMatches}/${res.parity.greedyTotal}` : "greedy not attached"}`
			: "attach golden.json for MLX reference parity";
	}

	const rows: [string, string, string][] = [];
	if (res.load) {
		rows.push([
			"OPFS Cold Download (2.2b HTTP 206 + SHA-256)",
			`${res.load.coldLoadMs} ms`,
			`${(res.load.shardBytes / 1048576).toFixed(2)} MiB across ${res.load.chunkCount} chunks (cached=${res.load.coldCachedBytes} B)`,
		]);
		rows.push([
			"OPFS Warm Reload (0 network bytes)",
			`${res.load.warmLoadMs} ms`,
			`cached=${(res.load.warmCachedBytes / 1048576).toFixed(2)} MiB (${res.load.opfsCacheHit ? "100% OPFS hit" : res.load.opfsAvailable ? "MISS" : "OPFS unavailable"})`,
		]);
	}
	rows.push([
			"Tracked WebGPU Buffer Allocation",
		`${res.session.vram.peakVramMiB} MiB (${res.session.vram.peakVramGB} GB)`,
		`Q4=${(res.session.vram.weightBytes / 1048576).toFixed(2)} MiB · KV=${(res.session.vram.kvBytes / 1048576).toFixed(2)} MiB · Conv=${(res.session.vram.convBytes / 1048576).toFixed(2)} MiB · Act=${(res.session.vram.activationBytes / 1048576).toFixed(2)} MiB`,
	]);
	if (res.parity) {
		rows.push([
			`Reference Parity (${res.parity.source})`,
			res.parity.pass ? "PASS" : "FAIL",
			`teacher-forced ${res.parity.tokenMatches}/${res.parity.stepsChecked} · max logit Δ ${res.parity.maxLogitErr.toExponential(2)} · ${res.parity.tapStepsChecked ? `tap Δ ${res.parity.maxTapErr.toExponential(2)} (${res.parity.tapStepsChecked} steps)` : "taps not attached"} · ${res.parity.greedyTotal ? `greedy ${res.parity.greedyMatches}/${res.parity.greedyTotal}` : "greedy not attached"}`,
		]);
	} else {
		rows.push(["Reference Parity", "NOT ATTACHED", "No golden.json provided by server"]);
	}
	if (res.gen) {
		rows.push([
			"End-to-End Prompt Prefill + First Token (TTFT)",
			`${res.gen.ttftMs} ms`,
			`prompt="${res.gen.promptText.slice(0, 40)}" (${res.gen.promptIds.length} BPE tokens)`,
		]);
		rows.push([
			"Steady Autoregressive Decode (GPU-Resident)",
			`${res.gen.steadyTokPerSec} tok/s`,
			`${res.gen.decodeSteps} tokens · steady median ${res.gen.steadyMedianMsPerTok} ms/tok · stream ${res.gen.streamTokPerSec} tok/s (p95 ${res.gen.p95MsPerTok} ms) · exact match=${res.gen.steadyMatchesStream}`,
		]);
	}
	rows.push([
		"GPU Device Lifecycle",
		`${res.lifecycle.devicesCreated} created / ${res.lifecycle.devicesDestroyed} destroyed`,
		`active leaked=${Math.max(0, res.lifecycle.devicesCreated - res.lifecycle.devicesDestroyed)} · GPU errors=${gpuErrors.length}`,
	]);
	setRows(rows);
	footer.textContent = res.meta.mode === "fixture"
		? "Synthetic Q4G64 scaffold fixture + ByteLevel BPE tokenizer (CI / zero-setup pipeline verification; not published Inkling 2 Mini checkpoint quality or full-size throughput). Pass --export <dir> for real 2.3c weights."
		: "Running against external exported Q4G64 checkpoint directory (--export).";
}

async function runFullSuite(opts: { releaseAfter?: boolean } = {}): Promise<FullSuiteResult> {
	const releaseAfter = opts.releaseAfter ?? true;
	const meta = await getServerMeta();
	promptInput.value = clampPrompt(params.get("prompt"), meta.defaultPrompt);
	stepsInput.value = String(clampSteps(params.get("steps"), meta.defaultSteps, 4, MAX_NEW_TOKENS));

	releaseGpu();
	const { device, info } = await ensureGpu();
	let coldSession: Q4GenerationSession | null = null;

	try {
		// 1. Cold OPFS load (clear scoped OPFS cache first)
		statusBanner.className = "sub";
		statusBanner.textContent = "Step 1/4: Cold-loading Q4G64 shards via HTTP 206 Range -> SHA-256 -> OPFS -> WebGPU...";
		const cold = await Q4GenerationSession.openFromServer(device, info, { clearOpfs: true });
		coldSession = cold.session;
		const shardBytes = cold.session.shard.byteLength;
		const chunkCount = cold.session.shard.sha256.length;
		coldSession.destroy();
		coldSession = null;

		// 2. Warm OPFS reload (must hit OPFS cache with 100% cached bytes)
		statusBanner.textContent = "Step 2/4: Warm-reloading Q4G64 shards from OPFS cache...";
		const warm = await Q4GenerationSession.openFromServer(device, info, { clearOpfs: false });
		activeSession = warm.session;

		const opfsAvailable = typeof navigator.storage?.getDirectory === "function";
		const load: LoadMetrics = {
			coldLoadMs: cold.loadMs,
			warmLoadMs: warm.loadMs,
			shardBytes,
			chunkCount,
			coldCachedBytes: cold.cachedBytes,
			warmCachedBytes: warm.cachedBytes,
			opfsAvailable,
			opfsCacheHit: opfsAvailable && warm.cachedBytes === shardBytes && cold.cachedBytes === 0,
		};

		// 3. Reference / MLX Golden Parity
		let parity: ParityMetrics | null = null;
		if (warm.golden) {
			statusBanner.textContent = "Step 3/4: Verifying teacher-forced logits, 4-tap features, and greedy continuation against golden.json...";
			parity = await warm.session.verifyGoldenParity(warm.golden);
		}

		// 4. End-to-end streaming text generation (BPE encode -> prefill -> streaming decode -> steady benchmark)
		statusBanner.textContent = "Step 4/4: Running end-to-end BPE prefill + streaming WebGPU text generation...";
		streamOut.textContent = "";
		const promptText = clampPrompt(promptInput.value, meta.defaultPrompt);
		const maxNewTokens = clampSteps(stepsInput.value, meta.defaultSteps, 2, MAX_NEW_TOKENS);
		const gen = await warm.session.generate(promptText, {
			maxNewTokens,
			stopOnEos: false, // Ensure full steady-decode step count is measured on synthetic fixture
			onToken: (ev) => {
				streamOut.textContent = `${streamOut.textContent ?? ""}${ev.textChunk}`;
			},
		});
		streamOut.textContent = `[prompt ${gen.promptIds.length} tok] ${gen.promptText}\n[generated ${gen.generatedIds.length} tok | ids: ${gen.generatedIds.slice(0, 12).join(",")}${gen.generatedIds.length > 12 ? "..." : ""}]\n${gen.generatedText}`;

		await device.queue.onSubmittedWorkDone();

		const cfg = warm.session.manifest.config;
		const visits = cfg.physicalLayers / 4 + cfg.loopCount * (cfg.physicalLayers / 2) + cfg.physicalLayers / 4;
		const vram = { ...warm.session.vram };
		const adapter = {
			vendor: info.vendor,
			architecture: info.architecture,
			subgroups: device.features.has("subgroups"),
			reduce: warm.session.engine.variant.reduce,
		};

		const sessionRef = warm.session;
		if (releaseAfter) releaseGpu();
		const lifecycle = getGpuLifecycle();
		updateDisplay({ meta, info, session: sessionRef, load, parity, gen, lifecycle });

		const ok =
			gpuErrors.length === 0 &&
			load.opfsCacheHit &&
			(parity ? parity.pass : true) &&
			gen.steadyMatchesStream &&
			gen.generatedIds.length >= 2 &&
			(!releaseAfter || lifecycle.devicesCreated === lifecycle.devicesDestroyed);

		return {
			ok,
			mode: meta.mode,
			label: meta.label,
			note: meta.mode === "fixture"
				? "Synthetic Q4G64 scaffold fixture + ByteLevel BPE tokenizer verifying the full 2.2e HTTP 206 -> OPFS -> WebGPU -> BPE pipeline (not real Inkling 2 Mini checkpoint weights, controller, or full-size tok/s)."
				: "External exported Q4G64 checkpoint run.",
			adapter,
			topology: {
				hiddenSize: cfg.hiddenSize,
				queryWidth: cfg.numHeads * cfg.headDim,
				numHeads: cfg.numHeads,
				numKvHeads: cfg.numKvHeads,
				headDim: cfg.headDim,
				physicalLayers: cfg.physicalLayers,
				loopCount: cfg.loopCount,
				visits,
				numExperts: cfg.numExperts,
				topK: cfg.topK,
				vocabSize: cfg.vocabSize,
				maxSeqLen: cfg.maxSeqLen,
			},
			load,
			vram,
			parity,
			generation: gen,
			gpuLifecycle: lifecycle,
			gpuErrors: [...gpuErrors],
		};
	} catch (err) {
		if (coldSession) {
			try {
				coldSession.destroy();
			} catch {
				/* ignore */
			}
		}
		releaseGpu();
		throw err;
	}
}

btnGen.addEventListener("click", async () => {
	if (!beginRun()) return;
	try {
		const meta = await getServerMeta();
		const { device, info } = await ensureGpu();
		if (!activeSession) {
			statusBanner.className = "sub";
			statusBanner.textContent = "Warm-loading Q4G64 shards from OPFS...";
			const loaded = await Q4GenerationSession.openFromServer(device, info, { clearOpfs: false });
			activeSession = loaded.session;
		}
		streamOut.textContent = "";
		const promptText = clampPrompt(promptInput.value, meta.defaultPrompt);
		const maxNewTokens = clampSteps(stepsInput.value, meta.defaultSteps, 1, MAX_NEW_TOKENS);
		const gen = await activeSession.generate(promptText, {
			maxNewTokens,
			stopOnEos: meta.mode === "export",
			onToken: (ev) => {
				streamOut.textContent = `${streamOut.textContent ?? ""}${ev.textChunk}`;
			},
		});
		streamOut.textContent = `[prompt ${gen.promptIds.length} tok] ${gen.promptText}\n[generated ${gen.generatedIds.length} tok]\n${gen.generatedText}`;
		updateDisplay({ meta, info, session: activeSession, gen, lifecycle: getGpuLifecycle() });
	} catch (err: any) {
		statusBanner.className = "sub fail";
		statusBanner.textContent = `ERROR: ${err?.message || String(err)}`;
		releaseGpu();
	} finally {
		endRun();
	}
});

btnSuite.addEventListener("click", async () => {
	if (!beginRun()) return;
	try {
		await runFullSuite({ releaseAfter: true });
	} catch (err: any) {
		statusBanner.className = "sub fail";
		statusBanner.textContent = `ERROR: ${err?.message || String(err)}`;
	} finally {
		endRun();
	}
});

btnClear.addEventListener("click", async () => {
	if (!beginRun()) return;
	try {
		await clearGenerationOpfsCache();
		statusBanner.className = "sub";
		statusBanner.textContent = "Cleared OPFS weight cache (inkling-22e-q4-cache).";
	} catch (err) {
		statusBanner.className = "sub fail";
		statusBanner.textContent = `ERROR: ${String(err)}`;
	} finally {
		endRun();
	}
});

btnRelease.addEventListener("click", () => {
	if (running) return;
	releaseGpu();
	const lc = getGpuLifecycle();
	statusBanner.className = "sub";
	statusBanner.textContent = `Released WebGPU session and device (${lc.devicesCreated} created / ${lc.devicesDestroyed} destroyed).`;
});

async function boot() {
	if (!beginRun()) return;
	try {
		const res = await runFullSuite({ releaseAfter: true });
		if (AUTO) {
			await fetch("./done", {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify(res),
			});
		}
	} catch (err: any) {
		releaseGpu();
		statusBanner.className = "sub fail";
		statusBanner.textContent = `ERROR: ${err?.message || String(err)}`;
		kpiParity.val.className = "val fail";
		kpiParity.val.textContent = "FAIL";
		if (AUTO) {
			await fetch("./done", {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify({
					ok: false,
					mode: serverMeta?.mode ?? "fixture",
					label: serverMeta?.label ?? "2.2e Q4G64 Generation",
					gpuLifecycle: getGpuLifecycle(),
					gpuErrors: [...gpuErrors],
					error: err?.stack || String(err),
				}),
			});
		}
	} finally {
		endRun();
	}
}

boot();

