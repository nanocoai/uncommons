// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Chat with the published Inkling 2 Mini (thinkingmachines/Inkling-2-Mini @ fcd43a4) in Chrome WebGPU.
// Page `/` of `inkling-chat-app-server.ts`. The weights stream from Hugging Face, or from a local copy when the
// server runs with `--fcd43a4-dir`. Decoding uses `InklingRealEngine.decodeStream` through the pipelined chat
// backend: two steps in flight with GPU token feedback, the same tokens as single-step decoding.
//
// Query parameters: source=local|huggingface, dense=q4|q6|q8|bf16 (default q4), effort=none|minimal|low|medium|high,
// max=<new tokens per turn>, pipelined=0 (single-step decoding for comparison).
// Automated runs: auto=<message> sends it after loading; followup=<message> sends a second turn; compare=1 then
// replays both turns from scratch on single-step decoding and checks every token. The report goes to /api/result.

import { InklingRealEngine } from "../runtime/inkling-real-engine.ts";
import {
	createRealEngineBackend,
	INKLING_EFFORT_MAP,
	InklingChatSession,
	type InklingChatTurnResult,
	type InklingDecodeBackend,
	type InklingReasoningEffort,
	loadInklingTokenizer,
} from "./inkling-chat.ts";
import type { ByteLevelBpeTokenizer } from "./tokenizer.ts";

const REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9";
const HF_MODEL = "https://huggingface.co/thinkingmachines/Inkling-2-Mini";
const CHECKPOINT_BYTES = 18_889_358_496;
const params = new URLSearchParams(location.search);

type DenseFormat = "bf16" | "q8" | "q6" | "q4";
const denseParam = params.get("dense") ?? "q4";
const dense: DenseFormat = denseParam === "bf16" || denseParam === "q8" || denseParam === "q6" ? denseParam : "q4";
const effortParam = params.get("effort") ?? "none";
const initialEffort: InklingReasoningEffort = Object.hasOwn(INKLING_EFFORT_MAP, effortParam)
	? effortParam as InklingReasoningEffort : "none";
const maxNewTokens = Math.min(1536, Math.max(8, Math.floor(Number(params.get("max") ?? 512)) || 512));
const pipelined = params.get("pipelined") !== "0";
const autoMessage = params.get("auto");
const followupMessage = params.get("followup");
const compare = params.get("compare") === "1";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const statusEl = $<HTMLDivElement>("status");
const progressEl = $<HTMLDivElement>("progress");
const progressBar = $<HTMLDivElement>("progress-bar");
const loadButton = $<HTMLButtonElement>("load");
const transcript = $<HTMLDivElement>("transcript");
const input = $<HTMLTextAreaElement>("input");
const sendButton = $<HTMLButtonElement>("send");
const stopButton = $<HTMLButtonElement>("stop");
const resetButton = $<HTMLButtonElement>("reset");
const effortSelect = $<HTMLSelectElement>("effort");
const liveEl = $<HTMLSpanElement>("live");

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
	const node = document.createElement(tag);
	if (cls) node.className = cls;
	if (text !== undefined) node.textContent = text;
	return node;
}

interface TurnReport {
	user: string;
	promptTokens: number;
	reusedKvTokens: number;
	prefilledTokens: number;
	generatedTokens: number;
	generatedTokenIds: number[];
	stopReason: string;
	ttftMs: number;
	decodeMs: number;
	tokPerSec: number;
	gpuMsPerToken: number | null;
	text: string;
}

const report: {
	runId: string;
	state: "loading" | "ready" | "complete" | "failed";
	ok?: boolean;
	revision: string;
	source: string;
	dense: DenseFormat;
	pipelined: boolean;
	adapter?: string;
	loadMs?: number;
	residentGpuBufferBytes?: number;
	turns: TurnReport[];
	compare?: { identical: boolean; serialTokPerSec: number[]; detail: string };
	errors: string[];
	error?: string;
} = {
	runId: crypto.randomUUID(),
	state: "loading",
	revision: REVISION,
	source: "",
	dense,
	pipelined,
	turns: [],
	errors: [],
};

async function publish(): Promise<void> {
	try {
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} catch {
		// The report is optional for interactive use.
	}
}

let engine: InklingRealEngine | undefined;
let device: GPUDevice | undefined;
let tokenizer: ByteLevelBpeTokenizer | undefined;
let session: InklingChatSession | undefined;
let busy = false;
let abort: AbortController | undefined;
let lastGpuMs: number | null = null;

/** Wrap a backend to show the live decode rate and record the GPU time of each streamed turn. */
function timedBackend(backend: InklingDecodeBackend): InklingDecodeBackend {
	if (!backend.streamFromAnchor) return backend;
	const stream = backend.streamFromAnchor.bind(backend);
	return {
		...backend,
		async streamFromAnchor(anchor, maxEmit, opts) {
			const start = performance.now();
			let count = 0;
			const res = await stream(anchor, maxEmit, {
				...opts,
				onToken(tokenId) {
					count++;
					if (count % 8 === 0) liveEl.textContent = `${(count * 1000 / (performance.now() - start)).toFixed(1)} tok/s`;
					return opts.onToken(tokenId);
				},
			});
			lastGpuMs = res.gpuMs;
			return res;
		},
	};
}

function newSession(pipelinedDecode: boolean): InklingChatSession {
	return new InklingChatSession(tokenizer!, timedBackend(createRealEngineBackend(engine!, { pipelined: pipelinedDecode })));
}

function setBusy(value: boolean): void {
	busy = value;
	sendButton.disabled = value || !session;
	stopButton.disabled = !value;
	resetButton.disabled = value || !session;
	input.disabled = !session;
}

async function load(): Promise<void> {
	loadButton.disabled = true;
	const cfg = await (await fetch("./api/config")).json() as { local: boolean };
	const source = params.get("source") === "huggingface" || !cfg.local ? "huggingface" : "local";
	report.source = source;
	const urls = source === "local"
		? {
			safetensorsUrl: "./fcd43a4/model.safetensors",
			configUrl: "./fcd43a4/config.json",
			quantConfigUrl: "./fcd43a4/hf_quant_config.json",
		}
		: {
			safetensorsUrl: `${HF_MODEL}/resolve/${REVISION}/model-00001-of-00001.safetensors`,
			configUrl: `${HF_MODEL}/raw/${REVISION}/config.json`,
			quantConfigUrl: `${HF_MODEL}/raw/${REVISION}/hf_quant_config.json`,
		};
	const tokenizerUrl = source === "local" ? "./fcd43a4/tokenizer.json" : `${HF_MODEL}/resolve/${REVISION}/tokenizer.json`;
	try {
		const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("WebGPU is not available in this browser");
		const bankLimit = Math.min(2 * 1024 ** 3, adapter.limits.maxStorageBufferBindingSize, adapter.limits.maxBufferSize);
		const features: GPUFeatureName[] = [];
		if (adapter.features.has("subgroups")) features.push("subgroups");
		if (adapter.features.has("timestamp-query")) features.push("timestamp-query");
		device = await adapter.requestDevice({
			requiredFeatures: features,
			requiredLimits: {
				maxStorageBufferBindingSize: bankLimit,
				maxBufferSize: bankLimit,
				maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
				maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
			},
		});
		device.addEventListener("uncapturederror", (event) => report.errors.push(event.error.message));
		report.adapter = `${adapter.info.vendor} / ${adapter.info.architecture}`;
		statusEl.textContent = "Loading tokenizer…";
		progressEl.hidden = false;
		const tok = await loadInklingTokenizer(tokenizerUrl);
		tokenizer = tok.tokenizer;
		const loadStart = performance.now();
		engine = await InklingRealEngine.fromUrl(device, urls, {
			maxBankBytes: bankLimit,
			denseFormat: dense,
			parallelTransfers: 3,
			onProgress({ loadedBytes, totalBytes }) {
				progressBar.style.width = `${(100 * loadedBytes / totalBytes).toFixed(1)}%`;
				statusEl.textContent = `Loading Inkling 2 Mini · ${(loadedBytes / 1e9).toFixed(2)} / ${(totalBytes / 1e9).toFixed(2)} GB`;
			},
		});
		await device.queue.onSubmittedWorkDone();
		report.loadMs = performance.now() - loadStart;
		report.residentGpuBufferBytes = engine.residentGpuBufferBytes;
		if (engine.bankPlan.includedBytes !== CHECKPOINT_BYTES) throw new Error("The checkpoint did not load completely");
		session = newSession(pipelined);
		progressEl.hidden = true;
		statusEl.textContent = `${report.adapter} · ${source === "local" ? "local copy" : "Hugging Face"} @ ${REVISION.slice(0, 7)} · ` +
			`${dense.toUpperCase()} dense · ${(engine.residentGpuBufferBytes / 1e9).toFixed(2)} GB on the GPU · ` +
			`loaded in ${(report.loadMs / 1000).toFixed(1)} s · ${pipelined ? "pipelined" : "single-step"} decode`;
		report.state = "ready";
		await publish();
		setBusy(false);
		input.focus();
	} catch (error) {
		fail(error);
	}
}

function fail(error: unknown): void {
	const message = error instanceof Error ? error.message : String(error);
	report.state = "failed";
	report.ok = false;
	report.error = message;
	statusEl.textContent = `Error: ${message}`;
	statusEl.className = "status fail";
	progressEl.hidden = true;
	void publish();
}

/** Send one user message and stream the answer into the transcript. */
async function send(text: string): Promise<InklingChatTurnResult> {
	if (!session || busy) throw new Error("The model is not ready");
	setBusy(true);
	const userBubble = el("div", "msg user");
	userBubble.append(el("div", "body", text));
	const botBubble = el("div", "msg bot");
	const thinking = el("details", "thinking");
	thinking.append(el("summary", undefined, "Thinking"));
	const thinkingBody = el("div", "body");
	thinking.append(thinkingBody);
	thinking.hidden = true;
	const body = el("div", "body");
	const stats = el("div", "stats", "…");
	botBubble.append(thinking, body, stats);
	transcript.append(userBubble, botBubble);
	transcript.scrollTop = transcript.scrollHeight;

	abort = new AbortController();
	lastGpuMs = null;
	try {
		const result = await session.sendUserMessage(text, {
			maxNewTokens,
			reasoningEffort: effortSelect.value as InklingReasoningEffort,
			signal: abort.signal,
			onEvent(event) {
				if (event.type === "thinking_delta" && event.text) {
					thinking.hidden = false;
					thinkingBody.textContent += event.text;
				} else if (event.type === "text_delta" && event.text) {
					body.textContent += event.text;
				}
				transcript.scrollTop = transcript.scrollHeight;
			},
		});
		const decoded = Math.max(0, result.generatedTokenIds.length - 1);
		const gpuMsPerToken = lastGpuMs !== null && decoded > 0 ? lastGpuMs / decoded : null;
		stats.textContent = `${result.generatedTokenIds.length} tokens · ${result.tokPerSec.toFixed(1)} tok/s` +
			`${gpuMsPerToken === null ? "" : ` (GPU ${gpuMsPerToken.toFixed(1)} ms/token)`} · ` +
			`first token ${(result.ttftMs / 1000).toFixed(2)} s · ${result.prefilledTokens} prompt tokens prefilled, ` +
			`${result.reusedKvTokens} reused · ${result.stopReason === "eos" ? "finished" : result.stopReason}`;
		liveEl.textContent = `${result.tokPerSec.toFixed(1)} tok/s`;
		report.turns.push({
			user: text,
			promptTokens: result.promptTokenIds.length,
			reusedKvTokens: result.reusedKvTokens,
			prefilledTokens: result.prefilledTokens,
			generatedTokens: result.generatedTokenIds.length,
			generatedTokenIds: result.generatedTokenIds,
			stopReason: result.stopReason,
			ttftMs: result.ttftMs,
			decodeMs: result.decodeMs,
			tokPerSec: result.tokPerSec,
			gpuMsPerToken,
			text: (result.message.reasoning_content ? `[thinking] ${result.message.reasoning_content}\n` : "") +
				result.message.content,
		});
		return result;
	} finally {
		abort = undefined;
		setBusy(false);
	}
}

/** Replay the recorded turns from an empty cache with single-step decoding and compare every token. */
async function compareWithSingleStep(): Promise<void> {
	engine!.reset();
	const replay = newSession(false);
	const serialTokPerSec: number[] = [];
	const diffs: string[] = [];
	for (const [i, turn] of report.turns.entries()) {
		const res = await replay.sendUserMessage(turn.user, {
			maxNewTokens,
			reasoningEffort: effortSelect.value as InklingReasoningEffort,
		});
		serialTokPerSec.push(res.tokPerSec);
		if (res.generatedTokenIds.join() !== turn.generatedTokenIds.join()) {
			const at = res.generatedTokenIds.findIndex((t, k) => t !== turn.generatedTokenIds[k]);
			diffs.push(`turn ${i + 1} differs at token ${at < 0 ? Math.min(res.generatedTokenIds.length, turn.generatedTokenIds.length) : at}`);
		}
	}
	report.compare = {
		identical: diffs.length === 0,
		serialTokPerSec,
		detail: diffs.length ? diffs.join("; ") : `${report.turns.length} turns identical to single-step decoding`,
	};
	// Leave the page usable: continue the same conversation on a fresh cache (the next turn prefills the history).
	engine!.reset();
	session = newSession(pipelined);
	for (const message of replay.messages) session.appendMessage(message);
}

async function runAuto(): Promise<void> {
	try {
		await load();
		if (!session) return;
		await send(autoMessage!);
		if (followupMessage) await send(followupMessage);
		if (compare) {
			const status = statusEl.textContent;
			statusEl.textContent = `${status} · replaying with single-step decoding…`;
			await compareWithSingleStep();
			statusEl.textContent = `${status} · single-step replay ${report.compare!.identical ? "identical" : "DIFFERS"}`;
		}
		report.state = "complete";
		report.ok = report.errors.length === 0 && report.turns.every((t) => t.generatedTokens > 0) &&
			(!report.compare || report.compare.identical);
		await publish();
		document.body.dataset.done = report.ok ? "ok" : "fail";
	} catch (error) {
		fail(error);
	}
}

effortSelect.value = initialEffort;
loadButton.addEventListener("click", () => void load());
sendButton.addEventListener("click", () => {
	const text = input.value.trim();
	if (!text) return;
	input.value = "";
	send(text).catch(fail);
});
input.addEventListener("keydown", (event) => {
	if (event.key === "Enter" && !event.shiftKey) {
		event.preventDefault();
		sendButton.click();
	}
});
stopButton.addEventListener("click", () => abort?.abort());
resetButton.addEventListener("click", () => {
	if (busy || !engine) return;
	engine.reset();
	session = newSession(pipelined);
	transcript.replaceChildren();
	liveEl.textContent = "";
});
addEventListener("pagehide", () => {
	engine?.destroy();
	device?.destroy();
});
setBusy(false);
if (autoMessage) void runAuto();
