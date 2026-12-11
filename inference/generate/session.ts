// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// End-to-end 2.2e Chrome WebGPU Q4G64 generation & benchmark session:
//   - Loads sharded Q4G64 weights through 2.2b (HTTP 206 Range -> SHA-256 -> OPFS -> multi-GPUBuffer)
//   - Measures cold OPFS download vs warm OPFS cache hit and exact WebGPU VRAM breakdown
//   - Verifies teacher-forced & greedy parity against 2.3a/2.3c golden.json (or CPU reference)
//   - Streams real BPE-decoded tokens while measuring true TTFT, steady decode tok/s, median & p95 latency

import type { WeightShard } from "../loader/weights.ts";
import { WebGpuQ4LoopedMoeEngine } from "../runtime/q4-engine.ts";
import { type Q4CheckpointManifest } from "../runtime/q4-layout.ts";
import { maxAbsDiff } from "../runtime/reference.ts";
import { ByteLevelBpeTokenizer, type HfTokenizerJson } from "./tokenizer.ts";

export interface GoldenStep {
	pos: number;
	inputToken: number;
	argmax: number;
	logits: number[];
	dsparkTaps?: number[];
}

export interface GoldenReference {
	version: number;
	source?: string;
	shard_sha256?: string;
	manifest_sha256?: string;
	steps: GoldenStep[];
	greedyContinuation?: {
		seedToken: number;
		startPos: number;
		tokens: number[];
	};
}

export interface LoadMetrics {
	coldLoadMs: number;
	warmLoadMs: number;
	shardBytes: number;
	chunkCount: number;
	coldCachedBytes: number;
	warmCachedBytes: number;
	opfsAvailable: boolean;
	opfsCacheHit: boolean;
}

export interface VramMetrics {
	weightBytes: number;
	kvBytes: number;
	convBytes: number;
	activationBytes: number;
	totalBytes: number;
	peakVramMiB: number;
	peakVramGB: number;
	shardBufferCount: number;
}

export interface ParityMetrics {
	source: string;
	stepsChecked: number;
	tokenMatches: number;
	maxLogitErr: number;
	maxTapErr: number;
	tapStepsChecked: number;
	greedyMatches: number;
	greedyTotal: number;
	pass: boolean;
}

export interface GenerationMetrics {
	promptText: string;
	promptIds: number[];
	generatedIds: number[];
	generatedText: string;
	prefillMs: number;
	ttftMs: number;
	decodeSteps: number;
	decodeTotalMs: number;
	streamTokPerSec: number;
	steadyTokPerSec: number;
	steadyMedianMsPerTok: number;
	medianMsPerTok: number;
	p95MsPerTok: number;
	steadyMatchesStream: boolean;
	stopReason: "max_tokens" | "eos" | "max_seq_len";
}

export interface TokenStreamEvent {
	step: number;
	tokenId: number;
	textChunk: string;
	stepMs: number;
}

const OPFS_SUBDIR = "inkling-22e-q4-cache";
export const MAX_PROMPT_CHARS = 4096;
export const MAX_NEW_TOKENS = 256;

function clampInt(val: unknown, fallback: number, min: number, max: number): number {
	if (val === null || val === undefined || val === "") return fallback;
	const n = typeof val === "number" ? val : Number(val);
	if (!Number.isFinite(n)) return fallback;
	return Math.max(min, Math.min(max, Math.floor(n)));
}

async function getScopedOpfsDir(clearFirst: boolean): Promise<FileSystemDirectoryHandle | undefined> {
	if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) return undefined;
	const root = await navigator.storage.getDirectory();
	if (clearFirst) {
		try {
			await root.removeEntry(OPFS_SUBDIR, { recursive: true });
		} catch {
			/* ignore when absent */
		}
	}
	return await root.getDirectoryHandle(OPFS_SUBDIR, { create: true });
}

export async function clearGenerationOpfsCache(): Promise<void> {
	if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) return;
	const root = await navigator.storage.getDirectory();
	try {
		await root.removeEntry(OPFS_SUBDIR, { recursive: true });
	} catch {
		/* already absent */
	}
}

export class Q4GenerationSession {
	readonly device: GPUDevice;
	readonly adapterInfo: GPUAdapterInfo;
	readonly manifest: Q4CheckpointManifest;
	readonly shard: WeightShard;
	readonly tokenizer: ByteLevelBpeTokenizer;
	readonly engine: WebGpuQ4LoopedMoeEngine;
	readonly vram: VramMetrics;
	private destroyed = false;

	private constructor(
		device: GPUDevice,
		adapterInfo: GPUAdapterInfo,
		manifest: Q4CheckpointManifest,
		shard: WeightShard,
		tokenizer: ByteLevelBpeTokenizer,
		engine: WebGpuQ4LoopedMoeEngine,
	) {
		this.device = device;
		this.adapterInfo = adapterInfo;
		this.manifest = manifest;
		this.shard = shard;
		this.tokenizer = tokenizer;
		this.engine = engine;
		const stats = engine.vramStats();
		const { weightBytes, totalBytes } = stats;
		this.vram = {
			weightBytes,
			kvBytes: stats.kvCacheBytes,
			convBytes: stats.convStateBytes,
			activationBytes: stats.activationBytes,
			totalBytes,
			peakVramMiB: +(totalBytes / 1048576).toFixed(2),
			peakVramGB: +(totalBytes / 1e9).toFixed(4),
			shardBufferCount: engine.weightBuffers.length,
		};
	}

	static async openFromServer(
		device: GPUDevice,
		adapterInfo: GPUAdapterInfo,
		opts: {
			baseUrl?: string;
			clearOpfs?: boolean;
			onProgress?: (p: { phase: "cold" | "warm"; loadedBytes: number; totalBytes: number; cachedBytes: number }) => void;
		} = {},
	): Promise<{ session: Q4GenerationSession; loadMs: number; cachedBytes: number; golden: GoldenReference | null }> {
		const base = (opts.baseUrl ?? ".").replace(/\/+$/, "");
		const [manifest, shard, tokJson, goldenRes] = await Promise.all([
			fetch(`${base}/manifest.json`).then((r) => {
				if (!r.ok) throw new Error(`Failed to fetch manifest.json (HTTP ${r.status})`);
				return r.json() as Promise<Q4CheckpointManifest>;
			}),
			fetch(`${base}/shard.json`).then((r) => {
				if (!r.ok) throw new Error(`Failed to fetch shard.json (HTTP ${r.status})`);
				return r.json() as Promise<WeightShard>;
			}),
			fetch(`${base}/tokenizer.json`).then((r) => {
				if (!r.ok) throw new Error(`Failed to fetch tokenizer.json (HTTP ${r.status})`);
				return r.json() as Promise<HfTokenizerJson>;
			}),
			fetch(`${base}/golden.json`),
		]);
		const golden = goldenRes.ok ? (await goldenRes.json() as GoldenReference) : null;
		const resolvedShard: WeightShard = {
			...shard,
			url: shard.url.startsWith("http://") || shard.url.startsWith("https://")
				? shard.url
				: `${base}/${shard.url.replace(/^\.?\//, "")}`,
		};
		const tokenizer = new ByteLevelBpeTokenizer(tokJson);
		const directory = await getScopedOpfsDir(!!opts.clearOpfs);
		let cachedBytes = 0;
		const t0 = performance.now();
		const engine = await WebGpuQ4LoopedMoeEngine.fromWeightShard(device, manifest, resolvedShard, {
			adapterInfo,
			directory,
			onProgress: (p) => {
				cachedBytes = p.cachedBytes;
				opts.onProgress?.({ phase: opts.clearOpfs ? "cold" : "warm", ...p });
			},
		});
		const loadMs = +(performance.now() - t0).toFixed(2);
		const session = new Q4GenerationSession(device, adapterInfo, manifest, resolvedShard, tokenizer, engine);
		return { session, loadMs, cachedBytes, golden };
	}

	/** Verify teacher-forced logits/taps + optional autonomous greedy continuation against golden.json. */
	async verifyGoldenParity(golden: GoldenReference): Promise<ParityMetrics> {
		if (this.destroyed) throw new Error("Q4GenerationSession has already been destroyed");
		const cfg = this.manifest.config;
		const tokenValid = (id: number) => Number.isInteger(id) && id >= 0 && id < cfg.vocabSize;
		const arrayValid = (a: unknown, length: number): a is number[] => Array.isArray(a) && a.length === length && a.every(Number.isFinite);
		if (!golden || golden.version !== 1 || !Array.isArray(golden.steps) || golden.steps.length < 1 || golden.steps.length > cfg.maxSeqLen) throw new Error("Golden reference requires version 1 and nonempty bounded steps");
		for (const [i, step] of golden.steps.entries()) {
			if (!step || step.pos !== i || !tokenValid(step.inputToken) || !tokenValid(step.argmax) || !arrayValid(step.logits, cfg.vocabSize)) throw new Error(`Invalid golden logits/tokens/position at step ${i}`);
			if (step.dsparkTaps !== undefined && !arrayValid(step.dsparkTaps, 4 * cfg.hiddenSize)) throw new Error(`Invalid golden taps at step ${i}`);
		}
		const continuation = golden.greedyContinuation;
		if (continuation && (!tokenValid(continuation.seedToken) || !Number.isInteger(continuation.startPos) || continuation.startPos < 0 || continuation.startPos > golden.steps.length || !Array.isArray(continuation.tokens) || continuation.tokens.length < 1 || continuation.startPos + continuation.tokens.length > cfg.maxSeqLen || !continuation.tokens.every(tokenValid))) throw new Error("Invalid golden greedy continuation or missing prefix steps");
		this.engine.resetState();
		let tokenMatches = 0;
		let maxLogitErr = 0;
		let maxTapErr = 0;
		let tapStepsChecked = 0;
		for (const step of golden.steps) {
			const gpu = await this.engine.forwardLogitsWithTaps(step.inputToken, step.pos);
			if (!gpu.logits.every(Number.isFinite)) throw new Error(`Non-finite GPU logits at golden step ${step.pos}`);
			if (gpu.nextToken === step.argmax) tokenMatches++;
			if (gpu.logits.length !== cfg.vocabSize) throw new Error("Unexpected GPU logit shape");
			maxLogitErr = Math.max(maxLogitErr, maxAbsDiff(gpu.logits, Float32Array.from(step.logits)));
			if (step.dsparkTaps) {
				if (gpu.dsparkTaps.length !== step.dsparkTaps.length || !gpu.dsparkTaps.every(Number.isFinite)) throw new Error(`Invalid GPU taps at step ${step.pos}`);
				maxTapErr = Math.max(maxTapErr, maxAbsDiff(gpu.dsparkTaps, Float32Array.from(step.dsparkTaps)));
				tapStepsChecked++;
			}
		}

		let greedyMatches = 0;
		let greedyTotal = 0;
		if (golden.greedyContinuation && golden.greedyContinuation.tokens.length > 0) {
			this.engine.resetState();
			const { seedToken, startPos, tokens } = golden.greedyContinuation;
			// Reconstruct the referenced prefix after reset before checking a continuation.
			for (let pos = 0; pos < startPos; pos++) await this.engine.forwardLogitsWithTaps(golden.steps[pos]!.inputToken, pos);
			const gpuGreedy = await this.engine.decodeGreedyBenchmark(seedToken, tokens.length, startPos);
			greedyTotal = tokens.length;
			for (let i = 0; i < tokens.length; i++) {
				if (gpuGreedy.tokens[i] === tokens[i]) greedyMatches++;
			}
		}

		const pass =
			tokenMatches === golden.steps.length &&
			greedyMatches === greedyTotal &&
			maxLogitErr < 1e-2 &&
			maxTapErr < 1e-2;
		return {
			source: golden.source ?? "golden_json",
			stepsChecked: golden.steps.length,
			tokenMatches,
			maxLogitErr,
			maxTapErr,
			tapStepsChecked,
			greedyMatches,
			greedyTotal,
			pass,
		};
	}

	/**
	 * End-to-end text generation: BPE tokenize prompt -> WebGPU prefill -> streaming autoregressive
	 * greedy decode -> incremental UTF-8 BPE decode. Measures true TTFT and steady decode tok/s.
	 */
	async generate(
		promptText: string,
		opts: {
			maxNewTokens?: number;
			stopOnEos?: boolean;
			onToken?: (ev: TokenStreamEvent) => void;
		} = {},
	): Promise<GenerationMetrics> {
		if (this.destroyed) throw new Error("Q4GenerationSession has already been destroyed");
		if (typeof promptText !== "string") throw new TypeError("promptText must be a string");
		const boundedPrompt = promptText.slice(0, MAX_PROMPT_CHARS);
		const maxNewTokens = clampInt(opts.maxNewTokens, 24, 1, MAX_NEW_TOKENS);
		const stopOnEos = opts.stopOnEos ?? true;
		const cfg = this.manifest.config;

		this.engine.resetState();
		const tStart = performance.now();
		let promptIds = this.tokenizer.encode(boundedPrompt);
		for (const id of promptIds) {
			if (!Number.isInteger(id) || id < 0 || id >= cfg.vocabSize) {
				throw new RangeError(`Tokenizer emitted token id ${id} outside model vocabSize ${cfg.vocabSize}`);
			}
		}
		if (promptIds.length === 0) {
			const fallbackBos = this.tokenizer.bosId !== null && this.tokenizer.bosId < cfg.vocabSize ? this.tokenizer.bosId : 0;
			promptIds = [fallbackBos];
		}
		if (promptIds.length >= cfg.maxSeqLen) {
			promptIds = promptIds.slice(0, cfg.maxSeqLen - 1);
		}

		// 1. Prefill prompt tokens 0..P-1 on GPU; last prompt token emits first generated token!
		let nextToken = 0;
		for (let pos = 0; pos < promptIds.length; pos++) {
			const res = await this.engine.forwardLogitsWithTaps(promptIds[pos]!, pos);
			if (!res.logits.every(Number.isFinite)) throw new Error(`Non-finite logits during prefill at pos ${pos}`);
			nextToken = res.nextToken;
		}
		const tFirst = performance.now();
		const prefillMs = +(tFirst - tStart).toFixed(2);
		const ttftMs = prefillMs;

		const generatedIds: number[] = [nextToken];
		const streamDec = this.tokenizer.createStreamDecoder({ skipSpecialTokens: true });
		let generatedText = streamDec.push(nextToken);
		opts.onToken?.({ step: 0, tokenId: nextToken, textChunk: generatedText, stepMs: ttftMs });

		// 2. Steady autoregressive decode (GPU-resident step_buf + 4-byte argmax readback per token)
		let stopReason: GenerationMetrics["stopReason"] = "max_tokens";
		const stepLatencies: number[] = [];
		const decodeT0 = performance.now();
		const remaining = Math.min(maxNewTokens - 1, cfg.maxSeqLen - promptIds.length);
		if (stopOnEos && this.tokenizer.eosId !== null && nextToken === this.tokenizer.eosId) {
			stopReason = "eos";
		} else {
			for (let s = 0; s < remaining; s++) {
				const pos = promptIds.length + s;
				const ts = performance.now();
				const stepRes = await this.engine.decodeGreedyBenchmark(nextToken, 1, pos);
				const dt = performance.now() - ts;
				stepLatencies.push(dt);
				nextToken = stepRes.tokens[0]!;
				if (!Number.isInteger(nextToken) || nextToken < 0 || nextToken >= cfg.vocabSize) {
					throw new RangeError(`GPU decode emitted out-of-range token id ${nextToken}`);
				}
				generatedIds.push(nextToken);
				const chunk = streamDec.push(nextToken);
				generatedText += chunk;
				opts.onToken?.({ step: s + 1, tokenId: nextToken, textChunk: chunk, stepMs: +dt.toFixed(2) });
				if (stopOnEos && this.tokenizer.eosId !== null && nextToken === this.tokenizer.eosId) {
					stopReason = "eos";
					break;
				}
			}
			if (stopReason === "max_tokens" && generatedIds.length < maxNewTokens) {
				stopReason = "max_seq_len";
			}
		}
		const decodeTotalMs = +(performance.now() - decodeT0).toFixed(2);
		generatedText += streamDec.flush();

		const sorted = [...stepLatencies].sort((a, b) => a - b);
		const medianMsPerTok = sorted.length > 0 ? +sorted[Math.floor(sorted.length / 2)]!.toFixed(2) : ttftMs;
		const p95MsPerTok = sorted.length > 0 ? +sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))]!.toFixed(2) : ttftMs;
		const decodeSteps = stepLatencies.length;
		const streamTokPerSec = decodeSteps > 0 && decodeTotalMs > 0
			? +((decodeSteps / decodeTotalMs) * 1000).toFixed(1)
			: +(1000 / Math.max(ttftMs, 0.01)).toFixed(1);

		// 3. Steady uninterrupted GPU-resident decode benchmark (same prompt state, zero per-token JS sync)
		let steadyTokPerSec = streamTokPerSec;
		let steadyMedianMsPerTok = medianMsPerTok;
		let steadyMatchesStream = true;
		if (decodeSteps > 0) {
			this.engine.resetState();
			let seedTok = 0;
			for (let pos = 0; pos < promptIds.length; pos++) {
				seedTok = (await this.engine.forwardLogitsWithTaps(promptIds[pos]!, pos)).nextToken;
			}
			const bench = await this.engine.decodeGreedyBenchmark(seedTok, decodeSteps, promptIds.length);
			steadyTokPerSec = bench.tokPerSec;
			steadyMedianMsPerTok = bench.medianMsPerTok;
			for (let i = 0; i < decodeSteps; i++) {
				if (bench.tokens[i] !== generatedIds[i + 1]) steadyMatchesStream = false;
			}
		}

		return {
			promptText: boundedPrompt,
			promptIds,
			generatedIds,
			generatedText,
			prefillMs,
			ttftMs,
			decodeSteps,
			decodeTotalMs,
			streamTokPerSec,
			steadyTokPerSec,
			steadyMedianMsPerTok,
			medianMsPerTok,
			p95MsPerTok,
			steadyMatchesStream,
			stopReason,
		};
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.engine.destroy();
	}
}

