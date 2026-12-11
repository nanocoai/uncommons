// SPDX-License-Identifier: MIT
import { InklingRealEngine } from "./inkling-real-engine.ts";

const revision = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9";
const model = "https://huggingface.co/thinkingmachines/Inkling-2-Mini";
const params = new URLSearchParams(location.search);
// ?source=local streams a pinned local copy served by `inkling-real-server.ts --fcd43a4-dir <dir>` (same bytes,
// no remote 19 GB download); the default streams the published revision from Hugging Face.
const source = params.get("source") === "local" ? "local" : "huggingface";
const urls = source === "local"
	? { safetensorsUrl: "./fcd43a4/model.safetensors", configUrl: "./fcd43a4/config.json", quantConfigUrl: "./fcd43a4/hf_quant_config.json" }
	: {
		safetensorsUrl: `${model}/resolve/${revision}/model-00001-of-00001.safetensors`,
		configUrl: `${model}/raw/${revision}/config.json`,
		quantConfigUrl: `${model}/raw/${revision}/hf_quant_config.json`,
	};
// Sustained decode: pipelined generate (two steps in flight, GPU token feedback), as a chat loop would run it.
const pipelinedTokens = Math.min(512, Math.max(16, Math.floor(Number(params.get("tokens") ?? 128)) || 128));
// The GPU needs a few seconds of back-to-back decode to reach steady clocks; discard two full-length warm-up rounds.
const pipelinedWarmupRounds = 2;
const pipelinedRounds = Math.min(12, Math.max(2, Math.floor(Number(params.get("rounds") ?? 5)) || 5));
const abMode = params.get("ab") === "fusedVisit" ? "fusedVisit" : null;
const autoRun = params.get("auto") === "1";
const prompt = [3, 17, 42, 108];
const sampleCount = 8;
const bankLimit = 2 * 1024 ** 3;
const checkpointBytes = 18_889_358_496;
const output = document.querySelector("pre")!;
const button = document.querySelector("button")!;
const median = (data: number[]) => {
	const sorted = [...data].sort((a, b) => a - b);
	return (sorted[(sorted.length - 1) >> 1]! + sorted[sorted.length >> 1]!) / 2;
};

async function publish(runId: string, report: object): Promise<void> {
	output.textContent = JSON.stringify(report, null, 2);
	const response = await fetch("./full-result", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ ...report, runId }),
	});
	if (!response.ok) throw new Error(`Saving report returned HTTP ${response.status}`);
}

async function run(): Promise<void> {
	button.disabled = true;
	const runId = crypto.randomUUID();
	let device: GPUDevice | undefined;
	let engine: InklingRealEngine | undefined;
	const errors: string[] = [];
	try {
		await publish(runId, { state: "loading", bytes: 0 });
		const denseFormat = params.get("dense") ?? "bf16";
		if (denseFormat !== "bf16" && denseFormat !== "q8" && denseFormat !== "q6" && denseFormat !== "q4") {
			throw new RangeError("Choose bf16, q8, q6, or q4 for dense projections");
		}
		const moeFormat = params.get("moe") ?? "native";
		if (moeFormat !== "native" && moeFormat !== "q3") {
			throw new RangeError("Choose native or q3 for routed experts");
		}
		const q3Kernel = params.get("q3Kernel") ?? "stream";
		if (q3Kernel !== "stream" && q3Kernel !== "kstep") {
			throw new RangeError("Choose stream or kstep for Q3 expert kernels");
		}
		const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter || !adapter.features.has("timestamp-query") || !adapter.features.has("subgroups") ||
			adapter.info.subgroupMinSize !== 32 || adapter.info.subgroupMaxSize !== 32) {
			throw new Error("The live run needs WebGPU timestamp queries and 32-lane subgroups");
		}
		if (adapter.limits.maxStorageBufferBindingSize < bankLimit || adapter.limits.maxBufferSize < bankLimit) {
			throw new Error("The adapter cannot bind a 2 GiB checkpoint bank");
		}
		device = await adapter.requestDevice({
			requiredFeatures: ["timestamp-query", "subgroups"],
			requiredLimits: {
				maxStorageBufferBindingSize: bankLimit,
				maxBufferSize: bankLimit,
				maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
				maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
			},
		});
		device.addEventListener("uncapturederror", (event) => errors.push(event.error.message));
		device.pushErrorScope("out-of-memory");
		device.pushErrorScope("validation");
		try {
			const loadStart = performance.now();
			let lastProgress = -1;
			engine = await InklingRealEngine.fromUrl(device, urls, {
				maxBankBytes: bankLimit,
				denseFormat,
				moeFormat,
				q3Kernel,
				parallelTransfers: 3,
				onProgress({ loadedBytes, totalBytes }) {
					const percent = Math.floor(100 * loadedBytes / totalBytes);
					output.textContent = `Loading published checkpoint · ${(loadedBytes / 1e9).toFixed(2)} / ${(totalBytes / 1e9).toFixed(2)} GB`;
					if (percent >= lastProgress + 1 || loadedBytes === totalBytes) {
						lastProgress = percent;
						void fetch("./full-result", { method: "POST", headers: { "content-type": "application/json" },
							body: JSON.stringify({ runId, state: "loading", bytes: loadedBytes, totalBytes }) }).catch(() => {});
					}
				},
			});
			await device.queue.onSubmittedWorkDone();
			const loadMs = performance.now() - loadStart;
			const totalLoadedBytes = engine.bankPlan.includedBytes + engine.q3StreamedExpertBytes;
			const expectedBankedCount = moeFormat === "q3" ? 822 - 4 * engine.config.numHiddenLayers : 822;
			if (totalLoadedBytes !== checkpointBytes || engine.bankPlan.includedCount !== expectedBankedCount) {
				throw new Error("The full run did not load the 822 published text tensors");
			}
			const prefillStart = performance.now();
			let { nextToken: next } = await engine.prefill(prompt);
			const ttftMs = performance.now() - prefillStart;
			const serialTokenIds = [next];

			const samples: { gpuMs: number; wallMs: number; token: number }[] = [];
			for (let i = 0; i < sampleCount + 2; i++) {
				const step = await engine.forwardToken(next);
				next = step.nextToken;
				serialTokenIds.push(next);
				if (step.gpuMs === null || step.gpuMs <= 0) throw new Error("Invalid GPU timestamp");
				if (i >= 2) samples.push({ gpuMs: step.gpuMs, wallMs: step.wallMs, token: next });
			}
			const profiled = await engine.forwardToken(next, { profileStages: true, readLogits: true });
			serialTokenIds.push(profiled.nextToken);
			if (!profiled.stageGpuMs || !profiled.logits?.every(Number.isFinite)) {
				throw new Error("The profiled token needs finite logits and per-stage GPU timestamps");
			}
			// Complete the serial control before timing any pipelined rounds, including their later tokens.
			let serialNext = profiled.nextToken;
			while (serialTokenIds.length < pipelinedTokens) {
				serialNext = (await engine.forwardToken(serialNext)).nextToken;
				serialTokenIds.push(serialNext);
			}
			const activeEngine = engine;
			const pipelinedIds = serialTokenIds;
			const runPipelinedRound = async () => {
				activeEngine.reset();
				const gen = await activeEngine.generate(prompt, { maxNewTokens: pipelinedTokens, eosTokenId: null, pipelined: true });
				if (gen.tokenIds.length !== pipelinedTokens || gen.stopReason !== "length" || gen.extraStepsAfterStop !== 0 ||
					gen.tokenIds.some((id) => !Number.isInteger(id) || id < 0 || id >= activeEngine.config.unpaddedVocabSize)) {
					throw new Error("Pipelined generation returned invalid token counts or IDs");
				}
				if (!Number.isFinite(gen.decodeWallMs) || gen.decodeWallMs <= 0 ||
					(gen.decodeGpuMs !== null && (!Number.isFinite(gen.decodeGpuMs) || gen.decodeGpuMs <= 0))) {
					throw new Error("Pipelined generation returned invalid timing");
				}
				if (serialTokenIds.some((id, i) => gen.tokenIds[i] !== id)) {
					throw new Error("Pipelined tokens differ from the serial reference");
				}
				const steps = gen.tokenIds.length - 1;
				return { msPerToken: gen.decodeWallMs / steps, gpuMsPerToken: gen.decodeGpuMs === null ? null : gen.decodeGpuMs / steps,
					tokens: gen.tokenIds.length, tokenIds: [...gen.tokenIds], decodeWallMs: gen.decodeWallMs, decodeGpuMs: gen.decodeGpuMs };
			};
			const warmup = [];
			const pipelined = [];
			const abOnly = abMode === "fusedVisit";
			if (abOnly) {
				// One sanity round verifying pipelined vs serial parity before spending the GPU budget on paired A/B.
				pipelined.push(await runPipelinedRound());
			} else {
				for (let w = 0; w < pipelinedWarmupRounds; w++) warmup.push(await runPipelinedRound());
				for (let r = 0; r < pipelinedRounds; r++) pipelined.push(await runPipelinedRound());
			}
			const pipelinedMs = median(pipelined.map((p) => p.msPerToken));

			let fusedVisitAb: Record<string, unknown> | undefined;
			if (abMode === "fusedVisit") {
				activeEngine.timeTokens = true;
				// 1. Exact teacher-forced logit parity check (baseline vs fused on identical inputs, prompt + 11 steps).
				const paritySteps = 12;
				const baseLogits: Float32Array[] = [];
				const baseTop1: number[] = [];
				const baseMargins: number[] = [];
				activeEngine.useFusedVisitOps = false;
				activeEngine.reset();
				const basePrefill = await activeEngine.prefill(prompt, { readLogits: true });
				const baselineDispatches = activeEngine.lastTokenDispatches;
				const recordMargin = (logits: Float32Array): number => {
					let b1 = -Infinity;
					let b2 = -Infinity;
					for (let i = 0; i < logits.length; i++) {
						const v = logits[i]!;
						if (v > b1) { b2 = b1; b1 = v; }
						else if (v > b2) { b2 = v; }
					}
					return b1 - b2;
				};
				if (!basePrefill.logits) throw new Error("Missing baseline prefill logits");
				baseLogits.push(basePrefill.logits);
				baseTop1.push(basePrefill.nextToken);
				baseMargins.push(recordMargin(basePrefill.logits));
				for (let s = 1; s < paritySteps; s++) {
					const st = await activeEngine.forwardToken(baseTop1[s - 1]!, { readLogits: true });
					if (!st.logits) throw new Error(`Missing baseline logits at step ${s}`);
					baseLogits.push(st.logits);
					baseTop1.push(st.nextToken);
					baseMargins.push(recordMargin(st.logits));
				}

				activeEngine.useFusedVisitOps = true;
				activeEngine.reset();
				const fusedPrefill = await activeEngine.prefill(prompt, { readLogits: true });
				const fusedDispatches = activeEngine.lastTokenDispatches;
				if (!fusedPrefill.logits) throw new Error("Missing fused prefill logits");
				let maxLogitAbsDiff = 0;
				let teacherForcedTop1Exact = 0;
				const perParityStep: Array<{
					step: number;
					maxAbsDiff: number;
					baseTop1: number;
					fusedTop1: number;
					baseTop1Margin: number;
				}> = [];
				const compareStep = (stepIdx: number, bLog: Float32Array, fLog: Float32Array, bTok: number, fTok: number) => {
					let stepMax = 0;
					for (let i = 0; i < bLog.length; i++) {
						const d = Math.abs(bLog[i]! - fLog[i]!);
						if (!Number.isFinite(d)) throw new Error(`Non-finite logit diff at step ${stepIdx}, vocab ${i}`);
						if (d > stepMax) stepMax = d;
					}
					if (stepMax > maxLogitAbsDiff) maxLogitAbsDiff = stepMax;
					if (bTok === fTok) teacherForcedTop1Exact++;
					perParityStep.push({
						step: stepIdx,
						maxAbsDiff: stepMax,
						baseTop1: bTok,
						fusedTop1: fTok,
						baseTop1Margin: baseMargins[stepIdx]!,
					});
				};
				compareStep(0, baseLogits[0]!, fusedPrefill.logits, baseTop1[0]!, fusedPrefill.nextToken);
				for (let s = 1; s < paritySteps; s++) {
					const st = await activeEngine.forwardToken(baseTop1[s - 1]!, { readLogits: true });
					if (!st.logits) throw new Error(`Missing fused logits at step ${s}`);
					compareStep(s, baseLogits[s]!, st.logits, baseTop1[s]!, st.nextToken);
				}

				// 2. Paired alternating interleaved pipelined A/B on the same loaded engine.
				const abRounds: Array<{
					round: number;
					order: string;
					baselineWallMs: number;
					fusedWallMs: number;
					baselineGpuMs: number | null;
					fusedGpuMs: number | null;
					wallSpeedup: number;
					gpuSpeedup: number | null;
				}> = [];
				let refBaseTokens: number[] = [];
				let refFusedTokens: number[] = [];
				let baseDeterminismMismatches = 0;
				let fusedDeterminismMismatches = 0;
				const runVariant = async (useFused: boolean) => {
					activeEngine.useFusedVisitOps = useFused;
					activeEngine.reset();
					const gen = await activeEngine.generate(prompt, { maxNewTokens: pipelinedTokens, eosTokenId: null, pipelined: true });
					if (gen.tokenIds.length !== pipelinedTokens) {
						throw new Error(`Fused visit A/B variant (${useFused}) returned ${gen.tokenIds.length} != ${pipelinedTokens} tokens`);
					}
					if (useFused) {
						if (refFusedTokens.length === 0) refFusedTokens = [...gen.tokenIds];
						else if (refFusedTokens.some((id, i) => gen.tokenIds[i] !== id)) fusedDeterminismMismatches++;
					} else {
						if (refBaseTokens.length === 0) refBaseTokens = [...gen.tokenIds];
						else if (refBaseTokens.some((id, i) => gen.tokenIds[i] !== id)) baseDeterminismMismatches++;
					}
					const steps = gen.tokenIds.length - 1;
					return {
						wallMs: gen.decodeWallMs / steps,
						gpuMs: gen.decodeGpuMs === null ? null : gen.decodeGpuMs / steps,
					};
				};
				// Warm-up both variants before alternating interleaved rounds
				await runVariant(false);
				await runVariant(true);
				for (let r = 0; r < pipelinedRounds; r++) {
					const firstFused = r % 2 === 1;
					const first = await runVariant(firstFused);
					const second = await runVariant(!firstFused);
					const base = firstFused ? second : first;
					const fused = firstFused ? first : second;
					abRounds.push({
						round: r,
						order: firstFused ? "fused->base" : "base->fused",
						baselineWallMs: base.wallMs,
						fusedWallMs: fused.wallMs,
						baselineGpuMs: base.gpuMs,
						fusedGpuMs: fused.gpuMs,
						wallSpeedup: base.wallMs / fused.wallMs,
						gpuSpeedup: base.gpuMs !== null && fused.gpuMs !== null ? base.gpuMs / fused.gpuMs : null,
					});
				}
				activeEngine.useFusedVisitOps = true;
				const firstGreedyDivergenceStep = refBaseTokens.length > 0 && refFusedTokens.length > 0
					? refBaseTokens.findIndex((id, i) => refFusedTokens[i] !== id)
					: -1;
				const greedyExactPrefix = firstGreedyDivergenceStep === -1 ? pipelinedTokens : firstGreedyDivergenceStep;
				const medBaseWall = median(abRounds.map((x) => x.baselineWallMs));
				const medFusedWall = median(abRounds.map((x) => x.fusedWallMs));
				const gpuPairs = abRounds.filter((x) => x.baselineGpuMs !== null && x.fusedGpuMs !== null);
				const medBaseGpu = gpuPairs.length ? median(gpuPairs.map((x) => x.baselineGpuMs!)) : null;
				const medFusedGpu = gpuPairs.length ? median(gpuPairs.map((x) => x.fusedGpuMs!)) : null;
				fusedVisitAb = {
					tokensPerRound: pipelinedTokens,
					rounds: abRounds.length,
					baselineDispatches,
					fusedDispatches,
					dispatchesSaved: baselineDispatches - fusedDispatches,
					teacherForcedSteps: paritySteps,
					teacherForcedTop1Exact,
					maxLogitAbsDiff,
					perParityStep,
					baseDeterminismMismatches,
					fusedDeterminismMismatches,
					greedyExactPrefix,
					firstGreedyDivergenceStep: firstGreedyDivergenceStep === -1 ? null : firstGreedyDivergenceStep,
					baselineFirstTokens: refBaseTokens.slice(0, 16),
					fusedFirstTokens: refFusedTokens.slice(0, 16),
					baselineWallMsPerToken: medBaseWall,
					fusedWallMsPerToken: medFusedWall,
					baselineTokPerSec: 1000 / medBaseWall,
					fusedTokPerSec: 1000 / medFusedWall,
					pairedMedianWallSpeedup: median(abRounds.map((x) => x.wallSpeedup)),
					baselineGpuMsPerToken: medBaseGpu,
					fusedGpuMsPerToken: medFusedGpu,
					pairedMedianGpuSpeedup: gpuPairs.length ? median(gpuPairs.map((x) => x.gpuSpeedup!)) : null,
					perRound: abRounds,
				};
				let abFailReason: string | null = null;
				if (baseDeterminismMismatches !== 0 || fusedDeterminismMismatches !== 0) {
					abFailReason = `Fused visit A/B non-deterministic (base=${baseDeterminismMismatches}, fused=${fusedDeterminismMismatches})`;
				} else if (teacherForcedTop1Exact !== paritySteps) {
					abFailReason = `Fused visit teacher-forced top-1 agreed on ${teacherForcedTop1Exact}/${paritySteps} steps (maxLogitAbsDiff=${maxLogitAbsDiff.toExponential(2)})`;
				} else if (!Number.isFinite(maxLogitAbsDiff) || maxLogitAbsDiff > 1.0) {
					abFailReason = `Fused visit teacher-forced logit diff ${maxLogitAbsDiff.toExponential(2)} exceeds 1.0`;
				}
				if (abFailReason) {
					const [validation, oom] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
					if (validation) errors.push(validation.message);
					if (oom) errors.push(oom.message);
					await publish(runId, {
						ok: false,
						state: "failed",
						error: abFailReason,
						denseFormat: engine.denseFormat,
						moeFormat: engine.moeFormat,
						q3Kernel: engine.q3Kernel,
						residentGpuBufferBytes: engine.residentGpuBufferBytes,
						loadMs,
						fusedVisitAb,
						errors,
					});
					return;
				}
			}
			const [validation, oom] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
			if (validation || oom || errors.length) throw new Error(validation?.message ?? oom?.message ?? errors.join(" | "));
			const medianWallMs = median(samples.map((s) => s.wallMs));
			await publish(runId, {
				ok: true,
				state: "complete",
				revision,
				adapter: { vendor: adapter.info.vendor, architecture: adapter.info.architecture, userAgent: navigator.userAgent },
				modelBytes: totalLoadedBytes,
				denseFormat: engine.denseFormat,
				moeFormat: engine.moeFormat,
				q3Kernel: engine.q3Kernel,
				q3StreamedExpertBytes: engine.q3StreamedExpertBytes,
				bankCount: engine.bankPlan.banks.length,
				residentGpuBufferBytes: engine.residentGpuBufferBytes,
				bankBytes: engine.bankPlan.banks.reduce((sum, bank) => sum + bank.byteLength, 0),
				maxGlobalPositions: engine.maxGlobalPositions,
				loadMs, prompt, ttftMs, samples, medianWallMs,
				medianGpuMs: median(samples.map((s) => s.gpuMs)),
				sustainedTokPerSec: 1000 * samples.length / samples.reduce((sum, s) => sum + s.wallMs, 0),
				source,
				pipelinedDecode: {
					tokensPerRound: pipelinedTokens,
					warmupRounds: pipelinedWarmupRounds,
					medianMsPerToken: pipelinedMs,
					tokPerSec: 1000 / pipelinedMs,
					firstTokens: pipelinedIds.slice(0, 16),
					serialTokenIds,
					rounds: pipelined,
					warmup,
				},
				profiledToken: { position: prompt.length + sampleCount + 2, gpuMs: profiled.gpuMs, stageGpuMs: profiled.stageGpuMs },
				...(fusedVisitAb ? { fusedVisitAb } : {}),
				errors,
			});
		} catch (error) {
			const scoped = await Promise.all([device.popErrorScope().catch(() => null), device.popErrorScope().catch(() => null)]);
			errors.push(...scoped.flatMap((e) => e ? [e.message] : []));
			throw error;
		}
	} catch (error) {
		await publish(runId, { ok: false, state: "failed", error: String(error), errors });
	} finally {
		engine?.destroy();
		device?.destroy();
		button.disabled = false;
	}
}
button.addEventListener("click", () => void run());
if (autoRun) void run();
void fetch("./full-result").then(async (response) => {
	if (!button.disabled && response.ok) {
		const previous: unknown = await response.json();
		if (previous && !button.disabled) output.textContent = JSON.stringify(previous, null, 2);
	}
}).catch(() => {});
