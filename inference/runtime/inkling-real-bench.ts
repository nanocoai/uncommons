// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU E2E verification harness for `InklingRealEngine` (`inference/runtime/inkling-real-engine.ts`):
//   1) Validates all 822 LLM tensors (18.889 GB across 5x4GiB aligned banks, skipping 422 vision tensors)
//      of the real pinned `thinkingmachines/Inkling-2-Mini @ fcd43a4` checkpoint header.
//   2) Streams an 822-tensor, 24-physical -> 48-logical-visit published-format binary `.safetensors`
//      through HTTP 206 Range requests (`InklingRealEngine.fromUrl`), verifying bit-equivalent GPU vs CPU
//      parity against `training/native/capture.py`-format `capture.safetensors` across:
//        - Case A: `subgroup` + `f16` KV + `stored_bf16` MessageGate (10 autoregressive steps, 4 taps [5,23,41,48])
//        - Case B: `subgroup` + `q8`  KV + `stored_bf16` MessageGate (10 autoregressive steps, 4 taps [5,23,41,48])
//        - Case C: `workgroup` fallback + `f16` KV + `float32` MessageGate (10 autoregressive steps, 4 taps [5,23,41,48])

import {
	parseInklingQuantConfig,
	parseSafetensorsHeader,
	planSafetensorsGpuBanks,
} from "../loader/safetensors.ts";
import {
	InklingRealEngine,
	type InklingCaptureParityReport,
	type InklingRealEngineOptions,
} from "./inkling-real-engine.ts";
import { InklingSpecEngine } from "./inkling-spec-engine.ts";
import type { InklingStressCoverage } from "./inkling-real-reference.ts";
import {
	parseInklingNativeCapture,
	parseInklingRealConfig,
	validateInklingSafetensorsHeader,
	type InklingHeaderValidation,
} from "./inkling-real-types.ts";

export interface RealEngineSuiteCase {
	name: string;
	reduce: "subgroup" | "workgroup";
	kvFormat: "f16" | "q8";
	messageGateDownPolicy: "stored_bf16" | "float32";
	pass: boolean;
	exactGreedyTokens: number;
	totalGreedyTokens: number;
	worstLogitMaxAbsErr: number;
	worstLogitRelErr: number;
	worstTapMaxAbsErr: number;
	worstTapRelErr: number;
	medianGpuMs: number;
	bankCount: number;
	includedTensors: number;
	detail: string;
	stressCoverage?: InklingStressCoverage;
	generationVerified?: boolean;
}

/** Quantized dense projections: fused attention projections vs one dispatch each, and vs the BF16 engine. */
export interface DenseProjectionCheck {
	format: "q8" | "q6" | "q4" | "q3a" | "q3s";
	reduce: "subgroup" | "workgroup";
	pass: boolean;
	/** The fused engine really ran one matvec per visit; the reference engine really ran six. */
	fusedActive: boolean;
	unfusedActive: boolean;
	/** Fused vs separate dispatches: must be bitwise identical (same per-row arithmetic). */
	fusedVsSeparateMaxAbs: number;
	tokensCompared: number;
	tokenMismatches: number;
	/** Quantized vs BF16 engine: max |dlogit| / max |logit| over all compared steps, and greedy agreement. */
	vsBf16RelErr: number;
	vsBf16GreedyAgree: number;
	/** BF16 source banks freed after re-quantization by the fused and separate engines (must be > 0). */
	releasedSourceBytes: number;
	detail: string;
}

/** moeFormat "q3": the real engine's Q3 experts against the spec engine's landed Q3 path, and against native experts. */
export interface Q3MoeCheck {
	reduce: "subgroup" | "workgroup";
	pass: boolean;
	tokensCompared: number;
	/** Real vs spec engine, both Q3, teacher-forced on the real engine's greedy tokens: max |dlogit| / max |logit|. */
	vsSpecQ3RelErr: number;
	vsSpecQ3GreedyMismatches: number;
	/** Q3 vs native real engine (gross-error guard; Q3 is lossy and compounds through 48 visits on random weights). */
	vsNativeRelErr: number;
	vsNativeGreedyAgree: number;
	/** Native expert bytes streamed through staging into Q3 without becoming resident (fromUrl default; must be > 0). */
	streamedExpertBytes: number;
	/** Streamed vs in-bank re-quantization (releaseQuantizedSources: false): max |dlogit|, must be exactly 0. */
	streamedVsInBankMaxAbs: number;
	detail: string;
}

export interface FusedVisitOpsCheck {
	pass: boolean;
	supported: boolean;
	baselineDispatches: number;
	fusedDispatches: number;
	dispatchesSaved: number;
	q3BaselineDispatches: number;
	q3FusedDispatches: number;
	q3DispatchesSaved: number;
	q3MaxLogitAbsDiff: number;
	q3TokenMismatches: number;
	passesPerToken: number;
	tokensCompared: number;
	tokenMismatches: number;
	maxLogitAbsDiff: number;
	baselinePipelinedMsPerTok: number;
	fusedPipelinedMsPerTok: number;
	pipelinedSpeedup: number;
	baselineEncodeMs: number;
	fusedEncodeMs: number;
	/** The batched depth-mix tail pipeline exists (subgroups, subgroup size >= 8). */
	batchedTailSupported: boolean;
	/** Fused visit ops with the batched vs the original depth-mix tail: must be bit-identical. */
	batchedTailMaxLogitAbsDiff: number;
	batchedTailTokenMismatches: number;
	/** Width of the register-resident depth-mix tail on this device (576 | 256), or null when unavailable. */
	regTailWidth: 576 | 256 | null;
	/** Fused visit ops with the register-resident vs the batched tail: tolerance-level (different reduction order). */
	regTailMaxLogitAbsDiff: number;
	regTailTokenMismatches: number;
	detail: string;
}

/**
 * moeFormat "q25" / "mixed": per-layer Q3/Q25 plumbing must be exact, Q25 streamed load must match in-bank, and
 * Q25 / the default balanced mix must stay close to native experts.
 */
export interface Q25MoeCheck {
	pass: boolean;
	tokensCompared: number;
	/** mixed with every layer at Q3 vs moeFormat "q3": max |dlogit|, must be exactly 0. */
	mixedAllQ3VsQ3MaxAbs: number;
	/** mixed with no Q3 layers vs moeFormat "q25": max |dlogit|, must be exactly 0. */
	mixedNoQ3VsQ25MaxAbs: number;
	/** Q25 streamed vs in-bank re-quantization: max |dlogit|, must be exactly 0. */
	q25StreamedVsInBankMaxAbs: number;
	/** Native expert bytes streamed into Q25 without becoming resident (must be > 0). */
	q25StreamedExpertBytes: number;
	/** Gross-error guards vs native experts (Q25 is lossy and compounds through 48 visits on random weights). */
	q25VsNativeRelErr: number;
	q25VsNativeGreedyAgree: number;
	mixedVsNativeRelErr: number;
	mixedVsNativeGreedyAgree: number;
	detail: string;
}

export interface RealEngineBenchResult {
	ok: boolean;
	cpuOverheadProbe?: CpuOverheadProbe;
	denseProjectionChecks?: DenseProjectionCheck[];
	q3MoeCheck?: Q3MoeCheck;
	q25MoeCheck?: Q25MoeCheck;
	fusedVisitOpsCheck?: FusedVisitOpsCheck;
	adapter: { vendor: string; architecture: string; subgroups: boolean; timestampQuery: boolean };
	publishedHeaderCheck: {
		checked: boolean;
		source: string;
		ok: boolean;
		matchedLlmTensors: number;
		expectedLlmTensors: number;
		skippedVisionTensors: number;
		llmGiB: number;
		visionGiB: number;
		banksAt4GiB: number;
		detail: string;
	};
	suites: RealEngineSuiteCase[];
	summary: {
		suitesPassed: number;
		suitesTotal: number;
		totalGreedyMatched: number;
		totalGreedyChecked: number;
		worstLogitMaxAbsErr: number;
		worstTapMaxAbsErr: number;
	};
	gpuLifecycle: { devicesCreated: number; devicesDestroyed: number };
	gpuErrors: string[];
	note: string;
}

function el<K extends keyof HTMLElementTagNameMap>(
	tag: K,
	attrs: Record<string, string> = {},
	text?: string,
): HTMLElementTagNameMap[K] {
	const node = document.createElement(tag);
	for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
	if (text !== undefined) node.textContent = text;
	return node;
}

function median(vals: number[]): number {
	if (vals.length === 0) return 0;
	const s = [...vals].sort((a, b) => a - b);
	return s[Math.floor(s.length / 2)]!;
}

async function runPublishedHeaderCheck(): Promise<RealEngineBenchResult["publishedHeaderCheck"]> {
	const res = await fetch("./fixture/fcd43a4-meta");
	if (!res.ok) {
		return {
			checked: false,
			source: "unavailable",
			ok: false,
			matchedLlmTensors: 0,
			expectedLlmTensors: 822,
			skippedVisionTensors: 0,
			llmGiB: 0,
			visionGiB: 0,
			banksAt4GiB: 0,
			detail: `HTTP ${res.status}`,
		};
	}
	const meta = (await res.json()) as {
		source: string;
		configJson: unknown;
		hfQuantConfigJson: unknown;
		headerJsonText: string;
		headerByteLength: number;
		totalFileBytes: number;
	};
	const cfg = parseInklingRealConfig(meta.configJson);
	const modes = parseInklingQuantConfig(meta.hfQuantConfigJson);
	const header = parseSafetensorsHeader(meta.headerJsonText, meta.headerByteLength, meta.totalFileBytes);
	const val: InklingHeaderValidation = validateInklingSafetensorsHeader(header, cfg, modes);
	const plan = planSafetensorsGpuBanks(header, {
		includePrefixes: ["model.llm."],
		maxBufferBytes: 4 * 1024 * 1024 * 1024,
		alignBytes: 256,
	});
	const llmGiB = +(val.totalLlmBytes / 1e9).toFixed(3);
	const visionGiB = +(val.totalVisionBytes / 1e9).toFixed(3);
	return {
		checked: true,
		source: meta.source,
		ok: val.ok && plan.includedCount === 822 && plan.skippedCount === 422,
		matchedLlmTensors: val.matchedLlmTensors,
		expectedLlmTensors: val.expectedLlmTensors,
		skippedVisionTensors: val.skippedVisionTensors,
		llmGiB,
		visionGiB,
		banksAt4GiB: plan.banks.length,
		detail: `${val.matchedLlmTensors}/${val.expectedLlmTensors} LLM (${llmGiB} GB in ${plan.banks.length}x4GiB banks), ${val.skippedVisionTensors} vision skipped (${visionGiB} GB)`,
	};
}

async function runParitySuite(
	device: GPUDevice,
	opts: {
		name: string;
		kvFormat: "f16" | "q8";
		forceWorkgroup: boolean;
		messageGateDownPolicy: "stored_bf16" | "float32";
		captureUrl: string;
		stress?: boolean;
		promptTokens: number[];
		maxBankBytes?: number;
		maxLogitErr: number;
		maxTapErr: number;
		maxLogitRelErr?: number;
		maxTapRelErr?: number;
	},
): Promise<RealEngineSuiteCase> {
	const capRes = await fetch(opts.captureUrl);
	if (!capRes.ok) throw new Error(`Failed to fetch ${opts.captureUrl}: HTTP ${capRes.status}`);
	const captureBytes = new Uint8Array(await capRes.arrayBuffer());

	// Exercise REAL zero-conversion HTTP 206 Range streaming + multi-bank GPUBuffer upload!
	const engine = await InklingRealEngine.fromUrl(
		device,
		{
			safetensorsUrl: opts.stress ? "./fixture/stress/model.safetensors" : "./fixture/model.safetensors",
			configUrl: "./fixture/config.json",
			quantConfigUrl: "./fixture/hf_quant_config.json",
		},
		{
			kvFormat: opts.kvFormat,
			messageGateDownPolicy: opts.messageGateDownPolicy,
			forceWorkgroup: opts.forceWorkgroup,
			...(opts.stress ? {} : { maxGlobalPositions: 32 }),
			// Force multi-bank planning (4 MiB banks) so multi-bank offset binding is exercised!
			maxBankBytes: opts.maxBankBytes ?? 4 * 1024 * 1024,
		},
	);

	try {
		const report: InklingCaptureParityReport = await engine.verifyAgainstCapture(
			captureBytes,
			opts.promptTokens,
			{
				maxLogitErr: opts.maxLogitErr,
				maxTapErr: opts.maxTapErr,
				maxLogitRelErr: opts.maxLogitRelErr,
				maxTapRelErr: opts.maxTapRelErr,
			},
		);

		// Measure 3 timed decode steps (48 logical visits in 1 submit, 4-byte token readback only)
		engine.reset();
		const stepTimes: number[] = [];
		let tok = opts.promptTokens[0]!;
		for (let i = 0; i < 4; i++) {
			const r = await engine.forwardToken(tok, { readLogits: false, captureTaps: false });
			tok = r.nextToken;
			if (i >= 1) stepTimes.push(r.gpuMs ?? r.wallMs);
		}
		await device.queue.onSubmittedWorkDone();

		let stressCoverage: InklingStressCoverage | undefined;
		let generationVerified = true;
		if (opts.stress) {
			const coverage = await fetch("./fixture/stress/coverage.json");
			if (!coverage.ok) throw new Error(`Missing stress coverage (HTTP ${coverage.status})`);
			stressCoverage = await coverage.json() as InklingStressCoverage;
			const expected = parseInklingNativeCapture(captureBytes).greedyTokens;
			engine.reset();
			const generated = await engine.generate(opts.promptTokens, { maxNewTokens: 4, eosTokenId: null });
			engine.reset();
			const stopped = await engine.generate(opts.promptTokens, { maxNewTokens: 4, eosTokenId: expected[0]! });
			engine.reset();
			const profiled = await engine.prefill(opts.promptTokens, { profileStages: true, readLogits: true });
			generationVerified = engine.maxGlobalPositions === 2048 &&
				generated.stopReason === "length" && generated.tokenIds.length === 4 &&
				generated.tokenIds.every((token, i) => token === expected[i]) &&
				stopped.stopReason === "eos" && stopped.tokenIds.length === 1 && stopped.tokenIds[0] === expected[0] &&
				profiled.nextToken === expected[0] && !!profiled.logits &&
				profiled.logits.every((logit) => Number.isFinite(logit) && Math.abs(logit) <= engine.config.finalLogitSoftcapping) &&
				(!engine.hasTimestampQuery || !!profiled.stageGpuMs && Object.keys(profiled.stageGpuMs).length === 9 &&
					Object.values(profiled.stageGpuMs).every((time) => Number.isFinite(time) && time >= 0));
		}

		const medMs = +median(stepTimes).toFixed(3);
		return {
			name: opts.name,
			reduce: engine.reduceMode,
			kvFormat: opts.kvFormat,
			messageGateDownPolicy: opts.messageGateDownPolicy,
			pass: report.ok && generationVerified && medMs >= 0 && engine.bankPlan.banks.length >= 2,
			exactGreedyTokens: report.exactGreedyTokens,
			totalGreedyTokens: report.totalGreedyTokens,
			worstLogitMaxAbsErr: report.worstLogitMaxAbsErr,
			worstLogitRelErr: report.worstLogitRelErr,
			worstTapMaxAbsErr: report.worstTapMaxAbsErr,
			worstTapRelErr: report.worstTapRelErr,
			medianGpuMs: medMs,
			bankCount: engine.bankPlan.banks.length,
			includedTensors: engine.bankPlan.includedCount,
			...(stressCoverage ? { stressCoverage, generationVerified } : {}),
			detail: `${report.exactGreedyTokens}/${report.totalGreedyTokens} greedy · logitΔ=${report.worstLogitMaxAbsErr.toExponential(2)} · tapΔ=${report.worstTapMaxAbsErr.toExponential(2)} · ${engine.bankPlan.banks.length} banks (${engine.bankPlan.includedCount} tensors)`,
		};
	} finally {
		engine.destroy();
	}
}

/** Prefill then greedy-decode `steps` tokens, returning the token stream and every step's logits. */
async function runLogitTrace(engine: InklingRealEngine, promptTokens: number[], steps: number) {
	engine.reset();
	const tokens: number[] = [];
	const logits: Float32Array[] = [];
	let r = await engine.prefill(promptTokens, { readLogits: true, captureTaps: false });
	for (let i = 0; i < steps; i++) {
		tokens.push(r.nextToken);
		logits.push(r.logits!.slice());
		if (i + 1 < steps) r = await engine.forwardToken(r.nextToken, { readLogits: true, captureTaps: false });
	}
	return { tokens, logits };
}

/**
 * Q8/Q6/Q4/Q3A/Q3S dense projections on the compact fixture. The fused attention projections (one matvec per visit with
 * per-row-block input slots) must reproduce one-dispatch-per-projection logits bit for bit across sliding, global
 * and message-pass visits; the quantized engines must also stay close to BF16 (a gross-error guard, since Q8/Q6/Q4/Q3
 * are lossy and the error compounds through 48 visits on random weights).
 */
async function runDenseProjectionChecks(device: GPUDevice, forceWorkgroup: boolean, promptTokens: number[]): Promise<DenseProjectionCheck[]> {
	const urls = {
		safetensorsUrl: "./fixture/model.safetensors",
		configUrl: "./fixture/config.json",
		quantConfigUrl: "./fixture/hf_quant_config.json",
	};
	const base = { kvFormat: "f16" as const, forceWorkgroup, maxGlobalPositions: 32, maxBankBytes: 4 * 1024 * 1024 };
	const steps = 10;
	const bf16 = await InklingRealEngine.fromUrl(device, urls, base);
	let ref: Awaited<ReturnType<typeof runLogitTrace>>;
	try {
		ref = await runLogitTrace(bf16, promptTokens, steps);
	} finally {
		bf16.destroy();
	}
	const out: DenseProjectionCheck[] = [];
	const cases: [DenseProjectionCheck["format"], boolean][] = [
		["q8", forceWorkgroup], ["q6", forceWorkgroup], ["q4", forceWorkgroup], ["q8", true],
		["q3a", forceWorkgroup], ["q3s", forceWorkgroup],
	];
	for (const [format, workgroup] of cases) {
		const opts = { ...base, forceWorkgroup: workgroup, denseFormat: format };
		const fused = await InklingRealEngine.fromUrl(device, urls, opts);
		const separate = await InklingRealEngine.fromUrl(device, urls, { ...opts, fusedAttnProjections: false });
		try {
			// Each engine decodes its own greedy stream. The BF16 comparison only uses steps whose earlier tokens match BF16.
			const a = await runLogitTrace(fused, promptTokens, steps);
			const b = await runLogitTrace(separate, promptTokens, steps);
			let fusedVsSeparateMaxAbs = 0;
			let tokenMismatches = 0;
			let maxDiff = 0;
			let maxRef = 0;
			let agree = 0;
			for (let i = 0; i < steps; i++) {
				if (a.tokens[i] !== b.tokens[i]) tokenMismatches++;
				const la = a.logits[i]!;
				const lb = b.logits[i]!;
				const lr = ref.logits[i]!;
				for (let v = 0; v < la.length; v++) {
					const d = Math.abs(la[v]! - lb[v]!);
					fusedVsSeparateMaxAbs = Number.isNaN(d) ? Number.POSITIVE_INFINITY : Math.max(fusedVsSeparateMaxAbs, d);
				}
				if (i === 0 || a.tokens.slice(0, i).every((t, j) => t === ref.tokens[j])) {
					for (let v = 0; v < la.length; v++) {
						maxDiff = Math.max(maxDiff, Math.abs(la[v]! - lr[v]!));
						maxRef = Math.max(maxRef, Math.abs(lr[v]!));
					}
				}
				if (a.tokens[i] === ref.tokens[i]) agree++;
			}
			const vsBf16RelErr = maxRef > 0 ? maxDiff / maxRef : Number.POSITIVE_INFINITY;
			const releasedSourceBytes = Math.min(fused.releasedSourceBytes, separate.releasedSourceBytes);
			const fusedActive = fused.fusedAttnProjections;
			const unfusedActive = !separate.fusedAttnProjections;
			// Gross-error guards on random fixture weights; Q3 dense error is about twice Q4's (#1535).
			const relLimit = format === "q8" ? 0.1 : format === "q6" ? 0.25 : format === "q4" ? 0.5 : 0.8;
			const pass = fusedActive && unfusedActive && fusedVsSeparateMaxAbs === 0 && tokenMismatches === 0 && releasedSourceBytes > 0 &&
				Number.isFinite(vsBf16RelErr) && vsBf16RelErr <= relLimit;
			out.push({
				format, reduce: fused.reduceMode, pass, fusedActive, unfusedActive, fusedVsSeparateMaxAbs, tokensCompared: steps, tokenMismatches,
				vsBf16RelErr, vsBf16GreedyAgree: agree, releasedSourceBytes,
				detail: `${format.toUpperCase()} (${fused.reduceMode}) fused vs 6 dispatches: max|dlogit|=${fusedVsSeparateMaxAbs.toExponential(2)}, tokens ${steps - tokenMismatches}/${steps} · vs BF16: rel ${vsBf16RelErr.toExponential(2)} (limit ${relLimit}), greedy ${agree}/${steps} · freed ${(releasedSourceBytes / 1048576).toFixed(1)} MiB BF16 sources`,
			});
		} finally {
			fused.destroy();
			separate.destroy();
		}
	}
	return out;
}

/**
 * moeFormat "q3" on the compact fixture: the real engine streams each native expert tensor through a staging buffer
 * into Q3_G64 (never resident) and runs its default Q3 streaming kernels at K=1. In-bank re-quantization must match it
 * bit for bit. Its logits must match the spec engine's landed Q3 K-step
 * path (same re-quantizer, independent kernels and engine) on identical prefixes, and stay close to native experts.
 */
async function runQ3MoeCheck(device: GPUDevice, forceWorkgroup: boolean, promptTokens: number[]): Promise<Q3MoeCheck> {
	const urls = {
		safetensorsUrl: "./fixture/model.safetensors",
		configUrl: "./fixture/config.json",
		quantConfigUrl: "./fixture/hf_quant_config.json",
	};
	const base = {
		kvFormat: "f16" as const,
		forceWorkgroup,
		maxGlobalPositions: 32,
		maxBankBytes: 4 * 1024 * 1024,
		messageGateDownPolicy: "stored_bf16" as const,
	};
	const steps = 10;
	const native = await InklingRealEngine.fromUrl(device, urls, base);
	let ref: Awaited<ReturnType<typeof runLogitTrace>>;
	try {
		ref = await runLogitTrace(native, promptTokens, steps);
	} finally {
		native.destroy();
	}
	const q3 = await InklingRealEngine.fromUrl(device, urls, { ...base, moeFormat: "q3" });
	let a: Awaited<ReturnType<typeof runLogitTrace>>;
	let streamedExpertBytes = 0;
	const reduce = q3.reduceMode;
	const kernel = q3.q3Kernel;
	try {
		a = await runLogitTrace(q3, promptTokens, steps);
		streamedExpertBytes = q3.q3StreamedExpertBytes;
	} finally {
		q3.destroy();
	}
	// Same re-quantizer reading native experts from the banks instead of streamed staging buffers: bitwise identical.
	const inBank = await InklingRealEngine.fromUrl(device, urls, { ...base, moeFormat: "q3", releaseQuantizedSources: false });
	let streamedVsInBankMaxAbs = 0;
	let inBankTokensMatch = true;
	try {
		const b = await runLogitTrace(inBank, promptTokens, steps);
		inBankTokensMatch = b.tokens.every((t, i) => t === a.tokens[i]);
		for (let i = 0; i < steps; i++) {
			const la = a.logits[i]!;
			const lb = b.logits[i]!;
			for (let v = 0; v < la.length; v++) {
				const d = Math.abs(la[v]! - lb[v]!);
				streamedVsInBankMaxAbs = Number.isNaN(d) ? Number.POSITIVE_INFINITY : Math.max(streamedVsInBankMaxAbs, d);
			}
		}
	} finally {
		inBank.destroy();
	}
	const spec = await InklingSpecEngine.fromUrl(device, urls, {
		kvFormat: "f16",
		moeFormat: "q3",
		moeKernel: "kstep",
		forceWorkgroupFallback: forceWorkgroup,
		maxGlobalPositions: 32,
		maxBankBytes: 4 * 1024 * 1024,
		messageGateDownPolicy: "stored_bf16",
		useOpfsCache: false,
	});
	const specLogits: Float32Array[] = [];
	try {
		const V = spec.config.unpaddedVocabSize;
		// Teacher-force the real engine's tokens so both engines see identical prefixes at every step.
		const feed = [...promptTokens, ...a.tokens.slice(0, steps - 1)];
		for (let i = 0; i < feed.length; i++) {
			const r = await spec.forwardVerifyBatch([feed[i]!], { mode: "prefill", readLogits: true });
			if (i >= promptTokens.length - 1) specLogits.push(r.logits!.slice(0, V));
		}
	} finally {
		spec.destroy();
	}
	let specDiff = 0;
	let specRef = 0;
	let specMismatches = 0;
	let nativeDiff = 0;
	let nativeRef = 0;
	let agree = 0;
	const argmax = (l: Float32Array) => {
		let best = 0;
		for (let v = 1; v < l.length; v++) if (l[v]! > l[best]!) best = v;
		return best;
	};
	for (let i = 0; i < steps; i++) {
		const la = a.logits[i]!;
		const ls = specLogits[i]!;
		for (let v = 0; v < la.length; v++) {
			const d = Math.abs(la[v]! - ls[v]!);
			specDiff = Number.isNaN(d) ? Number.POSITIVE_INFINITY : Math.max(specDiff, d);
			specRef = Math.max(specRef, Math.abs(ls[v]!));
		}
		if (argmax(ls) !== a.tokens[i]) specMismatches++;
		if (i === 0 || a.tokens.slice(0, i).every((t, j) => t === ref.tokens[j])) {
			const lr = ref.logits[i]!;
			for (let v = 0; v < la.length; v++) {
				nativeDiff = Math.max(nativeDiff, Math.abs(la[v]! - lr[v]!));
				nativeRef = Math.max(nativeRef, Math.abs(lr[v]!));
			}
		}
		if (a.tokens[i] === ref.tokens[i]) agree++;
	}
	const vsSpecQ3RelErr = specRef > 0 ? specDiff / specRef : Number.POSITIVE_INFINITY;
	const vsNativeRelErr = nativeRef > 0 ? nativeDiff / nativeRef : Number.POSITIVE_INFINITY;
	const specLimit = 5e-3;
	const nativeLimit = 0.5;
	const pass = specLogits.length === steps && Number.isFinite(vsSpecQ3RelErr) && vsSpecQ3RelErr <= specLimit &&
		specMismatches === 0 && Number.isFinite(vsNativeRelErr) && vsNativeRelErr <= nativeLimit && streamedExpertBytes > 0 &&
		streamedVsInBankMaxAbs === 0 && inBankTokensMatch;
	return {
		reduce, pass, tokensCompared: steps, vsSpecQ3RelErr, vsSpecQ3GreedyMismatches: specMismatches,
		vsNativeRelErr, vsNativeGreedyAgree: agree, streamedExpertBytes, streamedVsInBankMaxAbs,
		detail: `Q3 experts (${kernel} kernels, ${reduce}) vs spec engine Q3 K-step: rel ${vsSpecQ3RelErr.toExponential(2)} (limit ${specLimit}), greedy ${steps - specMismatches}/${steps} · vs native: rel ${vsNativeRelErr.toExponential(2)} (limit ${nativeLimit}), greedy ${agree}/${steps} · streamed ${(streamedExpertBytes / 1048576).toFixed(1)} MiB native experts (never resident), streamed vs in-bank max|dlogit| ${streamedVsInBankMaxAbs.toExponential(2)}`,
	};
}

type LogitTrace = Awaited<ReturnType<typeof runLogitTrace>>;

/** Max |dlogit| over every step and vocab entry (NaN counts as infinite); tokens must also match exactly. */
function traceMaxAbs(a: LogitTrace, b: LogitTrace): number {
	if (a.tokens.length !== b.tokens.length || a.tokens.some((t, i) => t !== b.tokens[i])) return Number.POSITIVE_INFINITY;
	let m = 0;
	for (let i = 0; i < a.logits.length; i++) {
		const la = a.logits[i]!;
		const lb = b.logits[i]!;
		for (let v = 0; v < la.length; v++) {
			const d = Math.abs(la[v]! - lb[v]!);
			m = Number.isNaN(d) ? Number.POSITIVE_INFINITY : Math.max(m, d);
		}
	}
	return m;
}

/** Gross-error guard vs a native trace: rel max |dlogit| over the steps whose prefix still matches, and greedy agreement. */
function traceVsNative(a: LogitTrace, ref: LogitTrace): { rel: number; agree: number } {
	let diff = 0;
	let refMax = 0;
	let agree = 0;
	for (let i = 0; i < a.tokens.length; i++) {
		if (i === 0 || a.tokens.slice(0, i).every((t, j) => t === ref.tokens[j])) {
			const la = a.logits[i]!;
			const lr = ref.logits[i]!;
			for (let v = 0; v < la.length; v++) {
				const d = Math.abs(la[v]! - lr[v]!);
				diff = Number.isNaN(d) ? Number.POSITIVE_INFINITY : Math.max(diff, d);
				refMax = Math.max(refMax, Math.abs(lr[v]!));
			}
		}
		if (a.tokens[i] === ref.tokens[i]) agree++;
	}
	return { rel: refMax > 0 ? diff / refMax : Number.POSITIVE_INFINITY, agree };
}

/**
 * moeFormat "q25" and "mixed" on the compact fixture. The spec engine has no Q25 path, so this checks the per-layer
 * plumbing exactly (mixed at its two extremes must reproduce "q3" and "q25" bit for bit, streamed must equal in-bank)
 * and guards Q25 against gross error vs native. Kernel accuracy on real weights is measured on the full checkpoint.
 */
async function runQ25MoeCheck(device: GPUDevice, forceWorkgroup: boolean, promptTokens: number[]): Promise<Q25MoeCheck> {
	const urls = {
		safetensorsUrl: "./fixture/model.safetensors",
		configUrl: "./fixture/config.json",
		quantConfigUrl: "./fixture/hf_quant_config.json",
	};
	const base = {
		kvFormat: "f16" as const,
		forceWorkgroup,
		maxGlobalPositions: 32,
		maxBankBytes: 4 * 1024 * 1024,
		messageGateDownPolicy: "stored_bf16" as const,
	};
	const steps = 10;
	const trace = async (opts: Partial<InklingRealEngineOptions>, onEngine?: (e: InklingRealEngine) => void) => {
		const e = await InklingRealEngine.fromUrl(device, urls, { ...base, ...opts });
		try {
			const t = await runLogitTrace(e, promptTokens, steps);
			onEngine?.(e);
			return t;
		} finally {
			e.destroy();
		}
	};
	const native = await trace({});
	const q3 = await trace({ moeFormat: "q3" });
	let numLayers = 0;
	let q25StreamedExpertBytes = 0;
	const q25 = await trace({ moeFormat: "q25" }, (e) => {
		numLayers = e.config.numHiddenLayers;
		q25StreamedExpertBytes = e.q3StreamedExpertBytes;
	});
	const q25InBank = await trace({ moeFormat: "q25", releaseQuantizedSources: false });
	const mixedAllQ3 = await trace({ moeFormat: "mixed", mixedQ3Layers: Array.from({ length: numLayers }, (_, i) => i) });
	const mixedNoQ3 = await trace({ moeFormat: "mixed", mixedQ3Layers: [] });
	const mixed = await trace({ moeFormat: "mixed" });

	const mixedAllQ3VsQ3MaxAbs = traceMaxAbs(mixedAllQ3, q3);
	const mixedNoQ3VsQ25MaxAbs = traceMaxAbs(mixedNoQ3, q25);
	const q25StreamedVsInBankMaxAbs = traceMaxAbs(q25, q25InBank);
	const q25Nat = traceVsNative(q25, native);
	const mixedNat = traceVsNative(mixed, native);
	const nativeLimit = 0.5;
	const pass = numLayers > 0 && mixedAllQ3VsQ3MaxAbs === 0 && mixedNoQ3VsQ25MaxAbs === 0 && q25StreamedVsInBankMaxAbs === 0 &&
		q25StreamedExpertBytes > 0 && q25Nat.rel <= nativeLimit && mixedNat.rel <= nativeLimit;
	return {
		pass, tokensCompared: steps, mixedAllQ3VsQ3MaxAbs, mixedNoQ3VsQ25MaxAbs, q25StreamedVsInBankMaxAbs, q25StreamedExpertBytes,
		q25VsNativeRelErr: q25Nat.rel, q25VsNativeGreedyAgree: q25Nat.agree,
		mixedVsNativeRelErr: mixedNat.rel, mixedVsNativeGreedyAgree: mixedNat.agree,
		detail: `Q25/mixed experts: mixed(all Q3) vs q3 max|dlogit| ${mixedAllQ3VsQ3MaxAbs.toExponential(2)}, mixed(no Q3) vs q25 ${mixedNoQ3VsQ25MaxAbs.toExponential(2)}, q25 streamed vs in-bank ${q25StreamedVsInBankMaxAbs.toExponential(2)} (all must be 0) · vs native: q25 rel ${q25Nat.rel.toExponential(2)} greedy ${q25Nat.agree}/${steps}, balanced mix rel ${mixedNat.rel.toExponential(2)} greedy ${mixedNat.agree}/${steps} (limit ${nativeLimit}) · streamed ${(q25StreamedExpertBytes / 1048576).toFixed(1)} MiB`,
	};
}

/**
 * CPU-overhead probe: decode wall vs GPU time per token on the compact 48-visit fixture (same dispatch count as the
 * full model), alternating bind-group caching off/on in blocks on ONE engine so both modes share weights and state.
 */
export interface CpuOverheadProbe {
	tokensPerMode: number;
	uncached: { wallMsMedian: number; gpuMsMedian: number | null };
	cached: { wallMsMedian: number; gpuMsMedian: number | null };
	cacheSizeAfterFirstToken: number;
	cacheSizeAtEnd: number;
	tokensMatch: boolean;
	/** Cached bind groups, no per-token GPU timing (what a production decode loop would do). */
	cachedUntimed: { wallMsMedian: number; encodeMsMedian: number };
	/** generate() with cached bind groups and no per-token timing: serial vs two steps in flight (GPU token feedback). */
	generate: { tokens: number; serialMsPerToken: number; pipelinedMsPerToken: number; tokensMatch: boolean };
	passesPerToken: number;
}

async function runFusedVisitOpsCheck(device: GPUDevice, forceWorkgroup: boolean, promptTokens: number[]): Promise<FusedVisitOpsCheck> {
	const urls = {
		safetensorsUrl: "./fixture/model.safetensors",
		configUrl: "./fixture/config.json",
		quantConfigUrl: "./fixture/hf_quant_config.json",
	};
	const engine = await InklingRealEngine.fromUrl(device, urls, {
		kvFormat: "f16",
		denseFormat: "q4",
		forceWorkgroup,
		maxGlobalPositions: 256,
		maxBankBytes: 4 * 1024 * 1024,
		fusedVisitOps: true,
	});
	let q3Engine: InklingRealEngine | null = null;
	try {
		const steps = 10;
		engine.useFusedVisitOps = false;
		const base = await runLogitTrace(engine, promptTokens, steps);
		const baselineDispatches = engine.lastTokenDispatches;
		const baselineEncodeMs = engine.lastEncodeMs;

		engine.useFusedVisitOps = true;
		const fused = await runLogitTrace(engine, promptTokens, steps);
		const fusedDispatches = engine.lastTokenDispatches;
		const fusedEncodeMs = engine.lastEncodeMs;
		const passesPerToken = engine.lastTokenPasses;

		// Batched-reduction depth-mix tail vs the original tail, both with fused visit ops: bit-identical logits.
		const batchedTailSupported = engine.batchedDepthMixTailSupported;
		let batchedTailMaxLogitAbsDiff = 0;
		let batchedTailTokenMismatches = 0;
		if (batchedTailSupported) {
			const defaultBatched = engine.batchedDepthMixTail;
			engine.batchedDepthMixTail = false;
			const orig = await runLogitTrace(engine, promptTokens, steps);
			engine.batchedDepthMixTail = true;
			const batched = await runLogitTrace(engine, promptTokens, steps);
			engine.batchedDepthMixTail = defaultBatched;
			for (let i = 0; i < steps; i++) {
				if (orig.tokens[i] !== batched.tokens[i]) batchedTailTokenMismatches++;
				const lo = orig.logits[i]!;
				const lb = batched.logits[i]!;
				for (let v = 0; v < lo.length; v++) {
					const d = Math.abs(lo[v]! - lb[v]!);
					batchedTailMaxLogitAbsDiff = Number.isNaN(d) ? Number.POSITIVE_INFINITY : Math.max(batchedTailMaxLogitAbsDiff, d);
				}
			}
		}

		// Register-resident depth-mix tail vs the batched tail: same tokens, logits within FP32 reduction-order tolerance.
		const regTailWidth = engine.regDepthMixTailWidth;
		let regTailMaxLogitAbsDiff = 0;
		let regTailTokenMismatches = 0;
		if (regTailWidth !== null) {
			const defaultReg = engine.regDepthMixTail;
			engine.regDepthMixTail = false;
			const ref = await runLogitTrace(engine, promptTokens, steps);
			engine.regDepthMixTail = true;
			const reg = await runLogitTrace(engine, promptTokens, steps);
			engine.regDepthMixTail = defaultReg;
			for (let i = 0; i < steps; i++) {
				if (ref.tokens[i] !== reg.tokens[i]) regTailTokenMismatches++;
				const lr = ref.logits[i]!;
				const lg = reg.logits[i]!;
				for (let v = 0; v < lr.length; v++) {
					const d = Math.abs(lr[v]! - lg[v]!);
					regTailMaxLogitAbsDiff = Number.isNaN(d) ? Number.POSITIVE_INFINITY : Math.max(regTailMaxLogitAbsDiff, d);
				}
			}
		}
		let tokenMismatches = 0;
		let maxLogitAbsDiff = 0;
		for (let i = 0; i < steps; i++) {
			if (base.tokens[i] !== fused.tokens[i]) tokenMismatches++;
			const lb = base.logits[i]!;
			const lf = fused.logits[i]!;
			for (let v = 0; v < lb.length; v++) {
				const d = Math.abs(lb[v]! - lf[v]!);
				maxLogitAbsDiff = Number.isNaN(d) ? Number.POSITIVE_INFINITY : Math.max(maxLogitAbsDiff, d);
			}
		}

		// Paired alternating pipelined generate timing (zero per-token timestamp overhead, matching production decode).
		engine.timeTokens = false;
		const genTokens = 24;
		const baseWall: number[] = [];
		const fusedWall: number[] = [];
		for (let round = 0; round < 4; round++) {
			const order = round % 2 === 0 ? [false, true] : [true, false];
			const out: Record<string, number[]> = {};
			for (const useFused of order) {
				engine.useFusedVisitOps = useFused;
				engine.reset();
				const g = await engine.generate(promptTokens, { maxNewTokens: genTokens, eosTokenId: null, pipelined: true });
				const msPerTok = g.decodeWallMs / (g.tokenIds.length - 1);
				(useFused ? fusedWall : baseWall).push(msPerTok);
				out[useFused ? "fused" : "base"] = g.tokenIds;
			}
			if (out.base!.some((t, i) => t !== out.fused![i])) tokenMismatches++;
		}
		engine.timeTokens = true;

		// Verify composition with moeFormat "q3" (streamed Q3_G64 experts + Lever 2 fused visit ops).
		q3Engine = await InklingRealEngine.fromUrl(device, urls, {
			kvFormat: "f16",
			denseFormat: "q4",
			moeFormat: "q3",
			forceWorkgroup,
			maxGlobalPositions: 256,
			maxBankBytes: 4 * 1024 * 1024,
			fusedVisitOps: true,
		});
		q3Engine.useFusedVisitOps = false;
		const q3Base = await runLogitTrace(q3Engine, promptTokens, steps);
		const q3BaselineDispatches = q3Engine.lastTokenDispatches;
		q3Engine.useFusedVisitOps = true;
		const q3Fused = await runLogitTrace(q3Engine, promptTokens, steps);
		const q3FusedDispatches = q3Engine.lastTokenDispatches;
		let q3TokenMismatches = 0;
		let q3MaxLogitAbsDiff = 0;
		for (let i = 0; i < steps; i++) {
			if (q3Base.tokens[i] !== q3Fused.tokens[i]) q3TokenMismatches++;
			const lb = q3Base.logits[i]!;
			const lf = q3Fused.logits[i]!;
			for (let v = 0; v < lb.length; v++) {
				const d = Math.abs(lb[v]! - lf[v]!);
				q3MaxLogitAbsDiff = Number.isNaN(d) ? Number.POSITIVE_INFINITY : Math.max(q3MaxLogitAbsDiff, d);
			}
		}

		const baselinePipelinedMsPerTok = median(baseWall);
		const fusedPipelinedMsPerTok = median(fusedWall);
		const pipelinedSpeedup = baselinePipelinedMsPerTok / Math.max(1e-6, fusedPipelinedMsPerTok);
		const dispatchesSaved = baselineDispatches - fusedDispatches;
		const q3DispatchesSaved = q3BaselineDispatches - q3FusedDispatches;
		const pass =
			engine.fusedVisitOpsSupported &&
			tokenMismatches === 0 &&
			q3TokenMismatches === 0 &&
			Number.isFinite(maxLogitAbsDiff) &&
			maxLogitAbsDiff <= 2e-4 &&
			Number.isFinite(q3MaxLogitAbsDiff) &&
			q3MaxLogitAbsDiff <= 2e-4 &&
			dispatchesSaved >= 300 &&
			q3DispatchesSaved >= 350 &&
			passesPerToken === 1 &&
			(!batchedTailSupported || (batchedTailMaxLogitAbsDiff === 0 && batchedTailTokenMismatches === 0)) &&
			(regTailWidth === null || (Number.isFinite(regTailMaxLogitAbsDiff) && regTailMaxLogitAbsDiff <= 2e-4 && regTailTokenMismatches === 0));
		return {
			pass,
			supported: engine.fusedVisitOpsSupported,
			baselineDispatches,
			fusedDispatches,
			dispatchesSaved,
			q3BaselineDispatches,
			q3FusedDispatches,
			q3DispatchesSaved,
			q3MaxLogitAbsDiff,
			q3TokenMismatches,
			passesPerToken,
			tokensCompared: steps,
			tokenMismatches,
			maxLogitAbsDiff,
			baselinePipelinedMsPerTok,
			fusedPipelinedMsPerTok,
			pipelinedSpeedup,
			baselineEncodeMs,
			fusedEncodeMs,
			batchedTailSupported,
			batchedTailMaxLogitAbsDiff,
			batchedTailTokenMismatches,
			regTailWidth,
			regTailMaxLogitAbsDiff,
			regTailTokenMismatches,
			detail: `Lever 2 fused vs baseline (Q4): native ${baselineDispatches}→${fusedDispatches} (−${dispatchesSaved}, Δ=${maxLogitAbsDiff.toExponential(2)}), Q3 ${q3BaselineDispatches}→${q3FusedDispatches} (−${q3DispatchesSaved}, Δ=${q3MaxLogitAbsDiff.toExponential(2)}), mismatches=${tokenMismatches + q3TokenMismatches}, pipelined ${baselinePipelinedMsPerTok.toFixed(2)}→${fusedPipelinedMsPerTok.toFixed(2)} ms/tok (${pipelinedSpeedup.toFixed(2)}×), batched depth-mix tail ${batchedTailSupported ? `vs original Δ=${batchedTailMaxLogitAbsDiff.toExponential(2)}, mismatches=${batchedTailTokenMismatches}` : "unavailable"}, register tail ${regTailWidth !== null ? `(${regTailWidth} threads) vs batched Δ=${regTailMaxLogitAbsDiff.toExponential(2)}, mismatches=${regTailTokenMismatches}` : "unavailable"}`,
		};
	} finally {
		q3Engine?.destroy();
		engine.destroy();
	}
}

async function runCpuOverheadProbe(device: GPUDevice): Promise<CpuOverheadProbe> {
	const engine = await InklingRealEngine.fromUrl(
		device,
		{
			safetensorsUrl: "./fixture/model.safetensors",
			configUrl: "./fixture/config.json",
			quantConfigUrl: "./fixture/hf_quant_config.json",
		},
		{ kvFormat: "f16", messageGateDownPolicy: "stored_bf16", maxGlobalPositions: 256 },
	);
	try {
		const wall: Record<"cached" | "uncached", number[]> = { cached: [], uncached: [] };
		const gpu: Record<"cached" | "uncached", number[]> = { cached: [], uncached: [] };
		// Same token stream in both modes: run each block from a reset state with the same start token.
		const streams: Record<"cached" | "uncached", number[]> = { cached: [], uncached: [] };
		let cacheSizeAfterFirstToken = 0;
		const block = 8;
		for (let round = 0; round < 4; round++) {
			for (const mode of (round % 2 === 0 ? ["uncached", "cached"] : ["cached", "uncached"]) as ("cached" | "uncached")[]) {
				engine.cacheBindGroups = mode === "cached";
				engine.reset();
				let tok = 3;
				const seen: number[] = [];
				for (let i = 0; i < block + 2; i++) {
					const r = await engine.forwardToken(tok, { readLogits: false, captureTaps: false });
					if (mode === "cached" && cacheSizeAfterFirstToken === 0) cacheSizeAfterFirstToken = engine.bindGroupCacheSize;
					tok = r.nextToken;
					seen.push(tok);
					if (i >= 2) {
						wall[mode].push(r.wallMs);
						if (r.gpuMs !== null) gpu[mode].push(r.gpuMs);
					}
				}
				if (round === 0) streams[mode] = seen;
			}
		}
		// Production-style loop: cached bind groups and no per-token timestamp queries.
		const untimed: number[] = [];
		const encodes: number[] = [];
		engine.cacheBindGroups = true;
		engine.timeTokens = false;
		for (let round = 0; round < 4; round++) {
			engine.reset();
			let tok = 3;
			for (let i = 0; i < block + 2; i++) {
				const r = await engine.forwardToken(tok, { readLogits: false, captureTaps: false });
				tok = r.nextToken;
				if (i >= 2) {
					untimed.push(r.wallMs);
					encodes.push(engine.lastEncodeMs);
				}
			}
		}
		// generate(): serial vs pipelined, interleaved, from the same reset state and prompt.
		const genSerial: number[] = [];
		const genPiped: number[] = [];
		let genMatch = true;
		const genTokens = 24;
		for (let round = 0; round < 4; round++) {
			const out: Record<"serial" | "piped", number[]> = { serial: [], piped: [] };
			for (const pipelined of round % 2 === 0 ? [false, true] : [true, false]) {
				engine.reset();
				const g = await engine.generate([3, 17, 42, 108], { maxNewTokens: genTokens, eosTokenId: null, pipelined });
				(pipelined ? genPiped : genSerial).push(g.decodeWallMs / (g.tokenIds.length - 1));
				out[pipelined ? "piped" : "serial"] = g.tokenIds;
			}
			if (out.piped.length !== genTokens || out.piped.some((t, i) => t !== out.serial[i])) genMatch = false;
		}
		engine.timeTokens = true;
		const med = (xs: number[]) => (xs.length ? median(xs) : null);
		return {
			tokensPerMode: wall.cached.length,
			uncached: { wallMsMedian: median(wall.uncached), gpuMsMedian: med(gpu.uncached) },
			cached: { wallMsMedian: median(wall.cached), gpuMsMedian: med(gpu.cached) },
			cacheSizeAfterFirstToken,
			cacheSizeAtEnd: engine.bindGroupCacheSize,
			tokensMatch: streams.cached.length > 0 && streams.cached.every((t, i) => t === streams.uncached[i]),
			cachedUntimed: { wallMsMedian: median(untimed), encodeMsMedian: median(encodes) },
			generate: { tokens: genTokens, serialMsPerToken: median(genSerial), pipelinedMsPerToken: median(genPiped), tokensMatch: genMatch },
			passesPerToken: engine.lastTokenPasses,
		};
	} finally {
		engine.destroy();
	}
}

async function main() {
	const root = document.getElementById("app")!;
	const params = new URLSearchParams(location.search);
	const AUTO = params.get("auto") === "1";

	root.replaceChildren();
	root.append(el("h1", {}, "2.2e — Real Published Inkling 2 Mini Zero-Conversion 48-Visit WebGPU Engine"));
	const status = el("div", { class: "sub" }, "Initializing Chrome WebGPU and validating published fcd43a4 checkpoint...");
	root.append(status);

	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let device: GPUDevice | null = null;
	const gpuErrors: string[] = [];

	const releaseDevice = () => {
		if (device) {
			const d = device;
			device = null;
			d.destroy();
			devicesDestroyed++;
		}
	};
	window.addEventListener("pagehide", releaseDevice);

	try {
		if (!navigator.gpu) throw new Error("WebGPU unavailable");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter");
		const hasSubgroups = adapter.features.has("subgroups");
		const hasTimestamp = adapter.features.has("timestamp-query");
		const requiredFeatures: GPUFeatureName[] = [];
		if (hasSubgroups) requiredFeatures.push("subgroups");
		if (hasTimestamp) requiredFeatures.push("timestamp-query");
		device = await adapter.requestDevice({
			requiredFeatures,
			requiredLimits: {
				maxBufferSize: adapter.limits.maxBufferSize,
				maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
			},
		});
		devicesCreated++;
		device.addEventListener("uncapturederror", (ev: GPUUncapturedErrorEvent) => {
			gpuErrors.push(ev.error?.message || String(ev.error));
		});

		status.textContent = "Step 1/4: Validating real published thinkingmachines/Inkling-2-Mini @ fcd43a4 822-tensor header...";
		const publishedHeaderCheck = await runPublishedHeaderCheck();

		const promptTokens = [3, 17, 42, 108];
		const suites: RealEngineSuiteCase[] = [];

		if (hasSubgroups) {
			status.textContent = "Step 2/4: Running 48-visit HTTP 206 WebGPU E2E parity (subgroup + f16 KV + stored_bf16)...";
			suites.push(
				await runParitySuite(device, {
					name: "48-Visit E2E (subgroup · f16 KV · stored_bf16)",
					kvFormat: "f16",
					forceWorkgroup: false,
					messageGateDownPolicy: "stored_bf16",
					captureUrl: "./fixture/capture-f16-bf16.safetensors",
					promptTokens,
					maxLogitErr: 1e-3,
					maxTapErr: 2e-3,
					maxLogitRelErr: 1e-3,
					maxTapRelErr: 1e-3,
				}),
			);

			status.textContent = "Step 3/4: Running 48-visit HTTP 206 WebGPU E2E parity (subgroup + Q8 KV + stored_bf16)...";
			suites.push(
				await runParitySuite(device, {
					name: "48-Visit E2E (subgroup · Q8 KV · stored_bf16)",
					kvFormat: "q8",
					forceWorkgroup: false,
					messageGateDownPolicy: "stored_bf16",
					captureUrl: "./fixture/capture-q8-bf16.safetensors",
					promptTokens,
					maxLogitErr: 5e-3,
					maxTapErr: 2.5e-2,
					maxLogitRelErr: 1e-2,
					maxTapRelErr: 1e-2,
				}),
			);
		}

		status.textContent = "Step 4/4: Running 48-visit HTTP 206 WebGPU E2E parity (workgroup fallback · f16 KV · float32)...";
		suites.push(
			await runParitySuite(device, {
				name: "48-Visit E2E (workgroup · f16 KV · float32)",
				kvFormat: "f16",
				forceWorkgroup: true,
				messageGateDownPolicy: "float32",
				captureUrl: "./fixture/capture-f16-f32.safetensors",
				promptTokens,
				maxLogitErr: 1e-3,
				maxTapErr: 2e-3,
				maxLogitRelErr: 1e-3,
				maxTapRelErr: 1e-3,
			}),
		);

		status.textContent = "Checking high-magnitude clip, SiTU, softcap and generation parity...";
		suites.push(await runParitySuite(device, {
			name: "High-magnitude clip, SiTU and generation",
			kvFormat: "f16",
			forceWorkgroup: !hasSubgroups,
			messageGateDownPolicy: "stored_bf16",
			captureUrl: "./fixture/stress/capture.safetensors",
			stress: true,
			promptTokens,
			maxLogitErr: 5e-2,
			maxTapErr: 8e-2,
			maxLogitRelErr: 2.5e-3,
			maxTapRelErr: 1.5e-3,
		}));

		status.textContent = "Checking Q8/Q6/Q4/Q3 fused attention projections against separate dispatches and BF16...";
		const denseProjectionChecks = await runDenseProjectionChecks(device, !hasSubgroups, promptTokens);
		console.log(`INKLING_DENSE_CHECKS ${JSON.stringify(denseProjectionChecks)}`);

		status.textContent = "Checking Q3 experts against the spec engine's Q3 path and native experts...";
		const q3MoeCheck = await runQ3MoeCheck(device, !hasSubgroups, promptTokens);
		console.log(`INKLING_Q3_MOE_CHECK ${JSON.stringify(q3MoeCheck)}`);

		status.textContent = "Checking Lever 2 fused visit ops vs baseline (native + Q3 parity, dispatch drop & paired timing)...";
		const fusedVisitOpsCheck = await runFusedVisitOpsCheck(device, !hasSubgroups, promptTokens);
		console.log(`INKLING_FUSED_VISIT_CHECK ${JSON.stringify(fusedVisitOpsCheck)}`);

		status.textContent = "Checking Q25 and mixed Q3/Q25 experts (per-layer plumbing, streamed load, vs native)...";
		const q25MoeCheck = await runQ25MoeCheck(device, !hasSubgroups, promptTokens);
		console.log(`INKLING_Q25_MOE_CHECK ${JSON.stringify(q25MoeCheck)}`);

		status.textContent = "Measuring decode CPU overhead (bind-group cache off vs on)...";
		const cpuOverheadProbe = await runCpuOverheadProbe(device!);
		console.log(`INKLING_CPU_PROBE ${JSON.stringify(cpuOverheadProbe)}`);
		const info = adapter.info;
		releaseDevice();

		const suitesPassed = suites.filter((s) => s.pass).length;
		const totalGreedyMatched = suites.reduce((a, s) => a + s.exactGreedyTokens, 0);
		const totalGreedyChecked = suites.reduce((a, s) => a + s.totalGreedyTokens, 0);
		const worstLogitMaxAbsErr = suites.reduce((m, s) => Math.max(m, s.worstLogitMaxAbsErr), 0);
		const worstTapMaxAbsErr = suites.reduce((m, s) => Math.max(m, s.worstTapMaxAbsErr), 0);
		const ok =
			gpuErrors.length === 0 &&
			publishedHeaderCheck.ok &&
			suitesPassed === suites.length &&
			denseProjectionChecks.length === 6 && denseProjectionChecks.every((c) => c.pass) &&
			q3MoeCheck.pass &&
			q25MoeCheck.pass &&
			fusedVisitOpsCheck.pass &&
			cpuOverheadProbe.tokensMatch && cpuOverheadProbe.generate.tokensMatch &&
			// Unprofiled decode records the whole 48-visit token into one compute pass.
			cpuOverheadProbe.passesPerToken === 1 &&
			devicesCreated === devicesDestroyed;

		const result: RealEngineBenchResult = {
			ok,
			adapter: { vendor: info.vendor, architecture: info.architecture, subgroups: hasSubgroups, timestampQuery: hasTimestamp },
			publishedHeaderCheck,
			suites,
			summary: {
				suitesPassed,
				suitesTotal: suites.length,
				totalGreedyMatched,
				totalGreedyChecked,
				worstLogitMaxAbsErr,
				worstTapMaxAbsErr,
			},
			gpuLifecycle: { devicesCreated, devicesDestroyed },
			cpuOverheadProbe,
			denseProjectionChecks,
			q3MoeCheck,
			q25MoeCheck,
			fusedVisitOpsCheck,
			gpuErrors: [...gpuErrors],
			note: "Verifies exact 822-tensor fcd43a4 schema binding (18.889 GB LLM, 422 vision skipped) and full 48-visit multi-step WebGPU vs CPU parity (f16/Q8 KV, subgroup/workgroup, stored_bf16/float32 MessageGate, 4 capture taps [5,23,41,48]) via HTTP 206 multi-bank streaming on compact H=128 geometry. Does not represent full 18.89 GB real-checkpoint throughput or language quality.",
		};

		status.className = ok ? "sub" : "sub fail";
		status.textContent = `${info.vendor} / ${info.architecture} · ${suitesPassed}/${suites.length} ${ok ? "PASS" : "FAIL"} · fcd43a4 schema ${publishedHeaderCheck.matchedLlmTensors}/${publishedHeaderCheck.expectedLlmTensors} · greedy ${totalGreedyMatched}/${totalGreedyChecked} · worst logitΔ=${worstLogitMaxAbsErr.toExponential(2)} · devices ${devicesCreated}/${devicesDestroyed} · GPU errors=${gpuErrors.length}`;

		const cards = el("div", { class: "cards" });
		const addCard = (label: string, val: string, detail: string, cls: string) => {
			const c = el("div", { class: "card" });
			c.append(el("div", { class: "label" }, label), el("div", { class: `val ${cls}` }, val), el("div", { class: "detail" }, detail));
			cards.append(c);
		};
		addCard(
			"Published fcd43a4 Map",
			`${publishedHeaderCheck.matchedLlmTensors}/${publishedHeaderCheck.expectedLlmTensors}`,
			`${publishedHeaderCheck.llmGiB} GB (${publishedHeaderCheck.banksAt4GiB}x4GiB banks) · ${publishedHeaderCheck.skippedVisionTensors} vision skipped`,
			publishedHeaderCheck.ok ? "ok" : "fail",
		);
		addCard(
			"48-Visit E2E Suites",
			`${suitesPassed}/${suites.length} ${ok ? "PASS" : "FAIL"}`,
			`f16 + Q8 KV · subgroup + workgroup · stored_bf16 + float32`,
			suitesPassed === suites.length ? "ok" : "fail",
		);
		addCard(
			"Greedy Token Match",
			`${totalGreedyMatched}/${totalGreedyChecked}`,
			`10 steps/suite across sliding window wrap & global log scale`,
			totalGreedyMatched === totalGreedyChecked ? "ok" : "fail",
		);
		addCard(
			"Worst Logit / Tap Δ",
			`${worstLogitMaxAbsErr.toExponential(2)}`,
			`4 capture taps [5,23,41,48] maxΔ=${worstTapMaxAbsErr.toExponential(2)} · GPU errs=${gpuErrors.length}`,
			ok ? "ok" : "fail",
		);
		root.append(cards);
		for (const c of denseProjectionChecks) {
			root.append(el("div", { class: c.pass ? "sub" : "sub fail" }, `${c.pass ? "PASS" : "FAIL"} dense ${c.detail}`));
		}
		root.append(el("div", { class: q3MoeCheck.pass ? "sub" : "sub fail" }, `${q3MoeCheck.pass ? "PASS" : "FAIL"} ${q3MoeCheck.detail}`));
		root.append(el("div", { class: q25MoeCheck.pass ? "sub" : "sub fail" }, `${q25MoeCheck.pass ? "PASS" : "FAIL"} ${q25MoeCheck.detail}`));
		root.append(el("div", { class: fusedVisitOpsCheck.pass ? "sub" : "sub fail" }, `${fusedVisitOpsCheck.pass ? "PASS" : "FAIL"} ${fusedVisitOpsCheck.detail}`));

		const table = el("table");
		const thead = el("thead");
		const hr = el("tr");
		for (const h of ["48-Visit WebGPU E2E Suite", "Greedy", "Logit maxΔ (rel)", "4-Tap maxΔ (rel)", "48v Step", "Status"]) {
			hr.append(el("th", {}, h));
		}
		thead.append(hr);
		const tbody = el("tbody");
		for (const s of suites) {
			const tr = el("tr");
			tr.append(
				el("td", {}, s.name),
				el("td", {}, `${s.exactGreedyTokens}/${s.totalGreedyTokens}`),
				el("td", {}, `${s.worstLogitMaxAbsErr.toExponential(2)} (${(s.worstLogitRelErr * 100).toFixed(4)}%)`),
				el("td", {}, `${s.worstTapMaxAbsErr.toExponential(2)} (${(s.worstTapRelErr * 100).toFixed(4)}%)`),
				el("td", {}, `${s.medianGpuMs} ms`),
				el("td", {}, s.pass ? "PASS" : "FAIL"),
			);
			tbody.append(tr);
		}
		table.append(thead, tbody);
		const wrap = el("div", { class: "table-wrap" });
		wrap.append(table);
		root.append(wrap, el("div", { class: "foot" }, result.note));

		if (AUTO) {
			await fetch("./done", {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify(result),
			});
		}
	} catch (err: unknown) {
		releaseDevice();
		const msg = err instanceof Error ? err.stack || err.message : String(err);
		status.className = "sub fail";
		status.textContent = `RUN FAILED: ${err instanceof Error ? err.message : String(err)}`;
		if (AUTO) {
			await fetch("./done", {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify({
					ok: false,
					gpuLifecycle: { devicesCreated, devicesDestroyed },
					gpuErrors: [...gpuErrors],
					error: msg,
				}),
			});
		}
	}
}

main();
