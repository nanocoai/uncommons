// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & full-dimension timing suite for InklingSpecEngine:
//   Part 1 (27 checks): Strict 48-visit parity vs InklingRealCpuReference on a full 822-tensor
//     published-format checkpoint (f16 & Q8 KV, K=1/4/8 prefill, full-accept, adversarial partial
//     & zero-accept rollback across window=4 ring wrap & 192 SConv states, and HTTP 206 + OPFS warm reload),
//     plus TILE_M=8 kstep vs grouped MoE parity, optional Q8/Q6/Q4 dense projections (K=8 vs K=1, vs BF16,
//     and direct kernel checks vs landed CPU references), zero-copy 6/8-way fused attention projections
//     (Q4/Q6/Q8 bit-exact vs unfused & 304 -> 48 dispatch cut), BF16 source-bank release & borrowed drafter
//     bindings, Q3_G64 MoE (CPU Q3 reference parity, Q3+Q4 K=8 & rollback, per-layer HTTP 206 streaming
//     peak-VRAM proof, wg8 fallback parity, validation guards), and the eight-stage GPU profiler.
//   Part 2 (Full-dim H=2304, I=1152, E=128, V=201024, 48 visits): Single-submission K=1, K=4, K=8
//     end-to-end speculative target-verify step timing on Apple Metal-3 WebGPU (honest synthetic bank scope).

import { clearSafetensorsOpfsCache } from "../loader/safetensors-stream.ts";
import { InklingRealCpuReference, buildSyntheticInklingCheckpoint } from "./inkling-real-reference.ts";
import { INKLING_PARITY_48_CONFIG } from "./inkling-real-types.ts";
import {
	InklingSpecEngine,
	specQ4GemmWGSL,
	specQ6GemmWGSL,
	specQ8GemmWGSL,
	type InklingDrafterFn,
	type InklingSpecDenseFormat,
	type InklingSpecMoeFormat,
	type InklingSpecMoeKernel,
} from "./inkling-spec-engine.ts";
import {
	quantizeBf16ToQ4G64Cpu,
	quantizeBf16ToQ6G64Cpu,
	quantizeBf16ToQ8G64Cpu,
	referenceQ4G64Matvec,
	referenceQ6G64Matvec,
	referenceQ8G64Matvec,
} from "../webgpu/inkling-dense-quant.ts";
import { encodeF32ToBf16 } from "../loader/safetensors.ts";

interface CheckResult {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	note: string;
}

interface FullDimRow {
	configLabel: string;
	kvFormat: "f16" | "q8";
	denseFormat: InklingSpecDenseFormat;
	moeKernel: InklingSpecMoeKernel;
	moeFormat: InklingSpecMoeFormat;
	K: number;
	/** "gpu" = timestamp queries; "wall" = timestamps unavailable, so the GPU columns hold wall time. */
	timing: "gpu" | "wall";
	medGpuMs: number;
	/** Fastest of the 5 timed runs (not a percentile). */
	minGpuMs: number;
	medWallMs: number;
	msPerTok: number;
	tokPerSecAllAccept: number;
	/** Projection: 6 committed tokens per step (5 accepted drafts + bonus). null when K < 6. */
	tokPerSec6PerStep: number | null;
	/** Projection: 7 committed tokens per step (6 accepted drafts + bonus). null when K < 7. */
	tokPerSec7PerStep: number | null;
	/** Optional `attnDense` GPU stage time (ms) and attention GEMM dispatch count when profiled (`?fusedAB=1`). */
	attnDenseGpuMs?: number | null;
	attnGemmDispatches?: number;
}

function el(tag: string, text?: string, cls?: string): HTMLElement {
	const e = document.createElement(tag);
	if (text !== undefined) e.textContent = text;
	if (cls) e.className = cls;
	return e;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	if (a.length !== b.length) return Number.POSITIVE_INFINITY;
	let worst = 0;
	for (let i = 0; i < a.length; i++) {
		const av = a[i]!;
		const bv = b[i]!;
		if (!Number.isFinite(av) || !Number.isFinite(bv)) return Number.POSITIVE_INFINITY;
		const d = Math.abs(av - bv);
		if (d > worst) worst = d;
	}
	return worst;
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[Math.floor(s.length / 2)]!;
}

function minOf(xs: number[]): number {
	return Math.min(...xs);
}

function buildCpuGroundTruth(
	cpu: InklingRealCpuReference,
	prompt: number[],
	genLen: number,
): { promptLogits: Float32Array[]; promptNext: number[]; generated: number[]; genLogits: Float32Array[]; tapsLast: Map<number, Float32Array> } {
	cpu.reset();
	const promptLogits: Float32Array[] = [];
	const promptNext: number[] = [];
	let lastOut = cpu.forwardToken(prompt[0]!);
	promptLogits.push(lastOut.logits);
	promptNext.push(lastOut.nextToken);
	for (let i = 1; i < prompt.length; i++) {
		lastOut = cpu.forwardToken(prompt[i]!);
		promptLogits.push(lastOut.logits);
		promptNext.push(lastOut.nextToken);
	}
	const generated: number[] = [lastOut.nextToken];
	const genLogits: Float32Array[] = [];
	let cur = lastOut.nextToken;
	while (generated.length < genLen) {
		lastOut = cpu.forwardToken(cur);
		genLogits.push(lastOut.logits);
		generated.push(lastOut.nextToken);
		cur = lastOut.nextToken;
	}
	return { promptLogits, promptNext, generated, genLogits, tapsLast: lastOut.taps };
}

function renderReport(app: HTMLElement, data: {
	ok: boolean;
	adapter: string;
	devicesCreated: number;
	devicesDestroyed: number;
	gpuErrors: string[];
	checks: CheckResult[];
	fullDim: FullDimRow[];
	opfsNote: string;
}): void {
	app.textContent = "";
	const passed = data.checks.filter((c) => c.pass).length;
	const hdr = el("div", "", "hdr");
	hdr.append(
		el("h2", "Inkling 2 Mini 2.2g — 48-Visit K=1..8 Speculative Target-Verify Engine"),
		el(
			"div",
			`${data.ok ? "PASS" : "FAIL"} ${passed}/${data.checks.length} • ${data.gpuErrors.length} GPU errs | Adapter: ${data.adapter} | devices=${data.devicesCreated}/${data.devicesDestroyed}`,
			data.ok ? "badge-pass" : "badge-fail",
		),
	);
	app.append(hdr);

	app.append(el("h3", "Full-Dimension Synthetic 48-Visit Timing (H=2304, I=1152, E=128, topK=8, V=201024; shared weights, verify only)"));
	app.append(
		el(
			"div",
			"tok/s columns are projections: GPU time + 2.6 ms derived drafter cost (art_c1882d8e0b component sum, no drafter runs here); acceptance is assumed, not measured. One dense-weight copy serves all 24 layers, so timings are optimistic.",
			"scope",
		),
	);
	const tbl = document.createElement("table");
	const thead = document.createElement("thead");
	const hr = document.createElement("tr");
	for (const h of ["Config", "K", "Med GPU (ms)", "Min GPU (ms, 5 runs)", "Med Wall (ms)", "ms/tok (all)", "All-Accept tok/s", "6 tok/step (+2.6ms)", "7 tok/step (+2.6ms)"]) {
		hr.append(el("th", h));
	}
	thead.append(hr);
	tbl.append(thead);
	const tbody = document.createElement("tbody");
	for (const r of data.fullDim) {
		const tr = document.createElement("tr");
		for (const v of [
			r.configLabel,
			String(r.K),
			r.timing === "gpu" ? r.medGpuMs.toFixed(2) : `${r.medGpuMs.toFixed(2)} (wall)`,
			r.minGpuMs.toFixed(2),
			r.medWallMs.toFixed(2),
			r.msPerTok.toFixed(2),
			r.tokPerSecAllAccept.toFixed(1),
			r.tokPerSec6PerStep !== null ? r.tokPerSec6PerStep.toFixed(1) : "—",
			r.tokPerSec7PerStep !== null ? r.tokPerSec7PerStep.toFixed(1) : "—",
		]) {
			tr.append(el("td", v));
		}
		tbody.append(tr);
	}
	tbl.append(tbody);
	const tableScroll = el("div", undefined, "table-scroll");
	tableScroll.style.overflowX = "auto";
	tableScroll.style.maxWidth = "100%";
	tableScroll.append(tbl);
	app.append(tableScroll);

	app.append(el("h3", `48-Visit End-to-End Parity & Rollback Suite (${passed}/${data.checks.length} PASS)`));
	const ul = document.createElement("ul");
	for (const c of data.checks) {
		ul.append(
			el(
				"li",
				`${c.pass ? "PASS" : "FAIL"} ${c.name} — ${c.note} (err=${Number.isFinite(c.maxErr) ? c.maxErr.toExponential(2) : "NaN/Inf"} <= ${c.limit.toExponential(1)})`,
				c.pass ? "ok" : "bad",
			),
		);
	}
	app.append(ul);
	app.append(
		el(
			"p",
			`OPFS stream test: ${data.opfsNote}. Scope: Part 1 checks 48-visit greedy/logit parity, 192-SConv rollback and ring-safe KV rollback on a small synthetic checkpoint in the published 822-tensor format (H=128, 2 query heads, 1 KV head, 8 experts top-4, vocab 250, ring 12); full-size paths are not compared with a reference. Part 2 times the 48-visit K=1..8 GPU pipeline at full Inkling 2 Mini dimensions (H=2304, V=201024) on ~3.2 GB of synthetic weights: one dense-weight copy shared by all 24 layers and one expert tiled 128x per bank. Timings are optimistic (far smaller working set than the real 18.9 GB) and outputs are not checked.`,
			"scope",
		),
	);
}

async function main() {
	const app = document.getElementById("app")!;
	const checks: CheckResult[] = [];
	const fullDim: FullDimRow[] = [];
	const bakedPlanABResults: Record<string, unknown> = {};
	const gpuErrors: string[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let adapterLabel = "unknown";
	let opfsNote = "not run";

	const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) {
		app.textContent = "WebGPU adapter unavailable";
		return;
	}
	const info = adapter.info;
	adapterLabel = `${info.vendor || "unknown"} / ${info.architecture || info.device || "unknown"}`;

	const requiredFeatures: GPUFeatureName[] = ["subgroups"];
	if (adapter.features.has("timestamp-query")) requiredFeatures.push("timestamp-query");
	const maxBuf = Math.min(1024 * 1024 * 1024, adapter.limits.maxBufferSize, adapter.limits.maxStorageBufferBindingSize);
	const device = await adapter.requestDevice({
		requiredFeatures,
		requiredLimits: { maxBufferSize: maxBuf, maxStorageBufferBindingSize: maxBuf },
	});
	devicesCreated++;
	let lostReason = "";
	device.lost.then((info) => {
		lostReason = `${info.reason}: ${info.message}`;
	});
	device.addEventListener("uncapturederror", (e) => gpuErrors.push((e as GPUUncapturedErrorEvent).error.message));
	device.pushErrorScope("validation");
	device.pushErrorScope("out-of-memory");
	device.pushErrorScope("internal");

	const progress = (msg: string) => {
		app.textContent = msg;
		void fetch("./api/progress", { method: "POST", body: msg }).catch(() => {});
	};

	try {
		progress("1/4 Building 822-tensor 48-visit parity fixture & CPU reference...");
		const cfg = INKLING_PARITY_48_CONFIG;
		const built = buildSyntheticInklingCheckpoint(cfg, 20260420);
		const cpuF16 = new InklingRealCpuReference(built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
			kvPrecision: "f16",
			maxGlobalPositions: 64,
		});
		const cpuQ8 = new InklingRealCpuReference(built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
			kvPrecision: "q8",
			maxGlobalPositions: 64,
		});

		const prompt4 = [11, 42, 7, 123];
		const seq12 = [11, 42, 7, 123, 88, 19, 204, 3, 155, 61, 9, 199];
		const seq16 = [...seq12, 37, 144, 2, 211];

		// Ground truth for sequential 16 tokens (f16 & q8)
		cpuF16.reset();
		const ref16F16 = seq16.map((t) => cpuF16.forwardToken(t));
		cpuQ8.reset();
		const ref12Q8 = seq12.map((t) => cpuQ8.forwardToken(t));

		const gtF16 = buildCpuGroundTruth(cpuF16, prompt4, 16);
		const gtQ8 = buildCpuGroundTruth(cpuQ8, prompt4, 16);

		// --- Engine F16 parity tests ---
		progress("2/4 Running F16 K=1/4/8 & speculative rollback parity checks...");
		const engF16 = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
			kvFormat: "f16",
			maxGlobalPositions: 64,
		});

		// 1. K=1 sequential vs CPU ref (12 tokens, 3x ring wrap on window=4)
		{
			engF16.reset();
			let worstLogit = 0;
			let worstTap = 0;
			let mismatches = 0;
			for (let i = 0; i < seq12.length; i++) {
				app.textContent = `Check 1 (K=1 f16) token ${i}/${seq12.length} gpuErrs=${gpuErrors.length} lost=${lostReason}`;
				const out = await engF16.forwardVerifyBatch([seq12[i]!], { mode: "prefill", readLogits: true, readTaps: i === seq12.length - 1 });
				const ref = ref16F16[i]!;
				if (out.nextAnchor !== ref.nextToken) mismatches++;
				worstLogit = Math.max(worstLogit, maxAbsDiff(out.logits!, ref.logits));
				if (i === seq12.length - 1 && out.taps) {
					for (const [v, tRef] of ref.taps.entries()) {
						worstTap = Math.max(worstTap, maxAbsDiff(out.taps.get(v)!, tRef));
					}
				}
			}
			const lim = 2e-3;
			checks.push({
				name: "k1-vs-cpu-ref-f16",
				pass: mismatches === 0 && worstLogit <= lim && worstTap <= lim,
				maxErr: Math.max(worstLogit, worstTap),
				limit: lim,
				note: `12 tok (3x window=4 wrap) mismatches=${mismatches} logitErr=${worstLogit.toExponential(2)} tapErr=${worstTap.toExponential(2)}`,
			});
		}

		// 2. K=4 prefill batches vs sequential CPU ref (12 tokens)
		{
			engF16.reset();
			let worst = 0;
			let mismatches = 0;
			for (let i = 0; i < seq12.length; i += 4) {
				const chunk = seq12.slice(i, i + 4);
				const out = await engF16.forwardVerifyBatch(chunk, { mode: "prefill", readLogits: true });
				for (let k = 0; k < 4; k++) {
					const ref = ref16F16[i + k]!;
					if (out.targetTokens[k] !== ref.nextToken) mismatches++;
					const row = out.logits!.subarray(k * cfg.unpaddedVocabSize, (k + 1) * cfg.unpaddedVocabSize);
					worst = Math.max(worst, maxAbsDiff(row, ref.logits));
				}
			}
			checks.push({
				name: "batch-k4-prefill-parity",
				pass: mismatches === 0 && worst <= 2e-3,
				maxErr: worst,
				limit: 2e-3,
				note: `3x K=4 batches (12 tok) mismatches=${mismatches}`,
			});
		}

		// 3. K=8 prefill batches vs sequential CPU ref (16 tokens, 4x ring wrap on window=4!)
		{
			engF16.reset();
			let worst = 0;
			let mismatches = 0;
			for (let i = 0; i < seq16.length; i += 8) {
				const chunk = seq16.slice(i, i + 8);
				const out = await engF16.forwardVerifyBatch(chunk, { mode: "prefill", readLogits: true });
				for (let k = 0; k < 8; k++) {
					const ref = ref16F16[i + k]!;
					if (out.targetTokens[k] !== ref.nextToken) mismatches++;
					const row = out.logits!.subarray(k * cfg.unpaddedVocabSize, (k + 1) * cfg.unpaddedVocabSize);
					worst = Math.max(worst, maxAbsDiff(row, ref.logits));
				}
			}
			checks.push({
				name: "batch-k8-prefill-parity",
				pass: mismatches === 0 && worst <= 2e-3,
				maxErr: worst,
				limit: 2e-3,
				note: `2x K=8 batches (16 tok, 4x window=4 wrap) mismatches=${mismatches}`,
			});
		}

		// Helper to compare generated tokens against CPU ground truth
		const compareGen = (actual: number[], expected: number[]) => {
			let mm = 0;
			for (let i = 0; i < expected.length; i++) if (actual[i] !== expected[i]) mm++;
			return mm + Math.abs(actual.length - expected.length);
		};

		// Oracle drafter: proposes exact ground-truth next tokens (100% accept!)
		const makeOracleDrafter = (truth: number[], promptLen: number): InklingDrafterFn => ({ position, maxDraft }) => {
			const genIdx = position - promptLen + 1;
			const out: number[] = [];
			for (let j = 0; j < maxDraft && genIdx + j < truth.length; j++) out.push(truth[genIdx + j]!);
			return out;
		};

		// Adversarial partial-accept drafter: corrupts token at scheduled rejectIdx to test mid-batch rollback!
		const makePartialDrafter = (truth: number[], promptLen: number, schedule: number[]): InklingDrafterFn => ({
			position,
			maxDraft,
			stepIndex,
		}) => {
			const genIdx = position - promptLen + 1;
			const corruptAt = schedule[stepIndex % schedule.length]!;
			const out: number[] = [];
			for (let j = 0; j < maxDraft && genIdx + j < truth.length; j++) {
				const t = truth[genIdx + j]!;
				out.push(j >= corruptAt ? (t + 7) % cfg.unpaddedVocabSize : t);
			}
			return out;
		};

		// 4. Full-accept K=4 speculative generation
		{
			const res = await engF16.generateSpeculative(prompt4, 16, makeOracleDrafter(gtF16.generated, prompt4.length), { verifyK: 4 });
			const mm = compareGen(res.generatedTokens, gtF16.generated);
			checks.push({
				name: "spec-full-accept-k4",
				pass: mm === 0 && res.acceptanceRate === 1,
				maxErr: mm,
				limit: 0,
				note: `16 tok in ${res.steps} steps, accept=${(res.acceptanceRate * 100).toFixed(0)}%, meanCommit=${res.meanCommittedPerStep.toFixed(2)}, mm=${mm}`,
			});
		}

		// 5. Full-accept K=8 speculative generation
		{
			const res = await engF16.generateSpeculative(prompt4, 16, makeOracleDrafter(gtF16.generated, prompt4.length), { verifyK: 8 });
			const mm = compareGen(res.generatedTokens, gtF16.generated);
			checks.push({
				name: "spec-full-accept-k8",
				pass: mm === 0 && res.acceptanceRate === 1,
				maxErr: mm,
				limit: 0,
				note: `16 tok in ${res.steps} steps, accept=${(res.acceptanceRate * 100).toFixed(0)}%, meanCommit=${res.meanCommittedPerStep.toFixed(2)}, mm=${mm}`,
			});
		}

		// 6. Adversarial partial-accept rollback K=4 across window=4 ring wrap & 192 SConv states
		{
			const res = await engF16.generateSpeculative(
				prompt4,
				16,
				makePartialDrafter(gtF16.generated, prompt4.length, [1, 2, 0, 2, 1, 3]),
				{ verifyK: 4 },
			);
			const mm = compareGen(res.generatedTokens, gtF16.generated);
			checks.push({
				name: "spec-partial-rollback-k4",
				pass: mm === 0 && res.totalAccepted > 0 && res.totalAccepted < res.totalDrafted,
				maxErr: mm,
				limit: 0,
				note: `16 tok in ${res.steps} steps, accepted=${res.totalAccepted}/${res.totalDrafted}, mm=${mm}`,
			});
		}

		// 7. Adversarial partial-accept rollback K=8 across window=4 ring=12 wrap & 192 SConv states
		{
			const res = await engF16.generateSpeculative(
				prompt4,
				16,
				makePartialDrafter(gtF16.generated, prompt4.length, [3, 0, 5, 2, 1]),
				{ verifyK: 8 },
			);
			const mm = compareGen(res.generatedTokens, gtF16.generated);
			checks.push({
				name: "spec-partial-rollback-k8",
				pass: mm === 0 && res.totalAccepted > 0 && res.totalAccepted < res.totalDrafted,
				maxErr: mm,
				limit: 0,
				note: `16 tok in ${res.steps} steps, accepted=${res.totalAccepted}/${res.totalDrafted}, mm=${mm}`,
			});
		}

		// 8. Adversarial 0-accept stress test (100% rejection & rollback on every single step!)
		{
			const res = await engF16.generateSpeculative(
				prompt4,
				12,
				makePartialDrafter(gtF16.generated, prompt4.length, [0]),
				{ verifyK: 8 },
			);
			const mm = compareGen(res.generatedTokens, gtF16.generated.slice(0, 12));
			checks.push({
				name: "spec-zero-accept-stress",
				pass: mm === 0 && res.totalAccepted === 0 && res.steps === 11,
				maxErr: mm,
				limit: 0,
				note: `12 tok, 0/${res.totalDrafted} accepted (${res.steps} consecutive full rollbacks), mm=${mm}`,
			});
		}
		engF16.destroy();

		// --- Engine Q8 KV parity + rollback tests ---
		progress(`3/4 F16 parity done (${checks.filter((c) => c.pass).length}/${checks.length}); running Q8 KV & OPFS checks...`);
		const engQ8 = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
			kvFormat: "q8",
			maxGlobalPositions: 64,
		});

		// 9. K=1 sequential Q8 vs CPU ref (check logit proximity across 48 looped layers + 0 NaN/Inf)
		//    and build GPU Q8 K=1 sequential ground truth for Check 10 rollback self-parity.
		let gpuQ8GroundTruth: number[] = [];
		{
			engQ8.reset();
			let worst = 0;
			let mismatches = 0;
			for (let i = 0; i < seq12.length; i++) {
				const out = await engQ8.forwardVerifyBatch([seq12[i]!], { mode: "prefill", readLogits: true });
				const ref = ref12Q8[i]!;
				if (out.nextAnchor !== ref.nextToken) mismatches++;
				worst = Math.max(worst, maxAbsDiff(out.logits!, ref.logits));
			}
			// Q8 quantization step (~0.015) across 48 looped layers amplifies 1-ULP rounding boundaries to ~0.02
			checks.push({
				name: "k1-vs-cpu-ref-q8",
				pass: Number.isFinite(worst) && worst <= 3e-2,
				maxErr: worst,
				limit: 3e-2,
				note: `12 tok Q8 KV vs CPU ref: logitErr=${worst.toExponential(2)} (greedy diffs=${mismatches})`,
			});

			// Build exact GPU Q8 K=1 sequential ground truth (prompt4 -> 16 generated tokens)
			engQ8.reset();
			let anchor = 0;
			for (const t of prompt4) {
				const out = await engQ8.forwardVerifyBatch([t], { mode: "prefill" });
				anchor = out.nextAnchor;
			}
			gpuQ8GroundTruth = [anchor];
			while (gpuQ8GroundTruth.length < 16) {
				const out = await engQ8.forwardVerifyBatch([anchor], { mode: "prefill" });
				anchor = out.nextAnchor;
				gpuQ8GroundTruth.push(anchor);
			}
		}

		// 10. K=8 partial-accept rollback Q8 vs GPU Q8 K=1 sequential (must be 0 token mismatches!)
		{
			const res = await engQ8.generateSpeculative(
				prompt4,
				16,
				makePartialDrafter(gpuQ8GroundTruth, prompt4.length, [2, 0, 4, 1, 3]),
				{ verifyK: 8 },
			);
			const mm = compareGen(res.generatedTokens, gpuQ8GroundTruth);
			checks.push({
				name: "spec-q8-rollback-k8",
				pass: mm === 0 && res.totalAccepted > 0 && res.totalAccepted < res.totalDrafted,
				maxErr: mm,
				limit: 0,
				note: `16 tok Q8 KV rollback vs GPU K=1 in ${res.steps} steps, accepted=${res.totalAccepted}/${res.totalDrafted}, mm=${mm}`,
			});
		}
		engQ8.destroy();

		// 11. HTTP 206 + OPFS cold/warm streaming roundtrip via InklingSpecEngine.fromUrl
		{
			const cacheKey = "inkling_spec_parity_48_v1";
			await clearSafetensorsOpfsCache(cacheKey).catch(() => {});
			const urls = {
				safetensorsUrl: "./fixture/model.safetensors",
				configUrl: "./fixture/config.json",
				quantConfigUrl: "./fixture/hf_quant_config.json",
			};
			const engCold = await InklingSpecEngine.fromUrl(device, urls, {
				kvFormat: "f16",
				maxGlobalPositions: 64,
				useOpfsCache: true,
				cacheKey,
			});
			const coldStats = engCold.streamStats!;
			const coldOut = await engCold.forwardVerifyBatch(seq12.slice(0, 8), { mode: "prefill" });
			engCold.destroy();

			const engWarm = await InklingSpecEngine.fromUrl(device, urls, {
				kvFormat: "f16",
				maxGlobalPositions: 64,
				useOpfsCache: true,
				cacheKey,
			});
			const warmStats = engWarm.streamStats!;
			const warmOut = await engWarm.forwardVerifyBatch(seq12.slice(0, 8), { mode: "prefill" });
			engWarm.destroy();
			await clearSafetensorsOpfsCache(cacheKey).catch(() => {});

			let mm = 0;
			for (let k = 0; k < 8; k++) {
				if (coldOut.targetTokens[k] !== ref16F16[k]!.nextToken) mm++;
				if (warmOut.targetTokens[k] !== ref16F16[k]!.nextToken) mm++;
			}
			const warmHit = warmStats.cachedBytes > 0 && warmStats.downloadedBytes === 0;
			opfsNote = `cold dl=${(coldStats.downloadedBytes / 1e6).toFixed(2)} MB, warm opfsHit=${(warmStats.cachedBytes / 1e6).toFixed(2)} MB dl=${warmStats.downloadedBytes} B, spans=${warmStats.spansCached}/${warmStats.totalSpans}`;
			checks.push({
				name: "opfs-http206-roundtrip",
				pass: mm === 0 && coldStats.downloadedBytes > 0 && warmHit,
				maxErr: mm,
				limit: 0,
				note: `${opfsNote}, mm=${mm}`,
			});
		}

		// 12. Optional Q8_G64 dense projections + unembed: K=8 batched vs K=1 sequential parity (must be 0 token mismatches!)
		{
			const engQ8Dense = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
				kvFormat: "f16",
				denseFormat: "q8",
				maxGlobalPositions: 64,
			});
			try {
				const seqToks: number[] = [];
				const seqLogits: Float32Array[] = [];
				for (let i = 0; i < 8; i++) {
					const out = await engQ8Dense.forwardVerifyBatch([seq12[i]!], { mode: "prefill", readLogits: true });
					seqToks.push(out.nextAnchor);
					seqLogits.push(out.logits!);
				}
				engQ8Dense.reset();
				const bat = await engQ8Dense.forwardVerifyBatch(seq12.slice(0, 8), {
					mode: "prefill",
					readLogits: true,
					profileStages: true,
				});
				let mm = 0;
				let worst = 0;
				const V = cfg.unpaddedVocabSize;
				for (let k = 0; k < 8; k++) {
					if (bat.targetTokens[k] !== seqToks[k]) mm++;
					worst = Math.max(worst, maxAbsDiff(bat.logits!.subarray(k * V, (k + 1) * V), seqLogits[k]!));
				}
				checks.push({
					name: "q8-dense-k8-batch-vs-seq",
					pass: mm === 0 && Number.isFinite(worst) && worst <= 1e-4,
					maxErr: worst,
					limit: 1e-4,
					note: `Q8 dense R=2 vec2 K=8 vs 8x K=1: logitErr=${worst.toExponential(2)}, mm=${mm}/8`,
				});
				// Independent anchor: the batch-vs-seq check above uses the same Q8 GEMM on both sides, so a shared
				// dequantization error would pass it. Compare Q8-dense logits with the BF16-dense engine (itself checked
				// against the CPU reference above). Q8_G64 is lossy, so this bounds the relative error instead of
				// requiring equality, and reports greedy agreement without gating on near-tie flips.
				{
					const engBf16 = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
						kvFormat: "f16",
						maxGlobalPositions: 64,
					});
					try {
						let maxDiff = 0;
						let maxRef = 0;
						let agree = 0;
						for (let i = 0; i < 8; i++) {
							const out = await engBf16.forwardVerifyBatch([seq12[i]!], { mode: "prefill", readLogits: true });
							const ref = out.logits!;
							const q8 = seqLogits[i]!;
							for (let v = 0; v < V; v++) {
								maxDiff = Math.max(maxDiff, Math.abs(q8[v]! - ref[v]!));
								maxRef = Math.max(maxRef, Math.abs(ref[v]!));
							}
							if (out.nextAnchor === seqToks[i]) agree++;
						}
						const rel = maxRef > 0 ? maxDiff / maxRef : Number.POSITIVE_INFINITY;
						// Gross-error guard only: Q8 noise compounds through 48 visits of quantized projections on this
						// small random fixture. Kernel exactness is checked directly by q8-gemm-kernel-vs-landed-ref below.
						checks.push({
							name: "q8-dense-vs-bf16-dense",
							pass: Number.isFinite(rel) && rel <= 0.25 && agree >= 6,
							maxErr: rel,
							limit: 0.25,
							note: `Q8 dense vs BF16 dense, 8 tok: max|dlogit|/max|logit|=${rel.toExponential(2)}, greedy agree ${agree}/8`,
						});
					} finally {
						engBf16.destroy();
					}
				}
				const hasTs = adapter.features.has("timestamp-query");
				const st = bat.stageGpuMs ?? {};
				const stSum = Object.values(st).reduce((a, b) => a + (b ?? 0), 0);
				const requiredStages = ["embed", "crossPass", "attnIn", "attnDense", "attnCore", "mlpIn", "moe", "unembed"] as const;
				// Every stage must be reported. Chrome quantizes timestamps (65.536 us steps on Apple, 100 us by default
				// elsewhere), so a stage holding one or two tiny dispatches (embed, crossPass on this compact fixture)
				// can legitimately read 0. Passes never overlap, so the per-pass sum can never exceed the first-to-last span.
				const gpuSpan = bat.gpuMs ?? Number.NaN;
				const stOk = hasTs
					? Object.keys(st).length === requiredStages.length &&
						requiredStages.every((name) => Number.isFinite(st[name]) && st[name]! >= 0) &&
						stSum > 0 &&
						stSum <= gpuSpan + 1e-6
					: true;
				checks.push({
					name: "stage-profiler-sanity",
					pass: stOk,
					maxErr: 0,
					limit: 0,
					note: hasTs
						? `stages=${Object.keys(st).length}/${requiredStages.length} sum=${stSum.toFixed(2)}ms <= span=${gpuSpan.toFixed(2)}ms; ${requiredStages.map((n) => `${n}=${(st[n] ?? Number.NaN).toFixed(2)}`).join(" ")}`
						: "timestamp-query unavailable (skipped)",
				});
			} finally {
				engQ8Dense.destroy();
			}
		}

		// Kernel-level anchor: the spec engine's Q8 GEMM vs the landed CPU reference on landed-quantizer weights.
		{
			const rows = 200;
			const cols = 256;
			const K = 3;
			const src = Float32Array.from({ length: rows * cols }, (_, i) => Math.sin(i * 0.731) * 0.05 + Math.cos(i * 0.017) * 0.01);
			const bf = encodeF32ToBf16(src);
			const q = quantizeBf16ToQ8G64Cpu(new Uint32Array(bf.buffer.slice(bf.byteOffset, bf.byteOffset + bf.byteLength)), rows, cols);
			const xs = Float32Array.from({ length: K * cols }, (_, i) => Math.sin(i * 0.29 + 0.3) * 0.7);
			const mk = (data: ArrayBufferView, usage: number) => {
				const b = device.createBuffer({ size: Math.max(16, data.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
				device.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength);
				return b;
			};
			const dBuf = mk(q.data, GPUBufferUsage.STORAGE);
			const mBuf = mk(q.meta, GPUBufferUsage.STORAGE);
			const xBufK = mk(xs, GPUBufferUsage.STORAGE);
			const yBufK = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			let worst = Number.POSITIVE_INFINITY;
			try {
				const pipe = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: specQ8GemmWGSL(K) }), entryPoint: "main" } });
				worst = 0;
				for (const softcap of [0, 30]) {
					const pAb = new ArrayBuffer(16);
					new Uint32Array(pAb, 0, 3).set([rows, cols, K]);
					new Float32Array(pAb, 12, 1)[0] = softcap;
					const pBuf = mk(new Uint8Array(pAb), GPUBufferUsage.UNIFORM);
					const rb = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
					try {
						const enc = device.createCommandEncoder();
						const pass = enc.beginComputePass();
						pass.setPipeline(pipe);
						pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [pBuf, dBuf, mBuf, xBufK, yBufK].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
						pass.dispatchWorkgroups(Math.ceil(rows / 8));
						pass.end();
						enc.copyBufferToBuffer(yBufK, 0, rb, 0, K * rows * 4);
						device.queue.submit([enc.finish()]);
						await rb.mapAsync(GPUMapMode.READ);
						const got = new Float32Array(rb.getMappedRange().slice(0));
						rb.unmap();
						for (let k = 0; k < K; k++) {
							const ref = referenceQ8G64Matvec(q, xs.subarray(k * cols, (k + 1) * cols), softcap > 0 ? { epilogue: "softcap", softcap } : {});
							worst = Math.max(worst, maxAbsDiff(got.subarray(k * rows, (k + 1) * rows), ref));
						}
					} finally {
						rb.destroy();
						pBuf.destroy();
					}
				}
			} finally {
				for (const b of [dBuf, mBuf, xBufK, yBufK]) b.destroy();
			}
			checks.push({
				name: "q8-gemm-kernel-vs-landed-ref",
				pass: Number.isFinite(worst) && worst <= 1e-5,
				maxErr: worst,
				limit: 1e-5,
				note: `specQ8GemmWGSL K=${K} (200x256, ragged row tail) vs landed referenceQ8G64Matvec, plain + softcap 30: maxErr=${worst.toExponential(2)}`,
			});
		}

		// 16. Explicit TILE_M=8 (kstep) vs TILE_M=4 (grouped) MoE K=8 48-visit parity
		{
			const engKstep = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
				kvFormat: "f16",
				moeKernel: "kstep",
				maxGlobalPositions: 64,
			});
			const engGrouped = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
				kvFormat: "f16",
				moeKernel: "grouped",
				maxGlobalPositions: 64,
			});
			try {
				const outK = await engKstep.forwardVerifyBatch(seq12.slice(0, 8), { mode: "prefill", readLogits: true });
				const outG = await engGrouped.forwardVerifyBatch(seq12.slice(0, 8), { mode: "prefill", readLogits: true });
				const diff = maxAbsDiff(outK.logits!, outG.logits!);
				let mm = 0;
				for (let k = 0; k < 8; k++) if (outK.targetTokens[k] !== outG.targetTokens[k]) mm++;
				checks.push({
					name: "kstep-m8-vs-grouped-m4-exact",
					pass: mm === 0 && Number.isFinite(diff) && diff <= 2e-4,
					maxErr: diff,
					limit: 2e-4,
					note: `48-visit K=8 TILE_M=8 kstep vs TILE_M=4 grouped: logitΔ=${diff.toExponential(2)}, mm=${mm}/8`,
				});
			} finally {
				engKstep.destroy();
				engGrouped.destroy();
			}
		}

		// 17 & 19. Optional Q6_G64 & Q4_G64 dense projections + unembed: K=8 vs 8x K=1 parity + vs BF16 engine anchor
		{
			const bf16RefLogits: Float32Array[] = [];
			const bf16RefToks: number[] = [];
			const engBf16Anchor = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
				kvFormat: "f16",
				maxGlobalPositions: 64,
			});
			try {
				for (let i = 0; i < 8; i++) {
					const out = await engBf16Anchor.forwardVerifyBatch([seq12[i]!], { mode: "prefill", readLogits: true });
					bf16RefLogits.push(out.logits!);
					bf16RefToks.push(out.nextAnchor);
				}
			} finally {
				engBf16Anchor.destroy();
			}

			for (const [fmt, relLimit] of [
				["q6", 0.35],
				["q4", 0.55],
			] as const) {
				const engD = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
					kvFormat: "f16",
					denseFormat: fmt,
					maxGlobalPositions: 64,
				});
				try {
					const seqToks: number[] = [];
					const seqLogits: Float32Array[] = [];
					for (let i = 0; i < 8; i++) {
						const out = await engD.forwardVerifyBatch([seq12[i]!], { mode: "prefill", readLogits: true });
						seqToks.push(out.nextAnchor);
						seqLogits.push(out.logits!);
					}
					engD.reset();
					const bat = await engD.forwardVerifyBatch(seq12.slice(0, 8), { mode: "prefill", readLogits: true });
					let mm = 0;
					let worstBatch = 0;
					const V = cfg.unpaddedVocabSize;
					for (let k = 0; k < 8; k++) {
						if (bat.targetTokens[k] !== seqToks[k]) mm++;
						worstBatch = Math.max(worstBatch, maxAbsDiff(bat.logits!.subarray(k * V, (k + 1) * V), seqLogits[k]!));
					}
					let maxDiff = 0;
					let maxRef = 0;
					let agree = 0;
					for (let i = 0; i < 8; i++) {
						const ref = bf16RefLogits[i]!;
						const got = seqLogits[i]!;
						for (let v = 0; v < V; v++) {
							maxDiff = Math.max(maxDiff, Math.abs(got[v]! - ref[v]!));
							maxRef = Math.max(maxRef, Math.abs(ref[v]!));
						}
						if (seqToks[i] === bf16RefToks[i]) agree++;
					}
					const rel = maxRef > 0 ? maxDiff / maxRef : Number.POSITIVE_INFINITY;
					checks.push({
						name: `${fmt}-dense-k8-and-vs-bf16`,
						pass: mm === 0 && Number.isFinite(worstBatch) && worstBatch <= 1e-4 && Number.isFinite(rel) && rel <= relLimit,
						maxErr: worstBatch,
						limit: 1e-4,
						note: `${fmt.toUpperCase()} K=8 vs 8xK=1: Δ=${worstBatch.toExponential(2)} mm=${mm}/8 · vs BF16 rel=${rel.toExponential(2)} (<=${relLimit}) agree=${agree}/8`,
					});
				} finally {
					engD.destroy();
				}
			}
		}

		// 18 & 20. Kernel-level anchors: specQ6GemmWGSL & specQ4GemmWGSL vs landed CPU references (plain + softcap 30)
		{
			const rows = 200;
			const cols = 256;
			const K = 3;
			const src = Float32Array.from({ length: rows * cols }, (_, i) => Math.sin(i * 0.731) * 0.05 + Math.cos(i * 0.017) * 0.01);
			const bf = encodeF32ToBf16(src);
			const bfU32 = new Uint32Array(bf.buffer.slice(bf.byteOffset, bf.byteOffset + bf.byteLength));
			const xs = Float32Array.from({ length: K * cols }, (_, i) => Math.sin(i * 0.29 + 0.3) * 0.7);
			const mk = (data: ArrayBufferView, usage: number) => {
				const b = device.createBuffer({ size: Math.max(16, data.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
				device.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength);
				return b;
			};

			// Q6 kernel check
			{
				const q = quantizeBf16ToQ6G64Cpu(bfU32, rows, cols);
				const loBuf = mk(q.lo4, GPUBufferUsage.STORAGE);
				const hiBuf = mk(q.hi2, GPUBufferUsage.STORAGE);
				const mBuf = mk(q.meta, GPUBufferUsage.STORAGE);
				const xBufK = mk(xs, GPUBufferUsage.STORAGE);
				const yBufK = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				let worst = Number.POSITIVE_INFINITY;
				try {
					const pipe = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: specQ6GemmWGSL(K) }), entryPoint: "main" } });
					worst = 0;
					for (const softcap of [0, 30]) {
						const pAb = new ArrayBuffer(16);
						new Uint32Array(pAb, 0, 3).set([rows, cols, K]);
						new Float32Array(pAb, 12, 1)[0] = softcap;
						const pBuf = mk(new Uint8Array(pAb), GPUBufferUsage.UNIFORM);
						const rb = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
						try {
							const enc = device.createCommandEncoder();
							const pass = enc.beginComputePass();
							pass.setPipeline(pipe);
							pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [pBuf, loBuf, hiBuf, mBuf, xBufK, yBufK].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
							pass.dispatchWorkgroups(Math.ceil(rows / 8));
							pass.end();
							enc.copyBufferToBuffer(yBufK, 0, rb, 0, K * rows * 4);
							device.queue.submit([enc.finish()]);
							await rb.mapAsync(GPUMapMode.READ);
							const got = new Float32Array(rb.getMappedRange().slice(0));
							rb.unmap();
							for (let k = 0; k < K; k++) {
								const ref = referenceQ6G64Matvec(q, xs.subarray(k * cols, (k + 1) * cols), softcap > 0 ? { epilogue: "softcap", softcap } : {});
								worst = Math.max(worst, maxAbsDiff(got.subarray(k * rows, (k + 1) * rows), ref));
							}
						} finally {
							rb.destroy();
							pBuf.destroy();
						}
					}
				} finally {
					for (const b of [loBuf, hiBuf, mBuf, xBufK, yBufK]) b.destroy();
				}
				checks.push({
					name: "q6-gemm-kernel-vs-landed-ref",
					pass: Number.isFinite(worst) && worst <= 1e-5,
					maxErr: worst,
					limit: 1e-5,
					note: `specQ6GemmWGSL K=${K} (200x256, ragged tail) vs landed referenceQ6G64Matvec, plain + softcap 30: maxErr=${worst.toExponential(2)}`,
				});
			}

			// Q4 kernel check
			{
				const q = quantizeBf16ToQ4G64Cpu(bfU32, rows, cols);
				const loBuf = mk(q.lo4, GPUBufferUsage.STORAGE);
				const mBuf = mk(q.meta, GPUBufferUsage.STORAGE);
				const xBufK = mk(xs, GPUBufferUsage.STORAGE);
				const yBufK = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				let worst = Number.POSITIVE_INFINITY;
				try {
					const pipe = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: specQ4GemmWGSL(K) }), entryPoint: "main" } });
					worst = 0;
					for (const softcap of [0, 30]) {
						const pAb = new ArrayBuffer(16);
						new Uint32Array(pAb, 0, 3).set([rows, cols, K]);
						new Float32Array(pAb, 12, 1)[0] = softcap;
						const pBuf = mk(new Uint8Array(pAb), GPUBufferUsage.UNIFORM);
						const rb = device.createBuffer({ size: K * rows * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
						try {
							const enc = device.createCommandEncoder();
							const pass = enc.beginComputePass();
							pass.setPipeline(pipe);
							pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [pBuf, loBuf, mBuf, xBufK, yBufK].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
							pass.dispatchWorkgroups(Math.ceil(rows / 8));
							pass.end();
							enc.copyBufferToBuffer(yBufK, 0, rb, 0, K * rows * 4);
							device.queue.submit([enc.finish()]);
							await rb.mapAsync(GPUMapMode.READ);
							const got = new Float32Array(rb.getMappedRange().slice(0));
							rb.unmap();
							for (let k = 0; k < K; k++) {
								const ref = referenceQ4G64Matvec(q, xs.subarray(k * cols, (k + 1) * cols), softcap > 0 ? { epilogue: "softcap", softcap } : {});
								worst = Math.max(worst, maxAbsDiff(got.subarray(k * rows, (k + 1) * rows), ref));
							}
						} finally {
							rb.destroy();
							pBuf.destroy();
						}
					}
				} finally {
					for (const b of [loBuf, mBuf, xBufK, yBufK]) b.destroy();
				}
				checks.push({
					name: "q4-gemm-kernel-vs-landed-ref",
					pass: Number.isFinite(worst) && worst <= 1e-5,
					maxErr: worst,
					limit: 1e-5,
					note: `specQ4GemmWGSL K=${K} (200x256, ragged tail) vs landed referenceQ4G64Matvec, plain + softcap 30: maxErr=${worst.toExponential(2)}`,
				});
			}
		}

		// 21. HTTP 206 fromUrl BF16 source-bank release + borrowed drafter bindings ({ embed, unembed? }) contract
		{
			const urls = {
				safetensorsUrl: "./fixture/model.safetensors",
				configUrl: "./fixture/config.json",
				quantConfigUrl: "./fixture/hf_quant_config.json",
			};
			const engRel = await InklingSpecEngine.fromUrl(device, urls, {
				kvFormat: "f16",
				denseFormat: "q4",
				releaseQuantizedSources: true,
				maxGlobalPositions: 64,
				useOpfsCache: false,
			});
			const engKeep = await InklingSpecEngine.fromUrl(device, urls, {
				kvFormat: "f16",
				denseFormat: "q4",
				releaseQuantizedSources: false,
				maxGlobalPositions: 64,
				useOpfsCache: false,
			});
			let relBytes = 0;
			let keepBytes = 0;
			let resRel = 0;
			let resKeep = 0;
			let bindOk = false;
			let destroyedGuardOk = false;
			let diff = Number.POSITIVE_INFINITY;
			try {
				relBytes = engRel.releasedSourceBytes;
				keepBytes = engKeep.releasedSourceBytes;
				resRel = engRel.residentGpuBufferBytes;
				resKeep = engKeep.residentGpuBufferBytes;
				const bRel = engRel.getDrafterWeightBindings();
				const bKeep = engKeep.getDrafterWeightBindings();
				bindOk =
					bRel.embed.size > 0 &&
					bRel.unembed === undefined &&
					bKeep.embed.size === bRel.embed.size &&
					bKeep.unembed !== undefined &&
					bKeep.unembed.size > 0;
				const outRel = await engRel.forwardVerifyBatch(seq12.slice(0, 4), { mode: "prefill", readLogits: true });
				const outKeep = await engKeep.forwardVerifyBatch(seq12.slice(0, 4), { mode: "prefill", readLogits: true });
				diff = maxAbsDiff(outRel.logits!, outKeep.logits!);
			} finally {
				engRel.destroy();
				engKeep.destroy();
			}
			try {
				engRel.getDrafterWeightBindings();
			} catch {
				destroyedGuardOk = true;
			}
			const memOk = relBytes > 0 && keepBytes === 0 && resRel < resKeep;
			checks.push({
				name: "fromUrl-source-release-and-drafter-bindings",
				pass: memOk && bindOk && destroyedGuardOk && diff === 0,
				maxErr: diff,
				limit: 0,
				note: `freed=${(relBytes / 1048576).toFixed(2)} MiB (resident ${(resKeep / 1048576).toFixed(1)}->${(resRel / 1048576).toFixed(1)} MiB), bindingsOk=${bindOk}, destroyedGuard=${destroyedGuardOk}, logitΔ=${diff.toExponential(1)}`,
			});
		}

		// 22. Q3_G64 MoE end-to-end 48-visit parity vs independent CPU Q3 reference (K=1 & K=8, NVFP4 + MXFP8 layers)
		{
			const cpuQ3 = new InklingRealCpuReference(built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
				kvPrecision: "f16",
				moeFormat: "q3",
			});
			const q3Truth = buildCpuGroundTruth(cpuQ3, seq12.slice(0, 8), 1);
			const engQ3 = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
				kvFormat: "f16",
				denseFormat: "bf16",
				moeFormat: "q3",
				maxGlobalPositions: 64,
			});
			try {
				let worstK1 = 0;
				let mmK1 = 0;
				const seqLogits: Float32Array[] = [];
				const seqToks: number[] = [];
				for (let i = 0; i < 8; i++) {
					const out = await engQ3.forwardVerifyBatch([seq12[i]!], { mode: "prefill", readLogits: true });
					seqLogits.push(out.logits!);
					seqToks.push(out.nextAnchor);
					worstK1 = Math.max(worstK1, maxAbsDiff(out.logits!, q3Truth.promptLogits[i]!));
					if (out.nextAnchor !== q3Truth.promptNext[i]) mmK1++;
				}
				engQ3.reset();
				const bat = await engQ3.forwardVerifyBatch(seq12.slice(0, 8), { mode: "prefill", readLogits: true });
				const V = cfg.unpaddedVocabSize;
				let worstK8Cpu = 0;
				let worstK8Seq = 0;
				let mmK8 = 0;
				for (let k = 0; k < 8; k++) {
					const sl = bat.logits!.subarray(k * V, (k + 1) * V);
					worstK8Cpu = Math.max(worstK8Cpu, maxAbsDiff(sl, q3Truth.promptLogits[k]!));
					worstK8Seq = Math.max(worstK8Seq, maxAbsDiff(sl, seqLogits[k]!));
					if (bat.targetTokens[k] !== q3Truth.promptNext[k]) mmK8++;
				}
				const worst = Math.max(worstK1, worstK8Cpu);
				checks.push({
					name: "q3-moe-vs-cpu-q3-ref",
					pass:
						mmK1 === 0 &&
						mmK8 === 0 &&
						Number.isFinite(worst) &&
						worst <= 1e-3 &&
						Number.isFinite(worstK8Seq) &&
						worstK8Seq <= 1.5e-4,
					maxErr: worst,
					limit: 1e-3,
					note: `48v Q3_G64 GPU vs CPU Q3 ref: K=1 Δ=${worstK1.toExponential(2)} (${mmK1}/8 mm), K=8 Δ=${worstK8Cpu.toExponential(2)} (${mmK8}/8 mm), K=8 vs 8xK=1 Δ=${worstK8Seq.toExponential(2)}`,
				});
			} finally {
				engQ3.destroy();
			}
		}

		// 23. Combined Sub-12 GB mode: Q3_G64 MoE + Q4_G64 dense (F16 KV strict K=8 parity + Q8 KV adversarial speculative rollback)
		{
			const engQ3Q4F16 = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
				kvFormat: "f16",
				denseFormat: "q4",
				moeFormat: "q3",
				maxGlobalPositions: 64,
			});
			let f16BatchMm = 0;
			let f16WorstBatch = Number.POSITIVE_INFINITY;
			try {
				const seqToks: number[] = [];
				const seqLogits: Float32Array[] = [];
				for (let i = 0; i < 8; i++) {
					const out = await engQ3Q4F16.forwardVerifyBatch([seq12[i]!], { mode: "prefill", readLogits: true });
					seqToks.push(out.nextAnchor);
					seqLogits.push(out.logits!);
				}
				engQ3Q4F16.reset();
				const bat = await engQ3Q4F16.forwardVerifyBatch(seq12.slice(0, 8), { mode: "prefill", readLogits: true });
				const V = cfg.unpaddedVocabSize;
				f16WorstBatch = 0;
				for (let k = 0; k < 8; k++) {
					if (bat.targetTokens[k] !== seqToks[k]) f16BatchMm++;
					f16WorstBatch = Math.max(f16WorstBatch, maxAbsDiff(bat.logits!.subarray(k * V, (k + 1) * V), seqLogits[k]!));
				}
			} finally {
				engQ3Q4F16.destroy();
			}

			const engQ3Q4 = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
				kvFormat: "q8",
				denseFormat: "q4",
				moeFormat: "q3",
				maxGlobalPositions: 64,
			});
			try {
				const seqToks: number[] = [];
				const seqLogits: Float32Array[] = [];
				for (let i = 0; i < 8; i++) {
					const out = await engQ3Q4.forwardVerifyBatch([seq12[i]!], { mode: "prefill", readLogits: true });
					seqToks.push(out.nextAnchor);
					seqLogits.push(out.logits!);
				}
				engQ3Q4.reset();
				const bat = await engQ3Q4.forwardVerifyBatch(seq12.slice(0, 8), { mode: "prefill", readLogits: true });
				const V = cfg.unpaddedVocabSize;
				let q8BatchMm = 0;
				let q8WorstBatch = 0;
				for (let k = 0; k < 8; k++) {
					if (bat.targetTokens[k] !== seqToks[k]) q8BatchMm++;
					q8WorstBatch = Math.max(q8WorstBatch, maxAbsDiff(bat.logits!.subarray(k * V, (k + 1) * V), seqLogits[k]!));
				}

				// Sequential K=1 reference for 16 generated tokens after 6-token prompt
				engQ3Q4.reset();
				const p6 = seq12.slice(0, 6);
				let anchor = 0;
				for (const t of p6) {
					anchor = (await engQ3Q4.forwardVerifyBatch([t], { mode: "prefill" })).nextAnchor;
				}
				const refGen: number[] = [anchor];
				let cur = anchor;
				while (refGen.length < 16) {
					cur = (await engQ3Q4.forwardVerifyBatch([cur], { mode: "speculative" })).nextAnchor;
					refGen.push(cur);
				}

				// Speculative K=8 with alternating exact/partial/zero-accept drafts across ring wrap & 192 SConv states
				let stepIdx = 0;
				const advDrafter: InklingDrafterFn = ({ position, maxDraft }) => {
					const genOffset = position - p6.length;
					const pat = stepIdx++ % 3;
					const out: number[] = [];
					for (let j = 0; j < maxDraft; j++) {
						const truth = refGen[genOffset + 1 + j] ?? 1;
						if (pat === 0) out.push(truth);
						else if (pat === 1) out.push(j < 2 ? truth : (truth + 13) % cfg.unpaddedVocabSize);
						else out.push((truth + 29) % cfg.unpaddedVocabSize);
					}
					return out;
				};
				const specRes = await engQ3Q4.generateSpeculative(p6, 16, advDrafter, { verifyK: 8 });
				let rbMm = 0;
				for (let i = 0; i < 16; i++) {
					if (specRes.generatedTokens[i] !== refGen[i]) rbMm++;
				}
				checks.push({
					name: "q3-q4-dense-k8-and-rollback",
					pass:
						f16BatchMm === 0 &&
						Number.isFinite(f16WorstBatch) &&
						f16WorstBatch <= 1.5e-4 &&
						q8BatchMm === 0 &&
						Number.isFinite(q8WorstBatch) &&
						q8WorstBatch <= 5e-3 &&
						rbMm === 0,
					maxErr: f16WorstBatch,
					limit: 1.5e-4,
					note: `Q3+Q4: F16 KV K=8 Δ=${f16WorstBatch.toExponential(2)} (${f16BatchMm}/8 mm), Q8 KV K=8 Δ=${q8WorstBatch.toExponential(2)} (${q8BatchMm}/8 mm), rollback=${rbMm}/16 mm (${specRes.steps} steps, ${specRes.totalAccepted}/${specRes.totalDrafted} accepted)`,
				});
			} finally {
				engQ3Q4.destroy();
			}
		}

		// 24. HTTP 206 per-layer streaming Q3_G64 peak-VRAM bound, resident drop, bit-exactness vs in-memory, & drafter bindings
		{
			const urls = {
				safetensorsUrl: "./fixture/model.safetensors",
				configUrl: "./fixture/config.json",
				quantConfigUrl: "./fixture/hf_quant_config.json",
			};
			const engNativeBf16 = await InklingSpecEngine.fromUrl(device, urls, {
				kvFormat: "f16",
				denseFormat: "bf16",
				moeFormat: "native",
				maxGlobalPositions: 64,
				useOpfsCache: false,
			});
			const engQ3Bf16 = await InklingSpecEngine.fromUrl(device, urls, {
				kvFormat: "f16",
				denseFormat: "bf16",
				moeFormat: "q3",
				maxGlobalPositions: 64,
				useOpfsCache: false,
			});
			const engQ3Q4Rel = await InklingSpecEngine.fromUrl(device, urls, {
				kvFormat: "f16",
				denseFormat: "q4",
				moeFormat: "q3",
				releaseQuantizedSources: true,
				maxGlobalPositions: 64,
				useOpfsCache: false,
			});
			const engQ3Q4Keep = await InklingSpecEngine.fromUrl(device, urls, {
				kvFormat: "f16",
				denseFormat: "q4",
				moeFormat: "q3",
				releaseQuantizedSources: false,
				maxGlobalPositions: 64,
				useOpfsCache: false,
			});
			const engQ3Q4Mem = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
				kvFormat: "f16",
				denseFormat: "q4",
				moeFormat: "q3",
				maxGlobalPositions: 64,
			});
			let nativeRes = 0;
			let q3Bf16Res = 0;
			let q3Bf16Peak = 0;
			let q3Q4RelRes = 0;
			let q3Q4KeepRes = 0;
			let relSourceBytes = 0;
			let requantMs = 0;
			let bindingsOk = false;
			let peakDestroyedGuardOk = false;
			let logitDiff = Number.POSITIVE_INFINITY;
			try {
				nativeRes = engNativeBf16.residentGpuBufferBytes;
				q3Bf16Res = engQ3Bf16.residentGpuBufferBytes;
				q3Bf16Peak = engQ3Bf16.peakGpuBufferBytes;
				q3Q4RelRes = engQ3Q4Rel.residentGpuBufferBytes;
				q3Q4KeepRes = engQ3Q4Keep.residentGpuBufferBytes;
				relSourceBytes = engQ3Q4Rel.releasedSourceBytes;
				requantMs = engQ3Q4Rel.expertRequantMs;

				const bRel = engQ3Q4Rel.getDrafterWeightBindings();
				const bKeep = engQ3Q4Keep.getDrafterWeightBindings();
				bindingsOk =
					bRel.embed.size > 0 &&
					bRel.unembed === undefined &&
					bKeep.embed.size === bRel.embed.size &&
					bKeep.unembed !== undefined &&
					bKeep.unembed.size > 0;

				const outUrl = await engQ3Q4Rel.forwardVerifyBatch(seq12.slice(0, 4), { mode: "prefill", readLogits: true });
				const outMem = await engQ3Q4Mem.forwardVerifyBatch(seq12.slice(0, 4), { mode: "prefill", readLogits: true });
				logitDiff = maxAbsDiff(outUrl.logits!, outMem.logits!);
			} finally {
				engNativeBf16.destroy();
				engQ3Bf16.destroy();
				engQ3Q4Rel.destroy();
				engQ3Q4Keep.destroy();
				engQ3Q4Mem.destroy();
			}
			try {
				void engQ3Q4Rel.peakGpuBufferBytes;
			} catch {
				peakDestroyedGuardOk = true;
			}
			// Staging overhead for 1-tensor-at-a-time streaming is ~278 KiB (< 512 KiB), vs 6.04 MiB for all 24 raw layers.
			const stagingOverhead = q3Bf16Peak - q3Bf16Res;
			const memOk =
				q3Bf16Res < nativeRes &&
				stagingOverhead > 0 &&
				stagingOverhead < 512 * 1024 &&
				q3Q4RelRes < q3Q4KeepRes &&
				q3Q4RelRes < q3Bf16Res &&
				relSourceBytes > 0;
			checks.push({
				name: "q3-fromUrl-streaming-peak-and-bindings",
				pass: memOk && bindingsOk && peakDestroyedGuardOk && logitDiff === 0,
				maxErr: logitDiff,
				limit: 0,
				note: `BF16+native=${(nativeRes / 1048576).toFixed(2)} -> BF16+Q3=${(q3Bf16Res / 1048576).toFixed(2)} (staging +${(stagingOverhead / 1024).toFixed(0)} KiB) -> Q4+Q3=${(q3Q4RelRes / 1048576).toFixed(2)} MiB, requant=${requantMs.toFixed(1)}ms, bindingsOk=${bindingsOk}, peakGuard=${peakDestroyedGuardOk}, Δ=${logitDiff.toExponential(1)}`,
			});
		}

		// 25. Q3_G64 portable workgroup fallback (wg8) vs subgroup shuffle (sg8) parity over K=8 & 48 visits
		{
			const engSg8 = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
				kvFormat: "f16",
				denseFormat: "bf16",
				moeFormat: "q3",
				forceWorkgroupFallback: false,
				maxGlobalPositions: 64,
			});
			const engWg8 = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
				kvFormat: "f16",
				denseFormat: "bf16",
				moeFormat: "q3",
				forceWorkgroupFallback: true,
				maxGlobalPositions: 64,
			});
			try {
				const outSg = await engSg8.forwardVerifyBatch(seq12.slice(0, 8), { mode: "prefill", readLogits: true });
				const outWg = await engWg8.forwardVerifyBatch(seq12.slice(0, 8), { mode: "prefill", readLogits: true });
				const diff = maxAbsDiff(outSg.logits!, outWg.logits!);
				let mm = 0;
				for (let k = 0; k < 8; k++) {
					if (outSg.targetTokens[k] !== outWg.targetTokens[k]) mm++;
				}
				checks.push({
					name: "q3-moe-wg8-fallback-parity",
					pass: mm === 0 && Number.isFinite(diff) && diff <= 2e-5,
					maxErr: diff,
					limit: 2e-5,
					note: `Q3_G64 wg8 vs sg8 K=8 across 48 visits: maxErr=${diff.toExponential(2)}, mm=${mm}/8`,
				});
			} finally {
				engSg8.destroy();
				engWg8.destroy();
			}
		}

		// 26. Q3_G64 fail-closed option & 128-alignment validation guards (zero GPU leaks)
		{
			let groupedRejected = false;
			let unknownFmtRejected = false;
			let alignRejected = false;
			try {
				const bad = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
					moeFormat: "q3",
					moeKernel: "grouped",
				});
				bad.destroy();
			} catch (err) {
				groupedRejected = err instanceof RangeError;
			}
			try {
				const bad = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
					moeFormat: "q2" as InklingSpecMoeFormat,
				});
				bad.destroy();
			} catch (err) {
				unknownFmtRejected = err instanceof RangeError;
			}
			try {
				const bad = InklingSpecEngine.fromSafetensorsBuffer(
					device,
					built.safetensorsBytes,
					{ ...cfg, intermediateSize: 64 },
					built.hfQuantConfigJson,
					{ moeFormat: "q3" },
				);
				bad.destroy();
			} catch (err) {
				alignRejected = err instanceof RangeError;
			}
			const allOk = groupedRejected && unknownFmtRejected && alignRejected;
			checks.push({
				name: "q3-moe-validation-guards",
				pass: allOk,
				maxErr: allOk ? 0 : 1,
				limit: 0,
				note: `groupedRejected=${groupedRejected}, unknownFmtRejected=${unknownFmtRejected}, align64Rejected=${alignRejected}`,
			});
		}

		// 27. Zero-copy 6/8-way fused attention projections (Q4/Q6/Q8): 0.00e+0 bit-exact vs unfused at K=1/4/8 + rollback & 304 -> 48 dispatch cut
		{
			let worstDiff = 0;
			let tokMm = 0;
			let dispatchesOk = true;
			let fusedAttnDispatches = 0;
			let unfusedAttnDispatches = 0;
			for (const fmt of ["q4", "q6", "q8"] as const) {
				const engFused = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
					kvFormat: "f16",
					denseFormat: fmt,
					fuseAttnProjections: true,
					maxGlobalPositions: 64,
				});
				const engUnfused = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
					kvFormat: "f16",
					denseFormat: fmt,
					fuseAttnProjections: false,
					maxGlobalPositions: 64,
				});
				try {
					const expectedUnfused = engFused.schedule.reduce((a, s) => a + (s.isSliding ? 6 : 8), 0);
					const expectedFused = engFused.schedule.length;
					if (!engFused.fuseAttnProjections || engUnfused.fuseAttnProjections) dispatchesOk = false;

					for (const batch of [seq12.slice(0, 1), seq12.slice(0, 4), seq12.slice(0, 8)]) {
						engFused.reset();
						engUnfused.reset();
						const outF = await engFused.forwardVerifyBatch(batch, { mode: "prefill", readLogits: true });
						const outU = await engUnfused.forwardVerifyBatch(batch, { mode: "prefill", readLogits: true });
						fusedAttnDispatches = engFused.lastVerifyAttnGemmDispatches;
						unfusedAttnDispatches = engUnfused.lastVerifyAttnGemmDispatches;
						if (fusedAttnDispatches !== expectedFused || unfusedAttnDispatches !== expectedUnfused) {
							dispatchesOk = false;
						}
						worstDiff = Math.max(worstDiff, maxAbsDiff(outF.logits!, outU.logits!));
						for (let k = 0; k < batch.length; k++) {
							if (outF.targetTokens[k] !== outU.targetTokens[k]) tokMm++;
						}
					}

					// Speculative step with partial-accept rollback across sliding ring wrap & 192 SConv states (K=8)
					const specIn = [seq12[8]!, seq12[9]!, 77, 13, 99, 4, 180, 2];
					const spF = await engFused.forwardVerifyBatch(specIn, { mode: "speculative", readLogits: true });
					const spU = await engUnfused.forwardVerifyBatch(specIn, { mode: "speculative", readLogits: true });
					worstDiff = Math.max(worstDiff, maxAbsDiff(spF.logits!, spU.logits!));
					if (spF.accepted !== spU.accepted || spF.committed !== spU.committed || spF.nextAnchor !== spU.nextAnchor) {
						tokMm++;
					}
					// Follow-up K=4 verify step to prove committed KV + 192 SConv states stay bit-exact post-rollback
					const postIn = [spF.nextAnchor, 5, 19, 42];
					const postF = await engFused.forwardVerifyBatch(postIn, { mode: "speculative", readLogits: true });
					const postU = await engUnfused.forwardVerifyBatch(postIn, { mode: "speculative", readLogits: true });
					worstDiff = Math.max(worstDiff, maxAbsDiff(postF.logits!, postU.logits!));
					if (postF.nextAnchor !== postU.nextAnchor) tokMm++;
				} finally {
					engFused.destroy();
					engUnfused.destroy();
				}
			}
			checks.push({
				name: "fused-attn-q4-q6-q8-bit-exact-and-dispatch-cut",
				pass: dispatchesOk && tokMm === 0 && worstDiff === 0,
				maxErr: worstDiff,
				limit: 0,
				note: `Q4/Q6/Q8 fused vs unfused (K=1/4/8 + rollback): attn dispatches ${unfusedAttnDispatches} -> ${fusedAttnDispatches} (-${unfusedAttnDispatches - fusedAttnDispatches}), tokMm=${tokMm}, maxErr=${worstDiff.toExponential(1)}`,
			});
		}

		// 28. Single-pass compute (49 -> 1 main verify pass / 50 -> 2 whole non-profiled call): 0.00e+0 bit-exact vs 49-pass split
		{
			let worstDiff = 0;
			let tokMm = 0;
			let bitExact = true;
			const compareLogits = (a: Float32Array, b: Float32Array) => {
				worstDiff = Math.max(worstDiff, maxAbsDiff(a, b));
				const lhs = new Uint32Array(a.buffer, a.byteOffset, a.length);
				const rhs = new Uint32Array(b.buffer, b.byteOffset, b.length);
				bitExact &&= lhs.length === rhs.length && lhs.every((bits, i) => bits === rhs[i]);
			};
			let countsOk = true;
			let baseMainP = 0, optMainP = 0, baseTotP = 0, optTotP = 0;
			for (const moeFmt of ["native", "q3"] as const) {
				const engOpt = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
					kvFormat: "f16",
					denseFormat: "q4",
					moeKernel: "kstep",
					moeFormat: moeFmt,
					singlePass: true,
					maxGlobalPositions: 64,
				});
				const engBase = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
					kvFormat: "f16",
					denseFormat: "q4",
					moeKernel: "kstep",
					moeFormat: moeFmt,
					singlePass: false,
					maxGlobalPositions: 64,
				});
				try {
					const totalV = engOpt.schedule.length;
					for (const batch of [seq12.slice(0, 1), seq12.slice(0, 3), seq12.slice(0, 4), seq12.slice(0, 8)]) {
						engOpt.reset();
						engBase.reset();
						const outO = await engOpt.forwardVerifyBatch(batch, { mode: "prefill", readLogits: true });
						const outB = await engBase.forwardVerifyBatch(batch, { mode: "prefill", readLogits: true });
						baseMainP = engBase.lastVerifyMainComputePasses;
						optMainP = engOpt.lastVerifyMainComputePasses;
						baseTotP = engBase.lastVerifyComputePasses;
						optTotP = engOpt.lastVerifyComputePasses;
						if (baseMainP !== totalV + 1 || optMainP !== 1 || baseTotP !== totalV + 2 || optTotP !== 2) {
							countsOk = false;
						}
						compareLogits(outO.logits!, outB.logits!);
						for (let k = 0; k < batch.length; k++) {
							if (outO.targetTokens[k] !== outB.targetTokens[k]) tokMm++;
						}
					}
					const specIn = [seq12[8]!, seq12[9]!, 77, 13, 99, 4, 180, 2];
					const spO = await engOpt.forwardVerifyBatch(specIn, { mode: "speculative", readLogits: true });
					const spB = await engBase.forwardVerifyBatch(specIn, { mode: "speculative", readLogits: true });
					compareLogits(spO.logits!, spB.logits!);
					if (spO.accepted !== spB.accepted || spO.committed !== spB.committed || spO.nextAnchor !== spB.nextAnchor) tokMm++;
					const postIn = [spO.nextAnchor, 5, 19, 42];
					const pO = await engOpt.forwardVerifyBatch(postIn, { mode: "speculative", readLogits: true });
					const pB = await engBase.forwardVerifyBatch(postIn, { mode: "speculative", readLogits: true });
					compareLogits(pO.logits!, pB.logits!);
					if (pO.nextAnchor !== pB.nextAnchor) tokMm++;
					const prof = await engOpt.forwardVerifyBatch([pO.nextAnchor, 7], { mode: "speculative", profileStages: true });
					if (device.features.has("timestamp-query")) {
						const moeMs = prof.stageGpuMs?.moe;
						if (moeMs === undefined || !Number.isFinite(moeMs) || moeMs < 0 ||
							engOpt.lastVerifyComputePasses <= 2) countsOk = false;
					}
				} finally {
					engOpt.destroy();
					engBase.destroy();
				}
			}
			checks.push({
				name: "single-pass-bit-exact-parity",
				pass: countsOk && bitExact && tokMm === 0 && worstDiff === 0,
				maxErr: worstDiff,
				limit: 0,
				note: `native+q3 K=1/3/4/8+rollback: mainPasses ${baseMainP}->${optMainP}, totalPasses ${baseTotP}->${optTotP}, tokMm=${tokMm}, bitExact=${bitExact}, maxErr=${worstDiff.toExponential(1)}`,
			});
		}

		// 29. Pre-baked zero-alloc verify plan (650+ -> 2 writeBuffers, 0 bg lookups on replay) + chunk-crossing + readGpuMs=false: Uint32 bit-exact
		{
			let worstDiff = 0;
			let bitExact = true;
			let tokMm = 0;
			let telemetryOk = true;
			let legWb = 0, optWb = 0, legBg = 0, optBg = 0;
			const compareWords = (a: Float32Array, b: Float32Array) => {
				worstDiff = Math.max(worstDiff, maxAbsDiff(a, b));
				const ua = new Uint32Array(a.buffer, a.byteOffset, a.length);
				const ub = new Uint32Array(b.buffer, b.byteOffset, b.length);
				if (ua.length !== ub.length) { bitExact = false; return; }
				for (let i = 0; i < ua.length; i++) {
					if (ua[i] !== ub[i]) { bitExact = false; break; }
				}
			};
			for (const moeFmt of ["native", "q3"] as const) {
				const engOpt = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
					kvFormat: "f16",
					denseFormat: "q4",
					moeKernel: "kstep",
					moeFormat: moeFmt,
					singlePass: true,
					useBakedPlan: true,
					maxGlobalPositions: 128,
				});
				const engLeg = InklingSpecEngine.fromSafetensorsBuffer(device, built.safetensorsBytes, cfg, built.hfQuantConfigJson, {
					kvFormat: "f16",
					denseFormat: "q4",
					moeKernel: "kstep",
					moeFormat: moeFmt,
					singlePass: true,
					useBakedPlan: false,
					maxGlobalPositions: 128,
				});
				try {
					for (const batch of [seq12.slice(0, 1), seq12.slice(0, 3), seq12.slice(0, 4), seq12.slice(0, 8)]) {
						engOpt.reset();
						engLeg.reset();
						await engOpt.forwardVerifyBatch(batch, { mode: "prefill" });
						await engLeg.forwardVerifyBatch(batch, { mode: "prefill" });
						const o2 = await engOpt.forwardVerifyBatch(batch, { mode: "prefill", readLogits: true });
						const l2 = await engLeg.forwardVerifyBatch(batch, { mode: "prefill", readLogits: true });
						legWb = engLeg.lastVerifyWriteBuffers;
						optWb = engOpt.lastVerifyWriteBuffers;
						legBg = engLeg.lastVerifyBgLookups;
						optBg = engOpt.lastVerifyBgLookups;
						if (!engOpt.lastVerifyPlanHit || optWb !== 2 || optBg !== 0 || legWb < 194 || legBg < 500) {
							telemetryOk = false;
						}
						compareWords(o2.logits!, l2.logits!);
						for (let k = 0; k < batch.length; k++) {
							if (o2.targetTokens[k] !== l2.targetTokens[k]) tokMm++;
						}
					}
					// Cross CHUNK=64 boundary (seqLen 1..64 -> 65..68) using replayed K=4 plan so dynY switches 1->2 chunks
					engOpt.reset();
					engLeg.reset();
					const chunkBatch = [seq12[0]!, seq12[1]!, seq12[2]!, seq12[3]!];
					for (let step = 0; step < 17; step++) {
						const needLogits = step === 16;
						const oC = await engOpt.forwardVerifyBatch(chunkBatch, { mode: "prefill", readLogits: needLogits });
						const lC = await engLeg.forwardVerifyBatch(chunkBatch, { mode: "prefill", readLogits: needLogits });
						if (!engOpt.lastVerifyPlanHit || engOpt.lastVerifyWriteBuffers !== 2 || engOpt.lastVerifyBgLookups !== 0) {
							telemetryOk = false;
						}
						if (needLogits) {
							compareWords(oC.logits!, lC.logits!);
							for (let k = 0; k < 4; k++) if (oC.targetTokens[k] !== lC.targetTokens[k]) tokMm++;
						}
					}
					// Speculative rollback + follow-up with readGpuMs=false
					const spIn = [seq12[4]!, seq12[5]!, 77, 13];
					const spO = await engOpt.forwardVerifyBatch(spIn, { mode: "speculative", readLogits: true, readGpuMs: false });
					const spL = await engLeg.forwardVerifyBatch(spIn, { mode: "speculative", readLogits: true });
					if (spO.gpuMs !== null || !engOpt.lastVerifyPlanHit || engOpt.lastVerifyWriteBuffers !== 2) {
						telemetryOk = false;
					}
					compareWords(spO.logits!, spL.logits!);
					if (spO.accepted !== spL.accepted || spO.committed !== spL.committed || spO.nextAnchor !== spL.nextAnchor) tokMm++;
					const nxtIn = [spO.nextAnchor, 9, 27, 61];
					const nO = await engOpt.forwardVerifyBatch(nxtIn, { mode: "speculative", readLogits: true });
					const nL = await engLeg.forwardVerifyBatch(nxtIn, { mode: "speculative", readLogits: true });
					compareWords(nO.logits!, nL.logits!);
					if (nO.nextAnchor !== nL.nextAnchor) tokMm++;
				} finally {
					engOpt.destroy();
					engLeg.destroy();
				}
			}
			checks.push({
				name: "baked-plan-bit-exact-and-ipc-cut",
				pass: telemetryOk && bitExact && tokMm === 0 && worstDiff === 0,
				maxErr: worstDiff,
				limit: 0,
				note: `native+q3 K=1/3/4/8+chunk68+rollback: writeBufs ${legWb}->${optWb}, bgLookups ${legBg}->${optBg}, bitExact=${bitExact}, tokMm=${tokMm}, maxErr=${worstDiff.toExponential(1)}`,
			});
		}

		// --- Part 2: Full-Dimension (H=2304, I=1152, E=128, V=201024, 48 visits) Timing Sweep ---
		// Derived from separate component medians in art_c1882d8e0b (context write + 3 drafter layers); no drafter
		// runs in this bench and draft acceptance is not measured, so every tok/s figure below is a projection.
		const qs = new URLSearchParams(location.search);
		const parityOnly = qs.get("parityOnly") === "1";
		const fusedAB = qs.get("fusedAB") === "1";
		const bakedPlanAB = qs.get("bakedPlanAB") === "1";
		const DRAFTER_OVERHEAD_MS = 2.6;
		const timingConfigs: {
			label: string;
			kvFormat: "f16" | "q8";
			denseFormat: InklingSpecDenseFormat;
			moeKernel: InklingSpecMoeKernel;
			moeFormat: InklingSpecMoeFormat;
			fuseAttnProjections?: boolean;
		}[] = parityOnly || bakedPlanAB
			? []
			: fusedAB
				? [
						{ label: "F16 KV · Q4 · kstep(M8) · Unfused", kvFormat: "f16", denseFormat: "q4", moeKernel: "kstep", moeFormat: "native", fuseAttnProjections: false },
						{ label: "F16 KV · Q4 · kstep(M8) · Fused 6/8-way", kvFormat: "f16", denseFormat: "q4", moeKernel: "kstep", moeFormat: "native", fuseAttnProjections: true },
					]
				: [
						{ label: "F16 KV · BF16 · grouped", kvFormat: "f16", denseFormat: "bf16", moeKernel: "grouped", moeFormat: "native" },
						{ label: "F16 KV · Q4 · kstep(M8)", kvFormat: "f16", denseFormat: "q4", moeKernel: "kstep", moeFormat: "native" },
						{ label: "Q8 KV · Q4 · kstep(M8)", kvFormat: "q8", denseFormat: "q4", moeKernel: "kstep", moeFormat: "native" },
						{ label: "F16 KV · Q4 · Q3 MoE(M8)", kvFormat: "f16", denseFormat: "q4", moeKernel: "kstep", moeFormat: "q3" },
					];
		for (const tc of timingConfigs) {
			progress(`4/4 Parity ${checks.filter((c) => c.pass).length}/${checks.length}; running full-dim timing (${tc.label})...`);
			const rig = InklingSpecEngine.createFullDimTimingRig(device, {
				kvFormat: tc.kvFormat,
				denseFormat: tc.denseFormat,
				moeKernel: tc.moeKernel,
				moeFormat: tc.moeFormat,
				fuseAttnProjections: tc.fuseAttnProjections,
				maxGlobalPositions: 256,
			});
			try {
				for (const K of [1, 4, 8]) {
					rig.reset();
					// Prefill 32 tokens first so attention spans a realistic cached context
					for (let p = 0; p < 32; p += 8) {
						await rig.forwardVerifyBatch([1, 2, 3, 4, 5, 6, 7, 8], { mode: "prefill" });
					}
					const batch = Array.from({ length: K }, (_, i) => (i * 17 + 5) % 200000);
					// Warmup
					await rig.forwardVerifyBatch(batch, { mode: "speculative" });

					const gpuSamples: number[] = [];
					const wallSamples: number[] = [];
					for (let r = 0; r < 5; r++) {
						const out = await rig.forwardVerifyBatch(batch, { mode: "speculative" });
						if (out.gpuMs !== null && Number.isFinite(out.gpuMs) && out.gpuMs >= 0) gpuSamples.push(out.gpuMs);
						wallSamples.push(out.wallMs);
					}
					const timing = gpuSamples.length > 0 ? "gpu" : "wall";
					const medGpu = gpuSamples.length > 0 ? median(gpuSamples) : median(wallSamples);
					const minGpu = gpuSamples.length > 0 ? minOf(gpuSamples) : minOf(wallSamples);
					const medWall = median(wallSamples);
					let attnDenseGpuMs: number | null | undefined;
					let attnGemmDispatches: number | undefined;
					if (fusedAB) {
						const prof = await rig.forwardVerifyBatch(batch, { mode: "speculative", profileStages: true });
						attnDenseGpuMs =
							prof.stageGpuMs?.attnDense !== undefined ? Number(prof.stageGpuMs.attnDense.toFixed(2)) : null;
						attnGemmDispatches = rig.lastVerifyAttnGemmDispatches;
					}
					fullDim.push({
						configLabel: tc.label,
						kvFormat: tc.kvFormat,
						denseFormat: tc.denseFormat,
						moeKernel: tc.moeKernel,
						moeFormat: tc.moeFormat,
						K,
						timing,
						medGpuMs: Number(medGpu.toFixed(2)),
						minGpuMs: Number(minGpu.toFixed(2)),
						medWallMs: Number(medWall.toFixed(2)),
						msPerTok: Number((medGpu / K).toFixed(2)),
						tokPerSecAllAccept: Number(((K * 1000) / (medGpu + (K > 1 ? DRAFTER_OVERHEAD_MS : 0))).toFixed(1)),
						tokPerSec6PerStep: K >= 6 ? Number(((6 * 1000) / (medGpu + DRAFTER_OVERHEAD_MS)).toFixed(1)) : null,
						tokPerSec7PerStep: K >= 7 ? Number(((7 * 1000) / (medGpu + DRAFTER_OVERHEAD_MS)).toFixed(1)) : null,
						...(fusedAB ? { attnDenseGpuMs, attnGemmDispatches } : {}),
					});
				}
			} finally {
				rig.destroy();
			}
		}
		if (bakedPlanAB) {
			progress("4/4 Running zero-reload Williams 4x4 bakedPlan A/B (Q4+Q3, K=1,3,4,8)...");
			const convMed = (xs: number[]) => {
				const s = [...xs].sort((a, b) => a - b);
				const m = s.length >> 1;
				return s.length % 2 === 1 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
			};
			const geo = (xs: number[]) => Math.exp(xs.reduce((a, v) => a + Math.log(v), 0) / xs.length);
			const williams = [
				[0, 1, 3, 2],
				[1, 2, 0, 3],
				[2, 3, 1, 0],
				[3, 0, 2, 1],
			];
			const armNames = ["legacy", "baked_ts", "baked_nots", "legacy_rep"] as const;
			const rig = InklingSpecEngine.createFullDimTimingRig(device, {
				kvFormat: "f16",
				denseFormat: "q4",
				moeKernel: "kstep",
				moeFormat: "q3",
				singlePass: true,
				useBakedPlan: true,
				maxGlobalPositions: 256,
			});
			try {
				for (const K of [1, 3, 4, 8]) {
					progress(`4/4 bakedPlan Williams 4x4 (K=${K})...`);
					rig.reset();
					for (let p = 0; p < 32; p += 8) {
						await rig.forwardVerifyBatch([1, 2, 3, 4, 5, 6, 7, 8], { mode: "prefill" });
					}
					const batch = Array.from({ length: K }, (_, i) => (i * 17 + 5) % 200000);
					rig.useBakedPlan = true;
					await rig.forwardVerifyBatch(batch, { mode: "speculative" });
					await rig.forwardVerifyBatch(batch, { mode: "speculative" });
					rig.useBakedPlan = false;
					await rig.forwardVerifyBatch(batch, { mode: "speculative" });
					const legacyTelemetry = { writeBuffers: rig.lastVerifyWriteBuffers, bgLookups: rig.lastVerifyBgLookups };
					rig.useBakedPlan = true;
					await rig.forwardVerifyBatch(batch, { mode: "speculative" });
					const bakedTelemetry = { writeBuffers: rig.lastVerifyWriteBuffers, bgLookups: rig.lastVerifyBgLookups, planHit: rig.lastVerifyPlanHit };

					const rawGpu: Record<string, number[]> = Object.fromEntries(armNames.map((n) => [n, []]));
					const rawWall: Record<string, number[]> = Object.fromEntries(armNames.map((n) => [n, []]));
					const wallRatios: Record<string, number[]> = { baked_ts: [], baked_nots: [], legacy_rep: [] };
					const gpuRatios: Record<string, number[]> = { baked_ts: [], legacy_rep: [] };

					for (let cyc = 0; cyc < 3; cyc++) {
						for (const rot of williams) {
							rig.reset();
							for (let p = 0; p < 32; p += 8) {
								rig.useBakedPlan = true;
								await rig.forwardVerifyBatch([1, 2, 3, 4, 5, 6, 7, 8], { mode: "prefill", readGpuMs: false });
							}
							const bWall: Record<string, number> = {};
							const bGpu: Record<string, number> = {};
							for (const idx of rot) {
								const arm = armNames[idx]!;
								rig.useBakedPlan = arm === "baked_ts" || arm === "baked_nots";
								const out = await rig.forwardVerifyBatch(batch, {
									mode: "speculative",
									readGpuMs: arm !== "baked_nots",
								});
								bWall[arm] = out.wallMs;
								rawWall[arm]!.push(Number(out.wallMs.toFixed(3)));
								if (out.gpuMs !== null) {
									bGpu[arm] = out.gpuMs;
									rawGpu[arm]!.push(Number(out.gpuMs.toFixed(3)));
								}
							}
							wallRatios.baked_ts!.push(bWall.legacy! / bWall.baked_ts!);
							wallRatios.baked_nots!.push(bWall.legacy! / bWall.baked_nots!);
							wallRatios.legacy_rep!.push(bWall.legacy! / bWall.legacy_rep!);
							if (bGpu.legacy && bGpu.baked_ts) gpuRatios.baked_ts!.push(bGpu.legacy / bGpu.baked_ts);
							if (bGpu.legacy && bGpu.legacy_rep) gpuRatios.legacy_rep!.push(bGpu.legacy / bGpu.legacy_rep);
						}
					}
					bakedPlanABResults[`K${K}`] = {
						blocks: 12,
						legacyTelemetry,
						bakedTelemetry,
						wallConvMedMs: Object.fromEntries(armNames.map((n) => [n, Number(convMed(rawWall[n]!).toFixed(3))])),
						gpuConvMedMs: Object.fromEntries(
							["legacy", "baked_ts", "legacy_rep"].map((n) => [n, rawGpu[n]!.length ? Number(convMed(rawGpu[n]!).toFixed(3)) : null]),
						),
						wallPairedGeomean: {
							baked_ts_vs_legacy: Number(geo(wallRatios.baked_ts!).toFixed(4)),
							baked_nots_vs_legacy: Number(geo(wallRatios.baked_nots!).toFixed(4)),
							legacy_rep_vs_legacy: Number(geo(wallRatios.legacy_rep!).toFixed(4)),
						},
						wallPairedMed: {
							baked_ts_vs_legacy: Number(convMed(wallRatios.baked_ts!).toFixed(4)),
							baked_nots_vs_legacy: Number(convMed(wallRatios.baked_nots!).toFixed(4)),
							legacy_rep_vs_legacy: Number(convMed(wallRatios.legacy_rep!).toFixed(4)),
						},
						gpuPairedGeomean: {
							baked_ts_vs_legacy: gpuRatios.baked_ts!.length ? Number(geo(gpuRatios.baked_ts!).toFixed(4)) : null,
							legacy_rep_vs_legacy: gpuRatios.legacy_rep!.length ? Number(geo(gpuRatios.legacy_rep!).toFixed(4)) : null,
						},
						rawWallMs: rawWall,
						rawGpuMs: rawGpu,
					};
				}
			} finally {
				rig.destroy();
			}
		}
	} catch (err) {
		const msg = err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err);
		await new Promise((r) => setTimeout(r, 100));
		app.textContent = `ERROR: ${msg}\nLOST: ${lostReason}\nGPU_ERRORS: ${gpuErrors.join(" | ")}`;
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({ ok: false, error: msg, lostReason, gpuErrors, checks }),
		}).catch(() => {});
		return;
	} finally {
		for (let i = 0; i < 3; i++) {
			const error = await device.popErrorScope();
			if (error) gpuErrors.push(error.message);
		}
		device.destroy();
		devicesDestroyed++;
	}

	const ok = checks.length === 29 && checks.every((c) => c.pass) && gpuErrors.length === 0 && devicesCreated === devicesDestroyed;
	const payload = {
		ok,
		adapter: adapterLabel,
		gpuLifecycle: { devicesCreated, devicesDestroyed },
		gpuErrors,
		checksPassed: checks.filter((c) => c.pass).length,
		checksTotal: checks.length,
		checks,
		opfsNote,
		fullDim,
		...(Object.keys(bakedPlanABResults).length > 0 ? { bakedPlanAB: bakedPlanABResults } : {}),
	};
	renderReport(app, { ok, adapter: adapterLabel, devicesCreated, devicesDestroyed, gpuErrors, checks, fullDim, opfsNote });
	await fetch("./api/result", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(payload),
	});
}

void main().catch(async (err) => {
	const msg = err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err);
	const app = document.getElementById("app");
	if (app) app.textContent = `ERROR: ${msg}`;
	await fetch("./api/result", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ ok: false, error: msg }),
	}).catch(() => {});
});
