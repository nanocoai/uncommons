// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU 10-check parity & paired interleaved 48-visit A/B benchmark
// for `InklingPrefillEngine` (single-pass batched T-token prompt prefill) vs landed
// serial `InklingRealEngine.prefill()` and `InklingRealCpuReference`.

import {
	InklingPrefillEngine,
	groupedMoeTile4Backend,
	prefillMoeTile16Backend,
} from "./inkling-prefill-engine.ts";
import { InklingRealEngine } from "./inkling-real-engine.ts";
import {
	InklingRealCpuReference,
	buildSyntheticInklingCheckpoint,
	type InklingStepOutput,
} from "./inkling-real-reference.ts";
import { INKLING_PARITY_48_CONFIG, type InklingRealConfig } from "./inkling-real-types.ts";

interface ParityCheck {
	name: string;
	pass: boolean;
	detail: string;
}

interface BenchRow {
	model: string;
	T: number;
	chunks: number;
	serialWallMs: number;
	m4WallMs: number;
	m4GpuMs: number | null;
	m16WallMs: number;
	m16GpuMs: number | null;
	speedupWallVsSerial: number;
	speedupM16VsM4Gpu: number | null;
	prefillTokPerSecWall: number;
	prefillTokPerSecGpu: number | null;
	greedyMatch: boolean;
	maxLogitDiff: number;
	verifiedValues: number;
	maxRepeatLogitDiff: number;
	maxRepeatTapDiff: number;
	rawRounds: Record<string, number | null>[];
}

interface BenchReport {
	ok: boolean;
	adapter: string;
	features: string[];
	timestampQuery: boolean;
	devicesCreated: number;
	devicesDestroyed: number;
	gpuErrors: string[];
	parityPassed: number;
	parityTotal: number;
	parityChecks: ParityCheck[];
	benchmarks: BenchRow[];
	bestSpeedupWall: number;
	bestM16VsM4Gpu: number | null;
	bestTokPerSecWall: number;
	bestTokPerSecGpu: number | null;
	notes: string;
	error?: string;
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	const m = s.length >> 1;
	return s.length % 2 === 1 ? s[m]! : 0.5 * (s[m - 1]! + s[m]!);
}

function maxDiff(a: Float32Array, b: Float32Array): { maxAbs: number; maxRel: number } {
	if (a.length !== b.length) throw new RangeError(`Length mismatch ${a.length} vs ${b.length}`);
	let maxAbs = 0;
	let maxRel = 0;
	for (let i = 0; i < a.length; i++) {
		const av = a[i]!;
		const bv = b[i]!;
		if (!Number.isFinite(av) || !Number.isFinite(bv)) return { maxAbs: Infinity, maxRel: Infinity };
		const d = Math.abs(av - bv);
		if (d > maxAbs) maxAbs = d;
		const denom = Math.max(1e-3, Math.abs(bv));
		const r = d / denom;
		if (r > maxRel) maxRel = r;
	}
	return { maxAbs, maxRel };
}

function maxTapDiff(a: Map<number, Float32Array>, b: Map<number, Float32Array>, visits: number[]): number {
	let worst = 0;
	for (const v of visits) {
		const ta = a.get(v);
		const tb = b.get(v);
		if (!ta || !tb) return Infinity;
		const d = maxDiff(ta, tb).maxAbs;
		if (d > worst) worst = d;
	}
	return worst;
}

function makeTokens(count: number, vocab: number, seed: number): number[] {
	let x = seed >>> 0;
	const out: number[] = [];
	for (let i = 0; i < count; i++) {
		x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
		out.push(x % vocab);
	}
	return out;
}

function runCpuSequence(ref: InklingRealCpuReference, tokens: number[], taps?: number[]): InklingStepOutput {
	let last!: InklingStepOutput;
	for (let i = 0; i < tokens.length; i++) {
		last = ref.forwardToken(tokens[i]!, i === tokens.length - 1 ? taps : []);
	}
	return last;
}

function el(tag: string, cls?: string, text?: string): HTMLElement {
	const node = document.createElement(tag);
	if (cls) node.className = cls;
	if (text !== undefined) node.textContent = text;
	return node;
}

function renderReport(r: BenchReport): void {
	const root = document.getElementById("app");
	if (!root) return;
	root.textContent = "";

	root.appendChild(el("h1", "", "Inkling 2 Mini — Single-Pass 48-Visit Batched T-Token Prompt Prefill Engine"));
	const subText = r.error
		? `ERROR: ${r.error}`
		: `${r.adapter} · single compute pass/chunk (48 visits, TILE_M=16 NVFP4/MXFP8 MoE + FlashAttention-2 + 2D BF16 GEMM) · GPUDevice ${r.devicesDestroyed}/${r.devicesCreated} · ${r.gpuErrors.length} GPU errors`;
	root.appendChild(el("div", r.ok ? "sub" : "sub fail", subText));

	const cards = el("div", "cards");
	const addCard = (label: string, val: string, detail: string, good?: boolean) => {
		const c = el("div", "card");
		c.appendChild(el("div", "label", label));
		c.appendChild(el("div", good === undefined ? "val" : good ? "val ok" : "val fail", val));
		c.appendChild(el("div", "detail", detail));
		cards.appendChild(c);
	};
	addCard(
		"48-Visit Parity",
		`${r.parityPassed}/${r.parityTotal} ${r.parityPassed === r.parityTotal ? "PASS" : "FAIL"}`,
		`0 GPU errors: ${r.gpuErrors.length === 0 ? "YES" : "NO"} · exact greedy & 4 taps`,
		r.parityPassed === r.parityTotal && r.gpuErrors.length === 0,
	);
	addCard(
		"Peak Wall Speedup",
		`${r.bestSpeedupWall.toFixed(2)}×`,
		`vs landed serial InklingRealEngine.prefill()`,
		r.bestSpeedupWall > 1.5,
	);
	addCard(
		"TILE_M=16 vs M=4 GPU",
		r.bestM16VsM4Gpu !== null ? `${r.bestM16VsM4Gpu.toFixed(2)}×` : "n/a",
		"48-visit single-pass GPU MoE upgrade",
		r.bestM16VsM4Gpu === null || r.bestM16VsM4Gpu >= 1.0,
	);
	addCard(
		"Peak Prefill Rate",
		`${r.bestTokPerSecWall.toFixed(0)} tok/s`,
		r.bestTokPerSecGpu !== null ? `Medium 48v wall (${r.bestTokPerSecGpu.toFixed(0)} GPU tok/s)` : "Medium 48v wall",
		true,
	);
	root.appendChild(cards);

	const tw = el("div", "table-wrap");
	const tbl = document.createElement("table");
	const thead = document.createElement("thead");
	const htr = document.createElement("tr");
	for (const h of [
		"48-Visit Model",
		"T",
		"Serial Wall",
		"Prefill M4 Wall/GPU",
		"Prefill M16 Wall/GPU",
		"Wall vs Serial",
		"M16/M4 GPU",
		"Prefill tok/s (Wall/GPU)",
		"Parity",
	]) {
		htr.appendChild(el("th", "", h));
	}
	thead.appendChild(htr);
	tbl.appendChild(thead);

	const tbody = document.createElement("tbody");
	for (const b of r.benchmarks) {
		const tr = document.createElement("tr");
		const fmtPair = (w: number, g: number | null) => `${w.toFixed(2)} / ${g !== null ? g.toFixed(2) : "—"} ms`;
		tr.appendChild(el("td", "", b.model));
		tr.appendChild(el("td", "", `${b.T} (${b.chunks}c)`));
		tr.appendChild(el("td", "", `${b.serialWallMs.toFixed(2)} ms`));
		tr.appendChild(el("td", "", fmtPair(b.m4WallMs, b.m4GpuMs)));
		tr.appendChild(el("td", "", fmtPair(b.m16WallMs, b.m16GpuMs)));
		tr.appendChild(el("td", b.speedupWallVsSerial >= 1.2 ? "ok" : "", `${b.speedupWallVsSerial.toFixed(2)}×`));
		tr.appendChild(
			el(
				"td",
				b.speedupM16VsM4Gpu !== null && b.speedupM16VsM4Gpu >= 1.0 ? "ok" : "",
				b.speedupM16VsM4Gpu !== null ? `${b.speedupM16VsM4Gpu.toFixed(2)}×` : "—",
			),
		);
		tr.appendChild(
			el(
				"td",
				"",
				`${b.prefillTokPerSecWall.toFixed(0)} / ${b.prefillTokPerSecGpu !== null ? b.prefillTokPerSecGpu.toFixed(0) : "—"}`,
			),
		);
		tr.appendChild(
			el(
				"td",
				b.greedyMatch ? "ok" : "fail",
				`${b.greedyMatch ? "OK" : "DIFF"} (Δ=${b.maxLogitDiff.toExponential(1)})`,
			),
		);
		tbody.appendChild(tr);
	}
	tbl.appendChild(tbody);
	tw.appendChild(tbl);
	root.appendChild(tw);

	const pg = el("div", "parity-grid");
	for (const p of r.parityChecks) {
		const item = el("div", "parity-item");
		item.appendChild(el("span", p.pass ? "ok" : "fail", p.pass ? "PASS" : "FAIL"));
		item.appendChild(el("span", "parity-name", p.name));
		item.appendChild(el("span", "parity-detail", p.detail));
		pg.appendChild(item);
	}
	root.appendChild(pg);

	root.appendChild(el("div", "foot", r.notes));
}

async function runSuite(): Promise<BenchReport> {
	const gpuErrors: string[] = [];
	const parityChecks: ParityCheck[] = [];
	const benchmarks: BenchRow[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let adapterLabel = "unknown";
	let features: string[] = [];
	let hasTimestamp = false;
	let device: GPUDevice | null = null;

	const record = (name: string, pass: boolean, detail: string) => {
		parityChecks.push({ name, pass, detail });
	};

	try {
		if (!navigator.gpu) throw new Error("navigator.gpu unavailable");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter available");
		const info = adapter.info;
		adapterLabel = `${info.vendor || "gpu"} / ${info.architecture || info.device || "unknown"}`;

		const reqFeatures: GPUFeatureName[] = [];
		if (adapter.features.has("subgroups")) reqFeatures.push("subgroups");
		if (adapter.features.has("timestamp-query")) reqFeatures.push("timestamp-query");
		device = await adapter.requestDevice({
			requiredFeatures: reqFeatures,
			requiredLimits: {
				maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 512 * 1024 * 1024),
				maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
			},
		});
		devicesCreated++;
		features = Array.from(device.features);
		hasTimestamp = device.features.has("timestamp-query");
		device.addEventListener("uncapturederror", (ev) => {
			gpuErrors.push(`uncaptured: ${ev.error.message}`);
		});
		device.pushErrorScope("validation");
		device.pushErrorScope("internal");
		device.pushErrorScope("out-of-memory");

		// ---------- Build Compact 48-visit fixture (exact production schedule + window=4 ring wraps)
		const compactCfg = INKLING_PARITY_48_CONFIG;
		const compactCkpt = buildSyntheticInklingCheckpoint(compactCfg, 20260417);
		const tapsList = compactCfg.targetLayerIds; // [5, 23, 41, 48]

		const cpuRef = new InklingRealCpuReference(
			compactCkpt.safetensorsBytes,
			compactCfg,
			compactCkpt.hfQuantConfigJson,
			{ kvPrecision: "f16", messageGateDownPolicy: "stored_bf16", maxGlobalPositions: 64 },
		);
		const engCompact = InklingPrefillEngine.fromBuffer(
			device,
			compactCkpt.safetensorsBytes,
			compactCkpt.configJson,
			compactCkpt.hfQuantConfigJson,
			{ maxGlobalPositions: 64, maxChunkTokens: 8, messageGateDownPolicy: "stored_bf16" },
		);

		// Check 1: T=1 single-token 48v vs CPU ref
		{
			const toks = [19];
			cpuRef.reset();
			const cRes = runCpuSequence(cpuRef, toks, tapsList);
			engCompact.reset();
			const gRes = await engCompact.prefill(toks, { readLogits: true, captureTaps: tapsList });
			const ld = maxDiff(gRes.logits!, cRes.logits);
			const td = maxTapDiff(gRes.taps!, cRes.taps, tapsList);
			const ok = gRes.nextToken === cRes.nextToken && ld.maxAbs <= 2e-3 && td <= 2e-3;
			record(
				"1. T=1 48v vs CPU ref",
				ok,
				`tok=${gRes.nextToken}/${cRes.nextToken} logitΔ=${ld.maxAbs.toExponential(2)} tapΔ=${td.toExponential(2)}`,
			);
		}

		// Check 2: T=16 sliding ring-wrap (window=4, ring=12 -> multi-chunk ring wrap + global log-scale crossing nFloor=4)
		{
			const toks = makeTokens(16, compactCfg.unpaddedVocabSize, 101);
			cpuRef.reset();
			const cRes = runCpuSequence(cpuRef, toks, tapsList);
			engCompact.reset();
			const gRes = await engCompact.prefill(toks, { readLogits: true, captureTaps: tapsList });
			const ld = maxDiff(gRes.logits!, cRes.logits);
			const td = maxTapDiff(gRes.taps!, cRes.taps, tapsList);
			const ok = gRes.nextToken === cRes.nextToken && gRes.chunks === 2 && ld.maxAbs <= 3e-3 && td <= 3e-3;
			record(
				"2. T=16 ring-wrap + 4 taps vs CPU",
				ok,
				`chunks=${gRes.chunks} ring=${engCompact.slidingRing} tok=${gRes.nextToken}/${cRes.nextToken} logitΔ=${ld.maxAbs.toExponential(2)} tapΔ=${td.toExponential(2)}`,
			);
		}

		// Check 3: T=24 one-shot vs CPU ref
		const toks24 = makeTokens(24, compactCfg.unpaddedVocabSize, 202);
		let oneshot24Logits!: Float32Array;
		let oneshot24Taps!: Map<number, Float32Array>;
		let oneshot24Tok = -1;
		{
			cpuRef.reset();
			const cRes = runCpuSequence(cpuRef, toks24, tapsList);
			engCompact.reset();
			const gRes = await engCompact.prefill(toks24, { readLogits: true, captureTaps: tapsList });
			oneshot24Logits = gRes.logits!;
			oneshot24Taps = gRes.taps!;
			oneshot24Tok = gRes.nextToken;
			const ld = maxDiff(gRes.logits!, cRes.logits);
			const td = maxTapDiff(gRes.taps!, cRes.taps, tapsList);
			const ok = gRes.nextToken === cRes.nextToken && gRes.position === 24 && ld.maxAbs <= 3e-3 && td <= 3e-3;
			record(
				"3. T=24 one-shot vs CPU ref",
				ok,
				`pos=${gRes.position} tok=${gRes.nextToken}/${cRes.nextToken} logitΔ=${ld.maxAbs.toExponential(2)} tapΔ=${td.toExponential(2)}`,
			);
		}

		// Check 4: Chunked 13 + 11 vs one-shot 24 (KV + 3-slot sconv state continuity across unaligned chunks)
		{
			engCompact.reset();
			const r1 = await engCompact.prefill(toks24.slice(0, 13));
			const r2 = await engCompact.prefill(toks24.slice(13), { readLogits: true, captureTaps: tapsList });
			const ld = maxDiff(r2.logits!, oneshot24Logits);
			const td = maxTapDiff(r2.taps!, oneshot24Taps, tapsList);
			const ok = r1.position === 13 && r2.position === 24 && r2.nextToken === oneshot24Tok && ld.maxAbs <= 1e-4 && td <= 1e-4;
			record(
				"4. Chunked 13+11 vs one-shot 24",
				ok,
				`pos=${r1.position}→${r2.position} tok=${r2.nextToken}/${oneshot24Tok} logitΔ=${ld.maxAbs.toExponential(2)} tapΔ=${td.toExponential(2)}`,
			);
		}

		// Check 5: Multi-turn continuation 6 + 5 + 4 vs CPU ref
		{
			const toks15 = makeTokens(15, compactCfg.unpaddedVocabSize, 303);
			cpuRef.reset();
			const cRes = runCpuSequence(cpuRef, toks15, tapsList);
			engCompact.reset();
			await engCompact.prefill(toks15.slice(0, 6));
			await engCompact.prefill(toks15.slice(6, 11));
			const gRes = await engCompact.prefill(toks15.slice(11), { readLogits: true, captureTaps: tapsList });
			const ld = maxDiff(gRes.logits!, cRes.logits);
			const td = maxTapDiff(gRes.taps!, cRes.taps, tapsList);
			const ok = gRes.position === 15 && gRes.nextToken === cRes.nextToken && ld.maxAbs <= 3e-3 && td <= 3e-3;
			record(
				"5. Multi-turn 6+5+4 vs CPU ref",
				ok,
				`pos=${gRes.position} tok=${gRes.nextToken}/${cRes.nextToken} logitΔ=${ld.maxAbs.toExponential(2)} tapΔ=${td.toExponential(2)}`,
			);
		}

		// Check 6: float32 MessageGate policy parity vs CPU ref
		{
			const engF32 = InklingPrefillEngine.fromBuffer(
				device,
				compactCkpt.safetensorsBytes,
				compactCkpt.configJson,
				compactCkpt.hfQuantConfigJson,
				{ maxGlobalPositions: 32, maxChunkTokens: 8, messageGateDownPolicy: "float32" },
			);
			try {
				const toks = makeTokens(10, compactCfg.unpaddedVocabSize, 404);
				cpuRef.setPolicy("f16", "float32");
				const cRes = runCpuSequence(cpuRef, toks, tapsList);
				const gRes = await engF32.prefill(toks, { readLogits: true, captureTaps: tapsList });
				const ld = maxDiff(gRes.logits!, cRes.logits);
				const td = maxTapDiff(gRes.taps!, cRes.taps, tapsList);
				const ok = gRes.nextToken === cRes.nextToken && ld.maxAbs <= 3e-3 && td <= 3e-3;
				record(
					"6. float32 MessageGate policy",
					ok,
					`tok=${gRes.nextToken}/${cRes.nextToken} logitΔ=${ld.maxAbs.toExponential(2)} tapΔ=${td.toExponential(2)}`,
				);
			} finally {
				engF32.destroy();
				cpuRef.setPolicy("f16", "stored_bf16");
			}
		}

		// Check 7: Pluggable MoE backend parity (TILE_M=16 vs TILE_M=4 on single-chunk T=16, window=64)
		const compactW64Cfg: InklingRealConfig = { ...compactCfg, slidingWindowSize: 64, relExtent: 64 };
		const compactW64Ckpt = buildSyntheticInklingCheckpoint(compactW64Cfg, 20260418);
		const engW64M16 = InklingPrefillEngine.fromBuffer(
			device,
			compactW64Ckpt.safetensorsBytes,
			compactW64Ckpt.configJson,
			compactW64Ckpt.hfQuantConfigJson,
			{ maxGlobalPositions: 128, maxChunkTokens: 64, moeBackend: prefillMoeTile16Backend(device, compactW64Cfg) },
		);
		const engW64M4 = InklingPrefillEngine.fromBuffer(
			device,
			compactW64Ckpt.safetensorsBytes,
			compactW64Ckpt.configJson,
			compactW64Ckpt.hfQuantConfigJson,
			{ maxGlobalPositions: 128, maxChunkTokens: 64, moeBackend: groupedMoeTile4Backend(device, compactW64Cfg) },
		);
		const serialW64 = InklingRealEngine.fromBuffer(
			device,
			compactW64Ckpt.safetensorsBytes,
			compactW64Ckpt.configJson,
			compactW64Ckpt.hfQuantConfigJson,
			{ kvFormat: "f16", maxGlobalPositions: 128 },
		);

		{
			const toks = makeTokens(16, compactW64Cfg.unpaddedVocabSize, 505);
			engW64M16.reset();
			engW64M4.reset();
			const r16 = await engW64M16.prefill(toks, { readLogits: true, captureTaps: tapsList });
			const r4 = await engW64M4.prefill(toks, { readLogits: true, captureTaps: tapsList });
			const ld = maxDiff(r16.logits!, r4.logits!);
			const td = maxTapDiff(r16.taps!, r4.taps!, tapsList);
			const ok = r16.chunks === 1 && r16.nextToken === r4.nextToken && ld.maxAbs <= 1e-3 && td <= 1e-3;
			record(
				"7. TILE_M=16 vs TILE_M=4 (T=16)",
				ok,
				`1-chunk tok=${r16.nextToken}/${r4.nextToken} logitΔ=${ld.maxAbs.toExponential(2)} tapΔ=${td.toExponential(2)}`,
			);
		}

		// Check 8: GPU InklingPrefillEngine vs landed serial GPU InklingRealEngine.prefill() (Compact T=32, 1 chunk)
		{
			const toks = makeTokens(32, compactW64Cfg.unpaddedVocabSize, 606);
			engW64M16.reset();
			serialW64.reset();
			const gRes = await engW64M16.prefill(toks, { readLogits: true, captureTaps: tapsList });
			const sRes = await serialW64.prefill(toks, { readLogits: true, captureTaps: true });
			const ld = maxDiff(gRes.logits!, sRes.logits!);
			const td = maxTapDiff(gRes.taps!, sRes.taps!, tapsList);
			const ok = gRes.nextToken === sRes.nextToken && ld.maxAbs <= 3e-3 && td <= 3e-3;
			record(
				"8. GPU Prefill vs Serial Engine (T=32)",
				ok,
				`tok=${gRes.nextToken}/${sRes.nextToken} logitΔ=${ld.maxAbs.toExponential(2)} tapΔ=${td.toExponential(2)}`,
			);
		}

		// Check 9: Medium 48-visit model (H=256, I=256, E=16, topK=4, Hq=4, Hkv=2, W=256) T=64 single-chunk vs serial InklingRealEngine
		const medCfg: InklingRealConfig = {
			...compactCfg,
			hiddenSize: 256,
			intermediateSize: 256,
			nRoutedExperts: 16,
			numExpertsPerTok: 4,
			numAttentionHeads: 4,
			numKeyValueHeads: 2,
			vocabSize: 512,
			unpaddedVocabSize: 500,
			slidingWindowSize: 256,
			relExtent: 256,
			gateRank: 32,
			logScalingNFloor: 16,
			eosTokenId: 499,
		};
		const medCkpt = buildSyntheticInklingCheckpoint(medCfg, 20260419);
		const engMedM16 = InklingPrefillEngine.fromBuffer(
			device,
			medCkpt.safetensorsBytes,
			medCkpt.configJson,
			medCkpt.hfQuantConfigJson,
			{ maxGlobalPositions: 256, maxChunkTokens: 128, moeBackend: prefillMoeTile16Backend(device, medCfg) },
		);
		const engMedM4 = InklingPrefillEngine.fromBuffer(
			device,
			medCkpt.safetensorsBytes,
			medCkpt.configJson,
			medCkpt.hfQuantConfigJson,
			{ maxGlobalPositions: 256, maxChunkTokens: 128, moeBackend: groupedMoeTile4Backend(device, medCfg) },
		);
		const serialMed = InklingRealEngine.fromBuffer(
			device,
			medCkpt.safetensorsBytes,
			medCkpt.configJson,
			medCkpt.hfQuantConfigJson,
			{ kvFormat: "f16", maxGlobalPositions: 256 },
		);

		{
			const toks = makeTokens(64, medCfg.unpaddedVocabSize, 707);
			engMedM16.reset();
			serialMed.reset();
			const gRes = await engMedM16.prefill(toks, { readLogits: true, captureTaps: tapsList });
			const sRes = await serialMed.prefill(toks, { readLogits: true, captureTaps: true });
			const ld = maxDiff(gRes.logits!, sRes.logits!);
			const td = maxTapDiff(gRes.taps!, sRes.taps!, tapsList);
			const ok = gRes.chunks === 1 && gRes.nextToken === sRes.nextToken && ld.maxAbs <= 5e-3 && td <= 5e-3;
			record(
				"9. Medium 48v T=64 vs Serial Engine",
				ok,
				`H=256 E=16 tok=${gRes.nextToken}/${sRes.nextToken} logitΔ=${ld.maxAbs.toExponential(2)} tapΔ=${td.toExponential(2)}`,
			);
		}

		// Check 10: reset() bit-exact replay + strict bounds & lifecycle validation
		{
			const toks = makeTokens(8, compactCfg.unpaddedVocabSize, 808);
			engCompact.reset();
			const a = await engCompact.prefill(toks, { readLogits: true });
			engCompact.reset();
			const b = await engCompact.prefill(toks, { readLogits: true });
			const replayDiff = maxDiff(a.logits!, b.logits!).maxAbs;
			let rejected = 0;
			const expectReject = async (fn: () => Promise<unknown>) => {
				try {
					await fn();
				} catch {
					rejected++;
				}
			};
			await expectReject(() => engCompact.prefill([]));
			await expectReject(() => engCompact.prefill([compactCfg.vocabSize]));
			await expectReject(() => engCompact.prefill([-1]));
			await expectReject(() => engCompact.prefill(new Array(60).fill(0))); // 8 + 60 > 64
			await expectReject(() => engCompact.prefill([1], { captureTaps: [99] }));
			engCompact.destroy();
			await expectReject(() => engCompact.prefill([1]));
			const ok = replayDiff === 0 && rejected === 6;
			record("10. reset() replay + bounds + destroy", ok, `replayΔ=${replayDiff} guards=${rejected}/6`);
		}

		// ---------- Paired Interleaved End-to-End 48-Visit A/B Benchmarks
		const runPairedBench = async (
			label: string,
			cfg: InklingRealConfig,
			eng16: InklingPrefillEngine,
			eng4: InklingPrefillEngine,
			serial: InklingRealEngine,
			Ts: number[],
			rounds: number,
		) => {
			for (const T of Ts) {
				const toks = makeTokens(T, cfg.unpaddedVocabSize, 9000 + T);
				// Warmup all three + verify exact output parity on this exact prompt
				serial.reset();
				const sWarm = await serial.prefill(toks, { readLogits: true, captureTaps: true });
				eng4.reset();
				const m4Warm = await eng4.prefill(toks, { readLogits: true, captureTaps: tapsList });
				eng16.reset();
				const m16Warm = await eng16.prefill(toks, { readLogits: true, captureTaps: tapsList });
				const ld16 = maxDiff(m16Warm.logits!, sWarm.logits!).maxAbs;
				const ld4 = maxDiff(m4Warm.logits!, sWarm.logits!).maxAbs;
				const greedyMatch = m16Warm.nextToken === sWarm.nextToken && m4Warm.nextToken === sWarm.nextToken;

				const sWall: number[] = [];
				const m4Wall: number[] = [];
				const m4Gpu: number[] = [];
				const m16Wall: number[] = [];
				const m16Gpu: number[] = [];
				const ratioWall: number[] = [];
				const ratioM16M4: number[] = [];
				let verifiedTokens = true;
				let verifiedValues = 0, maxRepeatLogitDiff = 0, maxRepeatTapDiff = 0;
				const rawRounds: Record<string, number | null>[] = [];

				for (let r = 0; r < rounds; r++) {
					const order: Array<"s" | "4" | "16"> = r % 2 === 0 ? ["s", "4", "16"] : ["16", "4", "s"];
					let sw = 0;
					let w4 = 0;
					let g4: number | null = null;
					let w16 = 0;
					let g16: number | null = null;

					for (const which of order) {
						const engine = which === "s" ? serial : which === "4" ? eng4 : eng16;
						engine.reset();
						const t0 = performance.now();
						const res = which === "s"
							? await serial.prefill(toks, { readLogits: true, captureTaps: true })
							: await (which === "4" ? eng4 : eng16).prefill(toks, { readLogits: true, captureTaps: tapsList });
						const elapsed = performance.now() - t0;
						const ref = which === "s" ? sWarm : which === "4" ? m4Warm : m16Warm;
						if (!res.logits || !res.taps || !ref.logits || !ref.taps) throw new Error("Missing timed verification outputs");
						const logitDiff = maxDiff(res.logits, ref.logits).maxAbs;
						const tapDiff = maxTapDiff(res.taps, ref.taps, tapsList);
						if (!Number.isFinite(logitDiff) || !Number.isFinite(tapDiff) || logitDiff > 1e-5 || tapDiff > 1e-5) {
							throw new Error(`Timed prefill output mismatch ${label} T${T} backend${which}: logits=${logitDiff}, taps=${tapDiff}`);
						}
						if (!Number.isFinite(elapsed) || elapsed <= 0 || (which !== "s" && hasTimestamp &&
							(res.gpuMs === null || !Number.isFinite(res.gpuMs) || res.gpuMs <= 0))) throw new Error("Invalid prefill timing");
						verifiedValues += res.logits.length + tapsList.reduce((n, v) => n + res.taps!.get(v)!.length, 0);
						maxRepeatLogitDiff = Math.max(maxRepeatLogitDiff, logitDiff);
						maxRepeatTapDiff = Math.max(maxRepeatTapDiff, tapDiff);
						if (res.nextToken !== sWarm.nextToken) verifiedTokens = false;
						if (which === "s") sw = elapsed;
						else if (which === "4") { w4 = elapsed; g4 = res.gpuMs; }
						else { w16 = elapsed; g16 = res.gpuMs; }
					}
					rawRounds.push({sw,w4,g4,w16,g16});

					sWall.push(sw);
					m4Wall.push(w4);
					m16Wall.push(w16);
					ratioWall.push(sw / w16);
					if (g4 !== null && g16 !== null) {
						m4Gpu.push(g4);
						m16Gpu.push(g16);
						ratioM16M4.push(g4 / g16);
					}
				}

				const m16WMed = median(m16Wall);
				const m16GMed = m16Gpu.length > 0 ? median(m16Gpu) : null;
				benchmarks.push({
					model: label,
					T,
					chunks: m16Warm.chunks,
					serialWallMs: median(sWall),
					m4WallMs: median(m4Wall),
					m4GpuMs: m4Gpu.length > 0 ? median(m4Gpu) : null,
					m16WallMs: m16WMed,
					m16GpuMs: m16GMed,
					speedupWallVsSerial: median(ratioWall),
					speedupM16VsM4Gpu: ratioM16M4.length > 0 ? median(ratioM16M4) : null,
					prefillTokPerSecWall: (T * 1000) / m16WMed,
					prefillTokPerSecGpu: m16GMed !== null ? (T * 1000) / m16GMed : null,
					greedyMatch: greedyMatch && verifiedTokens,
					maxLogitDiff: Math.max(ld16, ld4),
					verifiedValues, maxRepeatLogitDiff, maxRepeatTapDiff, rawRounds,
				});
			}
		};

		await runPairedBench("Compact 48v (H=128 E=8)", compactW64Cfg, engW64M16, engW64M4, serialW64, [16, 32, 64], 5);
		await runPairedBench("Medium 48v (H=256 E=16)", medCfg, engMedM16, engMedM4, serialMed, [16, 32, 64, 128], 5);

		engW64M16.destroy();
		engW64M4.destroy();
		serialW64.destroy();
		engMedM16.destroy();
		engMedM4.destroy();
		serialMed.destroy();

		for (const scope of ["out-of-memory", "internal", "validation"] as const) {
			const err = await device.popErrorScope();
			if (err) gpuErrors.push(`${scope}: ${err.message}`);
		}
		device.destroy();
		devicesDestroyed++;
		device = null;

		const parityPassed = parityChecks.filter((c) => c.pass).length;
		const allGreedyOk = benchmarks.every((b) => b.greedyMatch);
		const bestSpeedupWall = Math.max(0, ...benchmarks.map((b) => b.speedupWallVsSerial));
		const m16m4Ratios = benchmarks.map((b) => b.speedupM16VsM4Gpu).filter((x): x is number => x !== null);
		const bestM16VsM4Gpu = m16m4Ratios.length > 0 ? Math.max(...m16m4Ratios) : null;
		const medRows = benchmarks.filter((b) => b.model.startsWith("Medium"));
		const bestTokPerSecWall = Math.max(0, ...medRows.map((b) => b.prefillTokPerSecWall));
		const medGpus = medRows.map((b) => b.prefillTokPerSecGpu).filter((x): x is number => x !== null);
		const bestTokPerSecGpu = medGpus.length > 0 ? Math.max(...medGpus) : null;

		return {
			ok: parityPassed === parityChecks.length && allGreedyOk && gpuErrors.length === 0,
			adapter: adapterLabel,
			features,
			timestampQuery: hasTimestamp,
			devicesCreated,
			devicesDestroyed,
			gpuErrors,
			parityPassed,
			parityTotal: parityChecks.length,
			parityChecks,
			benchmarks,
			bestSpeedupWall,
			bestM16VsM4Gpu,
			bestTokPerSecWall,
			bestTokPerSecGpu,
			notes:
				"Scope: exact 48-visit end-to-end synthetic BF16+NVFP4+MXFP8 safetensors benchmarks (Compact H=128/E=8 & Medium H=256/E=16) comparing single-pass batched InklingPrefillEngine (TILE_M=16 & TILE_M=4) against landed serial InklingRealEngine.prefill(). Serial gpuMs is omitted because InklingRealEngine.prefill() only timestamps its last token; wall speedups and M16/M4 single-pass GPU speedups are strictly apples-to-apples paired medians. Every timed run verifies greedy tokens, full final logits and four capture taps against the same backend warmup. All three paths read the same output scope; comparisons occur after timing.",
		};
	} catch (err) {
		if (device) {
			try {
				device.destroy();
				devicesDestroyed++;
			} catch {
				// ignore
			}
		}
		const msg = err instanceof Error ? err.message : String(err);
		return {
			ok: false,
			adapter: adapterLabel,
			features,
			timestampQuery: hasTimestamp,
			devicesCreated,
			devicesDestroyed,
			gpuErrors,
			parityPassed: parityChecks.filter((c) => c.pass).length,
			parityTotal: parityChecks.length,
			parityChecks,
			benchmarks,
			bestSpeedupWall: 0,
			bestM16VsM4Gpu: null,
			bestTokPerSecWall: 0,
			bestTokPerSecGpu: null,
			notes: "Run aborted with error.",
			error: msg,
		};
	}
}

async function main(): Promise<void> {
	const params = new URLSearchParams(location.search);
	if (params.get("view") === "result") {
		const res = await fetch("./result");
		const data = (await res.json()) as BenchReport | null;
		if (data) {
			renderReport(data);
			return;
		}
	}
	const report = await runSuite();
	renderReport(report);
	await fetch("./done", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(report),
	});
}

void main();
