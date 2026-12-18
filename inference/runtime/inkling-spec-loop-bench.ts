// inference/runtime/inkling-spec-loop-bench.ts
//
// Live Chrome WebGPU verification & full-dimension end-to-end speculative loop benchmark:
//   1. 10/10 exact parity, rollback invariance, EOS, determinism & full-dim smoke checks
//   2. Interleaved 3-round full-dimension (H=2304, 48 visits, 3-layer DFlare + RMH) per-stage
//      latency breakdown across K=1, 2, 4, 8 + projected effective tok/s at alpha = 0.50 / 0.70 / 0.85

import { parseSafetensorsBuffer } from "../loader/safetensors.ts";
import {
	INKLING_MTP_PARITY_CONFIG,
	buildSyntheticMtpCheckpoint,
} from "./inkling-dspark-drafter-runtime.ts";
import {
	buildSyntheticInklingCheckpoint,
} from "./inkling-real-reference.ts";
import {
	INKLING_PARITY_48_CONFIG,
} from "./inkling-real-types.ts";
import type { InklingExportedState } from "./inkling-kv-checkpoints.ts";
import {
	EmpiricalAcceptanceTracker,
	InklingSpecLoop,
	InklingSpecLoopCpuReference,
	packCommittedTaps,
	type SpecLoopStepRecord,
} from "./inkling-spec-loop.ts";

interface CheckRow {
	name: string;
	pass: boolean;
	detail: string;
}

interface FullDimKRow {
	K: number;
	numDraft: number;
	draftGpuMs: number | null;
	draftWallMs: number;
	verifyGpuMs: number | null;
	verifyWallMs: number;
	commitWallMs: number;
	totalStepGpuMs: number | null;
	totalStepWallMs: number;
	projTokSecAlpha50: number;
	projTokSecAlpha70: number;
	projTokSecAlpha85: number;
}

interface BenchResult {
	ok: boolean;
	adapter: string;
	checksPassed: number;
	checksTotal: number;
	gpuLifecycle: { devicesCreated: number; devicesDestroyed: number };
	gpuErrors: string[];
	checks: CheckRow[];
	fullDimRows: FullDimKRow[];
	caveat: string;
}

function median(xs: number[]): number {
	if (xs.length === 0) return 0;
	const s = [...xs].sort((a, b) => a - b);
	const mid = s.length >> 1;
	return s.length % 2 === 1 ? s[mid]! : 0.5 * (s[mid - 1]! + s[mid]!);
}

function gpuMedian(xs: readonly (number | null)[]): number | null {
	const measured = xs.filter((x): x is number => x !== null);
	return measured.length > 0 && measured.length === xs.length ? median(measured) : null;
}

function expectedCommittedGeom(alpha: number, K: number): number {
	if (K <= 1) return 1;
	let total = 1;
	let p = 1;
	for (let j = 0; j < K - 1; j++) {
		p *= alpha;
		total += p;
	}
	return total;
}

function sameTokens(a: readonly number[], b: readonly number[]): boolean {
	if (a.length !== b.length) return false;
	for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
	return true;
}

function sameBytes(a: Uint8Array, b: Uint8Array): boolean {
	if (a.byteLength !== b.byteLength) return false;
	for (let i = 0; i < a.byteLength; i++) if (a[i] !== b[i]) return false;
	return true;
}

function sameExportedState(a: InklingExportedState, b: InklingExportedState): boolean {
	if (a.engine !== b.engine || a.layout !== b.layout || a.position !== b.position) return false;
	if (a.parts.length !== b.parts.length) return false;
	for (let i = 0; i < a.parts.length; i++) if (!sameBytes(a.parts[i]!, b.parts[i]!)) return false;
	const ac = a.children ?? [];
	const bc = b.children ?? [];
	if (ac.length !== bc.length) return false;
	for (let i = 0; i < ac.length; i++) if (!sameExportedState(ac[i]!, bc[i]!)) return false;
	return true;
}

function sameStepTrace(a: readonly SpecLoopStepRecord[], b: readonly SpecLoopStepRecord[]): boolean {
	if (a.length !== b.length) return false;
	return a.every((s, i) => {
		const o = b[i]!;
		return s.chosenK === o.chosenK && s.accepted === o.accepted && s.committed === o.committed &&
			s.numDrafted === o.numDrafted && sameTokens(s.draftedTokens, o.draftedTokens) &&
			sameTokens(s.emittedTokens, o.emittedTokens);
	});
}

async function postJson(url: string, body: unknown): Promise<void> {
	try {
		await fetch(url, {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(body),
		});
	} catch {
		// ignore standalone browser mode without server
	}
}

function renderResult(root: HTMLElement, res: BenchResult): void {
	root.textContent = "";
	const wrap = document.createElement("div");
	wrap.style.cssText = "font-family:ui-monospace,SFMono-Regular,Menlo,monospace;max-width:1040px;margin:18px auto;padding:0 16px;color:#e5e7eb;";

	const h1 = document.createElement("h1");
	h1.style.cssText = "font-size:18px;margin:0 0 6px;color:#f8fafc;";
	h1.textContent = "Inkling 2 Mini — End-to-End Speculative Decoding Loop (SpecEngine + DFlare Drafter + Dynamic-K)";
	wrap.appendChild(h1);

	const meta = document.createElement("div");
	meta.style.cssText = "font-size:12px;margin-bottom:12px;color:#94a3b8;";
	meta.textContent = `Adapter: ${res.adapter} | Checks: ${res.checksPassed}/${res.checksTotal} | GPU Errors: ${res.gpuErrors.length} | Devices: ${res.gpuLifecycle.devicesCreated}/${res.gpuLifecycle.devicesDestroyed} | Status: ${res.ok ? "PASS" : "FAIL"}`;
	wrap.appendChild(meta);

	const t1 = document.createElement("table");
	t1.style.cssText = "width:100%;border-collapse:collapse;font-size:11.5px;margin-bottom:14px;";
	const hRow1 = document.createElement("tr");
	for (const col of ["Check", "Status", "Detail"]) {
		const th = document.createElement("th");
		th.style.cssText = "text-align:left;padding:4px 8px;border-bottom:1px solid #334155;color:#cbd5e1;";
		th.textContent = col;
		hRow1.appendChild(th);
	}
	t1.appendChild(hRow1);
	for (const c of res.checks) {
		const tr = document.createElement("tr");
		const td1 = document.createElement("td");
		td1.style.cssText = "padding:3px 8px;border-bottom:1px solid #1e293b;";
		td1.textContent = c.name;
		const td2 = document.createElement("td");
		td2.style.cssText = `padding:3px 8px;border-bottom:1px solid #1e293b;font-weight:700;color:${c.pass ? "#4ade80" : "#f87171"};`;
		td2.textContent = c.pass ? "PASS" : "FAIL";
		const td3 = document.createElement("td");
		td3.style.cssText = "padding:3px 8px;border-bottom:1px solid #1e293b;color:#cbd5e1;";
		td3.textContent = c.detail;
		tr.append(td1, td2, td3);
		t1.appendChild(tr);
	}
	const appendTable = (table: HTMLTableElement) => {
		const scroll = document.createElement("div");
		scroll.className = "table-scroll";
		scroll.style.cssText = "max-width:100%;overflow-x:auto;";
		scroll.appendChild(table);
		wrap.appendChild(scroll);
	};
	appendTable(t1);

	const h2 = document.createElement("h2");
	h2.style.cssText = "font-size:14px;margin:10px 0 6px;color:#f8fafc;";
	h2.textContent = "Full-Dim Timing Rig (H=2304, 48 Visits + 3-Layer DFlare + RMH, Interleaved 3-Round Medians)";
	wrap.appendChild(h2);

	const t2 = document.createElement("table");
	t2.style.cssText = "width:100%;border-collapse:collapse;font-size:11.5px;margin-bottom:10px;";
	const hRow2 = document.createElement("tr");
	for (const col of [
		"K",
		"Drafts",
		"Draft GPU ms",
		"Verify GPU ms",
		"Tap Commit ms",
		"Draft + Verify GPU ms",
		"Step Wall ms",
		"Proj tok/s (α=0.50)",
		"Proj tok/s (α=0.70)",
		"Proj tok/s (α=0.85)",
	]) {
		const th = document.createElement("th");
		th.style.cssText = "text-align:right;padding:4px 6px;border-bottom:1px solid #334155;color:#cbd5e1;";
		th.textContent = col;
		hRow2.appendChild(th);
	}
	t2.appendChild(hRow2);
	for (const r of res.fullDimRows) {
		const tr = document.createElement("tr");
		const cells = [
			String(r.K),
			String(r.numDraft),
			r.draftGpuMs?.toFixed(2) ?? "n/a",
			r.verifyGpuMs?.toFixed(2) ?? "n/a",
			r.commitWallMs.toFixed(2),
			r.totalStepGpuMs?.toFixed(2) ?? "n/a",
			r.totalStepWallMs.toFixed(2),
			r.projTokSecAlpha50.toFixed(1),
			r.projTokSecAlpha70.toFixed(1),
			r.projTokSecAlpha85.toFixed(1),
		];
		for (const val of cells) {
			const td = document.createElement("td");
			td.style.cssText = "text-align:right;padding:3px 6px;border-bottom:1px solid #1e293b;";
			td.textContent = val;
			tr.appendChild(td);
		}
		t2.appendChild(tr);
	}
	appendTable(t2);

	const note = document.createElement("div");
	note.style.cssText = "font-size:11px;color:#94a3b8;line-height:1.45;";
	note.textContent = res.caveat;
	wrap.appendChild(note);

	if (res.gpuErrors.length > 0) {
		const errBox = document.createElement("pre");
		errBox.style.cssText = "color:#fca5a5;font-size:11px;margin-top:8px;white-space:pre-wrap;";
		errBox.textContent = res.gpuErrors.join("\n");
		wrap.appendChild(errBox);
	}
	root.appendChild(wrap);
}

async function runSuite(): Promise<void> {
	const root = document.getElementById("app") ?? document.body;
	root.style.background = "#0f172a";
	const statusEl = document.createElement("pre");
	statusEl.style.cssText = "color:#93c5fd;font-family:monospace;padding:16px;";
	statusEl.textContent = "Initializing WebGPU for InklingSpecLoop verification...";
	root.textContent = "";
	root.appendChild(statusEl);

	const setProgress = async (msg: string) => {
		statusEl.textContent = msg;
		await postJson("./api/progress", { message: msg });
	};

	const stopAfterParity = new URLSearchParams(location.search).get("stop") === "parity";
	const checks: CheckRow[] = [];
	const fullDimRows: FullDimKRow[] = [];
	const gpuErrors: string[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let adapterStr = "unknown";
	let device: GPUDevice | null = null;

	try {
		if (!navigator.gpu) throw new Error("navigator.gpu unavailable");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter available");
		const info = adapter.info;
		adapterStr = `${info?.vendor || "unknown"} / ${info?.architecture || info?.device || "webgpu"}`;

		const reqFeatures: GPUFeatureName[] = [];
		if (adapter.features.has("subgroups")) reqFeatures.push("subgroups");
		if (adapter.features.has("timestamp-query")) reqFeatures.push("timestamp-query");
		device = await adapter.requestDevice({
			requiredFeatures: reqFeatures,
			requiredLimits: {
				maxBufferSize: adapter.limits.maxBufferSize,
				maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
			},
		});
		devicesCreated = 1;
		device.addEventListener("uncapturederror", (ev) => {
			gpuErrors.push(`uncaptured: ${ev.error?.message ?? String(ev.error)}`);
		});
		device.pushErrorScope("validation");
		device.pushErrorScope("internal");
		device.pushErrorScope("out-of-memory");

		// -----------------------------------------------------------------------
		// Check 1: packCommittedTaps & EmpiricalAcceptanceTracker unit contracts
		// -----------------------------------------------------------------------
		await setProgress("1/4 Running unit contracts & compact 48-visit GPU vs CPU oracle parity...");
		{
			let ok = true;
			let detail = "";
			try {
				const taps = new Map<number, Float32Array>([
					[5, new Float32Array([1, 2, 11, 12, 99, 99])],
					[23, new Float32Array([3, 4, 13, 14, 99, 99])],
					[41, new Float32Array([5, 6, 15, 16, 99, 99])],
					[48, new Float32Array([7, 8, 17, 18, 99, 99])],
				]);
				const packed = packCommittedTaps(taps, [5, 23, 41, 48], 2, 2);
				const expected = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18];
				if (packed.length !== expected.length || expected.some((v, i) => packed[i] !== v)) {
					ok = false;
					detail = "packCommittedTaps layout mismatch";
				}
				let threwMissing = false;
				try {
					packCommittedTaps(taps, [5, 99], 1, 2);
				} catch {
					threwMissing = true;
				}
				let threwZero = false;
				try {
					packCommittedTaps(taps, [5], 0, 2);
				} catch {
					threwZero = true;
				}
				const trk = new EmpiricalAcceptanceTracker({ maxDraft: 4, priorAlpha: 0.5, priorStrength: 2, emaDecay: 0.9 });
				const pBefore = trk.getProbs(4);
				trk.observe(4, 0); // rejects at position 0 only; positions 1..3 stay unreached and follow p[0]
				const pAfterRej0 = trk.getProbs(4);
				// Unreached positions are not given their own failure. The hierarchical prior makes them
				// equal the previous position's estimate, so p[1] moves with p[0] and does not drop further.
				if (!(pAfterRej0[0]! < pBefore[0]! && Math.abs(pAfterRej0[1]! - pAfterRej0[0]!) < 1e-12 && pAfterRej0[1]! < pBefore[1]!)) {
					ok = false;
					detail = "tracker did not shrink unreached positions toward the rejected position";
				}
				for (let i = 0; i < 10; i++) trk.observe(4, 4);
				const pAfterAcc = trk.getProbs(4);
				if (!(pAfterAcc[0]! > 0.75 && pAfterAcc[3]! > 0.85)) {
					ok = false;
					detail = "tracker failed to converge upward on accepts";
				}
				if (!threwMissing || !threwZero) {
					ok = false;
					detail = "packCommittedTaps validation did not throw";
				}
				if (ok) detail = `packed=[2,4,2] exact, unreached-pos invariant exact, p0=${pAfterRej0[0]!.toFixed(3)}->${pAfterAcc[0]!.toFixed(3)}`;
			} catch (err) {
				ok = false;
				detail = String(err);
			}
			checks.push({ name: "pack-taps-and-tracker-contracts", pass: ok, detail });
		}

		// -----------------------------------------------------------------------
		// Build paired compact 48-visit target + 54-tensor 3-layer DFlare drafter
		// sharing exact model.llm.embed.weight & model.llm.unembed.weight
		// -----------------------------------------------------------------------
		const targetCkpt = buildSyntheticInklingCheckpoint(INKLING_PARITY_48_CONFIG, 20260501);
		const targetHeader = parseSafetensorsBuffer(targetCkpt.safetensorsBytes);
		const embEntry = targetHeader.tensors.get("model.llm.embed.weight")!;
		const unembEntry = targetHeader.tensors.get("model.llm.unembed.weight")!;
		const sharedEmbed = targetCkpt.safetensorsBytes.subarray(embEntry.fileOffset, embEntry.fileOffset + embEntry.byteLength);
		const sharedUnembed = targetCkpt.safetensorsBytes.subarray(unembEntry.fileOffset, unembEntry.fileOffset + unembEntry.byteLength);
		const mtpCkpt = buildSyntheticMtpCheckpoint(INKLING_MTP_PARITY_CONFIG, 20260502, sharedEmbed, sharedUnembed);

		const loop = InklingSpecLoop.fromSafetensorsBuffers(
			device,
			targetCkpt.safetensorsBytes,
			mtpCkpt.safetensorsBytes,
			targetCkpt.config,
			targetCkpt.hfQuantConfigJson,
			INKLING_MTP_PARITY_CONFIG,
			{
				targetOptions: { maxGlobalPositions: 64 },
				drafterOptions: { maxGlobalPositions: 64 },
				// Compact H=128 parity fixture has sub-ms draft/verify latencies; match draft cost prior to fixture scale
				// so dynamic-K high-alpha scale-up isn't starved by full-model (2.5 + 1.2*d ms) draft priors on fast GPUs.
				loopOptions: {
					controllerConfig: {
						draftBodyMs: 0.25,
						draftPerTokMs: 0.15,
					},
				},
			},
		);

		try {
			// Check 2: GPU InklingSpecLoop vs independent CPU oracle (emitted AND drafted tokens exact!)
			{
				const prompt = [7, 42, 13, 88, 5];
				const maxNew = 16;
				const cpuOracle = new InklingSpecLoopCpuReference(
					targetCkpt.safetensorsBytes,
					mtpCkpt.safetensorsBytes,
					targetCkpt.config,
					targetCkpt.hfQuantConfigJson,
					INKLING_MTP_PARITY_CONFIG,
					{ maxGlobalPositions: 64 },
				);
				const cpuRes = cpuOracle.generateFixedK(prompt, maxNew, 4);
				const gpuRes = await loop.generate(prompt, maxNew, {
					mode: "fixed",
					verifyK: 4,
					recordStepTrace: true,
				});
				const trace = gpuRes.stepTrace ?? [];
				let draftExact = trace.length === cpuRes.stepDrafts.length;
				let accExact = trace.length === cpuRes.stepAccepted.length;
				for (let i = 0; i < Math.min(trace.length, cpuRes.stepDrafts.length); i++) {
					if (!sameTokens(trace[i]!.draftedTokens, cpuRes.stepDrafts[i]!)) draftExact = false;
					if (trace[i]!.accepted !== cpuRes.stepAccepted[i]!) accExact = false;
				}
				const tokExact = sameTokens(gpuRes.generatedTokens, cpuRes.generatedTokens);
				const syncOk =
					gpuRes.finalTargetPosition === gpuRes.finalDrafterContextLength &&
					trace.every((s) => s.targetPosition === s.drafterContextLength);
				const pass = tokExact && draftExact && accExact && syncOk;
				checks.push({
					name: "gpu-vs-cpu-oracle-k4-exact",
					pass,
					detail: `emitted=${gpuRes.generatedTokens.length}/${maxNew} exact=${tokExact} draftsExact=${draftExact} accExact=${accExact} steps=${trace.length} pos=${gpuRes.finalTargetPosition}/${gpuRes.finalDrafterContextLength}`,
				});
			}

			// Baseline sequential K=1 decode for lossless equivalence checks 3..7
			await setProgress("2/4 Running lossless speculative equivalence (K=1 vs K=2/4/8, Dynamic-K, Rollback, EOS)...");
			const promptLong = [11, 29, 64, 102, 3, 77];
			const maxNewLong = 18; // total pos = 23 >> slidingWindowSize=4 (>5x ring wraparound!)
			const seqRes = await loop.generate(promptLong, maxNewLong, { mode: "fixed", verifyK: 1 });
			const seqToks = seqRes.generatedTokens;

			// Checks 3, 4, 5: Fixed K=2, K=4, K=8 lossless vs K=1
			for (const K of [2, 4, 8] as const) {
				const res = await loop.generate(promptLong, maxNewLong, {
					mode: "fixed",
					verifyK: K,
					recordStepTrace: true,
				});
				const trace = res.stepTrace ?? [];
				const tokMatch = sameTokens(res.generatedTokens, seqToks);
				const syncOk =
					res.finalTargetPosition === res.finalDrafterContextLength &&
					trace.every((s) => s.targetPosition === s.drafterContextLength);
				checks.push({
					name: `lossless-vs-k1-fixed-k${K}`,
					pass: tokMatch && syncOk,
					detail: `match=${tokMatch} (${res.generatedTokens.length}/${maxNewLong}) steps=${res.steps} pos=${res.finalTargetPosition}/${res.finalDrafterContextLength}`,
				});
			}

			// Check 6b: GPU-chained steps (draft ids stay on the GPU) are lossless vs K=1 and accept exactly what the
			// CPU-readback path accepts, at K=4 and K=8.
			{
				const parts: string[] = [];
				let ok = true;
				for (const K of [4, 8] as const) {
					loop.gpuChained = false;
					const ref = await loop.generate(promptLong, maxNewLong, { mode: "fixed", verifyK: K, recordStepTrace: true });
					loop.gpuChained = true;
					const ch = await loop.generate(promptLong, maxNewLong, { mode: "fixed", verifyK: K, recordStepTrace: true });
					loop.gpuChained = false;
					const tr = ch.stepTrace ?? [];
					const tokMatch = sameTokens(ch.generatedTokens, seqToks);
					const rt = ref.stepTrace ?? [];
					const sameCommits =
						ch.steps === ref.steps &&
						tr.length === rt.length &&
						tr.every((s, i) => s.committed === rt[i]!.committed && s.chosenK === rt[i]!.chosenK && s.numDrafted === rt[i]!.numDrafted);
					const syncOk =
						ch.finalTargetPosition === ch.finalDrafterContextLength && tr.every((s) => s.targetPosition === s.drafterContextLength);
					ok = ok && tokMatch && sameCommits && syncOk && ch.totalAccepted === ref.totalAccepted;
					parts.push(`K=${K} match=${tokMatch} commits=${sameCommits} sync=${syncOk} accepted ${ch.totalAccepted}/${ref.totalAccepted}`);
				}
				checks.push({ name: "gpu-chained-lossless-k4-k8", pass: ok, detail: parts.join("; ") });
			}

			// Check 6: Dynamic-K adaptive controller lossless vs K=1 (throttles down on 0% alpha & scales up on high alpha)
			{
				const dynRes = await loop.generate(promptLong, maxNewLong, {
					mode: "dynamic",
					recordStepTrace: true,
				});
				const trace = dynRes.stepTrace ?? [];
				const tokMatch = sameTokens(dynRes.generatedTokens, seqToks);
				const syncOk =
					dynRes.finalTargetPosition === dynRes.finalDrafterContextLength &&
					trace.every((s) => s.targetPosition === s.drafterContextLength);
				// emaVerifyMs is 1-indexed (K = 1..maxK); index 0 is unused
				const emaK = dynRes.controllerStats.emaVerifyMs.slice(1);
				const statsOk =
					dynRes.controllerStats.steps > 0 &&
					emaK.every((x) => Number.isFinite(x) && x > 0) &&
					(dynRes.kHistogram[1] ?? 0) > 0;

				// Also verify dynamic-K scales UP when acceptance is high (index by basePos so any K=1 step never desyncs drafts)
				const dynHiRes = await loop.generate(promptLong, maxNewLong, {
					mode: "dynamic",
					recordStepTrace: true,
					draftOverride: ({ numDraft, basePos }) => {
						const idx = basePos - promptLong.length + 1;
						return seqToks.slice(idx, idx + numDraft);
					},
				});
				const hiTrace = dynHiRes.stepTrace ?? [];
				const hiTokMatch = sameTokens(dynHiRes.generatedTokens, seqToks);
				const hiSyncOk =
					dynHiRes.finalTargetPosition === dynHiRes.finalDrafterContextLength &&
					hiTrace.every((s) => s.targetPosition === s.drafterContextLength);
				const maxKHi = Math.max(...hiTrace.map((s) => s.chosenK), 0);
				const scaledUp = maxKHi >= 4 && dynHiRes.steps < dynRes.steps;

				checks.push({
					name: "lossless-vs-k1-dynamic-k",
					pass: tokMatch && syncOk && statsOk && hiTokMatch && hiSyncOk && scaledUp,
					detail: `lowα: kHist=[${dynRes.kHistogram.slice(1).join(",")}] (${dynRes.steps}st) | highα: maxK=${maxKHi} (${dynHiRes.steps}st) match=${tokMatch && hiTokMatch} pos=${dynHiRes.finalTargetPosition}/${dynHiRes.finalDrafterContextLength}`,
				});
			}

			// Check 7: Controlled rollback invariance across accept-all, partial-accept, reject-all + real drafter resumption
			{
				let stepPosCursor = 1; // index into seqToks after prefill anchor (seqToks[0])
				const rbRes = await loop.generate(promptLong, 16, {
					mode: "fixed",
					verifyK: 4,
					recordStepTrace: true,
					draftOverride: ({ anchorToken, numDraft, stepIndex }) => {
						if (stepIndex === 0) {
							// Force accept-all (all numDraft tokens match ground truth)
							const out = seqToks.slice(stepPosCursor, stepPosCursor + numDraft);
							stepPosCursor += numDraft + 1;
							return out;
						}
						if (stepIndex === 1) {
							// Force partial-accept (draft[0] matches, draft[1..numDraft-1] corrupted)
							const out: number[] = [];
							out.push(seqToks[stepPosCursor]!);
							for (let j = 1; j < numDraft; j++) {
								out.push((seqToks[stepPosCursor + j]! + 17) % INKLING_PARITY_48_CONFIG.unpaddedVocabSize);
							}
							stepPosCursor += 2;
							return out;
						}
						if (stepIndex === 2) {
							// Force reject-all (draft[0] corrupted -> 0 accepted, 3 rolled back)
							const out: number[] = [];
							for (let j = 0; j < numDraft; j++) {
								out.push((seqToks[stepPosCursor + j]! + 31) % INKLING_PARITY_48_CONFIG.unpaddedVocabSize);
							}
							stepPosCursor += 1;
							return out;
						}
						// Subsequent steps: invoke the real GPU DFlare drafter via its committed context KV!
						return loop.drafter.draftBlock(anchorToken, numDraft).then((r) => r.draftTokens);
					},
				});
				const trace = rbRes.stepTrace ?? [];
				const tokMatch = sameTokens(rbRes.generatedTokens, seqToks.slice(0, 16));
				const regOk =
					trace.length >= 4 &&
					trace[0]!.accepted === 3 &&
					trace[1]!.accepted === 1 &&
					trace[2]!.accepted === 0;
				const syncOk =
					rbRes.finalTargetPosition === rbRes.finalDrafterContextLength &&
					trace.every((s) => s.targetPosition === s.drafterContextLength);
				checks.push({
					name: "rollback-regimes-reject-partial-accept-all",
					pass: tokMatch && regOk && syncOk,
					detail: `match=${tokMatch} acc=[${trace.slice(0, 4).map((s) => s.accepted).join(",")}] pos=${rbRes.finalTargetPosition}/${rbRes.finalDrafterContextLength}`,
				});
			}

			// Check 8: Multi-turn reset determinism (identical emitted + identical drafted tokens)
			{
				const r1 = await loop.generate(promptLong, 12, { mode: "fixed", verifyK: 4, recordStepTrace: true });
				const r2 = await loop.generate(promptLong, 12, { mode: "fixed", verifyK: 4, recordStepTrace: true });
				const t1 = r1.stepTrace ?? [];
				const t2 = r2.stepTrace ?? [];
				const tokEq = sameTokens(r1.generatedTokens, r2.generatedTokens);
				const drEq =
					t1.length === t2.length &&
					t1.every((s, i) => sameTokens(s.draftedTokens, t2[i]!.draftedTokens));
				checks.push({
					name: "reset-determinism",
					pass: tokEq && drEq,
					detail: `emittedIdentical=${tokEq} draftsIdentical=${drEq} steps=${t1.length}`,
				});
			}

			// Check 9: EOS early stop inside accepted speculative prefix keeping targetPos === drafterCtxLen
			{
				const verifyK = 4;
				const eosTargetTok = seqToks[3]!; // lies inside the accepted prefix of step 0 at K=4!
				const eosCfg = { ...targetCkpt.config, eosTokenId: eosTargetTok };
				const eosLoop = InklingSpecLoop.fromSafetensorsBuffers(
					device,
					targetCkpt.safetensorsBytes,
					mtpCkpt.safetensorsBytes,
					eosCfg,
					targetCkpt.hfQuantConfigJson,
					INKLING_MTP_PARITY_CONFIG,
					{ targetOptions: { maxGlobalPositions: 64 }, drafterOptions: { maxGlobalPositions: 64 } },
				);
				try {
					const eosRes = await eosLoop.generate(promptLong, 12, {
						mode: "fixed",
						verifyK,
						stopOnEos: true,
						draftOverride: ({ numDraft }) => seqToks.slice(1, 1 + numDraft),
					});
					const expected = seqToks.slice(0, 4);
					const tokOk = sameTokens(eosRes.generatedTokens, expected);
					// generate() returns through EOS but retains the full accepted block in both caches.
					const expectedPosition = promptLong.length + verifyK;
					const positionOk = eosRes.finalTargetPosition === expectedPosition &&
						eosRes.finalDrafterContextLength === expectedPosition;
					checks.push({
						name: "eos-early-stop-in-accepted-prefix",
						pass: tokOk && positionOk,
						detail: `stoppedAt=${eosRes.generatedTokens.length}/12 eosTok=${eosTargetTok} exact=${tokOk} pos=${eosRes.finalTargetPosition}/${eosRes.finalDrafterContextLength} expectedPos=${expectedPosition}`,
					});
				} finally {
					eosLoop.destroy();
				}
			}

			// GPU tap commit keeps drafts, accepts, and the exported target+drafter state identical to the CPU
			// upload. Writing the full width into the shader's count, while the CPU still advances by the real
			// count, must change drafts or exported state. Emitted tokens can stay put when every draft is rejected.
			{
				const prevChained = loop.gpuChained;
				const prevTap = loop.gpuTapCommit;
				const encodeCommit = loop.drafter.encodeCommitFromGpu.bind(loop.drafter);
				const scratch: GPUBuffer[] = [];
				const runFixed = (K: 4 | 8) => loop.generate(promptLong, maxNewLong, {
					mode: "fixed",
					verifyK: K,
					recordStepTrace: true,
				});
				const capture = async () => {
					const snap = loop.captureState();
					await snap.ready;
					return loop.exportState(snap);
				};
				try {
					loop.gpuChained = false;
					const parts: string[] = [];
					let ok = true;
					let cpuK4Trace: readonly SpecLoopStepRecord[] = [];
					let cpuK4State: InklingExportedState | null = null;
					let cpuK4Commits: number[] = [];
					for (const K of [4, 8] as const) {
						loop.gpuTapCommit = false;
						const cpu = await runFixed(K);
						const cpuState = await capture();
						loop.gpuTapCommit = true;
						const gpu = await runFixed(K);
						const gpuState = await capture();
						const tok = sameTokens(gpu.generatedTokens, cpu.generatedTokens);
						const steps = sameStepTrace(gpu.stepTrace ?? [], cpu.stepTrace ?? []);
						const state = sameExportedState(gpuState, cpuState);
						const sync = gpu.finalTargetPosition === gpu.finalDrafterContextLength;
						ok = ok && tok && steps && state && sync && gpu.totalAccepted === cpu.totalAccepted;
						if (K === 4) {
							cpuK4Trace = cpu.stepTrace ?? [];
							cpuK4State = cpuState;
							cpuK4Commits = cpuK4Trace.map((s) => s.committed);
						}
						parts.push(`K=${K} tok=${tok} steps=${steps} state=${state} sync=${sync}`);
					}
					const commitHead = cpuK4Commits[0];
					const commitList = cpuK4Commits.length > 0 && cpuK4Commits.every((c) => c === commitHead)
						? `${commitHead}x${cpuK4Commits.length}`
						: cpuK4Commits.join(",") || "none";
					parts.push(`K=4 commits=${commitList}`);
					loop.gpuTapCommit = true;
					let commitCalls = 0;
					// The verify encoder copies the real count for CPU readback before this commit encoder runs.
					loop.drafter.encodeCommitFromGpu = (enc, src) => {
						commitCalls++;
						if (src.numRows > 1) {
							const buf = loop.target.device.createBuffer({
								size: 4,
								usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
							});
							scratch.push(buf);
							loop.target.device.queue.writeBuffer(buf, 0, new Uint32Array([src.numRows]));
							enc.copyBufferToBuffer(buf, 0, src.committed.buffer, src.committed.offset, 4);
						}
						encodeCommit(enc, src);
					};
					let broke = false;
					let breakDetail = "no divergence";
					try {
						const bad = await runFixed(4);
						const badState = await capture();
						const drafts = !sameStepTrace(bad.stepTrace ?? [], cpuK4Trace);
						const state = cpuK4State !== null && !sameExportedState(badState, cpuK4State);
						broke = commitCalls > 0 && (drafts || state);
						breakDetail = `calls=${commitCalls} drafts=${drafts} state=${state}`;
					} catch (err) {
						const message = err instanceof Error ? err.message : String(err);
						broke = commitCalls > 0 && message.includes("desync");
						breakDetail = `calls=${commitCalls} threw: ${message}`;
					}
					ok = ok && broke;
					parts.push(breakDetail);
					checks.push({ name: "gpu-tap-commit-matches-cpu-upload", pass: ok, detail: parts.join("; ") });
				} catch (err) {
					checks.push({
						name: "gpu-tap-commit-matches-cpu-upload",
						pass: false,
						detail: err instanceof Error ? err.message : String(err),
					});
				} finally {
					loop.drafter.encodeCommitFromGpu = encodeCommit;
					loop.gpuChained = prevChained;
					loop.gpuTapCommit = prevTap;
					for (const buf of scratch) buf.destroy();
				}
			}
		} finally {
			loop.destroy();
		}

		// -----------------------------------------------------------------------
		// Check 10 + Full-Dimension Timing Rig Latency Breakdown (H=2304, 48v + 3-layer DFlare)
		// -----------------------------------------------------------------------
		if (!stopAfterParity) {
		await setProgress("3/4 Running full-dimension end-to-end smoke (H=2304, 48 visits + 3-layer DFlare + RMH)...");
		const fullLoop = InklingSpecLoop.createFullDimTimingRig(device, { maxGlobalPositions: 64 });
		try {
			const smokePrompt = [42, 1337, 9001, 2048];
			const smokeFixed = await fullLoop.generate(smokePrompt, 8, {
				mode: "fixed",
				verifyK: 4,
				recordStepTrace: true,
			});
			const smokeDyn = await fullLoop.generate(smokePrompt, 8, {
				mode: "dynamic",
				recordStepTrace: true,
			});
			const validRange = (toks: number[]) =>
				toks.length === 8 &&
				toks.every((t) => Number.isInteger(t) && t >= 0 && t < fullLoop.target.config.unpaddedVocabSize);
			const smokeOk =
				validRange(smokeFixed.generatedTokens) &&
				validRange(smokeDyn.generatedTokens) &&
				smokeFixed.finalTargetPosition === smokeFixed.finalDrafterContextLength &&
				smokeDyn.finalTargetPosition === smokeDyn.finalDrafterContextLength &&
				(smokeFixed.decodeDraftGpuMs === null || smokeFixed.decodeDraftGpuMs > 0) &&
				(smokeFixed.decodeVerifyGpuMs === null || smokeFixed.decodeVerifyGpuMs > 0);
			checks.push({
				name: "full-dim-end-to-end-smoke",
				pass: smokeOk,
				detail: `fixedPos=${smokeFixed.finalTargetPosition}/${smokeFixed.finalDrafterContextLength} dynPos=${smokeDyn.finalTargetPosition}/${smokeDyn.finalDrafterContextLength} draftGpu=${smokeFixed.decodeDraftGpuMs?.toFixed(2) ?? "n/a"}ms verifyGpu=${smokeFixed.decodeVerifyGpuMs?.toFixed(2) ?? "n/a"}ms`,
			});

			// Interleaved 3-round timing sweep across K=1, 2, 4, 8
			await setProgress("4/4 Running interleaved 3-round full-dim latency sweep across K=1, 2, 4, 8...");
			const ks = [1, 2, 4, 8] as const;
			const samples = new Map<
				number,
				{ draftGpu: (number | null)[]; draftWall: number[]; verifyGpu: (number | null)[]; verifyWall: number[]; commitWall: number[]; stepGpu: (number | null)[]; stepWall: number[] }
			>();
			for (const K of ks) {
				samples.set(K, { draftGpu: [], draftWall: [], verifyGpu: [], verifyWall: [], commitWall: [], stepGpu: [], stepWall: [] });
			}

			// Warmup one step per K
			for (const K of ks) {
				fullLoop.reset();
				const pf = await fullLoop.prefill(smokePrompt);
				await fullLoop.step(pf.anchorToken, { mode: "fixed", verifyK: K });
			}

			const rounds = 3;
			for (let r = 0; r < rounds; r++) {
				const order = r % 2 === 0 ? [...ks] : [...ks].reverse();
				for (const K of order) {
					fullLoop.reset();
					const pf = await fullLoop.prefill(smokePrompt);
					let anchor = pf.anchorToken;
					// Run 2 steps per round per K and take both step samples
					for (let s = 0; s < 2; s++) {
						const rec = await fullLoop.step(anchor, { mode: "fixed", verifyK: K });
						const bucket = samples.get(K)!;
						bucket.draftGpu.push(rec.draftGpuMs);
						bucket.draftWall.push(rec.draftWallMs);
						bucket.verifyGpu.push(rec.verifyGpuMs);
						bucket.stepGpu.push(rec.draftGpuMs === null || rec.verifyGpuMs === null ? null : rec.draftGpuMs + rec.verifyGpuMs);
						bucket.verifyWall.push(rec.verifyWallMs);
						bucket.commitWall.push(rec.commitWallMs);
						bucket.stepWall.push(rec.stepWallMs);
						anchor = rec.nextAnchor;
					}
				}
			}

			for (const K of ks) {
				const b = samples.get(K)!;
				const draftGpuMs = gpuMedian(b.draftGpu);
				const draftWallMs = median(b.draftWall);
				const verifyGpuMs = gpuMedian(b.verifyGpu);
				const verifyWallMs = median(b.verifyWall);
				const commitWallMs = median(b.commitWall);
				const totalStepGpuMs = gpuMedian(b.stepGpu);
				const totalStepWallMs = median(b.stepWall);
				fullDimRows.push({
					K,
					numDraft: K - 1,
					draftGpuMs: draftGpuMs === null ? null : Number(draftGpuMs.toFixed(2)),
					draftWallMs: Number(draftWallMs.toFixed(2)),
					verifyGpuMs: verifyGpuMs === null ? null : Number(verifyGpuMs.toFixed(2)),
					verifyWallMs: Number(verifyWallMs.toFixed(2)),
					commitWallMs: Number(commitWallMs.toFixed(2)),
					totalStepGpuMs: totalStepGpuMs === null ? null : Number(totalStepGpuMs.toFixed(2)),
					totalStepWallMs: Number(totalStepWallMs.toFixed(2)),
					projTokSecAlpha50: Number(((expectedCommittedGeom(0.5, K) * 1000) / Math.max(0.01, totalStepWallMs)).toFixed(1)),
					projTokSecAlpha70: Number(((expectedCommittedGeom(0.7, K) * 1000) / Math.max(0.01, totalStepWallMs)).toFixed(1)),
					projTokSecAlpha85: Number(((expectedCommittedGeom(0.85, K) * 1000) / Math.max(0.01, totalStepWallMs)).toFixed(1)),
				});
			}
		} finally {
			fullLoop.destroy();
		}
		}

		const oomErr = await device.popErrorScope();
		const intErr = await device.popErrorScope();
		const valErr = await device.popErrorScope();
		if (oomErr) gpuErrors.push(`out-of-memory: ${oomErr.message}`);
		if (intErr) gpuErrors.push(`internal: ${intErr.message}`);
		if (valErr) gpuErrors.push(`validation: ${valErr.message}`);
	} catch (err) {
		gpuErrors.push(`exception: ${err instanceof Error ? err.stack ?? err.message : String(err)}`);
	} finally {
		if (device) {
			device.destroy();
			devicesDestroyed = 1;
		}
	}

	const checksPassed = checks.filter((c) => c.pass).length;
	const result: BenchResult = {
		ok: checks.length === (stopAfterParity ? 11 : 12) && checksPassed === checks.length && gpuErrors.length === 0 && devicesCreated === 1 && devicesDestroyed === 1,
		adapter: adapterStr,
		checksPassed,
		checksTotal: checks.length,
		gpuLifecycle: { devicesCreated, devicesDestroyed },
		gpuErrors,
		checks,
		fullDimRows,
		caveat:
			"Scope note: Checks 1–9 run exact full-graph 48-visit + 3-layer DFlare parity against independent CPU oracles and K=1 sequential decode on compact 48-visit checkpoints. Full-dim timings use synthetic shared-dense/tiled-expert banks (~1.3 GB drafter + shared target rig), so absolute ms/tok are optimistic vs the real 18.89 GB published checkpoint. GPU medians require timestamps for all samples; the combined GPU column sums draft and verify per step and excludes commit. Projected tok/s applies E[committed]=(1-α^K)/(1-α) to measured step wall ms.",
	};

	renderResult(root, result);
	await postJson("./api/result", result);
}

void runSuite();
