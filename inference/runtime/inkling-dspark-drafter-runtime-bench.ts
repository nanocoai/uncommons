// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & full-dimension timing suite for `InklingDFlareDrafter`:
//   Part 1 (17 checks):
//     1-8 (BF16): 54-tensor schema validation, exact CPU parity on K=1 & K=7 recurrent Markov
//       drafting, sliding-window ring wrap-around (layers 0/2) + global layer 1, variable incremental
//       tap commits, REAL closed-loop 48-visit InklingSpecEngine + 3-layer GPU InklingDFlareDrafter
//       at K=4 & K=8 (0 token mismatches vs sequential CPU reference), and HTTP 206 + OPFS warm reload.
//     9-12 (Q4_G64): opt-in `drafterFormat: "q4"` CPU parity on K=1/K=7/wrap + owned BF16 source
//       bank release, validated borrowed `{ format: "q4_g64", lo4, meta }` unembed at non-zero 256B
//       offset + non-destruction + pre-fetch guard rejections, closed-loop 48-visit target + Q4
//       drafter lossless parity (K=4 & K=8), and screened-vocab (V=4608 > 4096, R=256) Q4 parity.
//     13-14 (BF16 + Q4 + Q4 KV): GPU-sourced commits (`encodeCommitFromGpu` + `advanceContext`, 2.4o stage 2) match
//       `commitContextTaps` exactly over a wrapping plan, junk in rejected rows has no effect, a commit-every-row
//       negative arm diverges, and the request/pending-state guards reject bad calls.
//     15-17 (BF16 weights + opt-in Q4 global KV): fast/legacy commits, growth, grouped/non-grouped/tiled attention,
//       capture/restore/export/import, incompatible-layout rejection, accounted F16/Q4 cache memory at equal capacity,
//       and closed-loop target-exact output with draft/acceptance differences reported. Sliding KV stays F16.
//   Part 2: Full-dimension (H=2304, I=9216, R=256, V=201024, 3 DFlare layers + 4096-screened
//     Recurrent Markov Head) live Chrome Apple Metal-3 BF16 vs Q4_G64 draft latency sweep (numDraft = 3, 7).

import { parseSafetensorsBuffer } from "../loader/safetensors.ts";
import { clearSafetensorsOpfsCache } from "../loader/safetensors-stream.ts";
import {
	QUANTIZE_BF16_TO_Q4_G64_WGSL,
	denseQuantBufferSizes,
	denseQuantizeDispatch,
	denseQuantizeParams,
} from "../webgpu/inkling-dense-quant.ts";
import { InklingRealCpuReference, buildSyntheticInklingCheckpoint } from "./inkling-real-reference.ts";
import { INKLING_PARITY_48_CONFIG } from "./inkling-real-types.ts";
import { InklingSpecEngine } from "./inkling-spec-engine.ts";
import {
	INKLING_MTP_PARITY_CONFIG,
	InklingDFlareCpuReference,
	InklingDFlareDrafter,
	buildSyntheticMtpCheckpoint,
	expectedMtpShapesForConfig,
	type InklingDrafterFormat,
	type InklingDrafterQ4Binding,
	type InklingMtpConfig,
} from "./inkling-dspark-drafter-runtime.ts";

interface CheckResult {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	note: string;
}

interface FullDimDraftRow {
	format: InklingDrafterFormat;
	ctxLen: number;
	numDraft: number;
	medGpuMs: number;
	p10GpuMs: number;
	medWallMs: number;
	msPerDraftTok: number;
	speedupVsBf16?: number;
}

interface FullDimMemorySummary {
	bf16ResidentMB: number;
	q4ResidentBeforeReleaseMB: number;
	q4ResidentAfterReleaseMB: number;
	q4ReleasedSourceMB: number;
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

function cosSim(a: Float32Array, b: Float32Array): number {
	if (a.length !== b.length || a.length === 0) return 0;
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < a.length; i++) {
		const av = a[i]!;
		const bv = b[i]!;
		if (!Number.isFinite(av) || !Number.isFinite(bv)) return 0;
		dot += av * bv;
		na += av * av;
		nb += bv * bv;
	}
	return na > 0 && nb > 0 ? dot / Math.sqrt(na * nb) : 0;
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[Math.floor(s.length / 2)]!;
}

function p10(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	return s[0]!;
}

function makeTaps(count: number, numTaps: number, H: number, seed: number): Float32Array {
	let s = seed >>> 0;
	const out = new Float32Array(count * numTaps * H);
	for (let i = 0; i < out.length; i++) {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		out[i] = ((s / 0xffffffff) * 2 - 1) * 0.6;
	}
	return out;
}

/** Pack target capture taps `[5, 23, 41, 48]` for prefix `0..committed-1` into `[committed, 4, H]` layout. */
function packTargetTaps(
	tapsMap: Map<number, Float32Array>,
	tapIds: number[],
	committed: number,
	H: number,
): Float32Array {
	const numTaps = tapIds.length;
	const out = new Float32Array(committed * numTaps * H);
	for (let k = 0; k < committed; k++) {
		for (let t = 0; t < numTaps; t++) {
			const src = tapsMap.get(tapIds[t]!)!;
			out.set(src.subarray(k * H, (k + 1) * H), (k * numTaps + t) * H);
		}
	}
	return out;
}

function renderReport(
	app: HTMLElement,
	data: {
		ok: boolean;
		adapter: string;
		devicesCreated: number;
		devicesDestroyed: number;
		gpuErrors: string[];
		checks: CheckResult[];
		fullDim: FullDimDraftRow[];
		fullDimMem: FullDimMemorySummary | null;
		opfsNote: string;
	},
): void {
	app.textContent = "";
	const passed = data.checks.filter((c) => c.pass).length;
	const hdr = el("div");
	hdr.append(
		el("h2", "Inkling 2 Mini 2.2h — 3-Layer DFlare + Recurrent Markov Drafter (BF16/Q4_G64 + Q4 KV)"),
		el(
			"div",
			`${data.ok ? "PASS" : "FAIL"} ${passed}/${data.checks.length} • ${data.gpuErrors.length} GPU errs | Adapter: ${data.adapter} | devices=${data.devicesCreated}/${data.devicesDestroyed}`,
			data.ok ? "badge-pass" : "badge-fail",
		),
	);
	app.append(hdr);

	app.append(el("h3", "Full-Dimension 3-Layer DFlare + Screened 4096-Cand Markov Timing (H=2304, I=9216, R=256, V=201024)"));
	const tbl = document.createElement("table");
	const thead = document.createElement("thead");
	const hr = document.createElement("tr");
	for (const h of ["Format", "Context Len", "Draft Toks", "Med GPU (ms)", "p10 GPU (ms)", "Med Wall (ms)", "ms / draft tok", "vs BF16"]) {
		hr.append(el("th", h));
	}
	thead.append(hr);
	tbl.append(thead);
	const tbody = document.createElement("tbody");
	for (const r of data.fullDim) {
		const tr = document.createElement("tr");
		for (const v of [
			r.format.toUpperCase(),
			String(r.ctxLen),
			String(r.numDraft),
			r.medGpuMs.toFixed(2),
			r.p10GpuMs.toFixed(2),
			r.medWallMs.toFixed(2),
			r.msPerDraftTok.toFixed(2),
			r.speedupVsBf16 !== undefined ? `${r.speedupVsBf16.toFixed(2)}x` : "1.00x",
		]) {
			tr.append(el("td", v));
		}
		tbody.append(tr);
	}
	tbl.append(tbody);
	const tableScroll = el("div", undefined, "table-scroll");
	tableScroll.append(tbl);
	app.append(tableScroll);
	if (data.fullDimMem) {
		app.append(
			el(
				"p",
				`Full-dim synthetic shared-layer timing rig accounted buffers: BF16=${data.fullDimMem.bf16ResidentMB.toFixed(1)} MB | Q4 before release=${data.fullDimMem.q4ResidentBeforeReleaseMB.toFixed(1)} MB -> after release=${data.fullDimMem.q4ResidentAfterReleaseMB.toFixed(1)} MB (freed ${data.fullDimMem.q4ReleasedSourceMB.toFixed(1)} MB BF16 layer banks; vocab bank retained for BF16 embed).`,
				"scope",
			),
		);
	}

	app.append(el("h3", `Drafter Exactness, Borrowed Q4 Unembed & Closed-Loop Verification (${passed}/${data.checks.length} PASS)`));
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
			`OPFS stream test: ${data.opfsNote}. Scope: Part 1 verifies BF16 & opt-in Q4_G64 CPU parity, sliding ring wrap, owned BF16 source release, borrowed Q4_G64 unembed ownership/guards, screened-vocab (V=4224, R=256) Q4 folding, OPFS warm reload, opt-in Q4 global draft KV growth/rollback/snapshots and real closed-loop 48-visit target + 3-layer GPU DFlare drafter parity. Part 2 compares BF16 vs Q4_G64 on the synthetic full-dimension (H=2304, V=201024) timing rig (excludes real trained acceptance rate; defaults remain BF16 weights and F16 draft KV).`,
			"scope",
		),
	);
}

async function main() {
	const app = document.getElementById("app")!;
	const checks: CheckResult[] = [];
	const fullDim: FullDimDraftRow[] = [];
	let fullDimMem: FullDimMemorySummary | null = null;
	const gpuErrors: string[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let adapterLabel = "unknown";
	let opfsNote = "not run";

	const progress = (msg: string) => {
		app.textContent = msg;
		void fetch("./api/progress", { method: "POST", body: msg }).catch(() => {});
	};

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
	device.lost.then((li) => {
		lostReason = `${li.reason}: ${li.message}`;
	});
	device.addEventListener("uncapturederror", (e) => gpuErrors.push((e as GPUUncapturedErrorEvent).error.message));

	try {
		progress("1/4 Building 54-tensor MTP + 822-tensor target fixtures...");
		const targetCfg = INKLING_PARITY_48_CONFIG;
		const mtpCfg = INKLING_MTP_PARITY_CONFIG;
		const builtTarget = buildSyntheticInklingCheckpoint(targetCfg, 20260420);
		const targetHdr = parseSafetensorsBuffer(builtTarget.safetensorsBytes);
		const embedEntry = targetHdr.tensors.get("model.llm.embed.weight")!;
		const unembedEntry = targetHdr.tensors.get("model.llm.unembed.weight")!;
		const sharedEmbed = builtTarget.safetensorsBytes.subarray(embedEntry.fileOffset, embedEntry.fileOffset + embedEntry.byteLength);
		const sharedUnembed = builtTarget.safetensorsBytes.subarray(unembedEntry.fileOffset, unembedEntry.fileOffset + unembedEntry.byteLength);

		const builtMtp = buildSyntheticMtpCheckpoint(mtpCfg, 20260421, sharedEmbed, sharedUnembed);

		// 1. 54-tensor schema validation
		{
			const hdr = parseSafetensorsBuffer(builtMtp.safetensorsBytes);
			const expected = expectedMtpShapesForConfig(mtpCfg);
			let bad = 0;
			for (const [name, shape] of expected) {
				const e = hdr.tensors.get(name);
				if (!e || e.dtype !== "BF16" || e.shape.length !== shape.length || e.shape.some((d, i) => d !== shape[i])) bad++;
			}
			checks.push({
				name: "mtp-schema-54-tensors",
				pass: hdr.tensors.size === 54 && bad === 0,
				maxErr: bad,
				limit: 0,
				note: `tensors=${hdr.tensors.size}/54 mismatches=${bad} bytes=${(builtMtp.safetensorsBytes.byteLength / 1e6).toFixed(2)} MB`,
			});
		}

		progress("2/4 Running exact CPU vs GPU DFlare + Recurrent Markov parity checks...");
		const cpuDraft = new InklingDFlareCpuReference(builtMtp.safetensorsBytes, sharedEmbed, sharedUnembed, mtpCfg, 64);
		const gpuDraft = InklingDFlareDrafter.fromSafetensorsBuffer(
			device,
			builtMtp.safetensorsBytes,
			sharedEmbed,
			sharedUnembed,
			mtpCfg,
			{ maxGlobalPositions: 64 },
		);

		// 2. K=1 hidden & first-step logits parity
		{
			cpuDraft.reset();
			gpuDraft.reset();
			const taps4 = makeTaps(4, mtpCfg.numTaps, mtpCfg.hiddenSize, 101);
			cpuDraft.commitContextTaps(taps4, 4);
			await gpuDraft.commitContextTaps(taps4, 4);
			const ref = cpuDraft.draftBlock(19, 1);
			const out = await gpuDraft.draftBlock(19, 1, { readHidden: true, readFirstLogits: true });
			const hErr = maxAbsDiff(out.draftHidden!, ref.draftHidden);
			const lErr = maxAbsDiff(out.firstStepLogits!, ref.firstStepLogits);
			const mm = out.draftTokens[0] === ref.draftTokens[0] ? 0 : 1;
			checks.push({
				name: "dflare-hidden-k1-parity",
				pass: mm === 0 && hErr <= 5e-4 && lErr <= 5e-4,
				maxErr: Math.max(hErr, lErr),
				limit: 5e-4,
				note: `ctx=4 tok=${out.draftTokens[0]}/${ref.draftTokens[0]} hiddenErr=${hErr.toExponential(2)} logitErr=${lErr.toExponential(2)}`,
			});
		}

		// 3. K=7 block hidden + 7-step Recurrent Markov token parity
		{
			const ref = cpuDraft.draftBlock(42, 7);
			const out = await gpuDraft.draftBlock(42, 7, { readHidden: true });
			const hErr = maxAbsDiff(out.draftHidden!, ref.draftHidden);
			let mm = 0;
			for (let i = 0; i < 7; i++) if (out.draftTokens[i] !== ref.draftTokens[i]) mm++;
			checks.push({
				name: "dflare-hidden-k7-parity",
				pass: mm === 0 && hErr <= 5e-4,
				maxErr: hErr,
				limit: 5e-4,
				note: `ctx=4 7-step Markov tokens=${out.draftTokens.join(",")} mm=${mm}/7`,
			});
		}

		// 4. Sliding-window wrap-around (window=4 on layers 0 & 2, global on layer 1) across 10 committed tokens
		{
			const taps3a = makeTaps(3, mtpCfg.numTaps, mtpCfg.hiddenSize, 202);
			const taps3b = makeTaps(3, mtpCfg.numTaps, mtpCfg.hiddenSize, 303);
			cpuDraft.commitContextTaps(taps3a, 3);
			await gpuDraft.commitContextTaps(taps3a, 3);
			cpuDraft.commitContextTaps(taps3b, 3);
			await gpuDraft.commitContextTaps(taps3b, 3);
			const ref = cpuDraft.draftBlock(77, 7);
			const out = await gpuDraft.draftBlock(77, 7, { readHidden: true });
			const hErr = maxAbsDiff(out.draftHidden!, ref.draftHidden);
			let mm = 0;
			for (let i = 0; i < 7; i++) if (out.draftTokens[i] !== ref.draftTokens[i]) mm++;
			checks.push({
				name: "dflare-sliding-wrap-parity",
				pass: mm === 0 && hErr <= 5e-4 && gpuDraft.contextLength === 10,
				maxErr: hErr,
				limit: 5e-4,
				note: `ctx=10 (2.5x window=4 wrap on L0/L2 + global L1) mm=${mm}/7`,
			});
		}

		// 5. Variable incremental tap commits (1, 2, 1, 3, 2, 1) simulating speculative acceptance steps
		{
			cpuDraft.reset();
			gpuDraft.reset();
			let totalMm = 0;
			let worstErr = 0;
			const commitPlan = [1, 2, 1, 3, 2, 1];
			for (let step = 0; step < commitPlan.length; step++) {
				const c = commitPlan[step]!;
				const taps = makeTaps(c, mtpCfg.numTaps, mtpCfg.hiddenSize, 400 + step * 17);
				cpuDraft.commitContextTaps(taps, c);
				await gpuDraft.commitContextTaps(taps, c);
				const anc = (step * 29 + 5) % mtpCfg.unpaddedVocabSize;
				const ref = cpuDraft.draftBlock(anc, 4);
				const out = await gpuDraft.draftBlock(anc, 4, { readHidden: true });
				worstErr = Math.max(worstErr, maxAbsDiff(out.draftHidden!, ref.draftHidden));
				for (let i = 0; i < 4; i++) if (out.draftTokens[i] !== ref.draftTokens[i]) totalMm++;
			}
			checks.push({
				name: "dflare-multi-step-commit-drift",
				pass: totalMm === 0 && worstErr <= 5e-4,
				maxErr: worstErr,
				limit: 5e-4,
				note: `6 variable commits [${commitPlan.join(",")}] (24 drafted toks) mm=${totalMm}`,
			});
		}

		const gpuDraftQ4Kv = InklingDFlareDrafter.fromSafetensorsBuffer(
			device,
			builtMtp.safetensorsBytes,
			sharedEmbed,
			sharedUnembed,
			mtpCfg,
			{ maxGlobalPositions: 64, initialGlobalPositions: 2, draftKvFormat: "q4" },
		);

		// 15 & 16. Q4 global-context KV with BF16 weights: grow from two positions, compare fast and legacy commits,
		// exercise tiled/grouped/per-head attention, then verify snapshots, raw export/import, layout guards and memory.
		{
			const cpuQ4Kv = new InklingDFlareCpuReference(builtMtp.safetensorsBytes, sharedEmbed, sharedUnembed, mtpCfg, 64, {
				draftKvFormat: "q4",
			});
			const gpuPortable = InklingDFlareDrafter.fromSafetensorsBuffer(device, builtMtp.safetensorsBytes, sharedEmbed, sharedUnembed, mtpCfg, {
				maxGlobalPositions: 64,
				initialGlobalPositions: 2,
				draftKvFormat: "q4",
				useFastQ4Drafter: false,
				tiledBlockAttention: false,
			});
			const gpuF16Peer = InklingDFlareDrafter.fromSafetensorsBuffer(device, builtMtp.safetensorsBytes, sharedEmbed, sharedUnembed, mtpCfg, {
				maxGlobalPositions: 64,
				initialGlobalPositions: 2,
			});
			try {
				let tokenMm = 0;
				let worstErr = 0;
				const plan = [1, 2, 3, 2];
				for (let step = 0; step < plan.length; step++) {
					const count = plan[step]!;
					const taps = makeTaps(count, mtpCfg.numTaps, mtpCfg.hiddenSize, 8100 + step * 37);
					cpuQ4Kv.commitContextTaps(taps, count);
					await gpuDraftQ4Kv.commitContextTaps(taps, count);
					await gpuPortable.commitContextTaps(taps, count);
					const anchor = 17 + step * 23;
					const ref = cpuQ4Kv.draftBlock(anchor, 4);
					const outputs = [];
					outputs.push(await gpuDraftQ4Kv.draftBlock(anchor, 4, { readHidden: true }));
					outputs.push(await gpuPortable.draftBlock(anchor, 4, { readHidden: true }));
					gpuPortable.useGroupedBlockAttention = false;
					outputs.push(await gpuPortable.draftBlock(anchor, 4, { readHidden: true }));
					gpuPortable.useGroupedBlockAttention = true;
					for (const out of outputs) {
						worstErr = Math.max(worstErr, maxAbsDiff(out.draftHidden!, ref.draftHidden));
						for (let i = 0; i < 4; i++) if (out.draftTokens[i] !== ref.draftTokens[i]) tokenMm++;
					}
				}
				checks.push({
					name: "dflare-q4kv-commit-growth-attention",
					pass: tokenMm === 0 && worstErr <= 5e-3 && gpuDraftQ4Kv.contextLength === 8 && gpuDraftQ4Kv.globalPositionCapacity === 8,
					maxErr: worstErr,
					limit: 5e-3,
					note: `commits=[${plan.join(",")}], initial=2 grew=${gpuDraftQ4Kv.globalPositionCapacity}; tiled/grouped/per-head vs Q4 CPU tokenMm=${tokenMm}/48`,
				});

				const snapshot = gpuDraftQ4Kv.captureState();
				await snapshot.ready;
				const exported = await gpuDraftQ4Kv.exportState(snapshot);
				const prefix = await gpuDraftQ4Kv.draftBlock(91, 4, { readHidden: true });
				await gpuDraftQ4Kv.commitContextTaps(makeTaps(2, mtpCfg.numTaps, mtpCfg.hiddenSize, 8777), 2);
				gpuDraftQ4Kv.restoreState(snapshot);
				const restored = await gpuDraftQ4Kv.draftBlock(91, 4, { readHidden: true });
				gpuPortable.reset();
				await gpuPortable.importState(exported);
				const imported = await gpuPortable.draftBlock(91, 4, { readHidden: true });
				let incompatibleRejected = false;
				await gpuF16Peer.importState(exported).catch(() => { incompatibleRejected = true; });
				await gpuF16Peer.ensureContextCapacity(gpuDraftQ4Kv.globalPositionCapacity);
				snapshot.destroy();

				let restoreMm = 0;
				let importMm = 0;
				for (let i = 0; i < 4; i++) {
					if (restored.draftTokens[i] !== prefix.draftTokens[i]) restoreMm++;
					if (imported.draftTokens[i] !== prefix.draftTokens[i]) importMm++;
				}
				const restoreErr = maxAbsDiff(restored.draftHidden!, prefix.draftHidden!);
				const importErr = maxAbsDiff(imported.draftHidden!, prefix.draftHidden!);
				const globalLayers = mtpCfg.numLayers - mtpCfg.localLayerIds.length;
				const capacity = gpuDraftQ4Kv.globalPositionCapacity;
				const f16CacheBytes = 2 * globalLayers * capacity * mtpCfg.numKvHeads * 64 * 4;
				const q4CacheBytes = 2 * globalLayers * capacity * mtpCfg.numKvHeads * 18 * 4;
				const expectedSaved = f16CacheBytes - q4CacheBytes;
				const actualSaved = gpuF16Peer.residentGpuBufferBytes - gpuDraftQ4Kv.residentGpuBufferBytes;
				checks.push({
					name: "dflare-q4kv-snapshot-export-memory",
					pass: restoreMm === 0 && importMm === 0 && restoreErr <= 5e-4 && importErr <= 5e-4 && incompatibleRejected &&
						gpuF16Peer.globalPositionCapacity === capacity && actualSaved === expectedSaved,
					maxErr: Math.max(restoreErr, importErr),
					limit: 5e-4,
					note: `restoreMm=${restoreMm} importMm=${importMm} F16-layout-rejected=${incompatibleRejected}; synthetic global KV at ${capacity} pos: F16=${f16CacheBytes}B Q4=${q4CacheBytes}B saved=${actualSaved}B (${(100 * actualSaved / f16CacheBytes).toFixed(1)}%)`,
				});
			} finally {
				gpuPortable.destroy();
				gpuF16Peer.destroy();
			}
		}

		// 13 & 14. GPU-sourced commit (2.4o stage 2): the taps and the committed count stay on the GPU. The same commit
		// plan runs through commitContextTaps (CPU upload) and through encodeCommitFromGpu + advanceContext with two
		// different junk fills in the rejected rows; drafts and hidden states must match exactly, so rejected rows never
		// reach the sliding-window ring. A negative arm that commits every row must diverge (the check can see it).
		{
			const H = mtpCfg.hiddenSize;
			const nT = mtpCfg.numTaps;
			const tapIds = Array.from({ length: nT }, (_, t) => 10 * (t + 1));
			const width = Math.min(mtpCfg.blockSize, mtpCfg.slidingWindowSize);
			const tapBufs = new Map(
				tapIds.map((id) => [
					id,
					device.createBuffer({ size: width * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }),
				]),
			);
			// Same shape as InklingSpecEngine's accept state: [accepted, committed, nextAnchor, newSeqPos, tok0..tok7].
			const stateBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
			const plan = [[4, 1], [4, 4], [3, 2], [4, 3], [2, 1], [4, 2], [1, 1], [4, 4]].map(([r, c]) => ({
				rows: Math.min(r!, width),
				c: Math.min(c!, r!, width),
			}));
			const totalCtx = plan.reduce((a, st) => a + st.c, 0);
			type Arm = { tokens: number[]; hidden: Float32Array[]; kv: { k: Uint32Array; v: Uint32Array }[]; ctx: number };
			const readGlobalKv = async (d: InklingDFlareDrafter) => {
				const caches = d as unknown as { kCtxBufs: GPUBuffer[]; vCtxBufs: GPUBuffer[] };
				const bytes = d.contextLength * mtpCfg.numKvHeads * (d.draftKvFormat === "q4" ? 18 : 64) * 4;
				const kRead = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
				const vRead = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
				const enc = device.createCommandEncoder();
				enc.copyBufferToBuffer(caches.kCtxBufs[1]!, 0, kRead, 0, bytes);
				enc.copyBufferToBuffer(caches.vCtxBufs[1]!, 0, vRead, 0, bytes);
				device.queue.submit([enc.finish()]);
				await Promise.all([kRead.mapAsync(GPUMapMode.READ), vRead.mapAsync(GPUMapMode.READ)]);
				const out = { k: new Uint32Array(kRead.getMappedRange()).slice(), v: new Uint32Array(vRead.getMappedRange()).slice() };
				kRead.destroy();
				vRead.destroy();
				return out;
			};
			const runArm = async (d: InklingDFlareDrafter, mode: "cpu" | "gpu" | "gpu-all", junkSeed: number): Promise<Arm> => {
				d.reset();
				const arm: Arm = { tokens: [], hidden: [], kv: [], ctx: 0 };
				for (let s = 0; s < plan.length; s++) {
					const { rows, c } = plan[s]!;
					const taps = makeTaps(rows, nT, H, 900 + s * 31); // [rows, nT, H]; rows >= c are "rejected"
					if (mode === "cpu") {
						await d.commitContextTaps(taps.subarray(0, c * nT * H), c);
					} else {
						await d.ensureContextCapacity(d.contextLength + rows);
						const junk = makeTaps(rows, nT, H, junkSeed + s * 7);
						for (let t = 0; t < nT; t++) {
							const rowsT = new Float32Array(rows * H);
							for (let r = 0; r < rows; r++) {
								const src = r < c ? taps : junk;
								rowsT.set(src.subarray((r * nT + t) * H, (r * nT + t + 1) * H), r * H);
							}
							device.queue.writeBuffer(tapBufs.get(tapIds[t]!)!, 0, rowsT);
						}
						device.queue.writeBuffer(stateBuf, 0, new Uint32Array([c - 1, mode === "gpu-all" ? rows : c, 0, 0]));
						const enc = device.createCommandEncoder();
						d.encodeCommitFromGpu(enc, { tapBufs, tapIds, numRows: rows, committed: { buffer: stateBuf, offset: 4 } });
						device.queue.submit([enc.finish()]);
						d.advanceContext(c);
					}
					arm.kv.push(await readGlobalKv(d));
					const out = await d.draftBlock((s * 37 + 11) % mtpCfg.unpaddedVocabSize, 4, { readHidden: true });
					arm.tokens.push(...out.draftTokens);
					arm.hidden.push(out.draftHidden!.slice());
				}
				arm.ctx = d.contextLength;
				return arm;
			};
			const cmp = (a: Arm, b: Arm) => {
				let mm = 0;
				let err = 0;
				let first = -1;
				for (let i = 0; i < a.tokens.length; i++) if (a.tokens[i] !== b.tokens[i]) mm++;
				for (let s = 0; s < a.hidden.length; s++) {
					const stepErr = maxAbsDiff(a.hidden[s]!, b.hidden[s]!);
					if (first < 0 && stepErr > 0) first = s;
					err = Math.max(err, stepErr);
				}
				return { mm, err, first };
			};
			const cmpKv = (a: Arm, b: Arm) => {
				for (let s = 0; s < a.kv.length; s++) {
					for (const kind of ["k", "v"] as const) {
						const av = a.kv[s]![kind];
						const bv = b.kv[s]![kind];
						if (av.length !== bv.length) return `step${s}-${kind}-length:${av.length}/${bv.length}`;
						for (let i = 0; i < av.length; i++) if (av[i] !== bv[i]) return `step${s}-${kind}-word${i}:${av[i]}/${bv[i]}`;
					}
				}
				return "exact";
			};
			const gpuQ4 = InklingDFlareDrafter.fromSafetensorsBuffer(device, builtMtp.safetensorsBytes, sharedEmbed, sharedUnembed, mtpCfg, {
				maxGlobalPositions: 64,
				drafterFormat: "q4",
			});
			const notes: string[] = [];
			let exactOk = true;
			let guardsPassed = 0;
			const guardNames: string[] = [];
			try {
				for (const [label, d] of [["bf16", gpuDraft], ["q4", gpuQ4], ["q4kv", gpuDraftQ4Kv]] as const) {
					const cpu = await runArm(d, "cpu", 0);
					const g1 = await runArm(d, "gpu", 5000);
					const g2 = await runArm(d, "gpu", 7777);
					const all = await runArm(d, "gpu-all", 5000);
					const a = cmp(cpu, g1);
					const b = cmp(g1, g2);
					const n = cmp(cpu, all);
					const kvA = cmpKv(cpu, g1);
					const kvB = cmpKv(g1, g2);
					const ok = a.mm === 0 && a.err === 0 && b.mm === 0 && b.err === 0 && kvA === "exact" && kvB === "exact" && n.err > 0 &&
						cpu.ctx === totalCtx && g1.ctx === totalCtx && g2.ctx === totalCtx;
					exactOk &&= ok;
					notes.push(`${label}: cpu-vs-gpu mm=${a.mm} maxAbs=${a.err} first=${a.first} kv=${kvA}, junk-A-vs-B mm=${b.mm} maxAbs=${b.err} first=${b.first} kv=${kvB}, commit-all negative maxAbs=${n.err.toExponential(2)} mm=${n.mm} first=${n.first}, ctx=${g1.ctx}/${totalCtx}`);
				}

				// Guards: rejected requests throw before encoding anything, and a pending commit blocks other drafter calls.
				const d = gpuDraft;
				d.reset();
				const enc0 = device.createCommandEncoder();
				const expectThrow = (name: string, fn: () => unknown) => {
					let threw = false;
					try { fn(); } catch { threw = true; }
					if (threw) guardsPassed++;
					else guardNames.push(name);
				};
				const src = (o: Partial<Parameters<InklingDFlareDrafter["encodeCommitFromGpu"]>[1]> = {}) => ({
					tapBufs, tapIds, numRows: width, committed: { buffer: stateBuf, offset: 4 }, ...o,
				});
				expectThrow("numRows=0", () => d.encodeCommitFromGpu(enc0, src({ numRows: 0 })));
				expectThrow("numRows>width", () => d.encodeCommitFromGpu(enc0, src({ numRows: width + 1 })));
				expectThrow("missing tap", () => d.encodeCommitFromGpu(enc0, src({ tapIds: [...tapIds.slice(0, -1), 999] })));
				expectThrow("short tapIds", () => d.encodeCommitFromGpu(enc0, src({ tapIds: tapIds.slice(0, -1) })));
				expectThrow("misaligned committed", () => d.encodeCommitFromGpu(enc0, src({ committed: { buffer: stateBuf, offset: 2 } })));
				expectThrow("committed past end", () => d.encodeCommitFromGpu(enc0, src({ committed: { buffer: stateBuf, offset: 48 } })));
				expectThrow("advance without pending", () => d.advanceContext(1));
				const pendingCleanBefore = d.contextLength === 0;
				device.queue.writeBuffer(stateBuf, 0, new Uint32Array([1, 2, 0, 0]));
				const enc1 = device.createCommandEncoder();
				d.encodeCommitFromGpu(enc1, src());
				expectThrow("second encode while pending", () => d.encodeCommitFromGpu(enc1, src()));
				// The async drafter calls reject (rather than throw) while a GPU-sourced commit is pending.
				let commitRejected = false;
				await d.commitContextTaps(makeTaps(1, nT, H, 1), 1).catch(() => { commitRejected = true; });
				let draftRejected = false;
				await d.draftBlock(3, 2).catch(() => { draftRejected = true; });
				expectThrow("advance(0)", () => d.advanceContext(0));
				expectThrow("advance(>numRows)", () => d.advanceContext(width + 1));
				device.queue.submit([enc1.finish()]);
				d.advanceContext(2);
				const ctxAfter = d.contextLength;
				const afterOk = ctxAfter === 2;
				await d.draftBlock(3, 2); // allowed again once advanced
				d.reset();
				const guardTotal = 10;
				const guardsOk = guardsPassed === guardTotal && pendingCleanBefore && commitRejected && draftRejected && afterOk;
				checks.push({
					name: "dflare-gpu-sourced-commit-exact",
					pass: exactOk,
					maxErr: 0,
					limit: 0,
					note: `plan rows/committed ${plan.map((p) => `${p.rows}/${p.c}`).join(",")} over window ${mtpCfg.slidingWindowSize}; ${notes.join("; ")}`,
				});
				checks.push({
					name: "dflare-gpu-sourced-commit-guards",
					pass: guardsOk,
					maxErr: guardTotal - guardsPassed,
					limit: 0,
					note: `throws ${guardsPassed}/${guardTotal}${guardNames.length ? ` (missing: ${guardNames.join(", ")})` : ""}; pending blocks commitContextTaps=${commitRejected} draftBlock=${draftRejected}; ctx after advance=${ctxAfter} (want 2)`,
				});
			} finally {
				gpuQ4.destroy();
				for (const b of tapBufs.values()) b.destroy();
				stateBuf.destroy();
			}
		}

		// 6 & 7. REAL CLOSED-LOOP 48-Visit InklingSpecEngine + 3-Layer GPU InklingDFlareDrafter (K=4 & K=8)
		progress("3/4 Running closed-loop 48-visit target + 3-layer GPU DFlare drafter (K=4, K=8) & OPFS test...");
		const cpuTarget = new InklingRealCpuReference(builtTarget.safetensorsBytes, targetCfg, builtTarget.hfQuantConfigJson, {
			kvPrecision: "f16",
			maxGlobalPositions: 64,
		});
		const prompt4 = [11, 42, 7, 123];
		cpuTarget.reset();
		let lastCpu = cpuTarget.forwardToken(prompt4[0]!);
		for (let i = 1; i < prompt4.length; i++) lastCpu = cpuTarget.forwardToken(prompt4[i]!);
		const expectedGen: number[] = [lastCpu.nextToken];
		while (expectedGen.length < 12) {
			lastCpu = cpuTarget.forwardToken(expectedGen[expectedGen.length - 1]!);
			expectedGen.push(lastCpu.nextToken);
		}

		const gpuTarget = InklingSpecEngine.fromSafetensorsBuffer(
			device,
			builtTarget.safetensorsBytes,
			targetCfg,
			builtTarget.hfQuantConfigJson,
			{ kvFormat: "f16", maxGlobalPositions: 64 },
		);

		const bf16ClosedLoop = new Map<number, { accepted: number; drafted: number; tokens: number[] }>();
		for (const verifyK of [4, 8] as const) {
			gpuTarget.reset();
			gpuDraft.reset();
			const pre = await gpuTarget.forwardVerifyBatch(prompt4, { mode: "prefill", readTaps: true });
			const preTaps = packTargetTaps(pre.taps!, targetCfg.targetLayerIds, pre.committed, targetCfg.hiddenSize);
			await gpuDraft.commitContextTaps(preTaps, pre.committed);

			const generated: number[] = [pre.nextAnchor];
			let anchor = pre.nextAnchor;
			let steps = 0;
			let totalDrafted = 0;
			let totalAccepted = 0;
			const draftTokens: number[] = [];

			while (generated.length < expectedGen.length) {
				const rem = expectedGen.length - generated.length;
				const nDraft = Math.min(verifyK - 1, rem - 1);
				if (nDraft <= 0) {
					const r1 = await gpuTarget.forwardVerifyBatch([anchor], { mode: "speculative", readTaps: true });
					steps++;
					generated.push(r1.nextAnchor);
					break;
				}
				const drafted = await gpuDraft.draftBlock(anchor, nDraft);
				totalDrafted += drafted.draftTokens.length;
				draftTokens.push(...drafted.draftTokens);
				const ver = await gpuTarget.speculativeStep(anchor, drafted.draftTokens, { readTaps: true });
				steps++;
				totalAccepted += ver.accepted;
				// Commit ONLY the target's accepted prefix taps to the drafter KV cache (rollback-safe!)
				const accTaps = packTargetTaps(ver.taps!, targetCfg.targetLayerIds, ver.committed, targetCfg.hiddenSize);
				await gpuDraft.commitContextTaps(accTaps, ver.committed);

				for (const tok of ver.emittedTokens) {
					if (generated.length < expectedGen.length) generated.push(tok);
				}
				anchor = ver.nextAnchor;
			}

			let mm = 0;
			for (let i = 0; i < expectedGen.length; i++) if (generated[i] !== expectedGen[i]) mm++;
			checks.push({
				name: `closed-loop-target-plus-dflare-k${verifyK}`,
				pass: mm === 0 && gpuDraft.contextLength <= gpuTarget.currentPosition,
				maxErr: mm,
				limit: 0,
				note: `12 tok in ${steps} steps (targetPos=${gpuTarget.currentPosition}, draftCtx=${gpuDraft.contextLength}, acc=${totalAccepted}/${totalDrafted}) mm=${mm}`,
			});
			bf16ClosedLoop.set(verifyK, { accepted: totalAccepted, drafted: totalDrafted, tokens: draftTokens });
		}

		// 17. Q4 draft KV may change proposals and acceptance, but the full target must still produce the sequential greedy tokens.
		{
			let totalMm = 0;
			const notes: string[] = [];
			for (const verifyK of [4, 8] as const) {
				gpuTarget.reset();
				gpuDraftQ4Kv.reset();
				const pre = await gpuTarget.forwardVerifyBatch(prompt4, { mode: "prefill", readTaps: true });
				const preTaps = packTargetTaps(pre.taps!, targetCfg.targetLayerIds, pre.committed, targetCfg.hiddenSize);
				await gpuDraftQ4Kv.commitContextTaps(preTaps, pre.committed);
				const generated: number[] = [pre.nextAnchor];
				const draftTokens: number[] = [];
				let anchor = pre.nextAnchor;
				let steps = 0;
				let totalDrafted = 0;
				let totalAccepted = 0;
				while (generated.length < expectedGen.length) {
					const rem = expectedGen.length - generated.length;
					const nDraft = Math.min(verifyK - 1, rem - 1);
					if (nDraft <= 0) {
						const r1 = await gpuTarget.forwardVerifyBatch([anchor], { mode: "speculative", readTaps: true });
						steps++;
						generated.push(r1.nextAnchor);
						break;
					}
					const drafted = await gpuDraftQ4Kv.draftBlock(anchor, nDraft);
					totalDrafted += drafted.draftTokens.length;
					draftTokens.push(...drafted.draftTokens);
					const ver = await gpuTarget.speculativeStep(anchor, drafted.draftTokens, { readTaps: true });
					steps++;
					totalAccepted += ver.accepted;
					const accTaps = packTargetTaps(ver.taps!, targetCfg.targetLayerIds, ver.committed, targetCfg.hiddenSize);
					await gpuDraftQ4Kv.commitContextTaps(accTaps, ver.committed);
					for (const tok of ver.emittedTokens) {
						if (generated.length < expectedGen.length) generated.push(tok);
					}
					anchor = ver.nextAnchor;
				}
				let mm = 0;
				for (let i = 0; i < expectedGen.length; i++) if (generated[i] !== expectedGen[i]) mm++;
				totalMm += mm;
				const baseline = bf16ClosedLoop.get(verifyK)!;
				let draftDiff = Math.abs(draftTokens.length - baseline.tokens.length);
				for (let i = 0; i < Math.min(draftTokens.length, baseline.tokens.length); i++) {
					if (draftTokens[i] !== baseline.tokens[i]) draftDiff++;
				}
				notes.push(`K${verifyK}: ${steps}st mm=${mm} acc=${totalAccepted}/${totalDrafted} (F16KV ${baseline.accepted}/${baseline.drafted}) draftDiff=${draftDiff}`);
			}
			checks.push({
				name: "dflare-q4kv-closed-loop-target-exact",
				pass: totalMm === 0,
				maxErr: totalMm,
				limit: 0,
				note: `12 sequential target tokens exact with Q4 drafts; ${notes.join("; ")}`,
			});
		}
		gpuTarget.destroy();
		gpuDraft.destroy();
		gpuDraftQ4Kv.destroy();

		// 8. HTTP 206 + OPFS cold/warm streaming roundtrip via InklingDFlareDrafter.fromUrl
		{
			const cacheKey = "inkling_mtp_parity_v1";
			await clearSafetensorsOpfsCache(cacheKey).catch(() => {});
			const taps4 = makeTaps(4, mtpCfg.numTaps, mtpCfg.hiddenSize, 707);
			cpuDraft.reset();
			cpuDraft.commitContextTaps(taps4, 4);
			const ref = cpuDraft.draftBlock(33, 4);

			const dCold = await InklingDFlareDrafter.fromUrl(device, "./fixture/mtp.safetensors", sharedEmbed, sharedUnembed, mtpCfg, {
				maxGlobalPositions: 64,
				useOpfsCache: true,
				cacheKey,
			});
			const coldStats = dCold.streamStats!;
			await dCold.commitContextTaps(taps4, 4);
			const outCold = await dCold.draftBlock(33, 4);
			dCold.destroy();

			const dWarm = await InklingDFlareDrafter.fromUrl(device, "./fixture/mtp.safetensors", sharedEmbed, sharedUnembed, mtpCfg, {
				maxGlobalPositions: 64,
				useOpfsCache: true,
				cacheKey,
			});
			const warmStats = dWarm.streamStats!;
			await dWarm.commitContextTaps(taps4, 4);
			const outWarm = await dWarm.draftBlock(33, 4);
			dWarm.destroy();
			await clearSafetensorsOpfsCache(cacheKey).catch(() => {});

			let mm = 0;
			for (let i = 0; i < 4; i++) {
				if (outCold.draftTokens[i] !== ref.draftTokens[i]) mm++;
				if (outWarm.draftTokens[i] !== ref.draftTokens[i]) mm++;
			}
			const warmHit = warmStats.cachedBytes > 0 && warmStats.downloadedBytes === 0;
			opfsNote = `cold dl=${(coldStats.downloadedBytes / 1e6).toFixed(2)} MB, warm opfsHit=${(warmStats.cachedBytes / 1e6).toFixed(2)} MB weight payload=${warmStats.downloadedBytes} B (header and 32 B fuse fetch excluded)`;
			checks.push({
				name: "mtp-opfs-http206-roundtrip",
				pass: mm === 0 && coldStats.downloadedBytes > 0 && warmHit,
				maxErr: mm,
				limit: 0,
				note: `${opfsNote}, mm=${mm}`,
			});
		}

		// 9. Opt-in Q4_G64 CPU parity (K=1 with logits, K=7, sliding wrap) + owned BF16 source bank release
		progress("3b/5 Running Q4_G64 drafter parity, borrowed Q4 unembed, closed-loop & screened-vocab checks...");
		{
			const cpuQ4 = new InklingDFlareCpuReference(builtMtp.safetensorsBytes, sharedEmbed, sharedUnembed, mtpCfg, 64, {
				drafterFormat: "q4",
			});
			const bf16Baseline = InklingDFlareDrafter.fromSafetensorsBuffer(
				device,
				builtMtp.safetensorsBytes,
				sharedEmbed,
				sharedUnembed,
				mtpCfg,
				{ maxGlobalPositions: 64, drafterFormat: "bf16" },
			);
			const bf16ResBytes = bf16Baseline.residentGpuBufferBytes;
			bf16Baseline.destroy();

			const gpuQ4 = InklingDFlareDrafter.fromSafetensorsBuffer(
				device,
				builtMtp.safetensorsBytes,
				sharedEmbed,
				sharedUnembed,
				mtpCfg,
				{ maxGlobalPositions: 64, drafterFormat: "q4" },
			);
			try {
				const resBefore = gpuQ4.residentGpuBufferBytes;
				const freed = await gpuQ4.releaseQuantizedSourceBanks();
				const resAfter = gpuQ4.residentGpuBufferBytes;

				const taps4 = makeTaps(4, mtpCfg.numTaps, mtpCfg.hiddenSize, 101);
				cpuQ4.commitContextTaps(taps4, 4);
				await gpuQ4.commitContextTaps(taps4, 4);

				const ref1 = cpuQ4.draftBlock(19, 1);
				const out1 = await gpuQ4.draftBlock(19, 1, { readHidden: true, readFirstLogits: true });
				const hErr1 = maxAbsDiff(out1.draftHidden!, ref1.draftHidden);
				const lErr1 = maxAbsDiff(out1.firstStepLogits!, ref1.firstStepLogits);
				const cH1 = cosSim(out1.draftHidden!, ref1.draftHidden);
				const cL1 = cosSim(out1.firstStepLogits!, ref1.firstStepLogits);

				const ref7 = cpuQ4.draftBlock(42, 7);
				const out7 = await gpuQ4.draftBlock(42, 7, { readHidden: true });
				const hErr7 = maxAbsDiff(out7.draftHidden!, ref7.draftHidden);
				const cH7 = cosSim(out7.draftHidden!, ref7.draftHidden);

				const taps6 = makeTaps(6, mtpCfg.numTaps, mtpCfg.hiddenSize, 202);
				cpuQ4.commitContextTaps(taps6, 6);
				await gpuQ4.commitContextTaps(taps6, 6);
				const refW = cpuQ4.draftBlock(77, 7);
				const outW = await gpuQ4.draftBlock(77, 7, { readHidden: true });
				const hErrW = maxAbsDiff(outW.draftHidden!, refW.draftHidden);
				const cHW = cosSim(outW.draftHidden!, refW.draftHidden);

				let mm = out1.draftTokens[0] === ref1.draftTokens[0] ? 0 : 1;
				for (let i = 0; i < 7; i++) {
					if (out7.draftTokens[i] !== ref7.draftTokens[i]) mm++;
					if (outW.draftTokens[i] !== refW.draftTokens[i]) mm++;
				}
				const worstErr = Math.max(hErr1, lErr1, hErr7, hErrW);
				const minCos = Math.min(cH1, cL1, cH7, cHW);
				const memOk = freed > 0 && gpuQ4.releasedSourceBytes === freed && resAfter < resBefore && resAfter < bf16ResBytes;
				// GPU vs CPU Q4_G64 quantizer permits <=1 code tie-flip on fast-math midpoints (inkling-dense-quant-bench);
				// verify exact token agreement + >= 0.9995 cosine similarity + bounded L_inf across all 3 layers.
				checks.push({
					name: "dflare-q4-cpu-parity-k1-k7-wrap",
					pass: mm === 0 && minCos >= 0.9995 && worstErr <= 5e-2 && memOk && gpuQ4.contextLength === 10,
					maxErr: worstErr,
					limit: 5e-2,
					note: `Q4 K1/K7/wrap mm=${mm}/15 minCos=${minCos.toFixed(6)} (h1=${hErr1.toExponential(1)}, l1=${lErr1.toExponential(1)}, h7=${hErr7.toExponential(1)}, hW=${hErrW.toExponential(1)}) res=${(bf16ResBytes / 1e6).toFixed(2)}->${(resAfter / 1e6).toFixed(2)}MB freed=${(freed / 1e6).toFixed(2)}MB`,
				});
			} finally {
				gpuQ4.destroy();
			}
		}

		// 10. Validated borrowed Q4_G64 unembed at non-zero 256B offset + non-destruction + pre-fetch guards
		{
			const align = Math.max(256, device.limits.minStorageBufferOffsetAlignment);
			const qSizes = denseQuantBufferSizes("q4", mtpCfg.vocabSize, mtpCfg.hiddenSize);
			const srcBuf = device.createBuffer({
				size: sharedUnembed.byteLength,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			const uBuf = device.createBuffer({
				size: 16,
				usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			});
			const targetLo4Buf = device.createBuffer({
				size: align + qSizes.lo4Bytes,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
			});
			const targetMetaBuf = device.createBuffer({
				size: align + qSizes.metaBytes,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
			});
			const readLo4 = device.createBuffer({
				size: 16,
				usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
			});
			const readMeta = device.createBuffer({
				size: 16,
				usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
			});
			try {
				device.queue.writeBuffer(srcBuf, 0, sharedUnembed.slice().buffer);
				device.queue.writeBuffer(uBuf, 0, new Uint32Array(denseQuantizeParams(mtpCfg.vocabSize, mtpCfg.hiddenSize)));
				const quantPipe = device.createComputePipeline({
					layout: "auto",
					compute: { module: device.createShaderModule({ code: QUANTIZE_BF16_TO_Q4_G64_WGSL }), entryPoint: "main" },
				});
				const bg = device.createBindGroup({
					layout: quantPipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: uBuf } },
						{ binding: 1, resource: { buffer: srcBuf } },
						{ binding: 2, resource: { buffer: targetLo4Buf, offset: align, size: qSizes.lo4Bytes } },
						{ binding: 3, resource: { buffer: targetMetaBuf, offset: align, size: qSizes.metaBytes } },
					],
				});
				const enc = device.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(quantPipe);
				pass.setBindGroup(0, bg);
				const [gx, gy, gz] = denseQuantizeDispatch(mtpCfg.vocabSize, mtpCfg.hiddenSize);
				pass.dispatchWorkgroups(gx, gy, gz);
				pass.end();
				device.queue.submit([enc.finish()]);
				await device.queue.onSubmittedWorkDone();

				const borrowedUnembed: InklingDrafterQ4Binding = {
					format: "q4_g64",
					lo4: { buffer: targetLo4Buf, offset: align, size: qSizes.lo4Bytes },
					meta: { buffer: targetMetaBuf, offset: align, size: qSizes.metaBytes },
				};

				// Verify all 5 negative guards fail closed with RangeError BEFORE any network fetch
				let guardsPassed = 0;
				const expectGuard = async (fn: () => Promise<unknown>) => {
					try {
						await fn();
					} catch (e) {
						if (e instanceof RangeError) guardsPassed++;
					}
				};
				await expectGuard(() =>
					InklingDFlareDrafter.fromUrl(device, "./fixture/must-not-fetch.safetensors", sharedEmbed, borrowedUnembed, mtpCfg, {
						drafterFormat: "bf16",
					}),
				);
				await expectGuard(() =>
					InklingDFlareDrafter.fromUrl(
						device,
						"./fixture/must-not-fetch.safetensors",
						sharedEmbed,
						{
							format: "q4_g64",
							lo4: { buffer: targetLo4Buf, offset: align / 2, size: qSizes.lo4Bytes },
							meta: borrowedUnembed.meta,
						},
						mtpCfg,
						{ drafterFormat: "q4" },
					),
				);
				await expectGuard(() =>
					InklingDFlareDrafter.fromUrl(
						device,
						"./fixture/must-not-fetch.safetensors",
						sharedEmbed,
						{
							format: "q4_g64",
							lo4: { buffer: targetLo4Buf, offset: align, size: qSizes.lo4Bytes - 4 },
							meta: borrowedUnembed.meta,
						},
						mtpCfg,
						{ drafterFormat: "q4" },
					),
				);
				await expectGuard(() =>
					InklingDFlareDrafter.fromUrl(
						device,
						"./fixture/must-not-fetch.safetensors",
						sharedEmbed,
						{
							format: "q4_g64",
							lo4: borrowedUnembed.lo4,
							meta: { buffer: targetMetaBuf, offset: align, size: qSizes.metaBytes - 4 },
						},
						mtpCfg,
						{ drafterFormat: "q4" },
					),
				);
				await expectGuard(() =>
					InklingDFlareDrafter.fromUrl(device, "./fixture/must-not-fetch.safetensors", sharedEmbed, borrowedUnembed, mtpCfg, {
						drafterFormat: "q3" as InklingDrafterFormat,
					}),
				);

				const dBorrowed = await InklingDFlareDrafter.fromUrl(
					device,
					"./fixture/mtp.safetensors",
					sharedEmbed,
					borrowedUnembed,
					mtpCfg,
					{ maxGlobalPositions: 64, drafterFormat: "q4", useOpfsCache: false },
				);
				const dGpuMem = InklingDFlareDrafter.fromSafetensorsBuffer(
					device,
					builtMtp.safetensorsBytes,
					sharedEmbed,
					sharedUnembed,
					mtpCfg,
					{ maxGlobalPositions: 64, drafterFormat: "q4" },
				);
				let exactGpuErr = Number.POSITIVE_INFINITY;
				let cpuCos = 0;
				let mm = 99;
				const releasedInFromUrl = dBorrowed.releasedSourceBytes;
				try {
					await dGpuMem.releaseQuantizedSourceBanks();
					const taps4 = makeTaps(4, mtpCfg.numTaps, mtpCfg.hiddenSize, 555);
					const cpuQ4 = new InklingDFlareCpuReference(builtMtp.safetensorsBytes, sharedEmbed, sharedUnembed, mtpCfg, 64, {
						drafterFormat: "q4",
					});
					cpuQ4.commitContextTaps(taps4, 4);
					const ref1 = cpuQ4.draftBlock(27, 1);
					const ref4 = cpuQ4.draftBlock(27, 4);

					await dBorrowed.commitContextTaps(taps4, 4);
					await dGpuMem.commitContextTaps(taps4, 4);
					const outB1 = await dBorrowed.draftBlock(27, 1, { readHidden: true, readFirstLogits: true });
					const outM1 = await dGpuMem.draftBlock(27, 1, { readHidden: true, readFirstLogits: true });
					const outB4 = await dBorrowed.draftBlock(27, 4, { readHidden: true });
					const outM4 = await dGpuMem.draftBlock(27, 4, { readHidden: true });

					exactGpuErr = Math.max(
						maxAbsDiff(outB1.draftHidden!, outM1.draftHidden!),
						maxAbsDiff(outB1.firstStepLogits!, outM1.firstStepLogits!),
						maxAbsDiff(outB4.draftHidden!, outM4.draftHidden!),
					);
					cpuCos = Math.min(
						cosSim(outB1.draftHidden!, ref1.draftHidden),
						cosSim(outB1.firstStepLogits!, ref1.firstStepLogits),
						cosSim(outB4.draftHidden!, ref4.draftHidden),
					);
					mm = outB1.draftTokens[0] === ref1.draftTokens[0] && outB1.draftTokens[0] === outM1.draftTokens[0] ? 0 : 1;
					for (let i = 0; i < 4; i++) {
						if (outB4.draftTokens[i] !== ref4.draftTokens[i] || outB4.draftTokens[i] !== outM4.draftTokens[i]) mm++;
					}
				} finally {
					dBorrowed.destroy();
					dGpuMem.destroy();
				}

				// Verify borrowed target Q4 unembed buffers survive drafter.destroy() intact
				const verifyEnc = device.createCommandEncoder();
				verifyEnc.copyBufferToBuffer(targetLo4Buf, align, readLo4, 0, 16);
				verifyEnc.copyBufferToBuffer(targetMetaBuf, align, readMeta, 0, 16);
				device.queue.submit([verifyEnc.finish()]);
				await Promise.all([readLo4.mapAsync(GPUMapMode.READ), readMeta.mapAsync(GPUMapMode.READ)]);
				const lo4Words = new Uint32Array(readLo4.getMappedRange()).slice();
				const metaWords = new Uint32Array(readMeta.getMappedRange()).slice();
				readLo4.unmap();
				readMeta.unmap();
				const targetAlive = lo4Words.some((w) => w !== 0) && metaWords.some((w) => w !== 0);

				checks.push({
					name: "dflare-q4-borrowed-unembed-and-guards",
					pass: guardsPassed === 5 && mm === 0 && exactGpuErr <= 1e-6 && cpuCos >= 0.9995 && releasedInFromUrl > 0 && targetAlive,
					maxErr: exactGpuErr,
					limit: 1e-6,
					note: `guards=${guardsPassed}/5 offset=${align}B vsGpuMem=${exactGpuErr.toExponential(1)} cpuCos=${cpuCos.toFixed(6)} mm=${mm}/5 freed=${(releasedInFromUrl / 1e6).toFixed(2)}MB targetAlive=${targetAlive}`,
				});
			} finally {
				srcBuf.destroy();
				uBuf.destroy();
				targetLo4Buf.destroy();
				targetMetaBuf.destroy();
				readLo4.destroy();
				readMeta.destroy();
			}
		}

		// 11. Closed-loop 48-visit InklingSpecEngine + 3-layer Q4_G64 InklingDFlareDrafter (K=4 & K=8) -> 0 token mismatches
		{
			const gpuTargetQ4 = InklingSpecEngine.fromSafetensorsBuffer(
				device,
				builtTarget.safetensorsBytes,
				targetCfg,
				builtTarget.hfQuantConfigJson,
				{ kvFormat: "f16", maxGlobalPositions: 64 },
			);
			const gpuDraftQ4 = InklingDFlareDrafter.fromSafetensorsBuffer(
				device,
				builtMtp.safetensorsBytes,
				sharedEmbed,
				sharedUnembed,
				mtpCfg,
				{ maxGlobalPositions: 64, drafterFormat: "q4" },
			);
			try {
				await gpuDraftQ4.releaseQuantizedSourceBanks();
				let totalMm = 0;
				const notes: string[] = [];
				for (const verifyK of [4, 8] as const) {
					gpuTargetQ4.reset();
					gpuDraftQ4.reset();
					const pre = await gpuTargetQ4.forwardVerifyBatch(prompt4, { mode: "prefill", readTaps: true });
					const preTaps = packTargetTaps(pre.taps!, targetCfg.targetLayerIds, pre.committed, targetCfg.hiddenSize);
					await gpuDraftQ4.commitContextTaps(preTaps, pre.committed);

					const generated: number[] = [pre.nextAnchor];
					let anchor = pre.nextAnchor;
					let steps = 0;
					while (generated.length < expectedGen.length) {
						const rem = expectedGen.length - generated.length;
						const nDraft = Math.min(verifyK - 1, rem - 1);
						if (nDraft <= 0) {
							const r1 = await gpuTargetQ4.forwardVerifyBatch([anchor], { mode: "speculative", readTaps: true });
							steps++;
							generated.push(r1.nextAnchor);
							break;
						}
						const drafted = await gpuDraftQ4.draftBlock(anchor, nDraft);
						const ver = await gpuTargetQ4.speculativeStep(anchor, drafted.draftTokens, { readTaps: true });
						steps++;
						const accTaps = packTargetTaps(ver.taps!, targetCfg.targetLayerIds, ver.committed, targetCfg.hiddenSize);
						await gpuDraftQ4.commitContextTaps(accTaps, ver.committed);
						for (const tok of ver.emittedTokens) {
							if (generated.length < expectedGen.length) generated.push(tok);
						}
						anchor = ver.nextAnchor;
					}
					let mm = 0;
					for (let i = 0; i < expectedGen.length; i++) if (generated[i] !== expectedGen[i]) mm++;
					totalMm += mm;
					notes.push(`K${verifyK}:${steps}st/${mm}mm`);
				}
				checks.push({
					name: "dflare-q4-closed-loop-k4-k8",
					pass: totalMm === 0 && gpuDraftQ4.releasedSourceBytes > 0,
					maxErr: totalMm,
					limit: 0,
					note: `lossless 48-visit target + Q4 drafter (${notes.join(", ")}) freed=${(gpuDraftQ4.releasedSourceBytes / 1e6).toFixed(2)}MB`,
				});
			} finally {
				gpuTargetQ4.destroy();
				gpuDraftQ4.destroy();
			}
		}

		// 12. Screened-vocab Q4_G64 path (V=4224 > 4096, R=256) exercising q4BatchedUnembedBase + q4ScreenedFold
		{
			const screenedCfg: InklingMtpConfig = {
				...INKLING_MTP_PARITY_CONFIG,
				vocabSize: 4224,
				unpaddedVocabSize: 4224,
				markovRank: 256,
			};
			const builtScr = buildSyntheticMtpCheckpoint(screenedCfg, 20260429);
			const cpuScr = new InklingDFlareCpuReference(
				builtScr.safetensorsBytes,
				builtScr.embedWeightBytes,
				builtScr.unembedWeightBytes,
				screenedCfg,
				32,
				{ drafterFormat: "q4" },
			);
			const gpuScr = InklingDFlareDrafter.fromSafetensorsBuffer(
				device,
				builtScr.safetensorsBytes,
				builtScr.embedWeightBytes,
				builtScr.unembedWeightBytes,
				screenedCfg,
				{ maxGlobalPositions: 32, drafterFormat: "q4" },
			);
			try {
				await gpuScr.releaseQuantizedSourceBanks();
				const taps3 = makeTaps(3, screenedCfg.numTaps, screenedCfg.hiddenSize, 808);
				cpuScr.commitContextTaps(taps3, 3);
				await gpuScr.commitContextTaps(taps3, 3);
				const ref = cpuScr.draftBlock(511, 3);
				const out = await gpuScr.draftBlock(511, 3, { readHidden: true });
				const hErr = maxAbsDiff(out.draftHidden!, ref.draftHidden);
				const hCos = cosSim(out.draftHidden!, ref.draftHidden);
				let mm = 0;
				for (let i = 0; i < 3; i++) if (out.draftTokens[i] !== ref.draftTokens[i]) mm++;
				checks.push({
					name: "dflare-q4-screened-vocab-parity",
					pass: mm === 0 && hCos >= 0.9995 && hErr <= 5e-2 && gpuScr.releasedSourceBytes > 0,
					maxErr: hErr,
					limit: 5e-2,
					note: `V=4224 R=256 screened fold (256 WGs) cos=${hCos.toFixed(6)} toks=${out.draftTokens.join(",")} mm=${mm}/3`,
				});
			} finally {
				gpuScr.destroy();
			}
		}

		// --- Part 2: Full-Dimension (H=2304, I=9216, R=256, V=201024) Paired BF16 vs Q4_G64 Timing ---
		progress(`4/5 Parity ${checks.filter((c) => c.pass).length}/${checks.length}; running full-dim BF16 vs Q4_G64 A/B timing...`);
		const taps8 = makeTaps(8, 4, 2304, 909);
		const bf16ByKey = new Map<string, number>();
		let bf16ResidentMB = 0;
		let q4BeforeMB = 0;
		let q4AfterMB = 0;
		let q4FreedMB = 0;

		for (const fmt of ["bf16", "q4"] as const) {
			const rig = InklingDFlareDrafter.createFullDimTimingRig(device, { maxGlobalPositions: 640, drafterFormat: fmt });
			try {
				if (fmt === "bf16") {
					bf16ResidentMB = rig.residentGpuBufferBytes / 1e6;
				} else {
					q4BeforeMB = rig.residentGpuBufferBytes / 1e6;
					await rig.releaseQuantizedSourceBanks();
					q4AfterMB = rig.residentGpuBufferBytes / 1e6;
					q4FreedMB = rig.releasedSourceBytes / 1e6;
				}
				for (const targetCtx of [128, 512]) {
					while (rig.contextLength < targetCtx) {
						await rig.commitContextTaps(taps8, Math.min(8, targetCtx - rig.contextLength));
					}
					for (const numDraft of [3, 7]) {
						await rig.draftBlock(42, numDraft);
						const gSamples: number[] = [];
						const wSamples: number[] = [];
						for (let r = 0; r < 5; r++) {
							const res = await rig.draftBlock(42 + r, numDraft);
							if (res.gpuMs !== null && Number.isFinite(res.gpuMs)) gSamples.push(res.gpuMs);
							wSamples.push(res.wallMs);
						}
						const medG = gSamples.length > 0 ? median(gSamples) : median(wSamples);
						const p10G = gSamples.length > 0 ? p10(gSamples) : p10(wSamples);
						const medW = median(wSamples);
						const key = `${targetCtx}:${numDraft}`;
						let speedupVsBf16: number | undefined;
						if (fmt === "bf16") {
							bf16ByKey.set(key, medG);
						} else {
							const base = bf16ByKey.get(key);
							if (base && medG > 0) speedupVsBf16 = Number((base / medG).toFixed(2));
						}
						fullDim.push({
							format: fmt,
							ctxLen: targetCtx,
							numDraft,
							medGpuMs: Number(medG.toFixed(2)),
							p10GpuMs: Number(p10G.toFixed(2)),
							medWallMs: Number(medW.toFixed(2)),
							msPerDraftTok: Number((medG / numDraft).toFixed(2)),
							speedupVsBf16,
						});
					}
				}
			} finally {
				rig.destroy();
			}
		}
		fullDimMem = {
			bf16ResidentMB: Number(bf16ResidentMB.toFixed(2)),
			q4ResidentBeforeReleaseMB: Number(q4BeforeMB.toFixed(2)),
			q4ResidentAfterReleaseMB: Number(q4AfterMB.toFixed(2)),
			q4ReleasedSourceMB: Number(q4FreedMB.toFixed(2)),
		};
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
		device.destroy();
		devicesDestroyed++;
	}

	const ok = checks.length === 17 && checks.every((c) => c.pass) && gpuErrors.length === 0 && devicesCreated === devicesDestroyed;
	const payload = {
		ok,
		adapter: adapterLabel,
		gpuLifecycle: { devicesCreated, devicesDestroyed },
		gpuErrors,
		checksPassed: checks.filter((c) => c.pass).length,
		checksTotal: checks.length,
		checks,
		opfsNote,
		fullDimMem,
		fullDim,
	};
	renderReport(app, { ok, adapter: adapterLabel, devicesCreated, devicesDestroyed, gpuErrors, checks, fullDim, fullDimMem, opfsNote });
	await fetch("./api/result", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(payload),
	});
}

void main();
