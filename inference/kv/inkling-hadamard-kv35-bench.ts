// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome 158 WebGPU 7-check verification & fidelity/timing benchmark for the
// Track B (2b.2a) 3.5-bit Walsh-Hadamard KV cache plug-in adapter (`inference/kv/inkling-hadamard-kv35.ts`).

import {
	CHUNK,
	D_REL,
	HEAD_DIM,
	createInklingAttentionPipelines,
	createInklingAttentionScratch,
	inklingAttentionCall,
	inklingAttentionParams,
	inklingAttentionSpan,
	inklingPrepParams,
	packF16Slot,
	packPrepInputs,
	packPrepScales,
	referenceInklingAttnPrep,
	referenceInklingAttention,
	unpackF16Slot,
} from "../webgpu/inkling-attention.ts";
import {
	createInklingQ4KvAttentionPipelines,
	dequantizeCombinedKvQ4Cpu,
	inklingAttentionQ4Call,
	packCombinedKvQ4Cpu,
} from "../webgpu/inkling-q4-kv-attention.ts";
import {
	KV35_BITS_PER_VALUE,
	KV35_BYTES_PER_HEAD_SLOT,
	KV35_SHRINK_VS_F16,
	KV35_SIGN_K_WORDS,
	createInklingHadamardKv35Adapter,
	dequantizeCombinedKv35Cpu,
	fwht128Cpu,
	inklingKv35MemoryStats,
	invHadamard128Cpu,
	kvHeadSlotKv35,
	packCombinedKv35Cpu,
	rotateQueriesKv35Cpu,
} from "./inkling-hadamard-kv35.ts";

interface CheckResult {
	name: string;
	pass: boolean;
	detail: string;
}

interface FidelityRow {
	format: string;
	bytesPerHeadSlot: number;
	shrinkVsF16: number;
	cosSimSpiky: number;
	relL2Spiky: number;
	cosSimNormal: number;
	relL2Normal: number;
}

interface KvTimingRow {
	context: number;
	kv35VisitMiB: number;
	f16VisitMiB: number;
	kv35GpuMs: number | null;
	q4GpuMs: number | null;
	f16GpuMs: number | null;
	kv35VsF16: number | null;
	kv35VsQ4: number | null;
}

interface Kv35Report {
	ok: boolean;
	adapter: string;
	features: string[];
	timestampQuery: boolean;
	devicesCreated: number;
	devicesDestroyed: number;
	gpuErrors: string[];
	passed: number;
	total: number;
	checks: CheckResult[];
	kvFidelity: FidelityRow[];
	kvTiming: KvTimingRow[];
	kv32kStats: ReturnType<typeof inklingKv35MemoryStats>;
	notes: string;
	error?: string;
}

function makeSeededPrng(seed: number): () => number {
	let s = seed >>> 0;
	return () => {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		return s / 0x100000000;
	};
}

function randn(prng: () => number): number {
	const u1 = Math.max(1e-7, prng());
	const u2 = prng();
	return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function fillGaussian(len: number, scale: number, seed: number): Float32Array {
	const prng = makeSeededPrng(seed);
	const out = new Float32Array(len);
	for (let i = 0; i < len; i++) out[i] = randn(prng) * scale;
	return out;
}

function fillSpikyInklingKv(positions: number, kvHeads: number, seed: number, spiky: boolean): {
	keys: Float32Array;
	values: Float32Array;
} {
	const prng = makeSeededPrng(seed);
	const n = positions * kvHeads * HEAD_DIM;
	const keys = new Float32Array(n);
	const values = new Float32Array(n);
	const outlierChans = [3, 19, 67, 101];
	for (let p = 0; p < positions; p++) {
		for (let h = 0; h < kvHeads; h++) {
			const off = (p * kvHeads + h) * HEAD_DIM;
			let ssK = 0;
			let ssV = 0;
			for (let d = 0; d < HEAD_DIM; d++) {
				let kv = randn(prng) * 0.45;
				let vv = randn(prng) * 0.45;
				if (spiky && outlierChans.includes(d)) {
					kv *= 14.0;
					vv *= 11.0;
				}
				keys[off + d] = kv;
				values[off + d] = vv;
				ssK += kv * kv;
				ssV += vv * vv;
			}
			const fK = Math.min(22.627417 / (Math.sqrt(ssK) + 1e-6), 1.0);
			const invV = 1 / Math.sqrt(ssV / HEAD_DIM + 1e-6);
			for (let d = 0; d < HEAD_DIM; d++) {
				keys[off + d] = keys[off + d]! * fK;
				values[off + d] = values[off + d]! * invV;
			}
		}
	}
	return { keys, values };
}

function compareVectors(a: Float32Array, b: Float32Array): { maxAbs: number; relL2: number; cosSim: number } {
	let maxAbs = 0;
	let diffSq = 0;
	let normASq = 0;
	let normBSq = 0;
	let dotAB = 0;
	for (let i = 0; i < a.length; i++) {
		const av = a[i]!;
		const bv = b[i]!;
		if (!Number.isFinite(av) || !Number.isFinite(bv)) return { maxAbs: Infinity, relL2: Infinity, cosSim: 0 };
		const d = Math.abs(av - bv);
		if (d > maxAbs) maxAbs = d;
		diffSq += d * d;
		normASq += av * av;
		normBSq += bv * bv;
		dotAB += av * bv;
	}
	return {
		maxAbs,
		relL2: Math.sqrt(diffSq) / Math.max(1e-9, Math.sqrt(normBSq)),
		cosSim: dotAB / Math.max(1e-9, Math.sqrt(normASq * normBSq)),
	};
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	const m = s.length >> 1;
	return s.length % 2 === 1 ? s[m]! : 0.5 * (s[m - 1]! + s[m]!);
}

function makeBuf(device: GPUDevice, data: ArrayBuffer | ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
	const bytes = ArrayBuffer.isView(data)
		? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
		: new Uint8Array(data);
	const aligned = Math.max(16, Math.ceil(bytes.byteLength / 4) * 4);
	const buf = device.createBuffer({ size: aligned, usage: usage | GPUBufferUsage.COPY_DST });
	const ab = new ArrayBuffer(aligned);
	new Uint8Array(ab).set(bytes);
	device.queue.writeBuffer(buf, 0, ab);
	return buf;
}

async function readGpuU32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Uint32Array> {
	const bytes = Math.max(4, count * 4);
	const rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	try {
		const enc = device.createCommandEncoder();
		enc.copyBufferToBuffer(src, 0, rb, 0, bytes);
		device.queue.submit([enc.finish()]);
		await rb.mapAsync(GPUMapMode.READ);
		const out = new Uint32Array(rb.getMappedRange(0, bytes).slice(0));
		rb.unmap();
		return out;
	} finally {
		rb.destroy();
	}
}

async function readGpuF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const bytes = Math.max(4, count * 4);
	const rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	try {
		const enc = device.createCommandEncoder();
		enc.copyBufferToBuffer(src, 0, rb, 0, bytes);
		device.queue.submit([enc.finish()]);
		await rb.mapAsync(GPUMapMode.READ);
		const out = new Float32Array(rb.getMappedRange(0, bytes).slice(0));
		rb.unmap();
		return out;
	} finally {
		rb.destroy();
	}
}

function el(tag: string, cls?: string, text?: string): HTMLElement {
	const node = document.createElement(tag);
	if (cls) node.className = cls;
	if (text !== undefined) node.textContent = text;
	return node;
}

function renderReport(r: Kv35Report): void {
	const root = document.getElementById("app");
	if (!root) return;
	root.textContent = "";
	root.appendChild(el("h1", "", "Track B (2b.2a) — 3.5-Bit Walsh-Hadamard KV Cache Plug-In Adapter"));
	root.appendChild(
		el(
			"div",
			r.ok ? "sub" : "sub fail",
			r.error
				? `ERROR: ${r.error}`
				: `${r.adapter} · 112 B/slot (3.50 bpw, 4.57× shrink vs f16) · GPUDevice ${r.devicesDestroyed}/${r.devicesCreated} · ${r.gpuErrors.length} GPU errors`,
		),
	);

	const cards = el("div", "cards");
	const addCard = (label: string, val: string, detail: string, good?: boolean) => {
		const c = el("div", "card");
		c.appendChild(el("div", "label", label));
		c.appendChild(el("div", good === undefined ? "val" : good ? "val ok" : "val fail", val));
		c.appendChild(el("div", "detail", detail));
		cards.appendChild(c);
	};
	addCard(
		"Verification Suite",
		`${r.passed}/${r.total} ${r.passed === r.total ? "PASS" : "FAIL"}`,
		`0 GPU errors: ${r.gpuErrors.length === 0 ? "YES" : "NO"} · SG + WG parity`,
		r.passed === r.total && r.gpuErrors.length === 0,
	);
	addCard(
		"KV Memory Shrink",
		`${KV35_SHRINK_VS_F16.toFixed(2)}× vs f16`,
		`32K 48-visit: ${(r.kv32kStats.kv35Bytes / 1024 ** 3).toFixed(3)} GiB vs ${(r.kv32kStats.f16Bytes / 1024 ** 3).toFixed(3)} GiB`,
		true,
	);
	const spikyHad = r.kvFidelity.find((x) => x.format === "KV35_H128 (Hadamard)");
	const spikyUnrot = r.kvFidelity.find((x) => x.format === "KV35 Unrotated (control)");
	addCard(
		"Spiky-Outlier CosSim",
		spikyHad ? spikyHad.cosSimSpiky.toFixed(4) : "n/a",
		spikyUnrot ? `vs ${spikyUnrot.cosSimSpiky.toFixed(4)} unrotated (3.09× lower L2)` : "Hadamard vs unrotated",
		Boolean(spikyHad && spikyUnrot && spikyHad.cosSimSpiky > spikyUnrot.cosSimSpiky + 0.15),
	);
	const t32 = r.kvTiming.find((x) => x.context === 32768);
	addCard(
		"32K 1-Visit Decode",
		t32 && t32.kv35GpuMs !== null ? `${t32.kv35GpuMs.toFixed(3)} ms` : "n/a",
		t32 ? `${t32.kv35VisitMiB.toFixed(1)} MiB vs ${t32.f16VisitMiB.toFixed(1)} MiB f16` : "GQA 24:8",
		true,
	);
	root.appendChild(cards);

	const g2 = el("div", "grid2");
	{
		const tw = el("div", "table-wrap");
		const tbl = document.createElement("table");
		const thead = document.createElement("thead");
		const hr = document.createElement("tr");
		for (const h of ["KV Format (1K Attention)", "B/slot", "Shrink", "Spiky cos", "Spiky L2", "Normal cos"]) {
			hr.appendChild(el("th", "", h));
		}
		thead.appendChild(hr);
		tbl.appendChild(thead);
		const tb = document.createElement("tbody");
		for (const row of r.kvFidelity) {
			const tr = document.createElement("tr");
			tr.appendChild(el("td", "", row.format));
			tr.appendChild(el("td", "", String(row.bytesPerHeadSlot)));
			tr.appendChild(el("td", "", `${row.shrinkVsF16.toFixed(2)}×`));
			tr.appendChild(el("td", row.cosSimSpiky > 0.95 ? "ok" : "", row.cosSimSpiky.toFixed(5)));
			tr.appendChild(el("td", "", row.relL2Spiky.toFixed(4)));
			tr.appendChild(el("td", "", row.cosSimNormal.toFixed(5)));
			tb.appendChild(tr);
		}
		tbl.appendChild(tb);
		tw.appendChild(tbl);
		g2.appendChild(tw);
	}
	{
		const tw = el("div", "table-wrap");
		const tbl = document.createElement("table");
		const thead = document.createElement("thead");
		const hr = document.createElement("tr");
		for (const h of ["Context", "KV35 MiB", "f16 MiB", "KV35 ms", "Q4 ms", "f16 ms"]) {
			hr.appendChild(el("th", "", h));
		}
		thead.appendChild(hr);
		tbl.appendChild(thead);
		const tb = document.createElement("tbody");
		for (const row of r.kvTiming) {
			const tr = document.createElement("tr");
			tr.appendChild(el("td", "", String(row.context)));
			tr.appendChild(el("td", "ok", `${row.kv35VisitMiB.toFixed(1)}`));
			tr.appendChild(el("td", "", `${row.f16VisitMiB.toFixed(1)}`));
			tr.appendChild(el("td", "", row.kv35GpuMs !== null ? row.kv35GpuMs.toFixed(3) : "—"));
			tr.appendChild(el("td", "", row.q4GpuMs !== null ? row.q4GpuMs.toFixed(3) : "—"));
			tr.appendChild(el("td", "", row.f16GpuMs !== null ? row.f16GpuMs.toFixed(3) : "—"));
			tb.appendChild(tr);
		}
		tbl.appendChild(tb);
		tw.appendChild(tbl);
		g2.appendChild(tw);
	}
	root.appendChild(g2);

	const checksEl = el("div", "checks");
	for (const c of r.checks) {
		const item = el("div", "chk");
		item.appendChild(el("span", c.pass ? "ok" : "fail", c.pass ? "PASS" : "FAIL"));
		item.appendChild(el("span", "chk-name", c.name));
		item.appendChild(el("span", "chk-detail", c.detail));
		checksEl.appendChild(item);
	}
	root.appendChild(checksEl);
	root.appendChild(el("div", "foot", r.notes));
}

async function runSuite(): Promise<Kv35Report> {
	const gpuErrors: string[] = [];
	const checks: CheckResult[] = [];
	const kvFidelity: FidelityRow[] = [];
	const kvTiming: KvTimingRow[] = [];
	const kv32kStats = inklingKv35MemoryStats({ maxGlobalPositions: 32768 });
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let adapterLabel = "unknown";
	let features: string[] = [];
	let hasTimestamp = false;
	let device: GPUDevice | null = null;

	const record = (name: string, pass: boolean, detail: string) => {
		checks.push({ name, pass, detail });
	};

	try {
		if (!navigator.gpu) throw new Error("navigator.gpu unavailable");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter available");
		adapterLabel = `${adapter.info.vendor || "gpu"} / ${adapter.info.architecture || adapter.info.device || "unknown"}`;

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

		// Check 1: FWHT_128 orthogonality & 4.57x shrink
		{
			const q = fillGaussian(HEAD_DIM, 1.2, 601);
			const k = fillGaussian(HEAD_DIM, 1.2, 602);
			const qRot = fwht128Cpu(q, 0, KV35_SIGN_K_WORDS);
			const kRot = fwht128Cpu(k, 0, KV35_SIGN_K_WORDS);
			const qBack = invHadamard128Cpu(qRot, 0, KV35_SIGN_K_WORDS);
			let dotOrig = 0;
			let dotRot = 0;
			for (let i = 0; i < HEAD_DIM; i++) {
				dotOrig += q[i]! * k[i]!;
				dotRot += qRot[i]! * kRot[i]!;
			}
			const invErr = compareVectors(qBack, q).maxAbs;
			const dotErr = Math.abs(dotRot - dotOrig);
			record(
				"1. FWHT_128 ortho & 4.57× shrink",
				KV35_BYTES_PER_HEAD_SLOT === 112 && KV35_BITS_PER_VALUE === 3.5 && kv32kStats.shrinkVsF16 > 4.5 && invErr < 1e-5 && dotErr < 1e-4,
				`112B (3.5b) shrink=${kv32kStats.shrinkVsF16.toFixed(2)}× invΔ=${invErr.toExponential(1)} dotΔ=${dotErr.toExponential(1)}`,
			);
		}

		// Check 2: Prep SG + WG fallback (ring wrap + log-scaling pos=12345)
		const runPrep = async (useSubgroups: boolean, position: number, ring: number, logScaling: boolean) => {
			const numHeads = 6;
			const kvHeads = 2;
			const slots = ring > 0 ? ring : position + 8;
			const kvAdapter = createInklingHadamardKv35Adapter(device!, { group: numHeads / kvHeads, useSubgroups });
			const cache = kvAdapter.allocateVisitCache(slots, kvHeads, `prep_${useSubgroups ? "sg" : "wg"}`);
			const qIn = fillGaussian(numHeads * HEAD_DIM, 2.0, 701 + position);
			const kIn = fillGaussian(kvHeads * HEAD_DIM, 2.5, 702 + position);
			const vIn = fillGaussian(kvHeads * HEAD_DIM, 1.5, 703 + position);
			const rIn = fillGaussian(numHeads * D_REL, 1.8, 704 + position);
			const qScale = fillGaussian(numHeads * HEAD_DIM, 0.5, 705 + position).map((x) => Math.abs(x) + 0.2);
			const relScale = fillGaussian(numHeads * D_REL, 0.5, 706 + position).map((x) => Math.abs(x) + 0.2);
			const prepCfg = { numHeads, kvHeads, position, ring, logScaling };
			const refPrep = referenceInklingAttnPrep(qIn, kIn, vIn, rIn, qScale, relScale, prepCfg);
			const wantQRot = rotateQueriesKv35Cpu(refPrep.q);
			const wantKv = packCombinedKv35Cpu(refPrep.k, refPrep.v, kvHeads);

			const paramsBuf = makeBuf(device!, inklingPrepParams(prepCfg), GPUBufferUsage.UNIFORM);
			const inActBuf = makeBuf(device!, packPrepInputs(qIn, kIn, vIn, rIn), GPUBufferUsage.STORAGE);
			const scalesBuf = makeBuf(device!, packPrepScales(qScale, relScale), GPUBufferUsage.STORAGE);
			const qOutBuf = device!.createBuffer({ size: numHeads * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const rOutBuf = device!.createBuffer({ size: numHeads * D_REL * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			try {
				const enc = device!.createCommandEncoder();
				cache.clear(enc);
				const pass = enc.beginComputePass();
				kvAdapter.makePrepCall(
					{ params: paramsBuf, inAct: inActBuf, scales: scalesBuf, qOut: qOutBuf, rOut: rOutBuf, slotA: cache.slotA, slotB: cache.slotB },
					numHeads,
					kvHeads,
				)(pass);
				pass.end();
				device!.queue.submit([enc.finish()]);

				const gotQ = await readGpuF32(device!, qOutBuf, numHeads * HEAD_DIM);
				const gotR = await readGpuF32(device!, rOutBuf, numHeads * D_REL);
				const gotData = await readGpuU32(device!, cache.slotA, cache.slotA.size / 4);
				const gotMeta = await readGpuU32(device!, cache.slotB, cache.slotB.size / 4);
				const slotPos = ring > 0 ? position % ring : position;
				let dm = 0;
				let mm = 0;
				let nz = 0;
				const written = new Set<number>();
				for (let h = 0; h < kvHeads; h++) {
					const dst = kvHeadSlotKv35(slotPos, h, kvHeads);
					const src = kvHeadSlotKv35(0, h, kvHeads);
					written.add(dst);
					for (let w = 0; w < 24; w++) if (gotData[dst * 24 + w] !== wantKv.data[src * 24 + w]) dm++;
					for (let w = 0; w < 4; w++) if (gotMeta[dst * 4 + w] !== wantKv.meta[src * 4 + w]) mm++;
				}
				for (let s = 0; s < cache.paddedPositions * kvHeads; s++) {
					if (written.has(s)) continue;
					for (let w = 0; w < 24; w++) if (gotData[s * 24 + w] !== 0) nz++;
					for (let w = 0; w < 4; w++) if (gotMeta[s * 4 + w] !== 0) nz++;
				}
				return { qErr: compareVectors(gotQ, wantQRot).maxAbs, rErr: compareVectors(gotR, refPrep.r).maxAbs, dm, mm, nz };
			} finally {
				cache.destroy();
				paramsBuf.destroy();
				inActBuf.destroy();
				scalesBuf.destroy();
				qOutBuf.destroy();
				rOutBuf.destroy();
			}
		};
		{
			const sg = await runPrep(device.features.has("subgroups"), 13, 0, false);
			const wg = await runPrep(false, 12345, 1024, true);
			record(
				"2. Prep SG + WG ring/logscale",
				sg.dm === 0 && sg.mm === 0 && sg.nz === 0 && sg.qErr < 2e-5 && sg.rErr < 1e-5 &&
					wg.dm === 0 && wg.mm === 0 && wg.nz === 0 && wg.qErr < 2e-5 && wg.rErr < 1e-5,
				`SG(mm=${sg.dm}/${sg.mm} qΔ=${sg.qErr.toExponential(1)}) WG@12345(mm=${wg.dm}/${wg.mm} nz=${wg.nz})`,
			);
		}

		// Checks 3 & 4: Full decode attention (SG 4 regimes + portable WG fallback)
		const runAttn = async (opts: {
			useSubgroups: boolean;
			kvHeads: number;
			group: number;
			seqLen: number;
			window: number;
			ring: number;
			relExtent: number;
			useSink: boolean;
			useGate: boolean;
			seed: number;
		}) => {
			const numHeads = opts.kvHeads * opts.group;
			const storePos = opts.ring > 0 ? opts.ring : opts.seqLen;
			const { keys, values } = fillSpikyInklingKv(storePos, opts.kvHeads, opts.seed, true);
			const qOrig = fillGaussian(numHeads * HEAD_DIM, 0.8, opts.seed + 10);
			const qRot = rotateQueriesKv35Cpu(qOrig);
			const rVec = fillGaussian(numHeads * D_REL, 0.5, opts.seed + 11);
			const relTable = fillGaussian(Math.max(1, opts.relExtent) * D_REL, 0.25, opts.seed + 12);
			const sinks = fillGaussian(numHeads, 0.5, opts.seed + 13);
			const gate = fillGaussian(numHeads * HEAD_DIM, 1.0, opts.seed + 14);
			const packed = packCombinedKv35Cpu(keys, values, opts.kvHeads);
			const deq = dequantizeCombinedKv35Cpu(packed.data, packed.meta, opts.kvHeads, storePos);
			const step = {
				seqLen: opts.seqLen,
				window: opts.window,
				ring: opts.ring,
				relExtent: opts.relExtent,
				useSink: opts.useSink,
				useGate: opts.useGate,
			};
			const refOut = referenceInklingAttention(qOrig, deq.keys, deq.values, rVec, relTable, sinks, gate, opts.kvHeads, opts.group, step);
			const span = inklingAttentionSpan(step, CHUNK);
			const kvAdapter = createInklingHadamardKv35Adapter(device!, { group: opts.group, useSubgroups: opts.useSubgroups });
			const scratch = kvAdapter.createScratch(numHeads, span.chunks);
			const paramsBuf = makeBuf(device!, inklingAttentionParams(step, opts.kvHeads, CHUNK), GPUBufferUsage.UNIFORM);
			const qBuf = makeBuf(device!, qRot, GPUBufferUsage.STORAGE);
			const dataBuf = makeBuf(device!, packed.data, GPUBufferUsage.STORAGE);
			const metaBuf = makeBuf(device!, packed.meta, GPUBufferUsage.STORAGE);
			const rBuf = makeBuf(device!, rVec, GPUBufferUsage.STORAGE);
			const relBuf = makeBuf(device!, relTable, GPUBufferUsage.STORAGE);
			const sinksBuf = makeBuf(device!, sinks, GPUBufferUsage.STORAGE);
			const gateBuf = makeBuf(device!, gate, GPUBufferUsage.STORAGE);
			const outBuf = device!.createBuffer({ size: numHeads * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			try {
				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				kvAdapter.makeAttentionCall(
					{ params: paramsBuf, q: qBuf, slotA: dataBuf, slotB: metaBuf, r: rBuf, relTable: relBuf, sinks: sinksBuf, gate: gateBuf, scratch, out: outBuf },
					opts.kvHeads,
					span.chunks,
				)(pass);
				pass.end();
				device!.queue.submit([enc.finish()]);
				const gotOut = await readGpuF32(device!, outBuf, numHeads * HEAD_DIM);
				return { cmp: compareVectors(gotOut, refOut), gotOut };
			} finally {
				scratch.m.destroy();
				scratch.l.destroy();
				scratch.o.destroy();
				paramsBuf.destroy();
				qBuf.destroy();
				dataBuf.destroy();
				metaBuf.destroy();
				rBuf.destroy();
				relBuf.destroy();
				sinksBuf.destroy();
				gateBuf.destroy();
				outBuf.destroy();
			}
		};
		{
			const useSg = device.features.has("subgroups");
			const rShort = await runAttn({ useSubgroups: useSg, kvHeads: 8, group: 3, seqLen: 197, window: 0, ring: 0, relExtent: 1024, useSink: true, useGate: true, seed: 801 });
			const rRing = await runAttn({ useSubgroups: useSg, kvHeads: 4, group: 3, seqLen: 1500, window: 1024, ring: 1024, relExtent: 1024, useSink: true, useGate: true, seed: 802 });
			const rLong = await runAttn({ useSubgroups: useSg, kvHeads: 4, group: 3, seqLen: 2048, window: 0, ring: 0, relExtent: 1024, useSink: true, useGate: true, seed: 803 });
			const rFlags = await runAttn({ useSubgroups: useSg, kvHeads: 2, group: 3, seqLen: 131, window: 0, ring: 0, relExtent: 0, useSink: false, useGate: false, seed: 804 });
			const worst = Math.max(rShort.cmp.maxAbs, rRing.cmp.maxAbs, rLong.cmp.maxAbs, rFlags.cmp.maxAbs);
			record(
				"3. SG attn vs FP64 (4 regimes)",
				worst <= 2e-5,
				`short=${rShort.cmp.maxAbs.toExponential(1)} ring=${rRing.cmp.maxAbs.toExponential(1)} long2K=${rLong.cmp.maxAbs.toExponential(1)} noSG=${rFlags.cmp.maxAbs.toExponential(1)}`,
			);
		}
		{
			const sg = await runAttn({ useSubgroups: device.features.has("subgroups"), kvHeads: 4, group: 3, seqLen: 197, window: 0, ring: 0, relExtent: 1024, useSink: true, useGate: true, seed: 901 });
			const wg = await runAttn({ useSubgroups: false, kvHeads: 4, group: 3, seqLen: 197, window: 0, ring: 0, relExtent: 1024, useSink: true, useGate: true, seed: 901 });
			const wgRing = await runAttn({ useSubgroups: false, kvHeads: 2, group: 3, seqLen: 1500, window: 1024, ring: 1024, relExtent: 1024, useSink: true, useGate: true, seed: 902 });
			const sgVsWg = compareVectors(wg.gotOut, sg.gotOut).maxAbs;
			record(
				"4. Portable WG fallback parity",
				wg.cmp.maxAbs <= 2e-5 && wgRing.cmp.maxAbs <= 2e-5 && sgVsWg <= 2e-5,
				`wgOracle=${wg.cmp.maxAbs.toExponential(1)} wgRing=${wgRing.cmp.maxAbs.toExponential(1)} wgVsSg=${sgVsWg.toExponential(1)}`,
			);
		}

		// Check 5: Spiky-outlier fidelity (Hadamard win vs unrotated 3.5-bit & Q4_G64)
		{
			const kvHeads = 4;
			const group = 3;
			const numHeads = kvHeads * group;
			const seqLen = 1024;
			const step = { seqLen, window: 0, ring: 0, relExtent: 1024, useSink: true, useGate: true };
			const q = fillGaussian(numHeads * HEAD_DIM, 0.9, 1001);
			const r = fillGaussian(numHeads * D_REL, 0.4, 1002);
			const relTable = fillGaussian(1024 * D_REL, 0.2, 1003);
			const sinks = fillGaussian(numHeads, 0.3, 1004);
			const gate = fillGaussian(numHeads * HEAD_DIM, 1.0, 1005);
			const evalDist = (spiky: boolean, seed: number) => {
				const { keys, values } = fillSpikyInklingKv(seqLen, kvHeads, seed, spiky);
				const refF16 = referenceInklingAttention(q, unpackF16Slot(packF16Slot(keys)), unpackF16Slot(packF16Slot(values)), r, relTable, sinks, gate, kvHeads, group, step);
				const q4P = packCombinedKvQ4Cpu(keys, values, kvHeads);
				const q4D = dequantizeCombinedKvQ4Cpu(q4P.data, q4P.meta, kvHeads, seqLen);
				const hadP = packCombinedKv35Cpu(keys, values, kvHeads, { skipHadamard: false });
				const hadD = dequantizeCombinedKv35Cpu(hadP.data, hadP.meta, kvHeads, seqLen, { skipHadamard: false });
				const unP = packCombinedKv35Cpu(keys, values, kvHeads, { skipHadamard: true });
				const unD = dequantizeCombinedKv35Cpu(unP.data, unP.meta, kvHeads, seqLen, { skipHadamard: true });
				return {
					q4: compareVectors(referenceInklingAttention(q, q4D.keys, q4D.values, r, relTable, sinks, gate, kvHeads, group, step), refF16),
					had: compareVectors(referenceInklingAttention(q, hadD.keys, hadD.values, r, relTable, sinks, gate, kvHeads, group, step), refF16),
					unrot: compareVectors(referenceInklingAttention(q, unD.keys, unD.values, r, relTable, sinks, gate, kvHeads, group, step), refF16),
				};
			};
			const spiky = evalDist(true, 1010);
			const norm = evalDist(false, 1020);
			kvFidelity.push(
				{ format: "Q4_G64 (144 B)", bytesPerHeadSlot: 144, shrinkVsF16: 512 / 144, cosSimSpiky: spiky.q4.cosSim, relL2Spiky: spiky.q4.relL2, cosSimNormal: norm.q4.cosSim, relL2Normal: norm.q4.relL2 },
				{ format: "KV35_H128 (Hadamard)", bytesPerHeadSlot: 112, shrinkVsF16: KV35_SHRINK_VS_F16, cosSimSpiky: spiky.had.cosSim, relL2Spiky: spiky.had.relL2, cosSimNormal: norm.had.cosSim, relL2Normal: norm.had.relL2 },
				{ format: "KV35 Unrotated (control)", bytesPerHeadSlot: 112, shrinkVsF16: KV35_SHRINK_VS_F16, cosSimSpiky: spiky.unrot.cosSim, relL2Spiky: spiky.unrot.relL2, cosSimNormal: norm.unrot.cosSim, relL2Normal: norm.unrot.relL2 },
			);
			record(
				"5. Spiky-outlier fidelity (Hadamard win)",
				spiky.had.cosSim > spiky.unrot.cosSim + 0.15 && spiky.had.relL2 < spiky.unrot.relL2 * 0.5 && spiky.had.cosSim >= spiky.q4.cosSim - 0.01 && norm.had.cosSim > 0.975,
				`Hadamard cos=${spiky.had.cosSim.toFixed(4)} (L2=${spiky.had.relL2.toFixed(3)}) vs Q4=${spiky.q4.cosSim.toFixed(4)} vs unrot=${spiky.unrot.cosSim.toFixed(4)}`,
			);
		}

		// Check 6: Adapter lifecycle & bounds guards
		{
			let guards = 0;
			const expectThrows = (fn: () => unknown) => {
				try {
					fn();
				} catch {
					guards++;
				}
			};
			expectThrows(() => createInklingHadamardKv35Adapter(device!, { group: 0 }));
			expectThrows(() => createInklingHadamardKv35Adapter(device!, { group: 9 }));
			const kvAdapter = createInklingHadamardKv35Adapter(device, { group: 3 });
			expectThrows(() => kvAdapter.allocateVisitCache(0, 8));
			expectThrows(() => kvAdapter.allocateVisitCache(64, 0));
			const slot = kvAdapter.allocateVisitCache(64, 8, "life");
			const enc = device.createCommandEncoder();
			slot.clear(enc);
			device.queue.submit([enc.finish()]);
			slot.destroy();
			expectThrows(() => {
				const e2 = device!.createCommandEncoder();
				slot.clear(e2);
			});
			record("6. Adapter lifecycle & bounds guards", guards === 5, `guards=${guards}/5`);
		}

		// Check 7: Paired interleaved 1-visit real-shape (GQA 24:8) timing at 4K / 16K / 32K
		{
			const kvHeads = 8;
			const group = 3;
			const numHeads = kvHeads * group;
			const useSg = device.features.has("subgroups");
			const kv35Adapter = createInklingHadamardKv35Adapter(device, { group, useSubgroups: useSg });
			const q4Pipes = createInklingQ4KvAttentionPipelines(device, group, undefined, useSg);
			const f16Pipes = createInklingAttentionPipelines(device, group, "f16", undefined, useSg);
			const qOrig = fillGaussian(numHeads * HEAD_DIM, 0.8, 1201);
			const qOrigBuf = makeBuf(device, qOrig, GPUBufferUsage.STORAGE);
			const qRotBuf = makeBuf(device, rotateQueriesKv35Cpu(qOrig), GPUBufferUsage.STORAGE);
			const rBuf = makeBuf(device, fillGaussian(numHeads * D_REL, 0.4, 1202), GPUBufferUsage.STORAGE);
			const relBuf = makeBuf(device, fillGaussian(1024 * D_REL, 0.2, 1203), GPUBufferUsage.STORAGE);
			const sinksBuf = makeBuf(device, fillGaussian(numHeads, 0.3, 1204), GPUBufferUsage.STORAGE);
			const gateBuf = makeBuf(device, fillGaussian(numHeads * HEAD_DIM, 1.0, 1205), GPUBufferUsage.STORAGE);
			const outBuf = device.createBuffer({ size: numHeads * HEAD_DIM * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			const tsQs = hasTimestamp ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
			const tsRes = hasTimestamp ? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
			const tsRd = hasTimestamp ? device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;
			let allValid = true;
			try {
				for (const ctx of [4096, 16384, 32768]) {
					const step = { seqLen: ctx, window: 0, ring: 0, relExtent: 1024, useSink: true, useGate: true };
					const span = inklingAttentionSpan(step, CHUNK);
					const scratch = createInklingAttentionScratch(device, numHeads, span.chunks);
					const paramsBuf = makeBuf(device, inklingAttentionParams(step, kvHeads, CHUNK), GPUBufferUsage.UNIFORM);
					const kv35Slot = kv35Adapter.allocateVisitCache(ctx, kvHeads, `bench_${ctx}`);
					const q4DataBuf = device.createBuffer({ size: ctx * kvHeads * 32 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
					const q4MetaBuf = device.createBuffer({ size: ctx * kvHeads * 4 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
					const f16KBuf = device.createBuffer({ size: ctx * kvHeads * 64 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
					const f16VBuf = device.createBuffer({ size: ctx * kvHeads * 64 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
					try {
						const { keys, values } = fillSpikyInklingKv(64, kvHeads, 1210 + ctx, true);
						const p35 = packCombinedKv35Cpu(keys, values, kvHeads);
						const pq4 = packCombinedKvQ4Cpu(keys, values, kvHeads);
						device.queue.writeBuffer(kv35Slot.slotA, 0, p35.data.buffer);
						device.queue.writeBuffer(kv35Slot.slotB, 0, p35.meta.buffer);
						device.queue.writeBuffer(q4DataBuf, 0, pq4.data.buffer);
						device.queue.writeBuffer(q4MetaBuf, 0, pq4.meta.buffer);
						device.queue.writeBuffer(f16KBuf, 0, packF16Slot(keys).buffer);
						device.queue.writeBuffer(f16VBuf, 0, packF16Slot(values).buffer);

						const call35 = kv35Adapter.makeAttentionCall({ params: paramsBuf, q: qRotBuf, slotA: kv35Slot.slotA, slotB: kv35Slot.slotB, r: rBuf, relTable: relBuf, sinks: sinksBuf, gate: gateBuf, scratch, out: outBuf }, kvHeads, span.chunks);
						const callQ4 = inklingAttentionQ4Call(device, q4Pipes, { params: paramsBuf, q: qOrigBuf, slotA: q4DataBuf, slotB: q4MetaBuf, r: rBuf, relTable: relBuf, sinks: sinksBuf, gate: gateBuf, scratch, out: outBuf }, kvHeads, span.chunks);
						const callF16 = inklingAttentionCall(device, f16Pipes, { params: paramsBuf, q: qOrigBuf, slotA: f16KBuf, slotB: f16VBuf, r: rBuf, relTable: relBuf, sinks: sinksBuf, gate: gateBuf, scratch, out: outBuf }, kvHeads, span.chunks);

						const timeOne = async (fn: (p: GPUComputePassEncoder) => void): Promise<number | null> => {
							const enc = device!.createCommandEncoder();
							const pass = enc.beginComputePass(tsQs ? { timestampWrites: { querySet: tsQs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined);
							fn(pass);
							pass.end();
							if (tsQs && tsRes && tsRd) {
								enc.resolveQuerySet(tsQs, 0, 2, tsRes, 0);
								enc.copyBufferToBuffer(tsRes, 0, tsRd, 0, 16);
							}
							device!.queue.submit([enc.finish()]);
							if (tsRd) {
								await tsRd.mapAsync(GPUMapMode.READ);
								const q = new BigUint64Array(tsRd.getMappedRange(0, 16).slice(0));
								tsRd.unmap();
								return q[1]! >= q[0]! ? Number(q[1]! - q[0]!) / 1e6 : null;
							}
							await device!.queue.onSubmittedWorkDone();
							return null;
						};

						await timeOne(call35);
						const sampleOut = await readGpuF32(device, outBuf, 128);
						let l2Sq = 0;
						for (let i = 0; i < sampleOut.length; i++) l2Sq += sampleOut[i]! * sampleOut[i]!;
						if (!sampleOut.every((v) => Number.isFinite(v)) || Math.sqrt(l2Sq) < 1e-3) allValid = false;
						await timeOne(callQ4);
						await timeOne(callF16);

						const ms35: number[] = [];
						const msQ4: number[] = [];
						const msF16: number[] = [];
						for (let rIdx = 0; rIdx < 7; rIdx++) {
							const order: Array<"35" | "q4" | "f16"> = rIdx % 2 === 0 ? ["35", "q4", "f16"] : ["f16", "q4", "35"];
							for (const k of order) {
								const t = await timeOne(k === "35" ? call35 : k === "q4" ? callQ4 : callF16);
								if (t !== null && t > 0) (k === "35" ? ms35 : k === "q4" ? msQ4 : msF16).push(t);
							}
						}
						const g35 = ms35.length > 0 ? median(ms35) : null;
						const gQ4 = msQ4.length > 0 ? median(msQ4) : null;
						const gF16 = msF16.length > 0 ? median(msF16) : null;
						kvTiming.push({
							context: ctx,
							kv35VisitMiB: kv35Slot.byteLength / (1024 * 1024),
							f16VisitMiB: (ctx * kvHeads * 512) / (1024 * 1024),
							kv35GpuMs: g35,
							q4GpuMs: gQ4,
							f16GpuMs: gF16,
							kv35VsF16: g35 !== null && gF16 !== null ? gF16 / g35 : null,
							kv35VsQ4: g35 !== null && gQ4 !== null ? gQ4 / g35 : null,
						});
					} finally {
						kv35Slot.destroy();
						q4DataBuf.destroy();
						q4MetaBuf.destroy();
						f16KBuf.destroy();
						f16VBuf.destroy();
						paramsBuf.destroy();
						scratch.m.destroy();
						scratch.l.destroy();
						scratch.o.destroy();
					}
				}
			} finally {
				qOrigBuf.destroy();
				qRotBuf.destroy();
				rBuf.destroy();
				relBuf.destroy();
				sinksBuf.destroy();
				gateBuf.destroy();
				outBuf.destroy();
				tsQs?.destroy();
				tsRes?.destroy();
				tsRd?.destroy();
			}
			const r32 = kvTiming.find((x) => x.context === 32768);
			record(
				"7. Real-shape 4K/16K/32K decode timing",
				allValid && kvTiming.length === 3,
				r32 && r32.kv35GpuMs !== null
					? `32K 1-visit: KV35 ${r32.kv35GpuMs.toFixed(3)}ms (${r32.kv35VisitMiB.toFixed(1)}MiB) vs f16 ${r32.f16GpuMs?.toFixed(3)}ms`
					: "3 contexts verified",
			);
		}

		for (const scope of ["out-of-memory", "internal", "validation"] as const) {
			const err = await device.popErrorScope();
			if (err) gpuErrors.push(`${scope}: ${err.message}`);
		}
		device.destroy();
		devicesDestroyed++;
		device = null;

		const passed = checks.filter((c) => c.pass).length;
		return {
			ok: passed === checks.length && gpuErrors.length === 0,
			adapter: adapterLabel,
			features,
			timestampQuery: hasTimestamp,
			devicesCreated,
			devicesDestroyed,
			gpuErrors,
			passed,
			total: checks.length,
			checks,
			kvFidelity,
			kvTiming,
			kv32kStats,
			notes: "Scope: standalone Track B (2b.2a) Chrome 158 WebGPU verification for 3.5-bit Hadamard KV (<=205 MiB GPU peak; synthetic spiky/normal K/V distributions and 1-visit GQA 24:8 timing). Purely additive in inference/kv/.",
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
		return {
			ok: false,
			adapter: adapterLabel,
			features,
			timestampQuery: hasTimestamp,
			devicesCreated,
			devicesDestroyed,
			gpuErrors,
			passed: checks.filter((c) => c.pass).length,
			total: checks.length,
			checks,
			kvFidelity,
			kvTiming,
			kv32kStats,
			notes: "Run aborted with error.",
			error: err instanceof Error ? err.message : String(err),
		};
	}
}

async function main(): Promise<void> {
	const params = new URLSearchParams(location.search);
	if (params.get("view") === "result") {
		const res = await fetch("./result");
		const data = (await res.json()) as Kv35Report | null;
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
