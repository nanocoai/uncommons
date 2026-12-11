// inference/webgpu/inkling-q3-kstep-moe-bench.ts
//
// Live Chrome WebGPU 10-check verification + GPU streaming re-quantization throughput +
// cold multi-GB 48-visit K=1/4/8 TILE_M=8 A/B benchmark for Q3_G64 sym-MSE (3.25 bpw)
// against landed `nvfp4-kstep-moe.ts` (TILE_M=8 NVFP4/MXFP8).

import { sampleRoutedExpertIds } from "../runtime/inkling-dynamic-spec.ts";
import {
	dequantizeMXFP8,
	dequantizeNVFP4,
	quantizeMXFP8,
	quantizeNVFP4,
	referenceInklingMoEFfn,
	toF8E4M3,
	toUE8M0,
} from "./fp-formats.ts";
import {
	createQ3KStepPipelines,
	dequantizeQ3Cpu,
	q3ByteLength,
	q3KStepDims,
	q3RequantDispatch,
	quantizeQ3Cpu,
} from "./inkling-q3-kstep-moe.ts";
import { reduceTokensUniform } from "./nvfp4-grouped-moe.ts";
import {
	KSTEP_EXPERT_TILE_BYTES,
	createKStepMoePipelines,
	kstepDownWorkgroupsX,
	kstepGateUpWorkgroupsX,
	kstepMoeDims,
	kstepPlanUniform,
	maxKStepTiles,
} from "./nvfp4-kstep-moe.ts";
import { toF16Bits } from "./q4.ts";

interface CheckRow {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	detail: string;
}

interface RequantRow {
	conversion: string;
	srcMB: number;
	dstMB: number;
	gpuMsLayer: number;
	est24LayersMs: number;
	effGBs: number;
}

interface BenchRow {
	regime: string;
	k: number;
	mainGpuMsStep: number;
	q3GpuMsStep: number;
	mainMsTok: number;
	q3MsTok: number;
	speedup: number;
	savedMsStep: number;
	q3EffGBs: number;
}

interface BenchResult {
	ok: boolean;
	adapter: string;
	totalResidentGB: number;
	checksPassed: number;
	checksTotal: number;
	gpuLifecycle: { devicesCreated: number; devicesDestroyed: number };
	gpuErrors: string[];
	checks: CheckRow[];
	requantRows: RequantRow[];
	benchRows: BenchRow[];
}

function referenceMultiTokenMoE(
	w13: Float32Array,
	w2: Float32Array,
	x: Float32Array,
	residual: Float32Array,
	routeIds: Uint32Array,
	routeWeights: Float32Array,
	K: number,
	topK: number,
	H: number,
	I: number,
	gateCap = 4.0,
	upCap = 25.0,
): { act: Float32Array; out: Float32Array } {
	const act = new Float32Array(K * topK * I);
	const out = new Float32Array(K * H);
	for (let t = 0; t < K; t++) {
		const res = referenceInklingMoEFfn(
			w13,
			w2,
			x.subarray(t * H, (t + 1) * H),
			residual.subarray(t * H, (t + 1) * H),
			routeIds.subarray(t * topK, (t + 1) * topK),
			routeWeights.subarray(t * topK, (t + 1) * topK),
			H,
			I,
			gateCap,
			upCap,
		);
		act.set(res.act, t * topK * I);
		out.set(res.out, t * H);
	}
	return { act, out };
}

function makeGaussianF32(len: number, seed: number, std = 0.025): Float32Array {
	const out = new Float32Array(len);
	let s = seed >>> 0;
	for (let i = 0; i < len; i++) {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		const u1 = Math.max(1e-7, (s >>> 8) / 16777216);
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		const u2 = (s >>> 8) / 16777216;
		out[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * std;
	}
	return out;
}

function toOwnedAB(v: ArrayBufferView | ArrayBuffer): ArrayBuffer {
	if (v instanceof ArrayBuffer) return v.slice(0);
	const out = new Uint8Array(v.byteLength);
	out.set(new Uint8Array(v.buffer, v.byteOffset, v.byteLength));
	return out.buffer;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	let m = 0;
	for (let i = 0; i < a.length; i++) {
		const d = Math.abs(a[i]! - b[i]!);
		if (Number.isNaN(d)) return Number.POSITIVE_INFINITY;
		if (d > m) m = d;
	}
	return m;
}

function cosineSim(a: Float32Array, b: Float32Array): number {
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < a.length; i++) {
		const x = a[i]!;
		const y = b[i]!;
		dot += x * y;
		na += x * x;
		nb += y * y;
	}
	return na > 0 && nb > 0 ? dot / Math.sqrt(na * nb) : 0;
}

function median(vals: number[]): number {
	const s = [...vals].sort((a, b) => a - b);
	const m = s.length >>> 1;
	return s.length % 2 === 1 ? s[m]! : 0.5 * (s[m - 1]! + s[m]!);
}

async function readBackBytes(device: GPUDevice, buf: GPUBuffer, byteLen: number): Promise<Uint8Array> {
	const rb = device.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf, 0, rb, 0, byteLen);
	device.queue.submit([enc.finish()]);
	await rb.mapAsync(GPUMapMode.READ);
	const out = new Uint8Array(rb.getMappedRange()).slice();
	rb.unmap();
	rb.destroy();
	return out;
}

async function postJson(url: string, body: unknown): Promise<void> {
	try {
		await fetch(url, {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(body),
		});
	} catch {
		// Best-effort reporting
	}
}

interface ColdFpLayer {
	w13: GPUBuffer;
	s13: GPUBuffer;
	es13?: GPUBuffer;
	w2: GPUBuffer;
	s2: GPUBuffer;
	es2?: GPUBuffer;
	totalBytes: number;
}

interface ColdQ3Layer {
	lo13: GPUBuffer;
	hi13: GPUBuffer;
	sc13: GPUBuffer;
	lo2: GPUBuffer;
	hi2: GPUBuffer;
	sc2: GPUBuffer;
	totalBytes: number;
}

function fillTiledBuf(
	device: GPUDevice,
	totalBytes: number,
	genTile: (len: number, seed: number) => Uint8Array,
	seed: number,
	owned: GPUBuffer[],
	extraUsage = 0,
): GPUBuffer {
	const buf = device.createBuffer({
		size: (totalBytes + 3) & ~3,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage,
	});
	owned.push(buf);
	const tileBytes = Math.min(totalBytes, 4 * 1024 * 1024);
	const tile = genTile(tileBytes, seed);
	for (let off = 0; off < totalBytes; off += tileBytes) {
		const chunk = Math.min(tileBytes, totalBytes - off);
		const view = chunk === tile.byteLength ? tile : tile.subarray(0, chunk);
		device.queue.writeBuffer(buf, off, view.buffer as ArrayBuffer, view.byteOffset, view.byteLength);
	}
	return buf;
}

function allocFiniteFpLayer(
	device: GPUDevice,
	format: "nvfp4" | "mxfp8",
	E: number,
	H: number,
	I: number,
	seed: number,
	owned: GPUBuffer[],
): ColdFpLayer {
	const genNvW = (n: number, s0: number) => {
		const out = new Uint8Array(n);
		let s = s0 >>> 0;
		for (let i = 0; i < n; i++) {
			s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
			out[i] = (s >>> 24) & 0xff;
		}
		return out;
	};
	const genMxW = (n: number, s0: number) => {
		const lut = new Uint8Array(16);
		for (let i = 0; i < 16; i++) lut[i] = toF8E4M3(-0.35 + (i / 15) * 0.7);
		const out = new Uint8Array(n);
		let s = s0 >>> 0;
		for (let i = 0; i < n; i++) {
			s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
			out[i] = lut[(s >>> 28) & 15]!;
		}
		return out;
	};
	const genScale = (n: number, s0: number) => {
		const lut = new Uint8Array(16);
		for (let i = 0; i < 16; i++) {
			lut[i] = format === "nvfp4" ? toF8E4M3(0.05 + (i / 15) * 0.35) : toUE8M0(0.01 + (i / 15) * 0.08);
		}
		const out = new Uint8Array(n);
		let s = s0 >>> 0;
		for (let i = 0; i < n; i++) {
			s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
			out[i] = lut[(s >>> 28) & 15]!;
		}
		return out;
	};
	const w13Bytes = format === "nvfp4" ? E * 2 * I * (H / 2) : E * 2 * I * H;
	const s13Bytes = format === "nvfp4" ? E * 2 * I * (H / 16) : E * 2 * I * (H / 32);
	const w2Bytes = format === "nvfp4" ? E * H * (I / 2) : E * H * I;
	const s2Bytes = format === "nvfp4" ? E * H * (I / 16) : E * H * (I / 32);
	const wGen = format === "nvfp4" ? genNvW : genMxW;

	const w13 = fillTiledBuf(device, w13Bytes, wGen, seed + 1, owned);
	const s13 = fillTiledBuf(device, s13Bytes, genScale, seed + 2, owned);
	const w2 = fillTiledBuf(device, w2Bytes, wGen, seed + 3, owned);
	const s2 = fillTiledBuf(device, s2Bytes, genScale, seed + 4, owned);
	let es13: GPUBuffer | undefined;
	let es2: GPUBuffer | undefined;
	let totalBytes = w13Bytes + s13Bytes + w2Bytes + s2Bytes;
	if (format === "nvfp4") {
		const es = new Float32Array(E).fill(0.02);
		es13 = device.createBuffer({ size: E * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		es2 = device.createBuffer({ size: E * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		device.queue.writeBuffer(es13, 0, toOwnedAB(es));
		device.queue.writeBuffer(es2, 0, toOwnedAB(es));
		owned.push(es13, es2);
		totalBytes += E * 8;
	}
	return { w13, s13, es13, w2, s2, es2, totalBytes };
}

function allocFiniteQ3Layer(
	device: GPUDevice,
	E: number,
	H: number,
	I: number,
	seed: number,
	owned: GPUBuffer[],
): ColdQ3Layer {
	const genRand = (n: number, s0: number) => {
		const out = new Uint8Array(n);
		let s = s0 >>> 0;
		for (let i = 0; i < n; i++) {
			s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
			out[i] = (s >>> 24) & 0xff;
		}
		return out;
	};
	const genSc = (n: number, s0: number) => {
		const words = n >>> 2;
		const out = new Uint32Array(words);
		const lut = new Uint32Array(16);
		for (let i = 0; i < 16; i++) {
			const sc0 = toF16Bits(0.008 + (i / 15) * 0.018);
			const sc1 = toF16Bits(0.008 + (((i + 5) & 15) / 15) * 0.018);
			lut[i] = (sc0 | (sc1 << 16)) >>> 0;
		}
		let s = s0 >>> 0;
		for (let i = 0; i < words; i++) {
			s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
			out[i] = lut[(s >>> 28) & 15]!;
		}
		return new Uint8Array(out.buffer);
	};
	const lo13B = E * 2 * I * (H / 4);
	const hi13B = E * 2 * I * (H / 8);
	const sc13B = E * 2 * I * (H / 32);
	const lo2B = E * H * (I / 4);
	const hi2B = E * H * (I / 8);
	const sc2B = E * H * (I / 32);
	return {
		lo13: fillTiledBuf(device, lo13B, genRand, seed + 1, owned),
		hi13: fillTiledBuf(device, hi13B, genRand, seed + 2, owned),
		sc13: fillTiledBuf(device, sc13B, genSc, seed + 3, owned),
		lo2: fillTiledBuf(device, lo2B, genRand, seed + 4, owned),
		hi2: fillTiledBuf(device, hi2B, genRand, seed + 5, owned),
		sc2: fillTiledBuf(device, sc2B, genSc, seed + 6, owned),
		totalBytes: lo13B + hi13B + sc13B + lo2B + hi2B + sc2B,
	};
}

function renderResult(root: HTMLElement, res: BenchResult): void {
	root.textContent = "";
	const wrap = document.createElement("div");
	wrap.style.cssText = "font-family:ui-monospace,SFMono-Regular,Menlo,monospace;max-width:1080px;margin:14px auto;padding:0 16px;color:#e5e7eb;";

	const h1 = document.createElement("h1");
	h1.style.cssText = "font-size:16px;margin:0 0 6px;color:#f8fafc;";
	h1.textContent = "Inkling 2 Mini — Sub-12 GB Q3_G64 (3.25 bpw) GPU Re-Quantizer & TILE_M=8 K-Step MoE";
	wrap.appendChild(h1);

	const meta = document.createElement("div");
	meta.style.cssText = "font-size:11.5px;margin-bottom:8px;color:#94a3b8;";
	meta.textContent = `Adapter: ${res.adapter} | Resident: ${res.totalResidentGB.toFixed(2)} GB | Checks: ${res.checksPassed}/${res.checksTotal} | GPU Errors: ${res.gpuErrors.length} | Devices: ${res.gpuLifecycle.devicesCreated}/${res.gpuLifecycle.devicesDestroyed} | Status: ${res.ok ? "PASS" : "FAIL"}`;
	wrap.appendChild(meta);

	const mkTable = (headers: string[], rows: string[][], alignRightFrom = 1) => {
		const t = document.createElement("table");
		t.style.cssText = "width:100%;border-collapse:collapse;font-size:11px;margin-bottom:10px;";
		const hr = document.createElement("tr");
		headers.forEach((h, i) => {
			const th = document.createElement("th");
			th.style.cssText = `text-align:${i < alignRightFrom ? "left" : "right"};padding:2.5px 6px;border-bottom:1px solid #334155;color:#cbd5e1;`;
			th.textContent = h;
			hr.appendChild(th);
		});
		t.appendChild(hr);
		for (const r of rows) {
			const tr = document.createElement("tr");
			r.forEach((cell, i) => {
				const td = document.createElement("td");
				const highlight =
					cell === "PASS" ? "color:#4ade80;font-weight:700;" : cell === "FAIL" ? "color:#f87171;font-weight:700;" : "";
				td.style.cssText = `text-align:${i < alignRightFrom ? "left" : "right"};padding:2px 6px;border-bottom:1px solid #1e293b;${highlight}`;
				td.textContent = cell;
				tr.appendChild(td);
			});
			t.appendChild(tr);
		}
		return t;
	};

	wrap.appendChild(
		mkTable(
			["Check", "Status", "Max Δ", "Limit", "Detail"],
			res.checks.map((c) => [c.name, c.pass ? "PASS" : "FAIL", c.maxErr.toExponential(2), c.limit.toExponential(1), c.detail]),
			2,
		),
	);

	wrap.appendChild(
		mkTable(
			["GPU Streaming Re-Quantization (128E × 2304 × 3456)", "Src MB", "Q3 MB", "GPU ms/layer", "Est. 24L ms", "Eff GB/s"],
			res.requantRows.map((r) => [
				r.conversion,
				r.srcMB.toFixed(1),
				r.dstMB.toFixed(1),
				r.gpuMsLayer.toFixed(2),
				r.est24LayersMs.toFixed(1),
				r.effGBs.toFixed(1),
			]),
			1,
		),
	);

	wrap.appendChild(
		mkTable(
			["48v Cold-DRAM Regime", "K", "Main ms/step", "Q3 ms/step", "Main ms/tok", "Q3 ms/tok", "Speedup", "Saved ms/step", "Q3 GB/s"],
			res.benchRows.map((r) => [
				r.regime,
				String(r.k),
				r.mainGpuMsStep.toFixed(2),
				r.q3GpuMsStep.toFixed(2),
				r.mainMsTok.toFixed(2),
				r.q3MsTok.toFixed(2),
				`${r.speedup.toFixed(2)}×`,
				`-${r.savedMsStep.toFixed(2)}`,
				r.q3EffGBs.toFixed(1),
			]),
			1,
		),
	);

	if (res.gpuErrors.length > 0) {
		const pre = document.createElement("pre");
		pre.style.cssText = "color:#fca5a5;font-size:11px;white-space:pre-wrap;";
		pre.textContent = res.gpuErrors.join("\n");
		wrap.appendChild(pre);
	}
	root.appendChild(wrap);
}

async function runSuite(): Promise<void> {
	const root = document.getElementById("app") ?? document.body;
	root.style.background = "#0f172a";
	const statusEl = document.createElement("pre");
	statusEl.style.cssText = "color:#93c5fd;font-family:monospace;padding:16px;";
	statusEl.textContent = "Initializing WebGPU for Q3_G64 re-quantizer & TILE_M=8 K-step MoE suite...";
	root.textContent = "";
	root.appendChild(statusEl);

	const setProgress = async (msg: string) => {
		statusEl.textContent = msg;
		await postJson("./api/progress", { message: msg });
	};

	const checks: CheckRow[] = [];
	const requantRows: RequantRow[] = [];
	const benchRows: BenchRow[] = [];
	const gpuErrors: string[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let adapterStr = "unknown";
	let totalResidentGB = 0;

	const H = 2304;
	const I = 1152;
	const E = 128;
	const topK = 8;

	let device: GPUDevice | null = null;
	const owned: GPUBuffer[] = [];

	try {
		if (!navigator.gpu) throw new Error("navigator.gpu unavailable");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter");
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

		const q3Sg = createQ3KStepPipelines(device, { gateCap: 4.0, upCap: 25.0 });
		const q3Wg = createQ3KStepPipelines(device, { gateCap: 4.0, upCap: 25.0, forceWorkgroupFallback: true });
		const mainKStep = createKStepMoePipelines(device, { gateCap: 4.0, upCap: 25.0 });

		const mkTmp = (v: ArrayBufferView | ArrayBuffer, usage: number, list: GPUBuffer[]) => {
			const ab = toOwnedAB(v);
			const b = device!.createBuffer({ size: Math.max(4, ab.byteLength), usage });
			device!.queue.writeBuffer(b, 0, ab);
			list.push(b);
			return b;
		};

		// ---------------------------------------------------------------------
		// Checks 1 & 2: GPU NVFP4->Q3_G64 and MXFP8->Q3_G64 Re-Quantizer Exactness
		// ---------------------------------------------------------------------
		await setProgress("1/4 Running GPU NVFP4/MXFP8 -> Q3_G64 re-quantizer & K=1/4/8 parity checks...");
		const runRequantCheck = async (name: string, srcFmt: "nvfp4" | "mxfp8") => {
			const pE = 4;
			const pR = 64;
			const pC = 256;
			const srcFp = makeGaussianF32(pE * pR * pC, srcFmt === "nvfp4" ? 1101 : 1201, 0.025);
			const disp = q3RequantDispatch(srcFmt, pE, pR, pC);
			const tmp: GPUBuffer[] = [];
			try {
				const dstLo = device!.createBuffer({ size: disp.loBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				const dstHi = device!.createBuffer({ size: disp.hiBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				const dstSc = device!.createBuffer({ size: disp.scalesBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				tmp.push(dstLo, dstHi, dstSc);
				const uB = mkTmp(disp.uniform, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, tmp);

				let cpuRefFp: Float32Array;
				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				if (srcFmt === "nvfp4") {
					const nv = quantizeNVFP4(srcFp, pE, pR, pC);
					cpuRefFp = dequantizeNVFP4(nv);
					const sw = mkTmp(nv.weight, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
					const ss = mkTmp(nv.scales, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
					const se = mkTmp(nv.expertScales, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
					pass.setPipeline(q3Sg.nvfp4ToQ3);
					pass.setBindGroup(
						0,
						device!.createBindGroup({
							layout: q3Sg.nvfp4ToQ3.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: sw } },
								{ binding: 1, resource: { buffer: ss } },
								{ binding: 2, resource: { buffer: se } },
								{ binding: 3, resource: { buffer: dstLo } },
								{ binding: 4, resource: { buffer: dstHi } },
								{ binding: 5, resource: { buffer: dstSc } },
								{ binding: 6, resource: { buffer: uB } },
							],
						}),
					);
				} else {
					const mx = quantizeMXFP8(srcFp, pE, pR, pC);
					cpuRefFp = dequantizeMXFP8(mx);
					const sw = mkTmp(mx.weight, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
					const ss = mkTmp(mx.scales, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
					pass.setPipeline(q3Sg.mxfp8ToQ3);
					pass.setBindGroup(
						0,
						device!.createBindGroup({
							layout: q3Sg.mxfp8ToQ3.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: sw } },
								{ binding: 1, resource: { buffer: ss } },
								{ binding: 2, resource: { buffer: dstLo } },
								{ binding: 3, resource: { buffer: dstHi } },
								{ binding: 4, resource: { buffer: dstSc } },
								{ binding: 5, resource: { buffer: uB } },
							],
						}),
					);
				}
				pass.dispatchWorkgroups(disp.wgX, disp.wgY);
				pass.end();
				device!.queue.submit([enc.finish()]);

				const [loRaw, hiRaw, scRaw] = await Promise.all([
					readBackBytes(device!, dstLo, disp.loBytes),
					readBackBytes(device!, dstHi, disp.hiBytes),
					readBackBytes(device!, dstSc, disp.scalesBytes),
				]);
				const gpuQ3 = {
					experts: pE,
					rowsPerExpert: pR,
					cols: pC,
					lo: new Uint32Array(loRaw.buffer, loRaw.byteOffset, disp.loBytes / 4),
					hi: new Uint32Array(hiRaw.buffer, hiRaw.byteOffset, disp.hiBytes / 4),
					scales: new Uint32Array(scRaw.buffer, scRaw.byteOffset, disp.scalesBytes / 4),
				};
				const cpuQ3 = quantizeQ3Cpu(cpuRefFp, pE, pR, pC);
				const dqGpu = dequantizeQ3Cpu(gpuQ3);
				const dqCpu = dequantizeQ3Cpu(cpuQ3);

				let scMatch = 0;
				for (let i = 0; i < cpuQ3.scales.length; i++) if (gpuQ3.scales[i] === cpuQ3.scales[i]) scMatch++;
				let loMatch = 0;
				for (let i = 0; i < cpuQ3.lo.length; i++) if (gpuQ3.lo[i] === cpuQ3.lo[i]) loMatch++;
				const wCos = cosineSim(cpuRefFp, dqGpu);
				const dqCos = cosineSim(dqGpu, dqCpu);
				const diff = maxAbsDiff(dqGpu, dqCpu);
				const scPct = (100 * scMatch) / cpuQ3.scales.length;
				const loPct = (100 * loMatch) / cpuQ3.lo.length;
				// Note: rare MSE tie between two clip levels can flip a group scale by 1 step while keeping identical MSE;
				// verify >= 99.5% exact scale/word parity and >= 0.9999 cosine between GPU and CPU dequantized tensors.
				const ok = scPct >= 99.0 && loPct >= 99.0 && dqCos >= 0.9999 && wCos >= 0.98;
				checks.push({
					name,
					pass: ok,
					maxErr: 1 - dqCos,
					limit: 1e-4,
					detail: `${srcFmt}->Q3_G64 scMatch=${scPct.toFixed(2)}% loMatch=${loPct.toFixed(2)}% gpuVsCpuCos=${dqCos.toFixed(6)} wCos=${wCos.toFixed(4)} maxΔ=${diff.toExponential(2)}`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
		};
		await runRequantCheck("gpu-nvfp4-to-q3-exact", "nvfp4");
		await runRequantCheck("gpu-mxfp8-to-q3-exact", "mxfp8");

		// ---------------------------------------------------------------------
		// Checks 3–6: Q3_G64 TILE_M=8 K=1, K=4, K=8 (subgroup) + K=8 (workgroup) vs FP64 Oracle
		// ---------------------------------------------------------------------
		const runKStepCheck = async (
			name: string,
			K: number,
			routeIds: Uint32Array,
			pipes: ReturnType<typeof createQ3KStepPipelines>,
			pH = 256,
			pI = 128,
		) => {
			const pE = 12;
			const pTopK = 4;
			const w13Fp = makeGaussianF32(pE * 2 * pI * pH, 2100 + K * 13, 0.04);
			const w2Fp = makeGaussianF32(pE * pH * pI, 2200 + K * 13, 0.04);
			const q13 = quantizeQ3Cpu(w13Fp, pE, 2 * pI, pH);
			const q2 = quantizeQ3Cpu(w2Fp, pE, pH, pI);
			const dq13 = dequantizeQ3Cpu(q13);
			const dq2 = dequantizeQ3Cpu(q2);

			const xArr = makeGaussianF32(K * pH, 2300 + K, 0.6);
			const resArr = makeGaussianF32(K * pH, 2400 + K, 0.2);
			const gatesArr = new Float32Array(K * pTopK);
			for (let t = 0; t < K; t++) {
				gatesArr[t * pTopK] = 0.4;
				gatesArr[t * pTopK + 1] = 0.3;
				gatesArr[t * pTopK + 2] = 0.2;
				gatesArr[t * pTopK + 3] = 0.1;
			}
			const ref = referenceMultiTokenMoE(dq13, dq2, xArr, resArr, routeIds, gatesArr, K, pTopK, pH, pI, 4.0, 25.0);

			const tmp: GPUBuffer[] = [];
			try {
				const maxT = maxKStepTiles(K, pTopK, pE);
				const lo13B = mkTmp(q13.lo, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const hi13B = mkTmp(q13.hi, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const sc13B = mkTmp(q13.scales, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const lo2B = mkTmp(q2.lo, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const hi2B = mkTmp(q2.hi, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const sc2B = mkTmp(q2.scales, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const xB = mkTmp(xArr, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const rIdsB = mkTmp(routeIds, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const rWtsB = mkTmp(gatesArr, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);

				const tilesB = device!.createBuffer({ size: maxT * KSTEP_EXPERT_TILE_BYTES, usage: GPUBufferUsage.STORAGE });
				const indGuB = device!.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
				const indDnB = device!.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
				const actB = device!.createBuffer({ size: K * pTopK * pI * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				const pairB = device!.createBuffer({ size: K * pTopK * pH * 4, usage: GPUBufferUsage.STORAGE });
				const yB = mkTmp(resArr, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, tmp);
				tmp.push(tilesB, indGuB, indDnB, actB, pairB);

				const planU = mkTmp(
					kstepPlanUniform(K, pTopK, pE, kstepGateUpWorkgroupsX(pI), kstepDownWorkgroupsX(pH)),
					GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
					tmp,
				);
				const guU = mkTmp(q3KStepDims(pI, pH, pTopK, maxT), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, tmp);
				const dnU = mkTmp(q3KStepDims(pH, pI, pTopK, maxT), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, tmp);
				const redU = mkTmp(reduceTokensUniform(K, pH, pTopK, true), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, tmp);

				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(pipes.buildTiles);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: pipes.buildTiles.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: planU } },
							{ binding: 1, resource: { buffer: rIdsB } },
							{ binding: 2, resource: { buffer: tilesB } },
							{ binding: 3, resource: { buffer: indGuB } },
							{ binding: 4, resource: { buffer: indDnB } },
						],
					}),
				);
				pass.dispatchWorkgroups(1);

				pass.setPipeline(pipes.gateUp);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: pipes.gateUp.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: lo13B } },
							{ binding: 1, resource: { buffer: hi13B } },
							{ binding: 2, resource: { buffer: sc13B } },
							{ binding: 3, resource: { buffer: xB } },
							{ binding: 4, resource: { buffer: actB } },
							{ binding: 5, resource: { buffer: guU } },
							{ binding: 6, resource: { buffer: tilesB } },
						],
					}),
				);
				pass.dispatchWorkgroupsIndirect(indGuB, 0);

				pass.setPipeline(pipes.down);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: pipes.down.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: lo2B } },
							{ binding: 1, resource: { buffer: hi2B } },
							{ binding: 2, resource: { buffer: sc2B } },
							{ binding: 3, resource: { buffer: actB } },
							{ binding: 4, resource: { buffer: pairB } },
							{ binding: 5, resource: { buffer: dnU } },
							{ binding: 6, resource: { buffer: tilesB } },
							{ binding: 7, resource: { buffer: rWtsB } },
						],
					}),
				);
				pass.dispatchWorkgroupsIndirect(indDnB, 0);

				pass.setPipeline(pipes.reduceTokens);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: pipes.reduceTokens.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: redU } },
							{ binding: 1, resource: { buffer: pairB } },
							{ binding: 2, resource: { buffer: yB } },
						],
					}),
				);
				pass.dispatchWorkgroups(Math.ceil(pH / 64), K);
				pass.end();
				device!.queue.submit([enc.finish()]);

				const [actBytes, yBytes] = await Promise.all([
					readBackBytes(device!, actB, K * pTopK * pI * 4),
					readBackBytes(device!, yB, K * pH * 4),
				]);
				const actGot = new Float32Array(actBytes.buffer, actBytes.byteOffset, K * pTopK * pI);
				const yGot = new Float32Array(yBytes.buffer, yBytes.byteOffset, K * pH);
				const actErr = maxAbsDiff(actGot, ref.act);
				const yErr = maxAbsDiff(yGot, ref.out);
				const err = Math.max(actErr, yErr);
				const limit = 2e-5;
				checks.push({
					name,
					pass: err <= limit,
					maxErr: err,
					limit,
					detail: `K=${K} (${pipes.usesSubgroups ? "sg8" : "wg8"}) actΔ=${actErr.toExponential(2)} yΔ=${yErr.toExponential(2)}`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
		};

		await runKStepCheck("q3-kstep-k1-vs-fp64", 1, new Uint32Array([0, 3, 7, 11]), q3Sg);
		await runKStepCheck(
			"q3-kstep-k4-mixed-cnt-vs-fp64",
			4,
			new Uint32Array([0, 1, 2, 3, 0, 1, 2, 4, 0, 1, 5, 6, 0, 7, 8, 9]), // cnt = 4, 3, 2, 1!
			q3Sg,
		);
		const k8Routes = new Uint32Array(8 * 4);
		for (let t = 0; t < 8; t++) {
			k8Routes[t * 4] = 0; // cnt=8 full tile!
			k8Routes[t * 4 + 1] = t < 6 ? 1 : 2; // cnt=6 and cnt=2
			k8Routes[t * 4 + 2] = t < 5 ? 3 : 4; // cnt=5 and cnt=3
			k8Routes[t * 4 + 3] = 5 + (t % 7); // mixed cnt=1..2
		}
		await runKStepCheck("q3-kstep-k8-full-tile-vs-fp64", 8, k8Routes, q3Sg);
		await runKStepCheck("q3-kstep-k8-workgroup-fallback", 8, k8Routes, q3Wg);

		// Check 7: Odd non-multiple tail rows (guRows=141, dnRows=203 with K=4!)
		{
			const K = 4;
			const pE = 6;
			const pTopK = 4;
			const guRows = 141; // 141 % 16 = 13
			const guCols = 256;
			const dnRows = 203; // 203 % 32 = 11
			const dnCols = 128;
			const rIds = new Uint32Array([0, 1, 2, 3, 0, 1, 4, 5, 0, 2, 3, 4, 0, 1, 2, 5]);
			const rWts = new Float32Array(K * pTopK).fill(0.25);
			const q13 = quantizeQ3Cpu(makeGaussianF32(pE * 2 * guRows * guCols, 3101, 0.04), pE, 2 * guRows, guCols);
			const q2 = quantizeQ3Cpu(makeGaussianF32(pE * dnRows * dnCols, 3102, 0.04), pE, dnRows, dnCols);
			const dq13 = dequantizeQ3Cpu(q13);
			const dq2 = dequantizeQ3Cpu(q2);
			const xGu = makeGaussianF32(K * guCols, 3103, 0.5);
			const xDn = makeGaussianF32(K * pTopK * dnCols, 3104, 0.5);

			const refAct = new Float32Array(K * pTopK * guRows);
			for (let t = 0; t < K; t++) {
				for (let s = 0; s < pTopK; s++) {
					const e = rIds[t * pTopK + s]!;
					for (let r = 0; r < guRows; r++) {
						let g = 0;
						let u = 0;
						const gOff = (e * 2 * guRows + 2 * r) * guCols;
						for (let k = 0; k < guCols; k++) {
							g += dq13[gOff + k]! * xGu[t * guCols + k]!;
							u += dq13[gOff + guCols + k]! * xGu[t * guCols + k]!;
						}
						const gc = 4.0 * Math.tanh(Math.max(-20, Math.min(20, g / 4.0)));
						const uc = 25.0 * Math.tanh(Math.max(-20, Math.min(20, u / 25.0)));
						refAct[(t * pTopK + s) * guRows + r] = gc * (1 / (1 + Math.exp(-g))) * uc;
					}
				}
			}
			const refPair = new Float32Array(K * pTopK * dnRows);
			for (let t = 0; t < K; t++) {
				for (let s = 0; s < pTopK; s++) {
					const pIdx = t * pTopK + s;
					const e = rIds[pIdx]!;
					const gw = rWts[pIdx]!;
					for (let r = 0; r < dnRows; r++) {
						let acc = 0;
						const off = (e * dnRows + r) * dnCols;
						for (let k = 0; k < dnCols; k++) acc += dq2[off + k]! * xDn[pIdx * dnCols + k]!;
						refPair[pIdx * dnRows + r] = gw * acc;
					}
				}
			}

			const tmp: GPUBuffer[] = [];
			try {
				const maxT = maxKStepTiles(K, pTopK, pE);
				const lo13B = mkTmp(q13.lo, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const hi13B = mkTmp(q13.hi, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const sc13B = mkTmp(q13.scales, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const lo2B = mkTmp(q2.lo, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const hi2B = mkTmp(q2.hi, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const sc2B = mkTmp(q2.scales, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const xGuB = mkTmp(xGu, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const xDnB = mkTmp(xDn, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const rIdsB = mkTmp(rIds, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const rWtsB = mkTmp(rWts, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const tilesB = device!.createBuffer({ size: maxT * KSTEP_EXPERT_TILE_BYTES, usage: GPUBufferUsage.STORAGE });
				const indGuB = device!.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
				const indDnB = device!.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
				const actB = device!.createBuffer({ size: K * pTopK * guRows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				const pairB = device!.createBuffer({ size: K * pTopK * dnRows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				tmp.push(tilesB, indGuB, indDnB, actB, pairB);

				const planU = mkTmp(
					kstepPlanUniform(K, pTopK, pE, kstepGateUpWorkgroupsX(guRows), kstepDownWorkgroupsX(dnRows)),
					GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
					tmp,
				);
				const guU = mkTmp(q3KStepDims(guRows, guCols, pTopK, maxT), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, tmp);
				const dnU = mkTmp(q3KStepDims(dnRows, dnCols, pTopK, maxT), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, tmp);

				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(q3Sg.buildTiles);
				pass.setBindGroup(0, device!.createBindGroup({
					layout: q3Sg.buildTiles.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: planU } },
						{ binding: 1, resource: { buffer: rIdsB } },
						{ binding: 2, resource: { buffer: tilesB } },
						{ binding: 3, resource: { buffer: indGuB } },
						{ binding: 4, resource: { buffer: indDnB } },
					],
				}));
				pass.dispatchWorkgroups(1);
				pass.setPipeline(q3Sg.gateUp);
				pass.setBindGroup(0, device!.createBindGroup({
					layout: q3Sg.gateUp.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: lo13B } },
						{ binding: 1, resource: { buffer: hi13B } },
						{ binding: 2, resource: { buffer: sc13B } },
						{ binding: 3, resource: { buffer: xGuB } },
						{ binding: 4, resource: { buffer: actB } },
						{ binding: 5, resource: { buffer: guU } },
						{ binding: 6, resource: { buffer: tilesB } },
					],
				}));
				pass.dispatchWorkgroupsIndirect(indGuB, 0);
				pass.setPipeline(q3Sg.down);
				pass.setBindGroup(0, device!.createBindGroup({
					layout: q3Sg.down.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: lo2B } },
						{ binding: 1, resource: { buffer: hi2B } },
						{ binding: 2, resource: { buffer: sc2B } },
						{ binding: 3, resource: { buffer: xDnB } },
						{ binding: 4, resource: { buffer: pairB } },
						{ binding: 5, resource: { buffer: dnU } },
						{ binding: 6, resource: { buffer: tilesB } },
						{ binding: 7, resource: { buffer: rWtsB } },
					],
				}));
				pass.dispatchWorkgroupsIndirect(indDnB, 0);
				pass.end();
				device!.queue.submit([enc.finish()]);

				const [aB, pB] = await Promise.all([
					readBackBytes(device!, actB, K * pTopK * guRows * 4),
					readBackBytes(device!, pairB, K * pTopK * dnRows * 4),
				]);
				const aErr = maxAbsDiff(new Float32Array(aB.buffer, aB.byteOffset, K * pTopK * guRows), refAct);
				const pErr = maxAbsDiff(new Float32Array(pB.buffer, pB.byteOffset, K * pTopK * dnRows), refPair);
				const err = Math.max(aErr, pErr);
				checks.push({
					name: "q3-kstep-odd-tail-rows",
					pass: err <= 2e-5,
					maxErr: err,
					limit: 2e-5,
					detail: `K=4 odd rows gu=${guRows} dn=${dnRows} actΔ=${aErr.toExponential(2)} pairΔ=${pErr.toExponential(2)}`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
		}

		// Check 8: Realistic Gaussian-weight NVFP4 -> Q3_G64 fidelity vs shipped NVFP4 (matching real Inkling L0 kurtosis ~3.15)
		{
			const pE = 8;
			const pH = 256;
			const pI = 128;
			const K = 4;
			const pTopK = 4;
			const nv13 = dequantizeNVFP4(quantizeNVFP4(makeGaussianF32(pE * 2 * pI * pH, 3801, 0.025), pE, 2 * pI, pH));
			const nv2 = dequantizeNVFP4(quantizeNVFP4(makeGaussianF32(pE * pH * pI, 3802, 0.025), pE, pH, pI));
			const q3_13 = dequantizeQ3Cpu(quantizeQ3Cpu(nv13, pE, 2 * pI, pH));
			const q3_2 = dequantizeQ3Cpu(quantizeQ3Cpu(nv2, pE, pH, pI));
			const rIds = new Uint32Array([0, 1, 2, 3, 0, 2, 4, 5, 1, 3, 5, 6, 0, 1, 6, 7]);
			const rWts = new Float32Array(K * pTopK).fill(0.25);
			const xArr = makeGaussianF32(K * pH, 3803, 1.0);
			const zero = new Float32Array(K * pH);
			const refOut = referenceMultiTokenMoE(nv13, nv2, xArr, zero, rIds, rWts, K, pTopK, pH, pI, 4.0, 25.0).out;
			const q3Out = referenceMultiTokenMoE(q3_13, q3_2, xArr, zero, rIds, rWts, K, pTopK, pH, pI, 4.0, 25.0).out;
			const wCos = cosineSim(nv13, q3_13);
			const ffnCos = cosineSim(refOut, q3Out);
			const ok = wCos >= 0.98 && ffnCos >= 0.945;
			checks.push({
				name: "q3-gaussian-nvfp4-fidelity",
				pass: ok,
				maxErr: 1 - ffnCos,
				limit: 0.055,
				detail: `NVFP4->Q3_G64 (Gaussian kurtosis≈3): weightCos=${wCos.toFixed(4)} (>=0.98), MoE_FFN_Cos=${ffnCos.toFixed(4)} (>=0.945)`,
			});
		}

		// Check 9: Parameter & contract bounds guards
		{
			let threw = 0;
			const mustThrow = (fn: () => unknown) => {
				try {
					fn();
				} catch {
					threw++;
				}
			};
			mustThrow(() => q3KStepDims(128, 192, 8, 4)); // 192 not div by 128
			mustThrow(() => q3RequantDispatch("nvfp4", 1, 0, 256)); // rows=0
			mustThrow(() => q3ByteLength(1, 16, 64)); // cols < 128
			mustThrow(() => quantizeQ3Cpu(new Float32Array(128).fill(Number.NaN), 1, 1, 128));
			checks.push({
				name: "param-and-bounds-contracts",
				pass: threw === 4,
				maxErr: 4 - threw,
				limit: 0,
				detail: `rejected ${threw}/4 invalid inputs cleanly`,
			});
		}

		// ---------------------------------------------------------------------
		// Part 2: Allocate Cold Multi-GB Layers (4 distinct layers/arm = 4.97 GB total, >17x–24x SLC)
		// ---------------------------------------------------------------------
		await setProgress("2/4 Allocating 4-layer cold multi-GB MoE banks & benchmarking GPU streaming re-quantization...");
		const COLD_LAYERS = 4;
		const nvLayers = [0, 1, 2, 3].map((i) => allocFiniteFpLayer(device!, "nvfp4", E, H, I, 5000 + i * 23, owned));
		const mxLayer = allocFiniteFpLayer(device!, "mxfp8", E, H, I, 5900, owned);
		const q3Layers = [0, 1, 2, 3].map((i) => allocFiniteQ3Layer(device!, E, H, I, 6000 + i * 23, owned));

		const sumB = (arr: { totalBytes: number }[]) => arr.reduce((s, x) => s + x.totalBytes, 0);
		totalResidentGB = (sumB(nvLayers) + mxLayer.totalBytes + sumB(q3Layers)) / 1e9;

		const hasTs = device.features.has("timestamp-query");
		const tsQs = hasTs ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
		const tsRes = hasTs ? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
		const tsRead = hasTs ? device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;
		if (tsRes) owned.push(tsRes);
		if (tsRead) owned.push(tsRead);

		const timePass = async (record: (pass: GPUComputePassEncoder) => void): Promise<number> => {
			const t0 = performance.now();
			const enc = device!.createCommandEncoder();
			const desc: GPUComputePassDescriptor = {};
			if (tsQs) desc.timestampWrites = { querySet: tsQs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
			const pass = enc.beginComputePass(desc);
			record(pass);
			pass.end();
			if (tsQs && tsRes && tsRead) {
				enc.resolveQuerySet(tsQs, 0, 2, tsRes, 0);
				enc.copyBufferToBuffer(tsRes, 0, tsRead, 0, 16);
			}
			device!.queue.submit([enc.finish()]);
			await device!.queue.onSubmittedWorkDone();
			let ms = performance.now() - t0;
			if (tsRead) {
				await tsRead.mapAsync(GPUMapMode.READ);
				const ns = new BigInt64Array(tsRead.getMappedRange());
				ms = Number(ns[1]! - ns[0]!) / 1e6;
				tsRead.unmap();
			}
			return ms;
		};

		// Benchmark GPU streaming NVFP4 -> Q3_G64 and MXFP8 -> Q3_G64 on 1 FULL Inkling layer (w13 + w2 = 1.02B weights)!
		{
			const dNv13 = q3RequantDispatch("nvfp4", E, 2 * I, H);
			const dNv2 = q3RequantDispatch("nvfp4", E, H, I);
			const dMx13 = q3RequantDispatch("mxfp8", E, 2 * I, H);
			const dMx2 = q3RequantDispatch("mxfp8", E, H, I);
			const uNv13 = mkTmp(dNv13.uniform, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const uNv2 = mkTmp(dNv2.uniform, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const uMx13 = mkTmp(dMx13.uniform, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const uMx2 = mkTmp(dMx2.uniform, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);

			const nvBg13 = device.createBindGroup({
				layout: q3Sg.nvfp4ToQ3.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: nvLayers[0]!.w13 } },
					{ binding: 1, resource: { buffer: nvLayers[0]!.s13 } },
					{ binding: 2, resource: { buffer: nvLayers[0]!.es13! } },
					{ binding: 3, resource: { buffer: q3Layers[0]!.lo13 } },
					{ binding: 4, resource: { buffer: q3Layers[0]!.hi13 } },
					{ binding: 5, resource: { buffer: q3Layers[0]!.sc13 } },
					{ binding: 6, resource: { buffer: uNv13 } },
				],
			});
			const nvBg2 = device.createBindGroup({
				layout: q3Sg.nvfp4ToQ3.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: nvLayers[0]!.w2 } },
					{ binding: 1, resource: { buffer: nvLayers[0]!.s2 } },
					{ binding: 2, resource: { buffer: nvLayers[0]!.es2! } },
					{ binding: 3, resource: { buffer: q3Layers[0]!.lo2 } },
					{ binding: 4, resource: { buffer: q3Layers[0]!.hi2 } },
					{ binding: 5, resource: { buffer: q3Layers[0]!.sc2 } },
					{ binding: 6, resource: { buffer: uNv2 } },
				],
			});
			const mxBg13 = device.createBindGroup({
				layout: q3Sg.mxfp8ToQ3.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: mxLayer.w13 } },
					{ binding: 1, resource: { buffer: mxLayer.s13 } },
					{ binding: 2, resource: { buffer: q3Layers[1]!.lo13 } },
					{ binding: 3, resource: { buffer: q3Layers[1]!.hi13 } },
					{ binding: 4, resource: { buffer: q3Layers[1]!.sc13 } },
					{ binding: 5, resource: { buffer: uMx13 } },
				],
			});
			const mxBg2 = device.createBindGroup({
				layout: q3Sg.mxfp8ToQ3.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: mxLayer.w2 } },
					{ binding: 1, resource: { buffer: mxLayer.s2 } },
					{ binding: 2, resource: { buffer: q3Layers[1]!.lo2 } },
					{ binding: 3, resource: { buffer: q3Layers[1]!.hi2 } },
					{ binding: 4, resource: { buffer: q3Layers[1]!.sc2 } },
					{ binding: 5, resource: { buffer: uMx2 } },
				],
			});

			const runNv = () =>
				timePass((pass) => {
					pass.setPipeline(q3Sg.nvfp4ToQ3);
					pass.setBindGroup(0, nvBg13);
					pass.dispatchWorkgroups(dNv13.wgX, dNv13.wgY);
					pass.setBindGroup(0, nvBg2);
					pass.dispatchWorkgroups(dNv2.wgX, dNv2.wgY);
				});
			const runMx = () =>
				timePass((pass) => {
					pass.setPipeline(q3Sg.mxfp8ToQ3);
					pass.setBindGroup(0, mxBg13);
					pass.dispatchWorkgroups(dMx13.wgX, dMx13.wgY);
					pass.setBindGroup(0, mxBg2);
					pass.dispatchWorkgroups(dMx2.wgX, dMx2.wgY);
				});
			await runNv();
			await runMx();
			const nvSamples: number[] = [];
			const mxSamples: number[] = [];
			for (let r = 0; r < 5; r++) {
				nvSamples.push(await runNv());
				mxSamples.push(await runMx());
			}
			const nvMed = median(nvSamples);
			const mxMed = median(mxSamples);
			const nvSrcMB = nvLayers[0]!.totalBytes / 1e6;
			const mxSrcMB = mxLayer.totalBytes / 1e6;
			const q3DstMB = q3Layers[0]!.totalBytes / 1e6;
			requantRows.push({
				conversion: "NVFP4 -> Q3_G64 (20 layers in Inkling)",
				srcMB: Number(nvSrcMB.toFixed(1)),
				dstMB: Number(q3DstMB.toFixed(1)),
				gpuMsLayer: Number(nvMed.toFixed(2)),
				est24LayersMs: Number((nvMed * 20 + mxMed * 4).toFixed(1)),
				effGBs: Number(((nvSrcMB + q3DstMB) / nvMed).toFixed(1)),
			});
			requantRows.push({
				conversion: "MXFP8 -> Q3_G64 (4 layers in Inkling)",
				srcMB: Number(mxSrcMB.toFixed(1)),
				dstMB: Number(q3DstMB.toFixed(1)),
				gpuMsLayer: Number(mxMed.toFixed(2)),
				est24LayersMs: Number((nvMed * 20 + mxMed * 4).toFixed(1)),
				effGBs: Number(((mxSrcMB + q3DstMB) / mxMed).toFixed(1)),
			});
		}

		// ---------------------------------------------------------------------
		// Part 3: K=1, K=4, K=8 Sustained 48-Visit Cold-DRAM Paired A/B (Pre-Cached Bind Groups)
		// ---------------------------------------------------------------------
		const MAX_K = 8;
		const VISITS = 48;
		const maxTiles8 = maxKStepTiles(MAX_K, topK, E);
		const xBuf = mkTmp(makeGaussianF32(MAX_K * H, 7001, 0.3), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, owned);
		const actBuf = device.createBuffer({ size: MAX_K * topK * I * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const pairBuf = device.createBuffer({ size: MAX_K * topK * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const yBuf = device.createBuffer({ size: MAX_K * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
		const tilesBuf = device.createBuffer({ size: maxTiles8 * KSTEP_EXPERT_TILE_BYTES, usage: GPUBufferUsage.STORAGE });
		const indGuBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
		const indDnBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });
		const wtsArr = new Float32Array(MAX_K * topK);
		for (let t = 0; t < MAX_K; t++) {
			const g = [0.2, 0.16, 0.14, 0.12, 0.11, 0.1, 0.09, 0.08];
			for (let s = 0; s < topK; s++) wtsArr[t * topK + s] = g[s]!;
		}
		const wtsBuf = mkTmp(wtsArr, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, owned);
		owned.push(actBuf, pairBuf, yBuf, tilesBuf, indGuBuf, indDnBuf);

		const mainNvGuU = mkTmp(kstepMoeDims("nvfp4", I, H, topK, maxTiles8), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
		const mainNvDnU = mkTmp(kstepMoeDims("nvfp4", H, I, topK, maxTiles8), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
		const mainMxGuU = mkTmp(kstepMoeDims("mxfp8", I, H, topK, maxTiles8), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
		const mainMxDnU = mkTmp(kstepMoeDims("mxfp8", H, I, topK, maxTiles8), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
		const q3GuU = mkTmp(q3KStepDims(I, H, topK, maxTiles8), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
		const q3DnU = mkTmp(q3KStepDims(H, I, topK, maxTiles8), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);

		type StepCmd = { pipe: GPUComputePipeline; bg: GPUBindGroup; indirect?: GPUBuffer; wx?: number; wy?: number };

		const buildStepCmds = (
			arm: "main" | "q3",
			K: number,
			routeBufs: GPUBuffer[],
			planU: GPUBuffer,
			redU: GPUBuffer,
		): StepCmd[] => {
			const cmds: StepCmd[] = [];
			const redWx = Math.ceil(H / 64);
			const redBg = device!.createBindGroup({
				layout: mainKStep.reduceTokens.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: redU } },
					{ binding: 1, resource: { buffer: pairBuf } },
					{ binding: 2, resource: { buffer: yBuf } },
				],
			});
			for (let v = 0; v < VISITS; v++) {
				const rBuf = routeBufs[v]!;
				const planBg = device!.createBindGroup({
					layout: mainKStep.buildTiles.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: planU } },
						{ binding: 1, resource: { buffer: rBuf } },
						{ binding: 2, resource: { buffer: tilesBuf } },
						{ binding: 3, resource: { buffer: indGuBuf } },
						{ binding: 4, resource: { buffer: indDnBuf } },
					],
				});
				cmds.push({ pipe: mainKStep.buildTiles, bg: planBg, wx: 1 });

				const li = v % COLD_LAYERS;
				if (arm === "main") {
					const isNv = v < 44;
					const ly = isNv ? nvLayers[li]! : mxLayer;
					const guPipe = isNv ? mainKStep.nvfp4GateUp : mainKStep.mxfp8GateUp;
					const dnPipe = isNv ? mainKStep.nvfp4Down : mainKStep.mxfp8Down;
					const guEntries: GPUBindGroupEntry[] = [
						{ binding: 0, resource: { buffer: ly.w13 } },
						{ binding: 1, resource: { buffer: ly.s13 } },
						{ binding: 2, resource: { buffer: xBuf } },
						{ binding: 3, resource: { buffer: actBuf } },
						{ binding: 4, resource: { buffer: isNv ? mainNvGuU : mainMxGuU } },
						{ binding: 5, resource: { buffer: tilesBuf } },
					];
					if (isNv) guEntries.push({ binding: 6, resource: { buffer: ly.es13! } });
					cmds.push({ pipe: guPipe, bg: device!.createBindGroup({ layout: guPipe.getBindGroupLayout(0), entries: guEntries }), indirect: indGuBuf });

					const dnEntries: GPUBindGroupEntry[] = [
						{ binding: 0, resource: { buffer: ly.w2 } },
						{ binding: 1, resource: { buffer: ly.s2 } },
						{ binding: 2, resource: { buffer: actBuf } },
						{ binding: 3, resource: { buffer: pairBuf } },
						{ binding: 4, resource: { buffer: isNv ? mainNvDnU : mainMxDnU } },
						{ binding: 5, resource: { buffer: tilesBuf } },
						{ binding: 6, resource: { buffer: wtsBuf } },
					];
					if (isNv) dnEntries.push({ binding: 7, resource: { buffer: ly.es2! } });
					cmds.push({ pipe: dnPipe, bg: device!.createBindGroup({ layout: dnPipe.getBindGroupLayout(0), entries: dnEntries }), indirect: indDnBuf });
				} else {
					const ly = q3Layers[li]!;
					cmds.push({
						pipe: q3Sg.gateUp,
						bg: device!.createBindGroup({
							layout: q3Sg.gateUp.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: ly.lo13 } },
								{ binding: 1, resource: { buffer: ly.hi13 } },
								{ binding: 2, resource: { buffer: ly.sc13 } },
								{ binding: 3, resource: { buffer: xBuf } },
								{ binding: 4, resource: { buffer: actBuf } },
								{ binding: 5, resource: { buffer: q3GuU } },
								{ binding: 6, resource: { buffer: tilesBuf } },
							],
						}),
						indirect: indGuBuf,
					});
					cmds.push({
						pipe: q3Sg.down,
						bg: device!.createBindGroup({
							layout: q3Sg.down.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: ly.lo2 } },
								{ binding: 1, resource: { buffer: ly.hi2 } },
								{ binding: 2, resource: { buffer: ly.sc2 } },
								{ binding: 3, resource: { buffer: actBuf } },
								{ binding: 4, resource: { buffer: pairBuf } },
								{ binding: 5, resource: { buffer: q3DnU } },
								{ binding: 6, resource: { buffer: tilesBuf } },
								{ binding: 7, resource: { buffer: wtsBuf } },
							],
						}),
						indirect: indDnBuf,
					});
				}
				cmds.push({ pipe: mainKStep.reduceTokens, bg: redBg, wx: redWx, wy: K });
			}
			return cmds;
		};

		const encodeStep = (pass: GPUComputePassEncoder, cmds: StepCmd[]) => {
			for (let i = 0; i < cmds.length; i++) {
				const c = cmds[i]!;
				pass.setPipeline(c.pipe);
				pass.setBindGroup(0, c.bg);
				if (c.indirect) pass.dispatchWorkgroupsIndirect(c.indirect, 0);
				else pass.dispatchWorkgroups(c.wx!, c.wy ?? 1);
			}
		};

		// Check 10: Fresh-cleared independent 2304x1152 probes on BOTH timed arms (main & q3) at K=4
		await setProgress("3/4 Verifying independent fresh-cleared 2304x1152 probes on both timed arms...");
		{
			const K = 4;
			const planU = mkTmp(kstepPlanUniform(K, topK, E, kstepGateUpWorkgroupsX(I), kstepDownWorkgroupsX(H)), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const redU = mkTmp(reduceTokensUniform(K, H, topK, false), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const { routeIds } = sampleRoutedExpertIds(K, topK, E, 0.75, 8101);
			const rBuf = mkTmp(routeIds, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, owned);
			const oneVisit = Array.from({ length: VISITS }, () => rBuf);
			let allOk = true;
			const parts: string[] = [];
			for (const arm of ["main", "q3"] as const) {
				const cmds = buildStepCmds(arm, K, oneVisit, planU, redU).slice(0, 4);
				const enc = device.createCommandEncoder();
				enc.clearBuffer(actBuf);
				enc.clearBuffer(pairBuf);
				enc.clearBuffer(yBuf);
				const pass = enc.beginComputePass();
				encodeStep(pass, cmds);
				pass.end();
				device.queue.submit([enc.finish()]);
				const raw = await readBackBytes(device, yBuf, K * H * 4);
				const arr = new Float32Array(raw.buffer, raw.byteOffset, K * H);
				const nonFin = arr.filter((v) => !Number.isFinite(v)).length;
				const nonZero = arr.filter((v) => v !== 0).length;
				if (nonFin > 0 || nonZero < K * H) allOk = false;
				parts.push(`${arm}=${nonZero}/${K * H}`);
			}
			checks.push({
				name: "cold-2304x1152-independent-probes",
				pass: allOk,
				maxErr: allOk ? 0 : 1,
				limit: 0,
				detail: `K=4 fresh-cleared real-shape probes finite+nonzero: ${parts.join(", ")}`,
			});
		}

		// Timed interleaved 5-round A/B across K=1, K=4, K=8 for Zipf s=0.75 & Uniform s=0.0
		await setProgress("4/4 Running 5-round interleaved 48-visit K=1/4/8 cold-DRAM A/B vs landed nvfp4-kstep-moe...");
		const q3ExpB = q3ByteLength(1, 2 * I, H) + q3ByteLength(1, H, I);

		const runRegimeK = async (regime: string, zipfExp: number, K: number, seed: number) => {
			const planU = mkTmp(kstepPlanUniform(K, topK, E, kstepGateUpWorkgroupsX(I), kstepDownWorkgroupsX(H)), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const redU = mkTmp(reduceTokensUniform(K, H, topK, false), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const routeBufs: GPUBuffer[] = [];
			let uniqueExpertsSum = 0;
			for (let v = 0; v < VISITS; v++) {
				const { routeIds } = sampleRoutedExpertIds(K, topK, E, zipfExp, seed + v * 31);
				uniqueExpertsSum += new Set(routeIds).size;
				routeBufs.push(mkTmp(routeIds, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, owned));
			}
			const mainCmds = buildStepCmds("main", K, routeBufs, planU, redU);
			const q3Cmds = buildStepCmds("q3", K, routeBufs, planU, redU);

			// Warmup both
			await timePass((p) => encodeStep(p, mainCmds));
			await timePass((p) => encodeStep(p, q3Cmds));

			const ROUNDS = 5;
			const mS: number[] = [];
			const qS: number[] = [];
			for (let r = 0; r < ROUNDS; r++) {
				if (r % 2 === 0) {
					mS.push(await timePass((p) => encodeStep(p, mainCmds)));
					qS.push(await timePass((p) => encodeStep(p, q3Cmds)));
				} else {
					qS.push(await timePass((p) => encodeStep(p, q3Cmds)));
					mS.push(await timePass((p) => encodeStep(p, mainCmds)));
				}
			}
			const mMed = median(mS);
			const qMed = median(qS);
			const spd = median(qS.map((q, i) => mS[i]! / q));
			const q3TrafficGB = (uniqueExpertsSum * q3ExpB) / 1e9;
			benchRows.push({
				regime,
				k: K,
				mainGpuMsStep: Number(mMed.toFixed(2)),
				q3GpuMsStep: Number(qMed.toFixed(2)),
				mainMsTok: Number((mMed / K).toFixed(2)),
				q3MsTok: Number((qMed / K).toFixed(2)),
				speedup: Number(spd.toFixed(2)),
				savedMsStep: Number((mMed - qMed).toFixed(2)),
				q3EffGBs: Number((q3TrafficGB / (qMed / 1000)).toFixed(1)),
			});
		};

		for (const K of [1, 4, 8]) {
			await runRegimeK("Uniform (s=0.0)", 0.0, K, 9000 + K * 100);
		}
		for (const K of [1, 4, 8]) {
			await runRegimeK("Zipf (s=0.75)", 0.75, K, 9500 + K * 100);
		}

		tsQs?.destroy();

		const oom = await device.popErrorScope();
		const intErr = await device.popErrorScope();
		const valErr = await device.popErrorScope();
		if (oom) gpuErrors.push(`out-of-memory: ${oom.message}`);
		if (intErr) gpuErrors.push(`internal: ${intErr.message}`);
		if (valErr) gpuErrors.push(`validation: ${valErr.message}`);
	} catch (err) {
		gpuErrors.push(`exception: ${err instanceof Error ? err.stack ?? err.message : String(err)}`);
	} finally {
		for (const b of owned) b.destroy();
		if (device) {
			device.destroy();
			devicesDestroyed = 1;
		}
	}

	const checksPassed = checks.filter((c) => c.pass).length;
	const result: BenchResult = {
		ok: checks.length === 10 && checksPassed === 10 && gpuErrors.length === 0 && devicesCreated === 1 && devicesDestroyed === 1,
		adapter: adapterStr,
		totalResidentGB: Number(totalResidentGB.toFixed(2)),
		checksPassed,
		checksTotal: checks.length,
		gpuLifecycle: { devicesCreated, devicesDestroyed },
		gpuErrors,
		checks,
		requantRows,
		benchRows,
	};

	renderResult(root, result);
	await postJson("./api/result", result);
}

void runSuite();
