// inference/webgpu/inkling-sub4-moe-bench.ts
//
// Live Chrome WebGPU 11-check parity + quality + cold multi-GB sustained 48-visit A/B benchmark
// for sub-4-bit Q2_G64 (2.50 bpw), Q2_G32 (3.00 bpw), and Mixed-Precision Hot-NVFP4 + Cold-Q2 MoE
// against main's exact InklingRealEngine baseline (`nvfp4-kernels.ts` vec2/L32/R2/f16bits).

import { sampleRoutedExpertIds } from "../runtime/inkling-dynamic-spec.ts";
import {
	dequantizeNVFP4,
	quantizeNVFP4,
	referenceInklingMoEFfn,
	toF8E4M3,
	toUE8M0,
} from "./fp-formats.ts";
import {
	buildMixedExpertMap,
	createMixedHotNvfp4Pipeline,
	createSub4MoEPipeline,
	dequantizeQ2,
	mixedHotWorkgroupsFor,
	quantizeQ2,
	sub4ByteLength,
	sub4Dims,
	sub4SubgroupsUsable,
	sub4WorkgroupsFor,
	type Sub4Format,
} from "./inkling-sub4-moe.ts";
import { subgroupsUsable } from "./kernels.ts";
import {
	createFpDecodePipeline,
	fpDims,
	fpWorkgroupsFor,
	type FpVariant,
} from "./nvfp4-kernels.ts";
import { toF16Bits } from "./q4.ts";

interface CheckRow {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	detail: string;
}

interface BenchRow {
	routing: string;
	arm: string;
	bpwLabel: string;
	modelFootprintGB: number;
	trafficGBTok: number;
	gpuMsTok: number;
	wallMsTok: number;
	effBandwidthGBs: number;
	speedupVsMain: number;
	savedMsTok: number;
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
	benchRows: BenchRow[];
}

function makeRng(seed: number): () => number {
	let s = seed >>> 0;
	return () => {
		s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
		return (s / 0xffffffff) * 2 - 1;
	};
}

function makeRandF32(n: number, seed: number, scale: number): Float32Array {
	const r = makeRng(seed);
	const out = new Float32Array(n);
	for (let i = 0; i < n; i++) out[i] = r() * scale;
	return out;
}

function median(xs: number[]): number {
	if (xs.length === 0) return 0;
	const s = [...xs].sort((a, b) => a - b);
	const m = s.length >> 1;
	return s.length % 2 === 1 ? s[m]! : 0.5 * (s[m - 1]! + s[m]!);
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	let m = 0;
	for (let i = 0; i < a.length; i++) {
		const d = Math.abs(a[i]! - b[i]!);
		if (!Number.isFinite(d)) return Number.POSITIVE_INFINITY;
		if (d > m) m = d;
	}
	return m;
}

/** Deterministic Gaussian (or Student-t with 3 dof when `heavy`) weights for the realistic quality check. */
function makeShapedF32(n: number, seed: number, scale: number, heavy: boolean): Float32Array {
	let s = seed >>> 0;
	const u = () => {
		s = (s * 1664525 + 1013904223) >>> 0;
		return (s + 0.5) / 4294967296;
	};
	const g = () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u());
	const out = new Float32Array(n);
	for (let i = 0; i < n; i++) {
		if (!heavy) {
			out[i] = g() * scale;
		} else {
			const chi = g() ** 2 + g() ** 2 + g() ** 2;
			out[i] = (g() / Math.sqrt(chi / 3)) * scale * 0.6;
		}
	}
	return out;
}

function cosineSim(a: Float32Array, b: Float32Array): number {
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < a.length; i++) {
		dot += a[i]! * b[i]!;
		na += a[i]! * a[i]!;
		nb += b[i]! * b[i]!;
	}
	return dot / Math.max(1e-12, Math.sqrt(na * nb));
}

function toOwnedArrayBuffer(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer((view.byteLength + 3) & ~3);
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

async function readBackF32(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const bytes = count * 4;
	const rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, rb, 0, bytes);
	device.queue.submit([enc.finish()]);
	await rb.mapAsync(GPUMapMode.READ);
	const out = new Float32Array(rb.getMappedRange()).slice();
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
		// standalone browser mode
	}
}

function fillFiniteFpLayer(
	device: GPUDevice,
	format: "nvfp4" | "mxfp8",
	experts: number,
	hidden: number,
	inter: number,
	seed: number,
	tracked: GPUBuffer[],
) {
	const mkBuf = (bytes: number) => {
		const b = device.createBuffer({ size: (bytes + 3) & ~3, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		tracked.push(b);
		return b;
	};
	const fillTiled = (buf: GPUBuffer, totalBytes: number, tileGen: (len: number, s: number) => Uint8Array, s0: number) => {
		const tileBytes = Math.min(totalBytes, 4 * 1024 * 1024);
		const tile = tileGen(tileBytes, s0);
		for (let off = 0; off < totalBytes; off += tileBytes) {
			const n = Math.min(tileBytes, totalBytes - off);
			device.queue.writeBuffer(buf, off, tile.buffer, tile.byteOffset, n);
		}
	};
	const rngBytes = (len: number, s0: number, isScale: boolean) => {
		const out = new Uint8Array(len);
		let s = s0 >>> 0;
		const next = () => {
			s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
			return s;
		};
		if (format === "nvfp4" && !isScale) {
			for (let i = 0; i < len; i++) out[i] = (next() >>> 24) & 0xff;
		} else if (format === "nvfp4" && isScale) {
			const lut = new Uint8Array(16);
			for (let i = 0; i < 16; i++) lut[i] = toF8E4M3(0.125 + (i / 15) * 1.875);
			for (let i = 0; i < len; i++) out[i] = lut[(next() >>> 28) & 15]!;
		} else if (format === "mxfp8" && !isScale) {
			const lut = new Uint8Array(32);
			for (let i = 0; i < 32; i++) lut[i] = toF8E4M3(((i / 31) * 2 - 1) * 2.0);
			for (let i = 0; i < len; i++) out[i] = lut[(next() >>> 27) & 31]!;
		} else {
			const lut = new Uint8Array(8);
			for (let i = 0; i < 8; i++) lut[i] = toUE8M0(Math.pow(2, -6 + (i % 5)));
			for (let i = 0; i < len; i++) out[i] = lut[(next() >>> 29) & 7]!;
		}
		return out;
	};

	const w13Bytes = experts * 2 * inter * (format === "nvfp4" ? hidden / 2 : hidden);
	const s13Bytes = experts * 2 * inter * (format === "nvfp4" ? hidden / 16 : hidden / 32);
	const w2Bytes = experts * hidden * (format === "nvfp4" ? inter / 2 : inter);
	const s2Bytes = experts * hidden * (format === "nvfp4" ? inter / 16 : inter / 32);

	const w13 = mkBuf(w13Bytes);
	const s13 = mkBuf(s13Bytes);
	const w2 = mkBuf(w2Bytes);
	const s2 = mkBuf(s2Bytes);

	fillTiled(w13, w13Bytes, (n, s) => rngBytes(n, s, false), seed + 1);
	fillTiled(s13, s13Bytes, (n, s) => rngBytes(n, s, true), seed + 2);
	fillTiled(w2, w2Bytes, (n, s) => rngBytes(n, s, false), seed + 3);
	fillTiled(s2, s2Bytes, (n, s) => rngBytes(n, s, true), seed + 4);

	let es13: GPUBuffer | null = null;
	let es2: GPUBuffer | null = null;
	if (format === "nvfp4") {
		const e13 = new Float32Array(experts);
		const e2 = new Float32Array(experts);
		for (let e = 0; e < experts; e++) {
			e13[e] = 0.008 + (e % 7) * 0.001;
			e2[e] = 0.008 + (e % 5) * 0.001;
		}
		es13 = mkBuf(e13.byteLength);
		es2 = mkBuf(e2.byteLength);
		device.queue.writeBuffer(es13, 0, toOwnedArrayBuffer(e13));
		device.queue.writeBuffer(es2, 0, toOwnedArrayBuffer(e2));
	}
	return { format, w13, s13, es13, w2, s2, es2, totalBytes: w13Bytes + s13Bytes + w2Bytes + s2Bytes };
}

function fillFiniteQ2Layer(
	device: GPUDevice,
	format: Sub4Format,
	experts: number,
	hidden: number,
	inter: number,
	seed: number,
	tracked: GPUBuffer[],
) {
	const g = format === "q2_g64" ? 64 : 32;
	const mkBuf = (bytes: number) => {
		const b = device.createBuffer({ size: (bytes + 3) & ~3, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		tracked.push(b);
		return b;
	};
	const fillTiled = (buf: GPUBuffer, totalBytes: number, gen: (len: number, s: number) => Uint8Array, s0: number) => {
		const tileBytes = Math.min(totalBytes, 4 * 1024 * 1024);
		const tile = gen(tileBytes, s0);
		for (let off = 0; off < totalBytes; off += tileBytes) {
			const n = Math.min(tileBytes, totalBytes - off);
			device.queue.writeBuffer(buf, off, tile.buffer, tile.byteOffset, n);
		}
	};
	const genQWords = (lenBytes: number, s0: number) => {
		const out = new Uint8Array(lenBytes);
		let s = s0 >>> 0;
		for (let i = 0; i < lenBytes; i++) {
			s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
			out[i] = (s >>> 24) & 0xff;
		}
		return out;
	};
	const genSB = (lenBytes: number, s0: number) => {
		const words = lenBytes >>> 2;
		const out = new Uint32Array(words);
		const sbLut = new Uint32Array(16);
		for (let i = 0; i < 16; i++) {
			const sc = 0.01 + (i / 15) * 0.04;
			const mn = -1.5 * sc;
			sbLut[i] = (toF16Bits(sc) | (toF16Bits(mn) << 16)) >>> 0;
		}
		let s = s0 >>> 0;
		for (let i = 0; i < words; i++) {
			s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
			out[i] = sbLut[(s >>> 28) & 15]!;
		}
		return new Uint8Array(out.buffer);
	};

	const w13Bytes = experts * 2 * inter * (hidden / 4);
	const sb13Bytes = experts * 2 * inter * (hidden / g) * 4;
	const w2Bytes = experts * hidden * (inter / 4);
	const sb2Bytes = experts * hidden * (inter / g) * 4;

	const w13 = mkBuf(w13Bytes);
	const sb13 = mkBuf(sb13Bytes);
	const w2 = mkBuf(w2Bytes);
	const sb2 = mkBuf(sb2Bytes);

	fillTiled(w13, w13Bytes, genQWords, seed + 1);
	fillTiled(sb13, sb13Bytes, genSB, seed + 2);
	fillTiled(w2, w2Bytes, genQWords, seed + 3);
	fillTiled(sb2, sb2Bytes, genSB, seed + 4);

	return { format, w13, sb13, w2, sb2, totalBytes: w13Bytes + sb13Bytes + w2Bytes + sb2Bytes };
}

function renderResult(root: HTMLElement, res: BenchResult): void {
	root.textContent = "";
	const wrap = document.createElement("div");
	wrap.style.cssText = "font-family:ui-monospace,SFMono-Regular,Menlo,monospace;max-width:1080px;margin:16px auto;padding:0 16px;color:#e5e7eb;";

	const h1 = document.createElement("h1");
	h1.style.cssText = "font-size:17px;margin:0 0 6px;color:#f8fafc;";
	h1.textContent = "Inkling 2 Mini — Sub-4-Bit Q2_G64 / Q2_G32 & Mixed Hot-NVFP4 / Cold-Q2 MoE (Cold Multi-GB 48v A/B)";
	wrap.appendChild(h1);

	const meta = document.createElement("div");
	meta.style.cssText = "font-size:11.5px;margin-bottom:10px;color:#94a3b8;";
	meta.textContent = `Adapter: ${res.adapter} | Total Resident: ${res.totalResidentGB.toFixed(2)} GB | Checks: ${res.checksPassed}/${res.checksTotal} | GPU Errors: ${res.gpuErrors.length} | Devices: ${res.gpuLifecycle.devicesCreated}/${res.gpuLifecycle.devicesDestroyed} | Status: ${res.ok ? "PASS" : "FAIL"}`;
	wrap.appendChild(meta);

	const t1 = document.createElement("table");
	t1.style.cssText = "width:100%;border-collapse:collapse;font-size:11px;margin-bottom:12px;";
	const hr1 = document.createElement("tr");
	for (const col of ["Verification Check", "Status", "Max Δ", "Limit", "Detail"]) {
		const th = document.createElement("th");
		th.style.cssText = "text-align:left;padding:3px 6px;border-bottom:1px solid #334155;color:#cbd5e1;";
		th.textContent = col;
		hr1.appendChild(th);
	}
	t1.appendChild(hr1);
	for (const c of res.checks) {
		const tr = document.createElement("tr");
		const cells = [c.name, c.pass ? "PASS" : "FAIL", c.maxErr.toExponential(2), c.limit.toExponential(1), c.detail];
		cells.forEach((v, idx) => {
			const td = document.createElement("td");
			td.style.cssText = `padding:2.5px 6px;border-bottom:1px solid #1e293b;${idx === 1 ? `font-weight:700;color:${c.pass ? "#4ade80" : "#f87171"};` : ""}`;
			td.textContent = v;
			tr.appendChild(td);
		});
		t1.appendChild(tr);
	}
	wrap.appendChild(t1);

	const t2 = document.createElement("table");
	t2.style.cssText = "width:100%;border-collapse:collapse;font-size:11px;";
	const hr2 = document.createElement("tr");
	for (const col of [
		"Routing",
		"MoE Format",
		"BPW",
		"Est. Model GB",
		"Traffic GB/tok",
		"GPU ms/tok",
		"Wall ms/tok",
		"Eff GB/s",
		"vs Main",
		"Saved ms/tok",
	]) {
		const th = document.createElement("th");
		th.style.cssText = "text-align:right;padding:3px 6px;border-bottom:1px solid #334155;color:#cbd5e1;";
		th.textContent = col;
		hr2.appendChild(th);
	}
	t2.appendChild(hr2);
	for (const r of res.benchRows) {
		const tr = document.createElement("tr");
		const cells = [
			r.routing,
			r.arm,
			r.bpwLabel,
			`${r.modelFootprintGB.toFixed(1)} GB`,
			r.trafficGBTok.toFixed(3),
			r.gpuMsTok.toFixed(2),
			r.wallMsTok.toFixed(2),
			r.effBandwidthGBs.toFixed(1),
			`${r.speedupVsMain.toFixed(2)}×`,
			`${r.savedMsTok >= 0 ? "-" : "+"}${Math.abs(r.savedMsTok).toFixed(2)}`,
		];
		cells.forEach((v, idx) => {
			const td = document.createElement("td");
			td.style.cssText = `text-align:${idx < 2 ? "left" : "right"};padding:2.5px 6px;border-bottom:1px solid #1e293b;${idx === 8 && r.speedupVsMain >= 1.1 ? "color:#4ade80;font-weight:700;" : ""}`;
			td.textContent = v;
			tr.appendChild(td);
		});
		t2.appendChild(tr);
	}
	wrap.appendChild(t2);

	if (res.gpuErrors.length > 0) {
		const pre = document.createElement("pre");
		pre.style.cssText = "color:#fca5a5;font-size:11px;margin-top:8px;white-space:pre-wrap;";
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
	statusEl.textContent = "Initializing WebGPU for sub-4-bit Q2 & mixed-precision MoE benchmark...";
	root.textContent = "";
	root.appendChild(statusEl);

	const setProgress = async (msg: string) => {
		statusEl.textContent = msg;
		await postJson("./api/progress", { message: msg });
	};

	const checks: CheckRow[] = [];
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

		const reduce: "subgroup" | "workgroup" = subgroupsUsable(device, adapter.info) ? "subgroup" : "workgroup";
		const q2Reduce: "subgroup" | "workgroup" =
			reduce === "subgroup" && sub4SubgroupsUsable(device, adapter.info) ? "subgroup" : "workgroup";

		// -----------------------------------------------------------------------
		// Checks 1–4 & 7: Exact FP64 Oracle Parity for Pure Q2_G64 / Q2_G32 + Workgroup + Tail Rows
		// -----------------------------------------------------------------------
		await setProgress("1/3 Running 11-check exact FP64 parity, mixed hot/cold, tail-row & quality verification...");

		const runPureQ2Check = async (
			name: string,
			format: Sub4Format,
			pH: number,
			pI: number,
			red: "subgroup" | "workgroup",
			rowsPerLane: 1 | 2 | 4 = 2,
		) => {
			const pE = 12;
			const pTopK = 8;
			const w13Raw = makeRandF32(pE * 2 * pI * pH, 3001, 0.35);
			const w2Raw = makeRandF32(pE * pH * pI, 3002, 0.35);
			const xArr = makeRandF32(pH, 3003, 0.4);
			const resArr = makeRandF32(pH, 3004, 0.2);
			const idsArr = new Uint32Array([0, 2, 3, 5, 7, 8, 10, 11]);
			const gatesArr = new Float32Array([0.18, 0.16, 0.14, 0.13, 0.12, 0.11, 0.09, 0.07]);

			const q13 = quantizeQ2(w13Raw, format, pE, 2 * pI, pH);
			const q2 = quantizeQ2(w2Raw, format, pE, pH, pI);
			const ref = referenceInklingMoEFfn(
				dequantizeQ2(q13),
				dequantizeQ2(q2),
				xArr,
				resArr,
				idsArr,
				gatesArr,
				pH,
				pI,
				4.0,
				25.0,
			);

			const tmp: GPUBuffer[] = [];
			const up = (v: ArrayBufferView, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) => {
				const ab = toOwnedArrayBuffer(v);
				const b = device!.createBuffer({ size: Math.max(4, ab.byteLength), usage });
				device!.queue.writeBuffer(b, 0, ab);
				tmp.push(b);
				return b;
			};
			try {
				const w13B = up(q13.qweight);
				const sb13B = up(q13.scaleBias);
				const w2B = up(q2.qweight);
				const sb2B = up(q2.scaleBias);
				const xB = up(xArr);
				const idsB = up(idsArr);
				const gatesB = up(gatesArr);
				const actB = device!.createBuffer({ size: pTopK * pI * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				const yB = up(resArr, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
				tmp.push(actB);

				const vSpec = { format, rowsPerLane, reduce: red };
				const guPipe = createSub4MoEPipeline(device!, vSpec, "expertGateUp", { gateCap: 4.0, upCap: 25.0 });
				const dnPipe = createSub4MoEPipeline(device!, vSpec, "expertDown");
				const guU = up(sub4Dims(format, pI, pH, pTopK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
				const dnU = up(sub4Dims(format, pH, pI, pTopK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(guPipe);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: guPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: w13B } },
							{ binding: 1, resource: { buffer: sb13B } },
							{ binding: 2, resource: { buffer: xB } },
							{ binding: 3, resource: { buffer: actB } },
							{ binding: 4, resource: { buffer: guU } },
							{ binding: 5, resource: { buffer: idsB } },
						],
					}),
				);
				pass.dispatchWorkgroups(sub4WorkgroupsFor(pI, vSpec), pTopK);

				pass.setPipeline(dnPipe);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: dnPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: w2B } },
							{ binding: 1, resource: { buffer: sb2B } },
							{ binding: 2, resource: { buffer: actB } },
							{ binding: 3, resource: { buffer: yB } },
							{ binding: 4, resource: { buffer: dnU } },
							{ binding: 5, resource: { buffer: idsB } },
							{ binding: 6, resource: { buffer: gatesB } },
						],
					}),
				);
				pass.dispatchWorkgroups(sub4WorkgroupsFor(pH, vSpec), 1);
				pass.end();
				device!.queue.submit([enc.finish()]);

				const actGot = await readBackF32(device!, actB, pTopK * pI);
				const yGot = await readBackF32(device!, yB, pH);
				const actErr = maxAbsDiff(actGot, ref.act);
				const yErr = maxAbsDiff(yGot, ref.out);
				const err = Math.max(actErr, yErr);
				const limit = 2e-5;
				checks.push({
					name,
					pass: err <= limit,
					maxErr: err,
					limit,
					detail: `${format} H=${pH} I=${pI} R=${rowsPerLane} ${red} actΔ=${actErr.toExponential(2)} yΔ=${yErr.toExponential(2)}`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
		};

		await runPureQ2Check("q2-g64-vs-fp64-ref", "q2_g64", 256, 128, q2Reduce);
		await runPureQ2Check("q2-g32-vs-fp64-ref", "q2_g32", 256, 128, q2Reduce);
		await runPureQ2Check("q2-g64-workgroup-fallback", "q2_g64", 256, 128, "workgroup");
		await runPureQ2Check("q2-g32-workgroup-fallback", "q2_g32", 256, 128, "workgroup");

		// Checks 5 & 6: Mixed-Precision Hot-NVFP4 + Cold-Q2 (subgroup & workgroup fallback)
		const runMixedCheck = async (name: string, coldFmt: Sub4Format, red: "subgroup" | "workgroup") => {
			const pE = 12;
			const pH = 256;
			const pI = 128;
			const pTopK = 8;
			const hotExpertList = [0, 2, 5, 10]; // 4 hot experts in NVFP4, 8 cold experts in Q2
			const { expertMap, hotIds, coldIds } = buildMixedExpertMap(pE, hotExpertList);

			const w13All = makeRandF32(pE * 2 * pI * pH, 4101, 0.35);
			const w2All = makeRandF32(pE * pH * pI, 4102, 0.35);
			const xArr = makeRandF32(pH, 4103, 0.4);
			const resArr = makeRandF32(pH, 4104, 0.2);
			// Route touches BOTH hot (0, 2, 5, 10) AND cold (1, 4, 7, 11) experts simultaneously!
			const idsArr = new Uint32Array([0, 1, 2, 4, 5, 7, 10, 11]);
			const gatesArr = new Float32Array([0.22, 0.16, 0.15, 0.12, 0.11, 0.09, 0.08, 0.07]);

			const packSubset = (all: Float32Array, ids: number[], perExp: number) => {
				const out = new Float32Array(ids.length * perExp);
				ids.forEach((eid, idx) => out.set(all.subarray(eid * perExp, (eid + 1) * perExp), idx * perExp));
				return out;
			};

			const hot13 = quantizeNVFP4(packSubset(w13All, hotIds, 2 * pI * pH), hotIds.length, 2 * pI, pH);
			const hot2 = quantizeNVFP4(packSubset(w2All, hotIds, pH * pI), hotIds.length, pH, pI);
			const cold13 = quantizeQ2(packSubset(w13All, coldIds, 2 * pI * pH), coldFmt, coldIds.length, 2 * pI, pH);
			const cold2 = quantizeQ2(packSubset(w2All, coldIds, pH * pI), coldFmt, coldIds.length, pH, pI);

			// Build exact mixed dequantized FP32 tensors for FP64 oracle
			const dqHot13 = dequantizeNVFP4(hot13);
			const dqHot2 = dequantizeNVFP4(hot2);
			const dqCold13 = dequantizeQ2(cold13);
			const dqCold2 = dequantizeQ2(cold2);
			const mixed13 = new Float32Array(pE * 2 * pI * pH);
			const mixed2 = new Float32Array(pE * pH * pI);
			hotIds.forEach((eid, li) => {
				mixed13.set(dqHot13.subarray(li * 2 * pI * pH, (li + 1) * 2 * pI * pH), eid * 2 * pI * pH);
				mixed2.set(dqHot2.subarray(li * pH * pI, (li + 1) * pH * pI), eid * pH * pI);
			});
			coldIds.forEach((eid, li) => {
				mixed13.set(dqCold13.subarray(li * 2 * pI * pH, (li + 1) * 2 * pI * pH), eid * 2 * pI * pH);
				mixed2.set(dqCold2.subarray(li * pH * pI, (li + 1) * pH * pI), eid * pH * pI);
			});
			const ref = referenceInklingMoEFfn(mixed13, mixed2, xArr, resArr, idsArr, gatesArr, pH, pI, 4.0, 25.0);

			const tmp: GPUBuffer[] = [];
			const up = (v: ArrayBufferView, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) => {
				const ab = toOwnedArrayBuffer(v);
				const b = device!.createBuffer({ size: Math.max(4, ab.byteLength), usage });
				device!.queue.writeBuffer(b, 0, ab);
				tmp.push(b);
				return b;
			};
			try {
				const hW13 = up(hot13.weight);
				const hS13 = up(hot13.scales);
				const hE13 = up(hot13.expertScales);
				const hW2 = up(hot2.weight);
				const hS2 = up(hot2.scales);
				const hE2 = up(hot2.expertScales);
				const cW13 = up(cold13.qweight);
				const cSB13 = up(cold13.scaleBias);
				const cW2 = up(cold2.qweight);
				const cSB2 = up(cold2.scaleBias);
				const mapB = up(expertMap);
				const xB = up(xArr);
				const idsB = up(idsArr);
				const gatesB = up(gatesArr);
				const actB = device!.createBuffer({ size: pTopK * pI * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				const yB = up(resArr, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
				tmp.push(actB);

				const hotV = { load: "vec2" as const, rowsPerLane: 2 as const, reduce: red };
				const coldV = { format: coldFmt, rowsPerLane: 2 as const, reduce: red, mixedColdOnly: true };
				const hGuPipe = createMixedHotNvfp4Pipeline(device!, hotV, "expertGateUp", { gateCap: 4.0, upCap: 25.0 });
				const hDnPipe = createMixedHotNvfp4Pipeline(device!, hotV, "expertDown");
				const cGuPipe = createSub4MoEPipeline(device!, coldV, "expertGateUp", { gateCap: 4.0, upCap: 25.0 });
				const cDnPipe = createSub4MoEPipeline(device!, coldV, "expertDown");

				const hGuU = up(fpDims("nvfp4", "vec2", pI, pH, pTopK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
				const hDnU = up(fpDims("nvfp4", "vec2", pH, pI, pTopK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
				const cGuU = up(sub4Dims(coldFmt, pI, pH, pTopK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
				const cDnU = up(sub4Dims(coldFmt, pH, pI, pTopK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				// Single pass: hot NVFP4 + cold Q2 gateUp -> hot NVFP4 + cold Q2 down
				pass.setPipeline(hGuPipe);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: hGuPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: hW13 } },
							{ binding: 1, resource: { buffer: hS13 } },
							{ binding: 2, resource: { buffer: xB } },
							{ binding: 3, resource: { buffer: actB } },
							{ binding: 4, resource: { buffer: hGuU } },
							{ binding: 5, resource: { buffer: hE13 } },
							{ binding: 6, resource: { buffer: idsB } },
							{ binding: 8, resource: { buffer: mapB } },
						],
					}),
				);
				pass.dispatchWorkgroups(mixedHotWorkgroupsFor(pI, hotV), pTopK);

				pass.setPipeline(cGuPipe);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: cGuPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: cW13 } },
							{ binding: 1, resource: { buffer: cSB13 } },
							{ binding: 2, resource: { buffer: xB } },
							{ binding: 3, resource: { buffer: actB } },
							{ binding: 4, resource: { buffer: cGuU } },
							{ binding: 5, resource: { buffer: idsB } },
							{ binding: 7, resource: { buffer: mapB } },
						],
					}),
				);
				pass.dispatchWorkgroups(sub4WorkgroupsFor(pI, coldV), pTopK);

				pass.setPipeline(hDnPipe);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: hDnPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: hW2 } },
							{ binding: 1, resource: { buffer: hS2 } },
							{ binding: 2, resource: { buffer: actB } },
							{ binding: 3, resource: { buffer: yB } },
							{ binding: 4, resource: { buffer: hDnU } },
							{ binding: 5, resource: { buffer: hE2 } },
							{ binding: 6, resource: { buffer: idsB } },
							{ binding: 7, resource: { buffer: gatesB } },
							{ binding: 8, resource: { buffer: mapB } },
						],
					}),
				);
				pass.dispatchWorkgroups(mixedHotWorkgroupsFor(pH, hotV), 1);

				pass.setPipeline(cDnPipe);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: cDnPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: cW2 } },
							{ binding: 1, resource: { buffer: cSB2 } },
							{ binding: 2, resource: { buffer: actB } },
							{ binding: 3, resource: { buffer: yB } },
							{ binding: 4, resource: { buffer: cDnU } },
							{ binding: 5, resource: { buffer: idsB } },
							{ binding: 6, resource: { buffer: gatesB } },
							{ binding: 7, resource: { buffer: mapB } },
						],
					}),
				);
				pass.dispatchWorkgroups(sub4WorkgroupsFor(pH, coldV), 1);
				pass.end();
				device!.queue.submit([enc.finish()]);

				const actGot = await readBackF32(device!, actB, pTopK * pI);
				const yGot = await readBackF32(device!, yB, pH);
				const actErr = maxAbsDiff(actGot, ref.act);
				const yErr = maxAbsDiff(yGot, ref.out);
				const err = Math.max(actErr, yErr);
				const limit = 2e-5;
				checks.push({
					name,
					pass: err <= limit,
					maxErr: err,
					limit,
					detail: `4 hot NVFP4 + 4 cold ${coldFmt} (${red}) actΔ=${actErr.toExponential(2)} yΔ=${yErr.toExponential(2)}`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
		};

		await runMixedCheck("mixed-hot-nvfp4-cold-q2g64-vs-fp64", "q2_g64", q2Reduce);
		await runMixedCheck("mixed-hot-nvfp4-cold-q2g32-workgroup", "q2_g32", "workgroup");

		// Check 7: Non-multiple tail rows (rowsPerWG = 32 with R=4; test odd rows 141 for gateUp and 203 for down!)
		{
			const pE = 6;
			const pTopK = 4;
			const guRows = 141; // 141 % 32 = 13 -> exercises outRow + r < d.rows clamping
			const guCols = 256;
			const dnRows = 203; // 203 % 32 = 11
			const dnCols = 128;
			const w13Fp = makeRandF32(pE * 2 * guRows * guCols, 4401, 0.35);
			const w2Fp = makeRandF32(pE * dnRows * dnCols, 4402, 0.35);
			const xGu = makeRandF32(guCols, 4403, 0.4);
			const xDn = makeRandF32(pTopK * dnCols, 4404, 0.4);
			const resDn = makeRandF32(dnRows, 4405, 0.2);
			const idsArr = new Uint32Array([0, 2, 4, 5]);
			const gatesArr = new Float32Array([0.4, 0.3, 0.2, 0.1]);

			const q13 = quantizeQ2(w13Fp, "q2_g64", pE, 2 * guRows, guCols);
			const q2 = quantizeQ2(w2Fp, "q2_g32", pE, dnRows, dnCols);
			const dq13 = dequantizeQ2(q13);
			const dq2 = dequantizeQ2(q2);

			// Reference gateUp (SiTU with caps 4.0, 25.0)
			const refAct = new Float32Array(pTopK * guRows);
			for (let j = 0; j < pTopK; j++) {
				const e = idsArr[j]!;
				for (let r = 0; r < guRows; r++) {
					let g = 0;
					let u = 0;
					const gOff = (e * 2 * guRows + 2 * r) * guCols;
					const uOff = gOff + guCols;
					for (let k = 0; k < guCols; k++) {
						g += dq13[gOff + k]! * xGu[k]!;
						u += dq13[uOff + k]! * xGu[k]!;
					}
					const gc = 4.0 * Math.tanh(Math.max(-20, Math.min(20, g / 4.0)));
					const uc = 25.0 * Math.tanh(Math.max(-20, Math.min(20, u / 25.0)));
					refAct[j * guRows + r] = gc * (1 / (1 + Math.exp(-g))) * uc;
				}
			}
			// Reference down
			const refOut = new Float32Array(resDn);
			for (let j = 0; j < pTopK; j++) {
				const e = idsArr[j]!;
				const gate = gatesArr[j]!;
				for (let r = 0; r < dnRows; r++) {
					let acc = 0;
					const off = (e * dnRows + r) * dnCols;
					for (let k = 0; k < dnCols; k++) acc += dq2[off + k]! * xDn[j * dnCols + k]!;
					refOut[r] = refOut[r]! + gate * acc;
				}
			}

			const tmp: GPUBuffer[] = [];
			const up = (v: ArrayBufferView, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) => {
				const ab = toOwnedArrayBuffer(v);
				const b = device!.createBuffer({ size: Math.max(4, ab.byteLength), usage });
				device!.queue.writeBuffer(b, 0, ab);
				tmp.push(b);
				return b;
			};
			try {
				const vGu = { format: "q2_g64" as const, rowsPerLane: 4 as const, reduce: q2Reduce };
				const vDn = { format: "q2_g32" as const, rowsPerLane: 4 as const, reduce: q2Reduce };
				const guPipe = createSub4MoEPipeline(device!, vGu, "expertGateUp", { gateCap: 4.0, upCap: 25.0 });
				const dnPipe = createSub4MoEPipeline(device!, vDn, "expertDown");
				const actB = device!.createBuffer({ size: pTopK * guRows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				tmp.push(actB);
				const yB = up(resDn, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
				const w13B = up(q13.qweight);
				const sb13B = up(q13.scaleBias);
				const w2B = up(q2.qweight);
				const sb2B = up(q2.scaleBias);
				const xGuB = up(xGu);
				const xDnB = up(xDn);
				const idsB = up(idsArr);
				const gatesB = up(gatesArr);
				const guU = up(sub4Dims("q2_g64", guRows, guCols, pTopK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
				const dnU = up(sub4Dims("q2_g32", dnRows, dnCols, pTopK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(guPipe);
				pass.setBindGroup(0, device!.createBindGroup({
					layout: guPipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w13B } },
						{ binding: 1, resource: { buffer: sb13B } },
						{ binding: 2, resource: { buffer: xGuB } },
						{ binding: 3, resource: { buffer: actB } },
						{ binding: 4, resource: { buffer: guU } },
						{ binding: 5, resource: { buffer: idsB } },
					],
				}));
				pass.dispatchWorkgroups(sub4WorkgroupsFor(guRows, vGu), pTopK);
				pass.setPipeline(dnPipe);
				pass.setBindGroup(0, device!.createBindGroup({
					layout: dnPipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: w2B } },
						{ binding: 1, resource: { buffer: sb2B } },
						{ binding: 2, resource: { buffer: xDnB } },
						{ binding: 3, resource: { buffer: yB } },
						{ binding: 4, resource: { buffer: dnU } },
						{ binding: 5, resource: { buffer: idsB } },
						{ binding: 6, resource: { buffer: gatesB } },
					],
				}));
				pass.dispatchWorkgroups(sub4WorkgroupsFor(dnRows, vDn), 1);
				pass.end();
				device!.queue.submit([enc.finish()]);

				const actGot = await readBackF32(device!, actB, pTopK * guRows);
				const yGot = await readBackF32(device!, yB, dnRows);
				const actErr = maxAbsDiff(actGot, refAct);
				const yErr = maxAbsDiff(yGot, refOut);
				const err = Math.max(actErr, yErr);
				const limit = 2e-5;
				checks.push({
					name: "q2-tail-rows-r4-nonmultiple",
					pass: err <= limit,
					maxErr: err,
					limit,
					detail: `R=4 (rowsPerWG=32) odd rows gu=${guRows} dn=${dnRows} actΔ=${actErr.toExponential(2)} yΔ=${yErr.toExponential(2)}`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
		}

		// Check 8: Quantization cosine quality ordering averaged over 8 input vectors under Zipf routing
		{
			const pE = 16;
			const pH = 256;
			const pI = 128;
			const w13Fp = makeRandF32(pE * 2 * pI * pH, 4501, 0.3);
			const w2Fp = makeRandF32(pE * pH * pI, 4502, 0.3);
			const zeroRes = new Float32Array(pH);
			// Zipf-weighted route: top-4 hot experts [0..3] carry 72% of gate weight
			const ids = new Uint32Array([0, 1, 2, 3, 5, 8, 11, 14]);
			const gates = new Float32Array([0.24, 0.20, 0.16, 0.12, 0.09, 0.08, 0.06, 0.05]);

			const nv13 = dequantizeNVFP4(quantizeNVFP4(w13Fp, pE, 2 * pI, pH));
			const nv2 = dequantizeNVFP4(quantizeNVFP4(w2Fp, pE, pH, pI));
			const g32_13 = dequantizeQ2(quantizeQ2(w13Fp, "q2_g32", pE, 2 * pI, pH));
			const g32_2 = dequantizeQ2(quantizeQ2(w2Fp, "q2_g32", pE, pH, pI));
			const g64_13 = dequantizeQ2(quantizeQ2(w13Fp, "q2_g64", pE, 2 * pI, pH));
			const g64_2 = dequantizeQ2(quantizeQ2(w2Fp, "q2_g64", pE, pH, pI));
			// Mixed: experts 0..3 hot NVFP4, 4..15 cold Q2_G64
			const mx13 = new Float32Array(g64_13);
			const mx2 = new Float32Array(g64_2);
			mx13.set(nv13.subarray(0, 4 * 2 * pI * pH), 0);
			mx2.set(nv2.subarray(0, 4 * pH * pI), 0);

			let sNv = 0;
			let sMix = 0;
			let s32 = 0;
			let s64 = 0;
			const SAMPLES = 8;
			for (let s = 0; s < SAMPLES; s++) {
				const xArr = makeRandF32(pH, 4510 + s * 17, 0.5);
				const fpRef = referenceInklingMoEFfn(w13Fp, w2Fp, xArr, zeroRes, ids, gates, pH, pI, 4.0, 25.0).out;
				sNv += cosineSim(fpRef, referenceInklingMoEFfn(nv13, nv2, xArr, zeroRes, ids, gates, pH, pI, 4.0, 25.0).out);
				sMix += cosineSim(fpRef, referenceInklingMoEFfn(mx13, mx2, xArr, zeroRes, ids, gates, pH, pI, 4.0, 25.0).out);
				s32 += cosineSim(fpRef, referenceInklingMoEFfn(g32_13, g32_2, xArr, zeroRes, ids, gates, pH, pI, 4.0, 25.0).out);
				s64 += cosineSim(fpRef, referenceInklingMoEFfn(g64_13, g64_2, xArr, zeroRes, ids, gates, pH, pI, 4.0, 25.0).out);
			}
			const cosNv = sNv / SAMPLES;
			const cosMix = sMix / SAMPLES;
			const cos32 = s32 / SAMPLES;
			const cos64 = s64 / SAMPLES;
			const ok = cosNv > cosMix && cosMix > cos32 && cos32 > cos64 && cosMix > 0.94 && cos64 > 0.80;
			checks.push({
				name: "quant-quality-zipf-hot-cold-ordering",
				pass: ok,
				maxErr: 1 - cosMix,
				limit: 0.06,
				detail: `uniform-random FP32 source (optimistic), 8-sample mean cosSim vs FP32: NVFP4=${cosNv.toFixed(4)} > Mixed=${cosMix.toFixed(4)} > Q2_G32=${cos32.toFixed(4)} > Q2_G64=${cos64.toFixed(4)}`,
			});
		}

		// Check 11: realistic quality. A browser only has the published NVFP4 experts, so Q2 must be re-quantized from
		// NVFP4, and the bar is the NVFP4 model as shipped. Reported for Gaussian and heavy-tailed (t3) weights; the
		// check only asserts the measurement is sound (finite, in (0, 1], Q2_G32 >= Q2_G64), not that Q2 is usable.
		{
			const pE = 16;
			const pH = 256;
			const pI = 128;
			const ids = new Uint32Array([0, 1, 2, 3, 5, 8, 11, 14]);
			const gates = new Float32Array([0.24, 0.20, 0.16, 0.12, 0.09, 0.08, 0.06, 0.05]);
			const zeroRes = new Float32Array(pH);
			const results: Record<string, number> = {};
			for (const heavy of [false, true]) {
				const w13 = makeShapedF32(pE * 2 * pI * pH, heavy ? 4611 : 4601, 0.05, heavy);
				const w2 = makeShapedF32(pE * pH * pI, heavy ? 4612 : 4602, 0.05, heavy);
				const nv13 = dequantizeNVFP4(quantizeNVFP4(w13, pE, 2 * pI, pH));
				const nv2 = dequantizeNVFP4(quantizeNVFP4(w2, pE, pH, pI));
				for (const fmt of ["q2_g64", "q2_g32"] as const) {
					const q13 = dequantizeQ2(quantizeQ2(nv13, fmt, pE, 2 * pI, pH));
					const q2w = dequantizeQ2(quantizeQ2(nv2, fmt, pE, pH, pI));
					let acc = 0;
					const SAMPLES = 8;
					for (let si = 0; si < SAMPLES; si++) {
						const xArr = makeShapedF32(pH, 4700 + si * 13, 1.0, false);
						const ref = referenceInklingMoEFfn(nv13, nv2, xArr, zeroRes, ids, gates, pH, pI, 4.0, 25.0).out;
						acc += cosineSim(ref, referenceInklingMoEFfn(q13, q2w, xArr, zeroRes, ids, gates, pH, pI, 4.0, 25.0).out);
					}
					results[`${heavy ? "t3" : "gauss"}_${fmt}`] = acc / SAMPLES;
				}
			}
			const vals = Object.values(results);
			const sound = vals.every((v) => Number.isFinite(v) && v > 0 && v <= 1) &&
				results.gauss_q2_g32! >= results.gauss_q2_g64! && results.t3_q2_g32! >= results.t3_q2_g64!;
			checks.push({
				name: "q2-requant-from-nvfp4-vs-shipped-nvfp4",
				pass: sound,
				maxErr: 1 - Math.min(...vals),
				limit: 1,
				detail: `per-MoE-layer cosSim vs shipped NVFP4 (Q2 re-quantized from NVFP4): Gaussian Q2_G64=${results.gauss_q2_g64!.toFixed(4)} Q2_G32=${results.gauss_q2_g32!.toFixed(4)}; t3 Q2_G64=${results.t3_q2_g64!.toFixed(4)} Q2_G32=${results.t3_q2_g32!.toFixed(4)} (measurement only, not a usability bar)`,
			});
		}

		// Check 10: Parameter & buildMixedExpertMap contract guards
		{
			let threw = 0;
			const mustThrow = (fn: () => unknown) => {
				try {
					fn();
				} catch {
					threw++;
				}
			};
			mustThrow(() => sub4Dims("q2_g64", 128, 96, 8)); // 96 not div by 64
			mustThrow(() => sub4Dims("q2_g32", 0, 128, 8)); // rows=0
			mustThrow(() => buildMixedExpertMap(128, [128])); // out of bounds
			mustThrow(() => quantizeQ2(new Float32Array([Number.NaN]), "q2_g32", 1, 1, 32));
			checks.push({
				name: "param-and-map-bounds-contracts",
				pass: threw === 4,
				maxErr: 4 - threw,
				limit: 0,
				detail: `rejected ${threw}/4 invalid inputs cleanly`,
			});
		}

		// -----------------------------------------------------------------------
		// Allocate Cold Multi-GB Resident Layers (6 distinct layers/arm, >20x–36x SLC)
		// -----------------------------------------------------------------------
		await setProgress("2/3 Allocating 6-layer cold multi-GB Inkling 2 Mini MoE banks (NVFP4/MXFP8 + Mixed + Q2_G32 + Q2_G64)...");
		const COLD_LAYERS = 6;
		const layerIdxList = Array.from({ length: COLD_LAYERS }, (_, i) => i);
		const nvLayers = layerIdxList.map((i) => fillFiniteFpLayer(device!, "nvfp4", E, H, I, 6000 + i * 29, owned));
		const mxLayer = fillFiniteFpLayer(device!, "mxfp8", E, H, I, 6900, owned);
		const q2g32Layers = layerIdxList.map((i) => fillFiniteQ2Layer(device!, "q2_g32", E, H, I, 7000 + i * 29, owned));
		const q2g64Layers = layerIdxList.map((i) => fillFiniteQ2Layer(device!, "q2_g64", E, H, I, 8000 + i * 29, owned));
		// Compact mixed banks: 32 hot NVFP4 + 96 cold Q2_G64 per layer (6 distinct cold layers)
		const hotCount = 32;
		const { expertMap: mixedMapArr } = buildMixedExpertMap(
			E,
			Array.from({ length: hotCount }, (_, i) => i),
		);
		const mixedHotLayers = layerIdxList.map((i) => fillFiniteFpLayer(device!, "nvfp4", hotCount, H, I, 8500 + i * 19, owned));
		const mixedColdLayers = layerIdxList.map((i) => fillFiniteQ2Layer(device!, "q2_g64", E - hotCount, H, I, 8800 + i * 19, owned));

		const sumBytes = (arr: { totalBytes: number }[]) => arr.reduce((s, x) => s + x.totalBytes, 0);
		totalResidentGB =
			(sumBytes(nvLayers) +
				mxLayer.totalBytes +
				sumBytes(q2g32Layers) +
				sumBytes(q2g64Layers) +
				sumBytes(mixedHotLayers) +
				sumBytes(mixedColdLayers)) /
			1e9;

		const mkShared = (arr: ArrayBufferView, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) => {
			const ab = toOwnedArrayBuffer(arr);
			const b = device!.createBuffer({ size: Math.max(4, ab.byteLength), usage });
			device!.queue.writeBuffer(b, 0, ab);
			owned.push(b);
			return b;
		};
		const xBuf = mkShared(makeRandF32(H, 9001, 0.25));
		const resInit = makeRandF32(H, 9002, 0.15);
		const actBuf = device.createBuffer({ size: topK * I * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
		const yBuf = device.createBuffer({ size: H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
		const gatesBuf = mkShared(new Float32Array([0.20, 0.16, 0.14, 0.12, 0.11, 0.10, 0.09, 0.08]), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		const mixedMapBuf = mkShared(mixedMapArr, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		owned.push(actBuf, yBuf);

		const TOKENS_PER_BURST = 16;
		const VISITS = 48;
		const buildRoutes = (zipfExp: number, seed: number) => {
			const total = TOKENS_PER_BURST * VISITS;
			const { routeIds } = sampleRoutedExpertIds(total, topK, E, zipfExp, seed);
			let hotHits = 0;
			for (let i = 0; i < routeIds.length; i++) if (routeIds[i]! < hotCount) hotHits++;
			const bufs: GPUBuffer[] = [];
			for (let i = 0; i < total; i++) {
				bufs.push(mkShared(routeIds.subarray(i * topK, (i + 1) * topK), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST));
			}
			return { bufs, hotFrac: hotHits / routeIds.length };
		};
		const zipfRoutes = buildRoutes(0.75, 9101);
		const unifRoutes = buildRoutes(0.0, 9601);

		// Pipelines & uniforms
		const mainNvVar: FpVariant = { format: "nvfp4", load: "vec2", rowsPerLane: 2, decode: "f16bits", reduce };
		const mainMxVar: FpVariant = { format: "mxfp8", load: "vec2", rowsPerLane: 2, decode: "f16bits", reduce };
		const mainNvGu = createFpDecodePipeline(device, mainNvVar, "expertGateUp", { gateCap: 4.0, upCap: 25.0 });
		const mainNvDn = createFpDecodePipeline(device, mainNvVar, "expertDown");
		const mainMxGu = createFpDecodePipeline(device, mainMxVar, "expertGateUp", { gateCap: 4.0, upCap: 25.0 });
		const mainMxDn = createFpDecodePipeline(device, mainMxVar, "expertDown");
		const mainNvGuU = mkShared(fpDims("nvfp4", "vec2", I, H, topK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
		const mainNvDnU = mkShared(fpDims("nvfp4", "vec2", H, I, topK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
		const mainMxGuU = mkShared(fpDims("mxfp8", "vec2", I, H, topK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
		const mainMxDnU = mkShared(fpDims("mxfp8", "vec2", H, I, topK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

		const g32V = { format: "q2_g32" as const, rowsPerLane: 2 as const, reduce: q2Reduce };
		const g64V = { format: "q2_g64" as const, rowsPerLane: 2 as const, reduce: q2Reduce };
		const cold64V = { format: "q2_g64" as const, rowsPerLane: 2 as const, reduce: q2Reduce, mixedColdOnly: true };
		const hotNvV = { load: "vec2" as const, rowsPerLane: 2 as const, reduce };

		const g32Gu = createSub4MoEPipeline(device, g32V, "expertGateUp", { gateCap: 4.0, upCap: 25.0 });
		const g32Dn = createSub4MoEPipeline(device, g32V, "expertDown");
		const g64Gu = createSub4MoEPipeline(device, g64V, "expertGateUp", { gateCap: 4.0, upCap: 25.0 });
		const g64Dn = createSub4MoEPipeline(device, g64V, "expertDown");
		const cold64Gu = createSub4MoEPipeline(device, cold64V, "expertGateUp", { gateCap: 4.0, upCap: 25.0 });
		const cold64Dn = createSub4MoEPipeline(device, cold64V, "expertDown");
		const hotNvGu = createMixedHotNvfp4Pipeline(device, hotNvV, "expertGateUp", { gateCap: 4.0, upCap: 25.0 });
		const hotNvDn = createMixedHotNvfp4Pipeline(device, hotNvV, "expertDown");

		const g32GuU = mkShared(sub4Dims("q2_g32", I, H, topK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
		const g32DnU = mkShared(sub4Dims("q2_g32", H, I, topK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
		const g64GuU = mkShared(sub4Dims("q2_g64", I, H, topK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
		const g64DnU = mkShared(sub4Dims("q2_g64", H, I, topK), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

		type ArmId = "main_nvfp4_mxfp8" | "mixed_25hot_nvfp4_75cold_q2g64" | "pure_q2_g32" | "pure_q2_g64";

		type DispatchCmd = { pipe: GPUComputePipeline; bg: GPUBindGroup; wx: number; wy: number };

		const buildVisitCmds = (arm: ArmId, visitIdx: number, routeBuf: GPUBuffer): DispatchCmd[] => {
			const li = visitIdx % COLD_LAYERS;
			if (arm === "main_nvfp4_mxfp8") {
				const isNV = visitIdx < 44;
				const ly = isNV ? nvLayers[li]! : mxLayer;
				const guPipe = isNV ? mainNvGu : mainMxGu;
				const dnPipe = isNV ? mainNvDn : mainMxDn;
				const guEntries: GPUBindGroupEntry[] = [
					{ binding: 0, resource: { buffer: ly.w13 } },
					{ binding: 1, resource: { buffer: ly.s13 } },
					{ binding: 2, resource: { buffer: xBuf } },
					{ binding: 3, resource: { buffer: actBuf } },
					{ binding: 4, resource: { buffer: isNV ? mainNvGuU : mainMxGuU } },
					{ binding: 6, resource: { buffer: routeBuf } },
				];
				if (isNV) guEntries.push({ binding: 5, resource: { buffer: ly.es13! } });
				const dnEntries: GPUBindGroupEntry[] = [
					{ binding: 0, resource: { buffer: ly.w2 } },
					{ binding: 1, resource: { buffer: ly.s2 } },
					{ binding: 2, resource: { buffer: actBuf } },
					{ binding: 3, resource: { buffer: yBuf } },
					{ binding: 4, resource: { buffer: isNV ? mainNvDnU : mainMxDnU } },
					{ binding: 6, resource: { buffer: routeBuf } },
					{ binding: 7, resource: { buffer: gatesBuf } },
				];
				if (isNV) dnEntries.push({ binding: 5, resource: { buffer: ly.es2! } });
				return [
					{ pipe: guPipe, bg: device!.createBindGroup({ layout: guPipe.getBindGroupLayout(0), entries: guEntries }), wx: fpWorkgroupsFor(I, mainNvVar), wy: topK },
					{ pipe: dnPipe, bg: device!.createBindGroup({ layout: dnPipe.getBindGroupLayout(0), entries: dnEntries }), wx: fpWorkgroupsFor(H, mainNvVar), wy: 1 },
				];
			}

			if (arm === "mixed_25hot_nvfp4_75cold_q2g64") {
				const hLy = mixedHotLayers[li]!;
				const cLy = mixedColdLayers[li]!;
				return [
					{
						pipe: hotNvGu,
						bg: device!.createBindGroup({
							layout: hotNvGu.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: hLy.w13 } },
								{ binding: 1, resource: { buffer: hLy.s13 } },
								{ binding: 2, resource: { buffer: xBuf } },
								{ binding: 3, resource: { buffer: actBuf } },
								{ binding: 4, resource: { buffer: mainNvGuU } },
								{ binding: 5, resource: { buffer: hLy.es13! } },
								{ binding: 6, resource: { buffer: routeBuf } },
								{ binding: 8, resource: { buffer: mixedMapBuf } },
							],
						}),
						wx: mixedHotWorkgroupsFor(I, hotNvV),
						wy: topK,
					},
					{
						pipe: cold64Gu,
						bg: device!.createBindGroup({
							layout: cold64Gu.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: cLy.w13 } },
								{ binding: 1, resource: { buffer: cLy.sb13 } },
								{ binding: 2, resource: { buffer: xBuf } },
								{ binding: 3, resource: { buffer: actBuf } },
								{ binding: 4, resource: { buffer: g64GuU } },
								{ binding: 5, resource: { buffer: routeBuf } },
								{ binding: 7, resource: { buffer: mixedMapBuf } },
							],
						}),
						wx: sub4WorkgroupsFor(I, cold64V),
						wy: topK,
					},
					{
						pipe: hotNvDn,
						bg: device!.createBindGroup({
							layout: hotNvDn.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: hLy.w2 } },
								{ binding: 1, resource: { buffer: hLy.s2 } },
								{ binding: 2, resource: { buffer: actBuf } },
								{ binding: 3, resource: { buffer: yBuf } },
								{ binding: 4, resource: { buffer: mainNvDnU } },
								{ binding: 5, resource: { buffer: hLy.es2! } },
								{ binding: 6, resource: { buffer: routeBuf } },
								{ binding: 7, resource: { buffer: gatesBuf } },
								{ binding: 8, resource: { buffer: mixedMapBuf } },
							],
						}),
						wx: mixedHotWorkgroupsFor(H, hotNvV),
						wy: 1,
					},
					{
						pipe: cold64Dn,
						bg: device!.createBindGroup({
							layout: cold64Dn.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: cLy.w2 } },
								{ binding: 1, resource: { buffer: cLy.sb2 } },
								{ binding: 2, resource: { buffer: actBuf } },
								{ binding: 3, resource: { buffer: yBuf } },
								{ binding: 4, resource: { buffer: g64DnU } },
								{ binding: 5, resource: { buffer: routeBuf } },
								{ binding: 6, resource: { buffer: gatesBuf } },
								{ binding: 7, resource: { buffer: mixedMapBuf } },
							],
						}),
						wx: sub4WorkgroupsFor(H, cold64V),
						wy: 1,
					},
				];
			}

			const is32 = arm === "pure_q2_g32";
			const ly = is32 ? q2g32Layers[li]! : q2g64Layers[li]!;
			const guPipe = is32 ? g32Gu : g64Gu;
			const dnPipe = is32 ? g32Dn : g64Dn;
			const guU = is32 ? g32GuU : g64GuU;
			const dnU = is32 ? g32DnU : g64DnU;
			const vSpec = is32 ? g32V : g64V;
			return [
				{
					pipe: guPipe,
					bg: device!.createBindGroup({
						layout: guPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: ly.w13 } },
							{ binding: 1, resource: { buffer: ly.sb13 } },
							{ binding: 2, resource: { buffer: xBuf } },
							{ binding: 3, resource: { buffer: actBuf } },
							{ binding: 4, resource: { buffer: guU } },
							{ binding: 5, resource: { buffer: routeBuf } },
						],
					}),
					wx: sub4WorkgroupsFor(I, vSpec),
					wy: topK,
				},
				{
					pipe: dnPipe,
					bg: device!.createBindGroup({
						layout: dnPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: ly.w2 } },
							{ binding: 1, resource: { buffer: ly.sb2 } },
							{ binding: 2, resource: { buffer: actBuf } },
							{ binding: 3, resource: { buffer: yBuf } },
							{ binding: 4, resource: { buffer: dnU } },
							{ binding: 5, resource: { buffer: routeBuf } },
							{ binding: 6, resource: { buffer: gatesBuf } },
						],
					}),
					wx: sub4WorkgroupsFor(H, vSpec),
					wy: 1,
				},
			];
		};

		const encodeCmds = (pass: GPUComputePassEncoder, cmds: DispatchCmd[]) => {
			for (let i = 0; i < cmds.length; i++) {
				const c = cmds[i]!;
				pass.setPipeline(c.pipe);
				pass.setBindGroup(0, c.bg);
				pass.dispatchWorkgroups(c.wx, c.wy);
			}
		};

		// Check 9: Independent fresh-cleared 2304x1152 probes on ALL 4 timed arms
		const arms: ArmId[] = ["main_nvfp4_mxfp8", "mixed_25hot_nvfp4_75cold_q2g64", "pure_q2_g32", "pure_q2_g64"];
		let probesOk = true;
		let probeSummary: string[] = [];
		for (const arm of arms) {
			const enc = device.createCommandEncoder();
			enc.clearBuffer(actBuf);
			device.queue.writeBuffer(yBuf, 0, toOwnedArrayBuffer(resInit));
			const pass = enc.beginComputePass();
			encodeCmds(pass, buildVisitCmds(arm, 0, zipfRoutes.bufs[0]!));
			pass.end();
			device.queue.submit([enc.finish()]);
			const y = await readBackF32(device, yBuf, H);
			const nonFin = y.filter((v) => !Number.isFinite(v)).length;
			const nonZero = y.filter((v) => v !== 0).length;
			if (nonFin > 0 || nonZero < H) probesOk = false;
			probeSummary.push(`${arm.split("_")[0]}=${nonZero}/${H}`);
		}
		checks.push({
			name: "cold-2304x1152-independent-output-probes",
			pass: probesOk,
			maxErr: probesOk ? 0 : 1,
			limit: 0,
			detail: `4/4 fresh-cleared real-shape probes finite+nonzero: ${probeSummary.join(", ")}`,
		});

		// -----------------------------------------------------------------------
		// Part 3: 5-Round Interleaved Sustained 16-Token x 48-Visit Cold-DRAM A/B
		// -----------------------------------------------------------------------
		await setProgress("3/3 Pre-caching bind groups & running 5-round interleaved cold-DRAM sustained 16-tok x 48-visit A/B...");
		const hasTs = device.features.has("timestamp-query");
		const tsQs = hasTs ? device.createQuerySet({ type: "timestamp", count: 2 }) : null;
		const tsRes = hasTs ? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
		const tsRead = hasTs ? device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;
		if (tsRes) owned.push(tsRes);
		if (tsRead) owned.push(tsRead);

		const buildBurstCmds = (arm: ArmId, routeBufs: GPUBuffer[]): DispatchCmd[] => {
			const all: DispatchCmd[] = [];
			for (let tok = 0; tok < TOKENS_PER_BURST; tok++) {
				for (let v = 0; v < VISITS; v++) {
					const cs = buildVisitCmds(arm, v, routeBufs[tok * VISITS + v]!);
					for (let k = 0; k < cs.length; k++) all.push(cs[k]!);
				}
			}
			return all;
		};

		const timeCmds = async (cmds: DispatchCmd[]) => {
			const t0 = performance.now();
			const enc = device!.createCommandEncoder();
			const passDesc: GPUComputePassDescriptor = {};
			if (tsQs) passDesc.timestampWrites = { querySet: tsQs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
			const pass = enc.beginComputePass(passDesc);
			encodeCmds(pass, cmds);
			pass.end();
			if (tsQs && tsRes && tsRead) {
				enc.resolveQuerySet(tsQs, 0, 2, tsRes, 0);
				enc.copyBufferToBuffer(tsRes, 0, tsRead, 0, 16);
			}
			device!.queue.submit([enc.finish()]);
			await device!.queue.onSubmittedWorkDone();
			const wallMsTok = (performance.now() - t0) / TOKENS_PER_BURST;
			let gpuMsTok = wallMsTok;
			if (tsRead) {
				await tsRead.mapAsync(GPUMapMode.READ);
				const ns = new BigInt64Array(tsRead.getMappedRange());
				gpuMsTok = Number(ns[1]! - ns[0]!) / 1e6 / TOKENS_PER_BURST;
				tsRead.unmap();
			}
			return { gpuMsTok, wallMsTok };
		};

		// Exact byte metrics per published Inkling 2 Mini 24-layer / 48-visit model
		const nvExpB = 2 * I * (H / 2 + H / 16) + H * (I / 2 + I / 16);
		const mxExpB = 2 * I * (H + H / 32) + H * (I + I / 32);
		const g32ExpB = sub4ByteLength("q2_g32", 1, 2 * I, H) + sub4ByteLength("q2_g32", 1, H, I);
		const g64ExpB = sub4ByteLength("q2_g64", 1, 2 * I, H) + sub4ByteLength("q2_g64", 1, H, I);
		const nonMoeGB = 3.17; // dense + embed + lm_head (2.97–3.17 GB)

		const metaForArm = (arm: ArmId, hotFrac: number) => {
			if (arm === "main_nvfp4_mxfp8") {
				return {
					bpw: "4.5 / 8.25",
					modelGB: (20 * E * nvExpB + 4 * E * mxExpB) / 1e9 + nonMoeGB,
					tokGB: (44 * topK * nvExpB + 4 * topK * mxExpB) / 1e9,
				};
			}
			if (arm === "mixed_25hot_nvfp4_75cold_q2g64") {
				return {
					bpw: "4.5h / 2.5c",
					modelGB: (24 * (hotCount * nvExpB + (E - hotCount) * g64ExpB)) / 1e9 + nonMoeGB,
					tokGB: (48 * topK * (hotFrac * nvExpB + (1 - hotFrac) * g64ExpB)) / 1e9,
				};
			}
			if (arm === "pure_q2_g32") {
				return {
					bpw: "3.00",
					modelGB: (24 * E * g32ExpB) / 1e9 + nonMoeGB,
					tokGB: (48 * topK * g32ExpB) / 1e9,
				};
			}
			return {
				bpw: "2.50",
				modelGB: (24 * E * g64ExpB) / 1e9 + nonMoeGB,
				tokGB: (48 * topK * g64ExpB) / 1e9,
			};
		};

		const ROUNDS = 5;
		const runRegime = async (label: string, routes: { bufs: GPUBuffer[]; hotFrac: number }) => {
			const cmdsByArm = new Map<ArmId, DispatchCmd[]>();
			for (const a of arms) cmdsByArm.set(a, buildBurstCmds(a, routes.bufs));
			// Warmup all arms on this routing table so GPU clocks & caches stabilize
			for (const a of arms) await timeCmds(cmdsByArm.get(a)!);
			const gMap = new Map<ArmId, number[]>();
			const wMap = new Map<ArmId, number[]>();
			for (const a of arms) {
				gMap.set(a, []);
				wMap.set(a, []);
			}
			for (let r = 0; r < ROUNDS; r++) {
				const order = r % 2 === 0 ? [...arms] : [...arms].reverse();
				for (const a of order) {
					const m = await timeCmds(cmdsByArm.get(a)!);
					gMap.get(a)!.push(m.gpuMsTok);
					wMap.get(a)!.push(m.wallMsTok);
				}
			}
			const baseG = gMap.get("main_nvfp4_mxfp8")!;
			const baseMed = median(baseG);
			for (const a of arms) {
				const gs = gMap.get(a)!;
				const ws = wMap.get(a)!;
				const gMed = median(gs);
				const wMed = median(ws);
				const speedup = median(gs.map((g, i) => baseG[i]! / g));
				const infoArm = metaForArm(a, routes.hotFrac);
				benchRows.push({
					routing: label,
					arm: a,
					bpwLabel: infoArm.bpw,
					modelFootprintGB: Number(infoArm.modelGB.toFixed(1)),
					trafficGBTok: Number(infoArm.tokGB.toFixed(3)),
					gpuMsTok: Number(gMed.toFixed(2)),
					wallMsTok: Number(wMed.toFixed(2)),
					effBandwidthGBs: Number((infoArm.tokGB / (gMed / 1000)).toFixed(1)),
					speedupVsMain: Number(speedup.toFixed(2)),
					savedMsTok: Number((baseMed - gMed).toFixed(2)),
				});
			}
		};

		await runRegime(`Uniform (hot=${Math.round(unifRoutes.hotFrac * 100)}%)`, unifRoutes);
		await runRegime(`Zipf s=0.75 (hot=${Math.round(zipfRoutes.hotFrac * 100)}%)`, zipfRoutes);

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
		ok: checks.length === 11 && checksPassed === 11 && gpuErrors.length === 0 && devicesCreated === 1 && devicesDestroyed === 1,
		adapter: adapterStr,
		totalResidentGB: Number(totalResidentGB.toFixed(2)),
		checksPassed,
		checksTotal: checks.length,
		gpuLifecycle: { devicesCreated, devicesDestroyed },
		gpuErrors,
		checks,
		benchRows,
	};

	renderResult(root, result);
	await postJson("./api/result", result);
}

void runSuite();
