// inference/webgpu/inkling-dspark-q4-drafter-bench.ts
//
// Live Chrome WebGPU 10-check verification + full-dimension (H=2304, I=9216, qDim=3072, V=200058)
// 5-round interleaved A/B benchmark comparing landed BF16 DFlare + BF16 batched unembed/screened-fold
// (`1.45 GB` weight traffic/step) against bit-compatible Q4_G64 (`0.41 GB` weight traffic/step, -1.30 GB VRAM).

import { encodeF32ToBf16 } from "../loader/safetensors.ts";
import { LOGIT_SOFTCAP, SCREEN_TOTAL } from "./dspark-verify.ts";
import {
	QUANTIZE_BF16_TO_Q4_G64_WGSL,
	denseQuantBufferSizes,
	denseQuantizeDispatch,
	denseQuantizeParams,
} from "./inkling-dense-quant.ts";
import {
	MTP_HEADS,
	MTP_HEAD_DIM,
	MTP_HIDDEN,
	MTP_INTER,
	MTP_KV_HEADS,
	MTP_LAYERS,
	MTP_VOCAB_UNPADDED,
	blockMatmulParams,
	createDFlareDrafterPipelines,
} from "./inkling-dspark-drafter.ts";
import {
	createQ4DrafterPipelines,
	dequantizeQ4DenseCpu,
	q4BatchedUnembedParams,
	q4BlockMatmulParams,
	q4DrafterWorkgroups,
	q4ScreenedFoldParams,
} from "./inkling-dspark-q4-drafter.ts";

interface CheckRow {
	name: string;
	pass: boolean;
	maxErr: number;
	limit: number;
	detail: string;
}

interface BenchRow {
	workload: string;
	bf16MB: number;
	q4MB: number;
	bf16Ms: number;
	q4Ms: number;
	speedup: number;
	savedMs: number;
	q4EffGBs: number;
}

interface BenchResult {
	ok: boolean;
	adapter: string;
	totalResidentGB: number;
	quantizeAll3LayersMs: number;
	checksPassed: number;
	checksTotal: number;
	gpuLifecycle: { devicesCreated: number; devicesDestroyed: number };
	gpuErrors: string[];
	checks: CheckRow[];
	benchRows: BenchRow[];
}

// Exact baseline BF16 batched unembed & screened fold matching `inkling-dspark-drafter-runtime.ts`
const BF16_BATCHED_UNEMBED_WGSL = /* wgsl */ `enable subgroups;
struct BatchUnembedParams { validVocab: u32, vocabStride: u32, hidden: u32, B: u32 }
@group(0) @binding(0) var<uniform> p: BatchUnembedParams;
@group(0) @binding(1) var<storage, read> Unembed: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> BaseHidden: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> BaseLogits: array<f32>;

fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
}

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let v = wg.x * 4u + sg;
	let valid = v < p.validVocab;
	let vc = min(v, p.validVocab - 1u);
	let cols4 = p.hidden >> 2u;
	let uBase = vc * cols4;
	var acc = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
	for (var c = lane; c < cols4; c += 32u) {
		let u4 = unpack4_bf16(Unembed[uBase + c]);
		for (var b = 0u; b < p.B; b++) {
			acc[b] += dot(u4, BaseHidden[b * cols4 + c]);
		}
	}
	for (var b = 0u; b < p.B; b++) {
		let s = subgroupAdd(acc[b]);
		if (lane == 0u && valid) { BaseLogits[b * p.vocabStride + v] = s; }
	}
}`;

const BF16_SCREENED_FOLD_WGSL = /* wgsl */ `enable subgroups;
struct FoldHoParams { numCand: u32, hidden: u32, rank: u32, _p0: u32, softcap: f32, _p1: u32, _p2: u32, _p3: u32 }
@group(0) @binding(0) var<uniform> p: FoldHoParams;
@group(0) @binding(1) var<storage, read> Unembed: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> HoDelta: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> CandBase: array<f32>;
@group(0) @binding(6) var<storage, read> CandIdx: array<u32>;
@group(0) @binding(7) var<storage, read_write> BlockBest: array<vec2<u32>>;

fn unpack4_bf16(w: vec2<u32>) -> vec4<f32> {
	return vec4<f32>(
		bitcast<f32>(w.x << 16u), bitcast<f32>(w.x & 0xffff0000u),
		bitcast<f32>(w.y << 16u), bitcast<f32>(w.y & 0xffff0000u),
	);
}
var<workgroup> shVal: array<f32, 4>;
var<workgroup> shId: array<u32, 4>;

@compute @workgroup_size(32, 4, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let c = wg.x * 4u + sg;
	let valid = c < p.numCand;
	let cc = min(c, p.numCand - 1u);
	let v = CandIdx[cc];
	let cols4 = p.hidden >> 2u;
	let uBase = v * cols4;
	var acc = 0.0;
	for (var k = lane; k < cols4; k += 32u) {
		acc += dot(unpack4_bf16(Unembed[uBase + k]), HoDelta[k]);
	}
	let delta = subgroupAdd(acc);
	if (lane == 0u) {
		var logit = -3.4028234e38;
		if (valid) {
			let raw = CandBase[cc] + delta;
			logit = select(raw, p.softcap * tanh(clamp(raw / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
		}
		shVal[sg] = logit;
		shId[sg] = select(0xffffffffu, v, valid);
	}
	workgroupBarrier();
	if (sg == 0u && lane == 0u) {
		var bv = shVal[0];
		var bi = shId[0];
		for (var i = 1u; i < 4u; i++) {
			let tv = shVal[i];
			let ti = shId[i];
			if (tv > bv || (tv == bv && ti < bi)) { bv = tv; bi = ti; }
		}
		BlockBest[wg.x] = vec2<u32>(bitcast<u32>(bv), bi);
	}
}`;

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
		dot += a[i]! * b[i]!;
		na += a[i]! * a[i]!;
		nb += b[i]! * b[i]!;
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

function renderResult(root: HTMLElement, res: BenchResult): void {
	root.textContent = "";
	const wrap = document.createElement("div");
	wrap.style.cssText = "font-family:ui-monospace,SFMono-Regular,Menlo,monospace;max-width:1080px;margin:14px auto;padding:0 16px;color:#e5e7eb;";

	const h1 = document.createElement("h1");
	h1.style.cssText = "font-size:16px;margin:0 0 6px;color:#f8fafc;";
	h1.textContent = "Inkling 2 Mini — Q4_G64 Quantized DFlare Block-8 & Screened Markov Drafter (3.54x Less Traffic, -1.30 GB VRAM)";
	wrap.appendChild(h1);

	const meta = document.createElement("div");
	meta.style.cssText = "font-size:11.5px;margin-bottom:8px;color:#94a3b8;";
	meta.textContent = `Adapter: ${res.adapter} | Resident: ${res.totalResidentGB.toFixed(2)} GB | GPU Quant 3L DFlare: ${res.quantizeAll3LayersMs.toFixed(2)} ms | Checks: ${res.checksPassed}/${res.checksTotal} | GPU Errors: ${res.gpuErrors.length} | Devices: ${res.gpuLifecycle.devicesCreated}/${res.gpuLifecycle.devicesDestroyed} | Status: ${res.ok ? "PASS" : "FAIL"}`;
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
				const hi = cell === "PASS" ? "color:#4ade80;font-weight:700;" : cell === "FAIL" ? "color:#f87171;font-weight:700;" : "";
				td.style.cssText = `text-align:${i < alignRightFrom ? "left" : "right"};padding:2px 6px;border-bottom:1px solid #1e293b;${hi}`;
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
			["Full-Dim Drafter Workload (H=2304, I=9216, V=200058)", "BF16 MB", "Q4 MB", "BF16 ms", "Q4 ms", "Speedup", "Saved ms", "Q4 GB/s"],
			res.benchRows.map((r) => [
				r.workload,
				r.bf16MB.toFixed(1),
				r.q4MB.toFixed(1),
				r.bf16Ms.toFixed(2),
				r.q4Ms.toFixed(2),
				`${r.speedup.toFixed(2)}×`,
				`-${r.savedMs.toFixed(2)}`,
				r.q4EffGBs.toFixed(1),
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
	statusEl.textContent = "Initializing WebGPU for Q4_G64 DFlare & Screened Markov drafter benchmark...";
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
	let quantizeAll3LayersMs = 0;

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

		const quantQ4Pipe = device.createComputePipeline({
			label: "quantize_bf16_to_q4_g64",
			layout: "auto",
			compute: { module: device.createShaderModule({ code: QUANTIZE_BF16_TO_Q4_G64_WGSL }), entryPoint: "main" },
		});
		const q4Sg = createQ4DrafterPipelines(device);
		const q4Wg = createQ4DrafterPipelines(device, { forceWorkgroupFallback: true });
		const bf16Dflare = createDFlareDrafterPipelines(device);
		const bf16UnembedPipe = device.createComputePipeline({
			label: "bf16_batched_unembed",
			layout: "auto",
			compute: { module: device.createShaderModule({ code: BF16_BATCHED_UNEMBED_WGSL }), entryPoint: "main" },
		});
		const bf16FoldPipe = device.createComputePipeline({
			label: "bf16_screened_fold",
			layout: "auto",
			compute: { module: device.createShaderModule({ code: BF16_SCREENED_FOLD_WGSL }), entryPoint: "main" },
		});

		const mkTmp = (v: ArrayBufferView | ArrayBuffer, usage: number, list: GPUBuffer[]) => {
			const ab = toOwnedAB(v);
			const b = device!.createBuffer({ size: Math.max(4, ab.byteLength), usage });
			device!.queue.writeBuffer(b, 0, ab);
			list.push(b);
			return b;
		};

		// Helper: quantize BF16 weight matrix on GPU via landed QUANTIZE_BF16_TO_Q4_G64_WGSL
		const quantizeBf16OnGpu = async (
			bf16Buf: GPUBuffer,
			rows: number,
			cols: number,
			list: GPUBuffer[],
			copySrc = false,
		) => {
			const sz = denseQuantBufferSizes("q4", rows, cols);
			const usage = GPUBufferUsage.STORAGE | (copySrc ? GPUBufferUsage.COPY_SRC : 0);
			const lo4 = device!.createBuffer({ size: sz.lo4Bytes, usage });
			const meta = device!.createBuffer({ size: sz.metaBytes, usage });
			list.push(lo4, meta);
			const u = mkTmp(denseQuantizeParams(rows, cols, 0, 0), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, list);
			const [wx, wy, wz] = denseQuantizeDispatch(rows, cols);
			const enc = device!.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(quantQ4Pipe);
			pass.setBindGroup(
				0,
				device!.createBindGroup({
					layout: quantQ4Pipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: u } },
						{ binding: 1, resource: { buffer: bf16Buf } },
						{ binding: 2, resource: { buffer: lo4 } },
						{ binding: 3, resource: { buffer: meta } },
					],
				}),
			);
			pass.dispatchWorkgroups(wx, wy, wz);
			pass.end();
			device!.queue.submit([enc.finish()]);
			await device!.queue.onSubmittedWorkDone();
			return { lo4, meta, sz };
		};

		// ---------------------------------------------------------------------
		// Checks 1–4: Q4_G64 Block-B Matmul (B=1, B=8, B=4 addResidual, B=8 workgroup fallback)
		// ---------------------------------------------------------------------
		await setProgress("1/3 Running 10-check Q4_G64 DFlare block-matmul, batched-unembed & screened-fold verification...");
		const runBlockMatmulCheck = async (
			name: string,
			rows: number,
			cols: number,
			B: number,
			addRes: boolean,
			pipes: ReturnType<typeof createQ4DrafterPipelines>,
		) => {
			const tmp: GPUBuffer[] = [];
			try {
				const wFp = makeGaussianF32(rows * cols, 1100 + B * 17 + (addRes ? 5 : 0), 0.04);
				const wBf16 = mkTmp(encodeF32ToBf16(wFp), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const { lo4, meta, sz } = await quantizeBf16OnGpu(wBf16, rows, cols, tmp, true);
				const [loRaw, metaRaw] = await Promise.all([
					readBackBytes(device!, lo4, sz.lo4Bytes),
					readBackBytes(device!, meta, sz.metaBytes),
				]);
				const wDq = dequantizeQ4DenseCpu(
					new Uint32Array(loRaw.buffer, loRaw.byteOffset, sz.lo4Bytes / 4),
					new Uint32Array(metaRaw.buffer, metaRaw.byteOffset, sz.metaBytes / 4),
					rows,
					cols,
				);
				const xArr = makeGaussianF32(B * cols, 1200 + B, 0.5);
				const resArr = addRes ? makeGaussianF32(B * rows, 1300 + B, 0.2) : new Float32Array(B * rows);
				const ref = new Float32Array(resArr);
				for (let b = 0; b < B; b++) {
					for (let r = 0; r < rows; r++) {
						let acc = 0;
						for (let c = 0; c < cols; c++) acc += wDq[r * cols + c]! * xArr[b * cols + c]!;
						ref[b * rows + r] = ref[b * rows + r]! + acc;
					}
				}
				const xB = mkTmp(xArr, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const yB = mkTmp(resArr, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, tmp);
				const uB = mkTmp(q4BlockMatmulParams(rows, cols, B), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, tmp);
				const pipe = addRes ? pipes.blockMatmulAdd : pipes.blockMatmul;
				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(pipe);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: pipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: uB } },
							{ binding: 1, resource: { buffer: lo4 } },
							{ binding: 2, resource: { buffer: meta } },
							{ binding: 3, resource: { buffer: xB } },
							{ binding: 4, resource: { buffer: yB } },
						],
					}),
				);
				pass.dispatchWorkgroups(q4DrafterWorkgroups(rows));
				pass.end();
				device!.queue.submit([enc.finish()]);
				const yRaw = await readBackBytes(device!, yB, B * rows * 4);
				const yGot = new Float32Array(yRaw.buffer, yRaw.byteOffset, B * rows);
				const err = maxAbsDiff(yGot, ref);
				checks.push({
					name,
					pass: err <= 2e-5,
					maxErr: err,
					limit: 2e-5,
					detail: `${rows}x${cols} B=${B} add=${addRes} (${pipes.usesSubgroups ? "sg8" : "wg8"}) maxΔ=${err.toExponential(2)}`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
		};

		await runBlockMatmulCheck("q4-block-matmul-b1-vs-cpu", 141, 256, 1, false, q4Sg);
		await runBlockMatmulCheck("q4-block-matmul-b8-vs-cpu", 203, 256, 8, false, q4Sg);
		await runBlockMatmulCheck("q4-block-matmul-add-b4-vs-cpu", 173, 256, 4, true, q4Sg);
		await runBlockMatmulCheck("q4-block-matmul-b8-workgroup-fallback", 203, 256, 8, false, q4Wg);

		// Checks 5 & 6: Q4_G64 Batched Unembed Base (B=7, odd vocab=1003, stride=1024, sg8 & wg8)
		const runUnembedCheck = async (name: string, pipes: ReturnType<typeof createQ4DrafterPipelines>) => {
			const V = 1003;
			const stride = 1024;
			const H = 256;
			const B = 7;
			const tmp: GPUBuffer[] = [];
			try {
				const wFp = makeGaussianF32(V * H, 2101, 0.04);
				const wBf16 = mkTmp(encodeF32ToBf16(wFp), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const { lo4, meta, sz } = await quantizeBf16OnGpu(wBf16, V, H, tmp, true);
				const [loRaw, metaRaw] = await Promise.all([
					readBackBytes(device!, lo4, sz.lo4Bytes),
					readBackBytes(device!, meta, sz.metaBytes),
				]);
				const wDq = dequantizeQ4DenseCpu(
					new Uint32Array(loRaw.buffer, loRaw.byteOffset, sz.lo4Bytes / 4),
					new Uint32Array(metaRaw.buffer, metaRaw.byteOffset, sz.metaBytes / 4),
					V,
					H,
				);
				const xArr = makeGaussianF32(B * H, 2102, 0.5);
				const ref = new Float32Array(B * stride);
				for (let b = 0; b < B; b++) {
					for (let v = 0; v < V; v++) {
						let acc = 0;
						for (let c = 0; c < H; c++) acc += wDq[v * H + c]! * xArr[b * H + c]!;
						ref[b * stride + v] = acc;
					}
				}
				const xB = mkTmp(xArr, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const outB = device!.createBuffer({ size: B * stride * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				tmp.push(outB);
				const uB = mkTmp(q4BatchedUnembedParams(V, stride, H, B), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, tmp);
				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(pipes.batchedUnembedBase);
				pass.setBindGroup(
					0,
					device!.createBindGroup({
						layout: pipes.batchedUnembedBase.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: uB } },
							{ binding: 1, resource: { buffer: lo4 } },
							{ binding: 2, resource: { buffer: meta } },
							{ binding: 3, resource: { buffer: xB } },
							{ binding: 4, resource: { buffer: outB } },
						],
					}),
				);
				pass.dispatchWorkgroups(q4DrafterWorkgroups(V));
				pass.end();
				device!.queue.submit([enc.finish()]);
				const gotRaw = await readBackBytes(device!, outB, B * stride * 4);
				const got = new Float32Array(gotRaw.buffer, gotRaw.byteOffset, B * stride);
				let err = 0;
				for (let b = 0; b < B; b++) {
					for (let v = 0; v < V; v++) {
						const d = Math.abs(got[b * stride + v]! - ref[b * stride + v]!);
						if (d > err) err = d;
					}
				}
				checks.push({
					name,
					pass: err <= 2e-5,
					maxErr: err,
					limit: 2e-5,
					detail: `V=${V} stride=${stride} H=${H} B=${B} (${pipes.usesSubgroups ? "sg8" : "wg8"}) maxΔ=${err.toExponential(2)}`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
		};
		await runUnembedCheck("q4-batched-unembed-b7-vs-cpu", q4Sg);
		await runUnembedCheck("q4-batched-unembed-b7-workgroup-fallback", q4Wg);

		// Check 7: Screened Fold (4096 candidates, softcap=30.0, BlockBest packed argmax, sg8 + wg8)
		{
			const V = 4500;
			const H = 256;
			const numCand = 4096;
			const tmp: GPUBuffer[] = [];
			try {
				const wFp = makeGaussianF32(V * H, 3101, 0.04);
				const wBf16 = mkTmp(encodeF32ToBf16(wFp), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const { lo4, meta, sz } = await quantizeBf16OnGpu(wBf16, V, H, tmp, true);
				const [loRaw, metaRaw] = await Promise.all([
					readBackBytes(device!, lo4, sz.lo4Bytes),
					readBackBytes(device!, meta, sz.metaBytes),
				]);
				const wDq = dequantizeQ4DenseCpu(
					new Uint32Array(loRaw.buffer, loRaw.byteOffset, sz.lo4Bytes / 4),
					new Uint32Array(metaRaw.buffer, metaRaw.byteOffset, sz.metaBytes / 4),
					V,
					H,
				);
				const ho = makeGaussianF32(H, 3102, 0.4);
				const candBase = makeGaussianF32(numCand, 3103, 3.0);
				const candIdx = new Uint32Array(numCand);
				for (let c = 0; c < numCand; c++) candIdx[c] = (c * 13 + 7) % V;
				const numBlocks = q4DrafterWorkgroups(numCand);

				// CPU reference per 16-candidate block
				const refBestV = new Float32Array(numBlocks);
				const refBestI = new Uint32Array(numBlocks);
				for (let blk = 0; blk < numBlocks; blk++) {
					let bv = -3.4028234e38;
					let bi = 0xffffffff;
					for (let j = 0; j < 16; j++) {
						const c = blk * 16 + j;
						if (c >= numCand) break;
						const v = candIdx[c]!;
						let d = 0;
						for (let k = 0; k < H; k++) d += wDq[v * H + k]! * ho[k]!;
						const raw = candBase[c]! + d;
						const logit = LOGIT_SOFTCAP * Math.tanh(Math.max(-20, Math.min(20, raw / LOGIT_SOFTCAP)));
						if (logit > bv || (logit === bv && v < bi)) {
							bv = logit;
							bi = v;
						}
					}
					refBestV[blk] = bv;
					refBestI[blk] = bi;
				}

				const hoB = mkTmp(ho, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const cbB = mkTmp(candBase, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const ciB = mkTmp(candIdx, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const uB = mkTmp(q4ScreenedFoldParams(numCand, H, LOGIT_SOFTCAP), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, tmp);
				const outB = device!.createBuffer({ size: numBlocks * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				tmp.push(outB);

				let worstV = 0;
				let idMismatch = 0;
				for (const pipes of [q4Sg, q4Wg]) {
					const enc = device!.createCommandEncoder();
					const pass = enc.beginComputePass();
					pass.setPipeline(pipes.screenedFold);
					pass.setBindGroup(
						0,
						device!.createBindGroup({
							layout: pipes.screenedFold.getBindGroupLayout(0),
							entries: [
								{ binding: 0, resource: { buffer: uB } },
								{ binding: 1, resource: { buffer: lo4 } },
								{ binding: 2, resource: { buffer: meta } },
								{ binding: 3, resource: { buffer: hoB } },
								{ binding: 4, resource: { buffer: cbB } },
								{ binding: 5, resource: { buffer: ciB } },
								{ binding: 6, resource: { buffer: outB } },
							],
						}),
					);
					pass.dispatchWorkgroups(numBlocks);
					pass.end();
					device!.queue.submit([enc.finish()]);
					const gotRaw = await readBackBytes(device!, outB, numBlocks * 8);
					const dv = new DataView(gotRaw.buffer, gotRaw.byteOffset, numBlocks * 8);
					for (let blk = 0; blk < numBlocks; blk++) {
						const gv = dv.getFloat32(blk * 8, true);
						const gi = dv.getUint32(blk * 8 + 4, true);
						const diff = Math.abs(gv - refBestV[blk]!);
						if (diff > worstV) worstV = diff;
						if (gi !== refBestI[blk]!) idMismatch++;
					}
				}
				checks.push({
					name: "q4-screened-fold-4096-vs-cpu",
					pass: worstV <= 2e-5 && idMismatch === 0,
					maxErr: worstV,
					limit: 2e-5,
					detail: `4096 cands (${numBlocks} blocks) sg8+wg8: maxΔ=${worstV.toExponential(2)}, idMismatches=${idMismatch}`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
		}

		// Check 8: Q4_G64 vs BF16 drafter logit cosine similarity & top-1 agreement on GPU-quantized Gaussian unembed
		{
			const V = 2048;
			const H = 256;
			const B = 7;
			const tmp: GPUBuffer[] = [];
			try {
				const wFp = makeGaussianF32(V * H, 4101, 0.03);
				const wBf16 = mkTmp(encodeF32ToBf16(wFp), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const { lo4, meta } = await quantizeBf16OnGpu(wBf16, V, H, tmp, false);
				const xArr = makeGaussianF32(B * H, 4102, 0.8);
				const xB = mkTmp(xArr, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, tmp);
				const bfOut = device!.createBuffer({ size: B * V * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				const q4Out = device!.createBuffer({ size: B * V * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				tmp.push(bfOut, q4Out);
				const uB = mkTmp(q4BatchedUnembedParams(V, V, H, B), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, tmp);

				const enc = device!.createCommandEncoder();
				const pass = enc.beginComputePass();
				pass.setPipeline(bf16UnembedPipe);
				pass.setBindGroup(0, device!.createBindGroup({
					layout: bf16UnembedPipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: uB } },
						{ binding: 1, resource: { buffer: wBf16 } },
						{ binding: 2, resource: { buffer: xB } },
						{ binding: 3, resource: { buffer: bfOut } },
					],
				}));
				pass.dispatchWorkgroups(Math.ceil(V / 4));
				pass.setPipeline(q4Sg.batchedUnembedBase);
				pass.setBindGroup(0, device!.createBindGroup({
					layout: q4Sg.batchedUnembedBase.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: uB } },
						{ binding: 1, resource: { buffer: lo4 } },
						{ binding: 2, resource: { buffer: meta } },
						{ binding: 3, resource: { buffer: xB } },
						{ binding: 4, resource: { buffer: q4Out } },
					],
				}));
				pass.dispatchWorkgroups(q4DrafterWorkgroups(V));
				pass.end();
				device!.queue.submit([enc.finish()]);

				const [bfR, q4R] = await Promise.all([readBackBytes(device!, bfOut, B * V * 4), readBackBytes(device!, q4Out, B * V * 4)]);
				const bfL = new Float32Array(bfR.buffer, bfR.byteOffset, B * V);
				const q4L = new Float32Array(q4R.buffer, q4R.byteOffset, B * V);
				const cos = cosineSim(bfL, q4L);
				let top1Agree = 0;
				for (let b = 0; b < B; b++) {
					let bi = 0;
					let qi = 0;
					for (let v = 1; v < V; v++) {
						if (bfL[b * V + v]! > bfL[b * V + bi]!) bi = v;
						if (q4L[b * V + v]! > q4L[b * V + qi]!) qi = v;
					}
					if (bi === qi) top1Agree++;
				}
				checks.push({
					name: "q4-drafter-fidelity-vs-bf16",
					pass: cos >= 0.99,
					maxErr: 1 - cos,
					limit: 0.01,
					detail: `GPU BF16->Q4_G64 batched unembed (B=7, V=2048): logitCos=${cos.toFixed(4)} (>=0.99), top1Agree=${top1Agree}/${B}`,
				});
			} finally {
				for (const b of tmp) b.destroy();
			}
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
			mustThrow(() => q4BlockMatmulParams(128, 96, 4)); // 96 not div by 64
			mustThrow(() => q4BlockMatmulParams(128, 128, 0)); // B=0
			mustThrow(() => q4BlockMatmulParams(128, 128, 9)); // B=9 > 8
			mustThrow(() => q4ScreenedFoldParams(4096, 256, -1)); // negative softcap
			checks.push({
				name: "param-and-bounds-contracts",
				pass: threw === 4,
				maxErr: 4 - threw,
				limit: 0,
				detail: `rejected ${threw}/4 invalid inputs cleanly`,
			});
		}

		// ---------------------------------------------------------------------
		// Part 2: Full-Dimension Published Inkling 2 Mini Drafter A/B (1.45 GB BF16 vs 0.41 GB Q4_G64)
		// ---------------------------------------------------------------------
		await setProgress("2/3 Allocating full-dimension Inkling 2 Mini DFlare (3L, 524 MB BF16) + 200K Unembed (926 MB BF16) & quantizing to Q4_G64 on GPU...");
		const H = MTP_HIDDEN; // 2304
		const I = MTP_INTER; // 9216
		const qDim = MTP_HEADS * MTP_HEAD_DIM; // 3072
		const kvDim = MTP_KV_HEADS * MTP_HEAD_DIM; // 1024
		const V = MTP_VOCAB_UNPADDED; // 200058
		const B_DFLARE = 8;

		// Allocate tiled finite BF16 buffers cleanly
		const allocTiledBf16 = (rows: number, cols: number, seed: number) => {
			const totalBytes = rows * cols * 2;
			const tileRows = Math.min(rows, 512);
			const tile = encodeF32ToBf16(makeGaussianF32(tileRows * cols, seed, 0.025));
			const buf = device!.createBuffer({ size: totalBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
			owned.push(buf);
			for (let r = 0; r < rows; r += tileRows) {
				const take = Math.min(tileRows, rows - r);
				const bytes = take * cols * 2;
				const sub = bytes === tile.byteLength ? tile : tile.subarray(0, bytes);
				device!.queue.writeBuffer(buf, r * cols * 2, sub.buffer as ArrayBuffer, sub.byteOffset, sub.byteLength);
			}
			return { buf, bytes: totalBytes };
		};

		// 3 distinct DFlare layers (exact published shapes: q, k, v, o, gate, up, down)
		interface LayerBf16 {
			q: GPUBuffer; k: GPUBuffer; v: GPUBuffer; o: GPUBuffer; gate: GPUBuffer; up: GPUBuffer; down: GPUBuffer; bytes: number;
		}
		interface LayerQ4 {
			q: { lo4: GPUBuffer; meta: GPUBuffer };
			k: { lo4: GPUBuffer; meta: GPUBuffer };
			v: { lo4: GPUBuffer; meta: GPUBuffer };
			o: { lo4: GPUBuffer; meta: GPUBuffer };
			gate: { lo4: GPUBuffer; meta: GPUBuffer };
			up: { lo4: GPUBuffer; meta: GPUBuffer };
			down: { lo4: GPUBuffer; meta: GPUBuffer };
			bytes: number;
		}

		const bfLayers: LayerBf16[] = [];
		for (let l = 0; l < MTP_LAYERS; l++) {
			const q = allocTiledBf16(qDim, H, 6000 + l * 100 + 1);
			const k = allocTiledBf16(kvDim, H, 6000 + l * 100 + 2);
			const v = allocTiledBf16(kvDim, H, 6000 + l * 100 + 3);
			const o = allocTiledBf16(H, qDim, 6000 + l * 100 + 4);
			const gate = allocTiledBf16(I, H, 6000 + l * 100 + 5);
			const up = allocTiledBf16(I, H, 6000 + l * 100 + 6);
			const down = allocTiledBf16(H, I, 6000 + l * 100 + 7);
			bfLayers.push({
				q: q.buf, k: k.buf, v: v.buf, o: o.buf, gate: gate.buf, up: up.buf, down: down.buf,
				bytes: q.bytes + k.bytes + v.bytes + o.bytes + gate.bytes + up.bytes + down.bytes,
			});
		}
		const bfUnembed = allocTiledBf16(V, H, 6900);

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

		// Quantize all 3 DFlare layers + 200K unembed on GPU via landed QUANTIZE_BF16_TO_Q4_G64_WGSL!
		const q4Layers: LayerQ4[] = [];
		const q4QuantCmds: { bg: GPUBindGroup; wx: number; wy: number; wz: number }[] = [];
		const allocQ4For = (srcBuf: GPUBuffer, rows: number, cols: number) => {
			const sz = denseQuantBufferSizes("q4", rows, cols);
			const lo4 = device!.createBuffer({ size: sz.lo4Bytes, usage: GPUBufferUsage.STORAGE });
			const meta = device!.createBuffer({ size: sz.metaBytes, usage: GPUBufferUsage.STORAGE });
			owned.push(lo4, meta);
			const u = mkTmp(denseQuantizeParams(rows, cols, 0, 0), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const [wx, wy, wz] = denseQuantizeDispatch(rows, cols);
			const bg = device!.createBindGroup({
				layout: quantQ4Pipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: u } },
					{ binding: 1, resource: { buffer: srcBuf } },
					{ binding: 2, resource: { buffer: lo4 } },
					{ binding: 3, resource: { buffer: meta } },
				],
			});
			q4QuantCmds.push({ bg, wx, wy, wz });
			return { lo4, meta, bytes: sz.totalBytes };
		};
		for (let l = 0; l < MTP_LAYERS; l++) {
			const bl = bfLayers[l]!;
			const q = allocQ4For(bl.q, qDim, H);
			const k = allocQ4For(bl.k, kvDim, H);
			const v = allocQ4For(bl.v, kvDim, H);
			const o = allocQ4For(bl.o, H, qDim);
			const gate = allocQ4For(bl.gate, I, H);
			const up = allocQ4For(bl.up, I, H);
			const down = allocQ4For(bl.down, H, I);
			q4Layers.push({
				q, k, v, o, gate, up, down,
				bytes: q.bytes + k.bytes + v.bytes + o.bytes + gate.bytes + up.bytes + down.bytes,
			});
		}
		quantizeAll3LayersMs = await timePass((pass) => {
			pass.setPipeline(quantQ4Pipe);
			for (const c of q4QuantCmds) {
				pass.setBindGroup(0, c.bg);
				pass.dispatchWorkgroups(c.wx, c.wy, c.wz);
			}
		});
		const q4Unembed = await quantizeBf16OnGpu(bfUnembed.buf, V, H, owned, false);

		const bf3LBytes = bfLayers.reduce((s, x) => s + x.bytes, 0);
		const q43LBytes = q4Layers.reduce((s, x) => s + x.bytes, 0);
		totalResidentGB = (bf3LBytes + bfUnembed.bytes + q43LBytes + q4Unembed.sz.totalBytes) / 1e9;

		// Shared activation / output buffers
		const xHBuf = mkTmp(makeGaussianF32(B_DFLARE * H, 7001, 0.4), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, owned);
		const qBuf = device.createBuffer({ size: B_DFLARE * qDim * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const kvBuf = device.createBuffer({ size: B_DFLARE * kvDim * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const iBuf = device.createBuffer({ size: B_DFLARE * I * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
		const outHBuf = device.createBuffer({ size: B_DFLARE * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
		const logitsBuf = device.createBuffer({ size: 7 * V * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
		const hoBuf = mkTmp(makeGaussianF32(H, 7002, 0.3), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, owned);
		const candBaseBuf = mkTmp(makeGaussianF32(SCREEN_TOTAL, 7003, 2.5), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, owned);
		const candIdxArr = new Uint32Array(SCREEN_TOTAL);
		for (let c = 0; c < SCREEN_TOTAL; c++) candIdxArr[c] = (c * 47 + 13) % V;
		const candIdxBuf = mkTmp(candIdxArr, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, owned);
		const blockBestBuf = device.createBuffer({ size: Math.ceil(SCREEN_TOTAL / 4) * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		owned.push(qBuf, kvBuf, iBuf, outHBuf, logitsBuf, blockBestBuf);

		type Cmd = { pipe: GPUComputePipeline; bg: GPUBindGroup; wx: number };

		// Pre-build 3-layer DFlare block-8 matmul chains (BF16 vs Q4_G64)
		const bfDflareCmds: Cmd[] = [];
		const q4DflareCmds: Cmd[] = [];
		{
			const uBfQ = mkTmp(blockMatmulParams(qDim, H, B_DFLARE), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const uBfKV = mkTmp(blockMatmulParams(kvDim, H, B_DFLARE), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const uBfO = mkTmp(blockMatmulParams(H, qDim, B_DFLARE), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const uBfI = mkTmp(blockMatmulParams(I, H, B_DFLARE), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const uBfD = mkTmp(blockMatmulParams(H, I, B_DFLARE), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);

			const uQ4Q = mkTmp(q4BlockMatmulParams(qDim, H, B_DFLARE), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const uQ4KV = mkTmp(q4BlockMatmulParams(kvDim, H, B_DFLARE), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const uQ4O = mkTmp(q4BlockMatmulParams(H, qDim, B_DFLARE), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const uQ4I = mkTmp(q4BlockMatmulParams(I, H, B_DFLARE), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			const uQ4D = mkTmp(q4BlockMatmulParams(H, I, B_DFLARE), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);

			const pushBf = (pipe: GPUComputePipeline, u: GPUBuffer, w: GPUBuffer, x: GPUBuffer, y: GPUBuffer, rows: number) => {
				bfDflareCmds.push({
					pipe,
					bg: device!.createBindGroup({
						layout: pipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: u } },
							{ binding: 1, resource: { buffer: w } },
							{ binding: 2, resource: { buffer: x } },
							{ binding: 3, resource: { buffer: y } },
						],
					}),
					wx: Math.ceil(rows / 4),
				});
			};
			const pushQ4 = (
				pipe: GPUComputePipeline,
				u: GPUBuffer,
				w: { lo4: GPUBuffer; meta: GPUBuffer },
				x: GPUBuffer,
				y: GPUBuffer,
				rows: number,
			) => {
				q4DflareCmds.push({
					pipe,
					bg: device!.createBindGroup({
						layout: pipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: u } },
							{ binding: 1, resource: { buffer: w.lo4 } },
							{ binding: 2, resource: { buffer: w.meta } },
							{ binding: 3, resource: { buffer: x } },
							{ binding: 4, resource: { buffer: y } },
						],
					}),
					wx: q4DrafterWorkgroups(rows),
				});
			};

			for (let l = 0; l < MTP_LAYERS; l++) {
				const bl = bfLayers[l]!;
				const ql = q4Layers[l]!;
				pushBf(bf16Dflare.matmul, uBfQ, bl.q, xHBuf, qBuf, qDim);
				pushBf(bf16Dflare.matmul, uBfKV, bl.k, xHBuf, kvBuf, kvDim);
				pushBf(bf16Dflare.matmul, uBfKV, bl.v, xHBuf, kvBuf, kvDim);
				pushBf(bf16Dflare.matmulAdd, uBfO, bl.o, qBuf, outHBuf, H);
				pushBf(bf16Dflare.matmul, uBfI, bl.gate, xHBuf, iBuf, I);
				pushBf(bf16Dflare.matmul, uBfI, bl.up, xHBuf, iBuf, I);
				pushBf(bf16Dflare.matmulAdd, uBfD, bl.down, iBuf, outHBuf, H);

				pushQ4(q4Sg.blockMatmul, uQ4Q, ql.q, xHBuf, qBuf, qDim);
				pushQ4(q4Sg.blockMatmul, uQ4KV, ql.k, xHBuf, kvBuf, kvDim);
				pushQ4(q4Sg.blockMatmul, uQ4KV, ql.v, xHBuf, kvBuf, kvDim);
				pushQ4(q4Sg.blockMatmulAdd, uQ4O, ql.o, qBuf, outHBuf, H);
				pushQ4(q4Sg.blockMatmul, uQ4I, ql.gate, xHBuf, iBuf, I);
				pushQ4(q4Sg.blockMatmul, uQ4I, ql.up, xHBuf, iBuf, I);
				pushQ4(q4Sg.blockMatmulAdd, uQ4D, ql.down, iBuf, outHBuf, H);
			}
		}

		// Pre-build batched unembed + screened fold chains for B_draft = 1, 3, 7 (K=2, 4, 8)
		const uBfFold = mkTmp(
			(() => {
				const ab = new ArrayBuffer(32);
				new Uint32Array(ab, 0, 4).set([SCREEN_TOTAL, H, 256, 0]);
				new Float32Array(ab, 16, 1)[0] = LOGIT_SOFTCAP;
				return ab;
			})(),
			GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
			owned,
		);
		const uQ4Fold = mkTmp(q4ScreenedFoldParams(SCREEN_TOTAL, H, LOGIT_SOFTCAP), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
		const bfFoldCmd: Cmd = {
			pipe: bf16FoldPipe,
			bg: device.createBindGroup({
				layout: bf16FoldPipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uBfFold } },
					{ binding: 1, resource: { buffer: bfUnembed.buf } },
					{ binding: 3, resource: { buffer: hoBuf } },
					{ binding: 5, resource: { buffer: candBaseBuf } },
					{ binding: 6, resource: { buffer: candIdxBuf } },
					{ binding: 7, resource: { buffer: blockBestBuf } },
				],
			}),
			wx: Math.ceil(SCREEN_TOTAL / 4),
		};
		const q4FoldCmd: Cmd = {
			pipe: q4Sg.screenedFold,
			bg: device.createBindGroup({
				layout: q4Sg.screenedFold.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: uQ4Fold } },
					{ binding: 1, resource: { buffer: q4Unembed.lo4 } },
					{ binding: 2, resource: { buffer: q4Unembed.meta } },
					{ binding: 3, resource: { buffer: hoBuf } },
					{ binding: 4, resource: { buffer: candBaseBuf } },
					{ binding: 5, resource: { buffer: candIdxBuf } },
					{ binding: 6, resource: { buffer: blockBestBuf } },
				],
			}),
			wx: q4DrafterWorkgroups(SCREEN_TOTAL),
		};

		const buildFullStepCmds = (arm: "bf16" | "q4", numDraft: number): Cmd[] => {
			const uUn = mkTmp(q4BatchedUnembedParams(V, V, H, numDraft), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, owned);
			if (arm === "bf16") {
				const unCmd: Cmd = {
					pipe: bf16UnembedPipe,
					bg: device!.createBindGroup({
						layout: bf16UnembedPipe.getBindGroupLayout(0),
						entries: [
							{ binding: 0, resource: { buffer: uUn } },
							{ binding: 1, resource: { buffer: bfUnembed.buf } },
							{ binding: 2, resource: { buffer: xHBuf } },
							{ binding: 3, resource: { buffer: logitsBuf } },
						],
					}),
					wx: Math.ceil(V / 4),
				};
				return [...bfDflareCmds, unCmd, ...Array.from({ length: numDraft }, () => bfFoldCmd)];
			}
			const unCmd: Cmd = {
				pipe: q4Sg.batchedUnembedBase,
				bg: device!.createBindGroup({
					layout: q4Sg.batchedUnembedBase.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: uUn } },
						{ binding: 1, resource: { buffer: q4Unembed.lo4 } },
						{ binding: 2, resource: { buffer: q4Unembed.meta } },
						{ binding: 3, resource: { buffer: xHBuf } },
						{ binding: 4, resource: { buffer: logitsBuf } },
					],
				}),
				wx: q4DrafterWorkgroups(V),
			};
			return [...q4DflareCmds, unCmd, ...Array.from({ length: numDraft }, () => q4FoldCmd)];
		};

		const encodeCmds = (pass: GPUComputePassEncoder, cmds: Cmd[]) => {
			for (let i = 0; i < cmds.length; i++) {
				const c = cmds[i]!;
				pass.setPipeline(c.pipe);
				pass.setBindGroup(0, c.bg);
				pass.dispatchWorkgroups(c.wx);
			}
		};

		// Check 10: Fresh-cleared independent full-dim probes on BOTH BF16 and Q4_G64 chains
		{
			let ok = true;
			const parts: string[] = [];
			for (const arm of ["bf16", "q4"] as const) {
				const cmds = buildFullStepCmds(arm, 3);
				const enc = device.createCommandEncoder();
				enc.clearBuffer(outHBuf);
				enc.clearBuffer(logitsBuf, 0, V * 4);
				const pass = enc.beginComputePass();
				encodeCmds(pass, cmds);
				pass.end();
				device.queue.submit([enc.finish()]);
				const [hRaw, lRaw] = await Promise.all([
					readBackBytes(device, outHBuf, H * 4),
					readBackBytes(device, logitsBuf, 4096 * 4),
				]);
				const hArr = new Float32Array(hRaw.buffer, hRaw.byteOffset, H);
				const lArr = new Float32Array(lRaw.buffer, lRaw.byteOffset, 4096);
				const badH = hArr.filter((v) => !Number.isFinite(v) || v === 0).length;
				const badL = lArr.filter((v) => !Number.isFinite(v) || v === 0).length;
				if (badH > 0 || badL > 0) ok = false;
				parts.push(`${arm}:H=${H - badH}/${H},L=${4096 - badL}/4096`);
			}
			checks.push({
				name: "full-dim-independent-probes",
				pass: ok,
				maxErr: ok ? 0 : 1,
				limit: 0,
				detail: `Fresh-cleared full-dim probes finite+nonzero: ${parts.join(" · ")}`,
			});
		}

		// Part 3: 5-Round Interleaved Full-Dimension A/B (3L DFlare alone + Full Draft Step K=2, K=4, K=8)
		await setProgress("3/3 Running 5-round interleaved full-dimension BF16 vs Q4_G64 drafter A/B (3L DFlare + K=2/4/8)...");
		const runAB = async (label: string, bfCmds: Cmd[], q4Cmds: Cmd[], bfBytes: number, q4Bytes: number) => {
			await timePass((p) => encodeCmds(p, bfCmds));
			await timePass((p) => encodeCmds(p, q4Cmds));
			const ROUNDS = 5;
			const bfS: number[] = [];
			const q4S: number[] = [];
			for (let r = 0; r < ROUNDS; r++) {
				if (r % 2 === 0) {
					bfS.push(await timePass((p) => encodeCmds(p, bfCmds)));
					q4S.push(await timePass((p) => encodeCmds(p, q4Cmds)));
				} else {
					q4S.push(await timePass((p) => encodeCmds(p, q4Cmds)));
					bfS.push(await timePass((p) => encodeCmds(p, bfCmds)));
				}
			}
			const bfMed = median(bfS);
			const q4Med = median(q4S);
			const spd = median(q4S.map((q, i) => bfS[i]! / q));
			benchRows.push({
				workload: label,
				bf16MB: Number((bfBytes / 1e6).toFixed(1)),
				q4MB: Number((q4Bytes / 1e6).toFixed(1)),
				bf16Ms: Number(bfMed.toFixed(2)),
				q4Ms: Number(q4Med.toFixed(2)),
				speedup: Number(spd.toFixed(2)),
				savedMs: Number((bfMed - q4Med).toFixed(2)),
				q4EffGBs: Number((q4Bytes / 1e9 / (q4Med / 1000)).toFixed(1)),
			});
		};

		await runAB("3-Layer DFlare Block-8 GEMMs only", bfDflareCmds, q4DflareCmds, bf3LBytes, q43LBytes);
		for (const numDraft of [1, 3, 7]) {
			const bfFoldBytes = numDraft * SCREEN_TOTAL * H * 2;
			const q4FoldBytes = numDraft * denseQuantBufferSizes("q4", SCREEN_TOTAL, H).totalBytes;
			await runAB(
				`Full Draft Step K=${numDraft + 1} (3L DFlare + B=${numDraft} Unembed + ${numDraft}× Fold)`,
				buildFullStepCmds("bf16", numDraft),
				buildFullStepCmds("q4", numDraft),
				bf3LBytes + bfUnembed.bytes + bfFoldBytes,
				q43LBytes + q4Unembed.sz.totalBytes + q4FoldBytes,
			);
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
		quantizeAll3LayersMs: Number(quantizeAll3LayersMs.toFixed(2)),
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
