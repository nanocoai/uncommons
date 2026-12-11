// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Browser benchmark for the decode attention kernels (attention.ts), served by bench-server.ts at /attention.
// 1) Correctness: GPU vs an f32 CPU reference on f16-rounded K/V, across context lengths, chunk boundaries,
//    sliding windows, ring-buffer slots and 1–8 query heads per KV head. The newest position is written by
//    the KV-write kernel, the rest from the CPU.
// 2) Per-token cost at Inkling 2 Mini shapes (24 query and 8 KV heads of 128): 40 local visits (1024-token window
//    in 1024-position ring slots) and 8 global visits over the whole context, each visit reading its own slot,
//    chained so every call waits for the previous one as in a decode step. GPU timestamps, best and median.
// Query: ?reps=7&contexts=1024,4096,16384,32768 (add &checkOnly for correctness only, &sweep to time chunk sizes
// 64/128/256 × 4/8 subgroups instead of the defaults).

import {
	attentionCall, attentionParams, attentionSpan, CHUNK, createAttentionPipelines, createAttentionScratch, HEAD_DIM, kvSlotWords,
	referenceAttention, type AttentionStep,
} from "./attention.ts";
import { fromF16Bits, seededRandom, toF16Bits } from "./q4.ts";

const out = document.getElementById("out")!;
const log = (line: string) => { out.textContent += line + "\n"; };
const params = new URLSearchParams(location.search);
const REPS = Number(params.get("reps") ?? 7);
const CONTEXTS = (params.get("contexts") ?? "1024,4096,16384,32768").split(",").map(Number);
const CHECK_ONLY = params.has("checkOnly");
const SWEEP = params.has("sweep");
const INKLING = { kvHeads: 8, group: 3, window: 1024, localVisits: 40, globalVisits: 8 };

async function setup() {
	if (!navigator.gpu) throw new Error("WebGPU is not available in this browser");
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter");
	const info = adapter.info as GPUAdapterInfo & { subgroupMinSize?: number; subgroupMaxSize?: number };
	if (!adapter.features.has("subgroups") || info.subgroupMinSize !== 32 || info.subgroupMaxSize !== 32) throw new Error("WebGPU adapter lacks 32-lane subgroups");
	const features = (["subgroups", "timestamp-query"] as GPUFeatureName[]).filter((f) => adapter.features.has(f));
	const device = await adapter.requestDevice({
		requiredFeatures: features,
		requiredLimits: { maxBufferSize: adapter.limits.maxBufferSize, maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize },
	});
	device.addEventListener("uncapturederror", (e) => log(`GPU ERROR: ${(e as GPUUncapturedErrorEvent).error.message}`));
	return { device, info, timestamps: device.features.has("timestamp-query") };
}
type Dev = Awaited<ReturnType<typeof setup>>;

function storage(device: GPUDevice, data: ArrayBufferView | number): GPUBuffer {
	const size = typeof data === "number" ? data : data.byteLength;
	const buffer = device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
	if (typeof data !== "number") device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
	return buffer;
}

function uniform(device: GPUDevice, data: ArrayBuffer): GPUBuffer {
	const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
	device.queue.writeBuffer(buffer, 0, data);
	return buffer;
}

async function readFloats(device: GPUDevice, src: GPUBuffer, count: number): Promise<Float32Array> {
	const staging = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, staging, 0, count * 4);
	device.queue.submit([enc.finish()]);
	await staging.mapAsync(GPUMapMode.READ);
	const result = new Float32Array(staging.getMappedRange().slice(0));
	staging.destroy();
	return result;
}

const randomTensor = (rand: () => number, n: number, scale: number) => Float32Array.from({ length: n }, () => (rand() * 2 - 1) * scale);
const roundF16 = (x: Float32Array) => x.map((v) => fromF16Bits(toF16Bits(v)));

/** Packs positions [from, to) of K or V (f32, [positions, kvHeads, 128]) into slot words (f16 pairs). */
function packSlot(values: Float32Array, kvHeads: number, from: number, to: number, ring: number, capacity: number): Uint32Array {
	const words = new Uint32Array(kvSlotWords(capacity, kvHeads));
	const perPos = kvHeads * (HEAD_DIM / 2);
	for (let t = from; t < to; t++) {
		const slot = ring > 0 ? t % ring : t;
		for (let i = 0; i < perPos; i++) words[slot * perPos + i] = toF16Bits(values[t * perPos * 2 + 2 * i]!) | (toF16Bits(values[t * perPos * 2 + 2 * i + 1]!) << 16);
	}
	return words;
}

async function check(dev: Dev, kvHeads: number, group: number, step: AttentionStep) {
	const { device } = dev;
	const rand = seededRandom(step.seqLen * 131 + step.window * 7 + step.ring + group * 17 + kvHeads);
	const heads = kvHeads * group;
	const kvLen = kvHeads * HEAD_DIM;
	// Keys spread enough that the softmax is far from uniform, so position or window mistakes show.
	const keys = roundF16(randomTensor(rand, step.seqLen * kvLen, 2));
	const values = roundF16(randomTensor(rand, step.seqLen * kvLen, 1));
	const q = randomTensor(rand, heads * HEAD_DIM, 1);
	const capacity = step.ring > 0 ? step.ring : step.seqLen;
	const { start, chunks } = attentionSpan(step);
	const last = step.seqLen - 1;
	// Every attended position but the newest comes from the CPU; the newest goes through the KV-write kernel.
	const kSlot = storage(device, packSlot(keys, kvHeads, start, last, step.ring, capacity));
	const vSlot = storage(device, packSlot(values, kvHeads, start, last, step.ring, capacity));
	const pipes = createAttentionPipelines(device, group);
	const paramBuf = uniform(device, attentionParams(step, kvHeads));
	const kNew = storage(device, keys.subarray(last * kvLen));
	const vNew = storage(device, values.subarray(last * kvLen));
	const outBuf = storage(device, heads * HEAD_DIM * 4);
	const run = attentionCall(device, pipes, { params: paramBuf, q: storage(device, q), kSlot, vSlot, scratch: createAttentionScratch(device, heads, chunks), out: outBuf }, kvHeads, chunks);
	const enc = device.createCommandEncoder();
	const pass = enc.beginComputePass();
	pass.setPipeline(pipes.kvWrite);
	pass.setBindGroup(0, device.createBindGroup({ layout: pipes.kvWrite.getBindGroupLayout(0), entries: [paramBuf, kNew, vNew, kSlot, vSlot].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
	pass.dispatchWorkgroups(kvHeads);
	run(pass);
	pass.end();
	device.queue.submit([enc.finish()]);
	const gpu = await readFloats(device, outBuf, heads * HEAD_DIM);
	const ref = referenceAttention(q, keys, values, kvHeads, group, step);
	let maxAbsErr = 0;
	for (let i = 0; i < ref.length; i++) maxAbsErr = Math.max(maxAbsErr, Math.abs(gpu[i]! - ref[i]!));
	for (const b of [kSlot, vSlot, kNew, vNew, outBuf]) b.destroy();
	return { kvHeads, group, ...step, chunks, maxAbsErr };
}

type Record = (pass: GPUComputePassEncoder) => void;

/**
 * GPU ms of one call of each record: passes repeat a record to ~60 ms (Chrome rounds timestamps), after a
 * 250 ms warm-up, and the records take turns so they see the same machine conditions. Best and median of REPS.
 */
async function timeRecords(dev: Dev, records: Record[]): Promise<{ best: number; median: number }[]> {
	const { device } = dev;
	const run = async (record: Record, repeat: number): Promise<number> => {
		const enc = device.createCommandEncoder();
		const qs = dev.timestamps ? device.createQuerySet({ type: "timestamp", count: 2 }) : undefined;
		const pass = enc.beginComputePass(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
		for (let i = 0; i < repeat; i++) record(pass);
		pass.end();
		let read: GPUBuffer | undefined;
		if (qs) {
			const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
			read = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
			enc.resolveQuerySet(qs, 0, 2, resolve, 0);
			enc.copyBufferToBuffer(resolve, 0, read, 0, 16);
		}
		const t0 = performance.now();
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
		let ms = performance.now() - t0;
		if (read) {
			await read.mapAsync(GPUMapMode.READ);
			const ts = new BigUint64Array(read.getMappedRange());
			const gpuMs = Number(ts[1]! - ts[0]!) / 1e6;
			read.destroy();
			if (gpuMs > 0) ms = gpuMs;
		}
		return ms / repeat;
	};
	const single = records.map(() => Infinity);
	const warmUntil = performance.now() + 250;
	while (performance.now() < warmUntil) {
		for (let i = 0; i < records.length; i++) single[i] = Math.min(single[i]!, await run(records[i]!, 1));
	}
	const repeats = single.map((ms) => Math.max(1, Math.ceil(60 / Math.max(ms, 0.01))));
	const times: number[][] = records.map(() => []);
	for (let r = 0; r < REPS; r++) {
		for (let i = 0; i < records.length; i++) times[i]!.push(await run(records[i]!, repeats[i]!));
	}
	return times.map((t) => {
		const sorted = [...t].sort((x, y) => x - y);
		return { best: sorted[0]!, median: sorted[Math.floor(sorted.length / 2)]! };
	});
}

interface KernelConfig { chunk: number; subgroups?: number }

/**
 * Attention for one Inkling 2 Mini decode token at context `seqLen`: 40 local + 8 global calls, chained,
 * timed for each kernel config on the same KV slots.
 */
async function benchToken(dev: Dev, seqLen: number, configs: KernelConfig[]) {
	const { device } = dev;
	const { kvHeads, group, window } = INKLING;
	const heads = kvHeads * group;
	const rand = seededRandom(seqLen);
	const fill = (positions: number) => {
		const words = new Uint32Array(kvSlotWords(positions, kvHeads));
		for (let i = 0; i < words.length; i++) words[i] = toF16Bits((rand() * 2 - 1) * 0.5) | (toF16Bits((rand() * 2 - 1) * 0.5) << 16);
		return words;
	};
	// Slots hold random f16 K/V (contents don't change the cost); one K and one V slot per visit.
	const localData = fill(window);
	const globalData = fill(seqLen);
	const local = Array.from({ length: INKLING.localVisits }, () => ({ k: storage(device, localData), v: storage(device, localData) }));
	const global = Array.from({ length: INKLING.globalVisits }, () => ({ k: storage(device, globalData), v: storage(device, globalData) }));
	const localStep: AttentionStep = { seqLen, window, ring: window };
	const globalStep: AttentionStep = { seqLen, window: 0, ring: 0 };
	// Ping-pong q/out so each call reads the previous call's output.
	const io = [storage(device, randomTensor(rand, heads * HEAD_DIM, 1)), storage(device, heads * HEAD_DIM * 4)];
	// Inkling's global layers are 5, 11, 17, 23: visits 5, 11/23/35 (layer 11), 17/29/41 (layer 17) and 47.
	const globalVisits = new Set([5, 11, 17, 23, 29, 35, 41, 47]);
	const records: Record[] = configs.map(({ chunk, subgroups }) => {
		const pipes = createAttentionPipelines(device, group, subgroups);
		const localChunks = attentionSpan(localStep, chunk).chunks;
		const globalChunks = attentionSpan(globalStep, chunk).chunks;
		const scratch = createAttentionScratch(device, heads, Math.max(localChunks, globalChunks));
		const localParams = uniform(device, attentionParams(localStep, kvHeads, chunk));
		const globalParams = uniform(device, attentionParams(globalStep, kvHeads, chunk));
		let li = 0;
		let gi = 0;
		const calls = Array.from({ length: 48 }, (_, visit) => {
			const isGlobal = globalVisits.has(visit);
			const slot = isGlobal ? global[gi++]! : local[li++]!;
			return attentionCall(device, pipes, {
				params: isGlobal ? globalParams : localParams, q: io[visit % 2]!, kSlot: slot.k, vSlot: slot.v, scratch, out: io[(visit + 1) % 2]!,
			}, kvHeads, isGlobal ? globalChunks : localChunks);
		});
		return (pass) => { for (const call of calls) call(pass); };
	});
	const timings = await timeRecords(dev, records);
	const kvBytes = (positions: number) => kvSlotWords(positions, kvHeads) * 4 * 2;
	const bytes = INKLING.localVisits * kvBytes(Math.min(seqLen, window)) + INKLING.globalVisits * kvBytes(seqLen);
	for (const s of [...local, ...global]) { s.k.destroy(); s.v.destroy(); }
	return configs.map((config, i) => {
		const t = timings[i]!;
		return {
			seqLen, ...config, kvGBPerToken: +(bytes / 1e9).toFixed(3), kvResidentGB: +((INKLING.localVisits * kvBytes(window) + INKLING.globalVisits * kvBytes(seqLen)) / 1e9).toFixed(3),
			msPerToken: +t.best.toFixed(3), medianMsPerToken: +t.median.toFixed(3), kvGBps: +(bytes / (t.best / 1e3) / 1e9).toFixed(1),
		};
	});
}

async function runBenchmark(dev: Dev) {
	const env = { vendor: dev.info.vendor, architecture: dev.info.architecture, userAgent: navigator.userAgent, gpuTimestamps: dev.timestamps, reps: REPS };
	log(`adapter: ${env.vendor} ${env.architecture} · timestamps=${env.gpuTimestamps}`);
	const cases: [number, number, AttentionStep][] = [
		[2, 3, { seqLen: 1, window: 0, ring: 0 }],
		[2, 3, { seqLen: 7, window: 0, ring: 0 }],
		[2, 3, { seqLen: 256, window: 0, ring: 0 }],
		[2, 3, { seqLen: 257, window: 0, ring: 0 }],
		[2, 3, { seqLen: 700, window: 0, ring: 0 }],
		[2, 3, { seqLen: 700, window: 300, ring: 0 }],
		[2, 3, { seqLen: 700, window: 256, ring: 256 }],
		[1, 8, { seqLen: 300, window: 0, ring: 0 }],
		[4, 1, { seqLen: 520, window: 0, ring: 0 }],
		[8, 3, { seqLen: 1500, window: 1024, ring: 1024 }],
		[8, 3, { seqLen: 1500, window: 0, ring: 0 }],
	];
	const correctness = [];
	for (const [kvHeads, group, step] of cases) {
		const r = await check(dev, kvHeads, group, step);
		correctness.push(r);
		log(`check kv${r.kvHeads}×g${r.group} len ${r.seqLen} window ${r.window} ring ${r.ring} (${r.chunks} chunks): max|gpu-ref|=${r.maxAbsErr.toExponential(2)}`);
	}
	const passed = correctness.every((c) => c.maxAbsErr < 1e-5);
	log(`correctness ${passed ? "PASSED" : "FAILED"} (GPU vs f32 reference on the same f16 K/V, max abs err < 1e-5)`);
	if (CHECK_ONLY) return { env, correctness, passed };
	const configs: KernelConfig[] = SWEEP
		? [64, 128, 256].flatMap((chunk) => [4, 8].map((subgroups) => ({ chunk, subgroups })))
		: [{ chunk: CHUNK }];
	const token = [];
	for (const seqLen of CONTEXTS) {
		for (const r of await benchToken(dev, seqLen, configs)) {
			token.push(r);
			log(`bench Inkling token attention @${r.seqLen} chunk ${r.chunk} × ${r.subgroups ?? "default"} subgroups: ${r.msPerToken} ms (median ${r.medianMsPerToken}) · ${r.kvGBPerToken} GB KV read · ${r.kvGBps} GB/s · ${r.kvResidentGB} GB KV resident`);
		}
	}
	return { env, correctness, token, passed };
}

async function main() {
	if (!Number.isSafeInteger(REPS) || REPS < 1 || CONTEXTS.some((c) => !Number.isSafeInteger(c) || c < 1)) throw new RangeError("reps and contexts must be positive integers");
	const dev = await setup();
	try {
		const result = await runBenchmark(dev);
		(window as unknown as { benchResult: unknown }).benchResult = result;
		log(JSON.stringify(result));
	} finally {
		dev.device.destroy();
	}
}

main().catch((error) => {
	log(`ERROR: ${error instanceof Error ? error.message : String(error)}`);
	(window as unknown as { benchResult: unknown }).benchResult = { error: String(error) };
});
