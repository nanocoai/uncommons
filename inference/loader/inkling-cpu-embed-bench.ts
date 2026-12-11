// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-cpu-embed-bench.ts
//
// Track B (`2b.10`) browser verification & Chrome 158 (`host_powermode=0`) overhead harness:
//   1. Bit-exact `0.0e+0` & `0` IEEE-754 u32 bit-mismatch parity vs landed `BF16_EMBED_LOOKUP_WGSL`
//      over published full-vocab `[201,024, 2304]` edge tokens (`0..201,023`, `883.406 MiB` table)
//      for BOTH `raw_u16_decode` (`4,608 B/token` exact) and `direct_f32` (`0` dispatches), plus
//      FP16 (`unpack2x16float`) parity and omitted-upload / wrong-token negative controls.
//   2. Paired Chrome 158 `apple/metal-3` (`host_powermode=0`) overhead benchmark across K=1, 2, 4, 8
//      with randomized full-vocab misses verifying `< 0.05 ms/token` median overhead.
//   3. Standalone 16 GB profile integration verifying `0` OPFS spills at 32K under `<= 9.50 GiB`.

import {
	BF16_EMBED_LOOKUP_WGSL,
	bf16EmbedParams,
} from "../webgpu/bf16-dense.ts";
import {
	CpuEmbedGpuUploader,
	CpuIndexedEmbedTable,
	INKLING_EMBED_GPU_BYTES,
	INKLING_EMBED_HIDDEN,
	INKLING_EMBED_ROW_BYTES,
	INKLING_EMBED_VOCAB_ACTIVE,
	INKLING_EMBED_VOCAB_PADDED,
	plan16GbWithCpuEmbedAdapter,
} from "./inkling-cpu-embed.ts";
import type { Inkling16GbProfileId } from "./inkling-16gb-profile.ts";

const FULL_VOCAB_EDGE_TOKENS = [
	0,
	1,
	2,
	127,
	128,
	1023,
	65_535,
	100_000,
	INKLING_EMBED_VOCAB_ACTIVE - 1, // 200,057 (last active vocab token)
	INKLING_EMBED_VOCAB_ACTIVE, // 200,058
	INKLING_EMBED_VOCAB_PADDED - 2, // 201,022
	INKLING_EMBED_VOCAB_PADDED - 1, // 201,023 (last padded vocab token)
] as const;

const SPECIAL_BF16_PATTERNS = new Uint16Array([
	0x0000, // +0.0
	0x8000, // -0.0
	0x3f80, // +1.0
	0xbf80, // -1.0
	0x0001, // smallest positive subnormal
	0x8001, // smallest negative subnormal
	0x0080, // smallest normal
	0x7f7f, // max finite positive
	0xff7f, // max finite negative
	0x3e2a, // arbitrary positive
	0xbe2a, // arbitrary negative
	0x42f6, // +123.0
]);

const SPECIAL_F16_PATTERNS = new Uint16Array([
	0x0000, // +0.0
	0x8000, // -0.0
	0x3c00, // +1.0
	0xbc00, // -1.0
	0x0001, // smallest positive subnormal
	0x8001, // smallest negative subnormal
	0x0400, // smallest normal
	0x7bff, // max finite positive (65504)
	0xfbff, // max finite negative (-65504)
	0x3555, // ~0.33325
	0xb555, // ~-0.33325
	0x57b0, // +123.0
]);

function makeRngU32(seed: number): () => number {
	let s = seed >>> 0 || 1;
	return () => {
		s ^= s << 13;
		s ^= s >>> 17;
		s ^= s << 5;
		return s >>> 0;
	};
}

function ownedBuffer(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer(view.byteLength);
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

async function readbackF32(device: GPUDevice, src: GPUBuffer, byteLength: number): Promise<Float32Array> {
	const stg = device.createBuffer({
		size: byteLength,
		usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
	});
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, stg, 0, byteLength);
	device.queue.submit([enc.finish()]);
	const res = await Promise.allSettled([stg.mapAsync(GPUMapMode.READ)]);
	if (res[0]!.status === "rejected") {
		stg.destroy();
		throw res[0]!.reason;
	}
	try {
		return new Float32Array(stg.getMappedRange().slice(0));
	} finally {
		stg.unmap();
		stg.destroy();
	}
}

async function readbackU64(device: GPUDevice, src: GPUBuffer, count: number): Promise<BigUint64Array> {
	const stg = device.createBuffer({
		size: count * 8,
		usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
	});
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(src, 0, stg, 0, count * 8);
	device.queue.submit([enc.finish()]);
	const res = await Promise.allSettled([stg.mapAsync(GPUMapMode.READ)]);
	if (res[0]!.status === "rejected") {
		stg.destroy();
		throw res[0]!.reason;
	}
	try {
		return new BigUint64Array(stg.getMappedRange().slice(0));
	} finally {
		stg.unmap();
		stg.destroy();
	}
}

function compareExactBits(a: Float32Array, b: Float32Array): {
	maxAbs: number;
	u32BitMismatches: number;
	allFinite: boolean;
} {
	if (a.length !== b.length) throw new Error(`Length mismatch ${a.length} !== ${b.length}`);
	const ua = new Uint32Array(a.buffer, a.byteOffset, a.length);
	const ub = new Uint32Array(b.buffer, b.byteOffset, b.length);
	let maxAbs = 0;
	let u32BitMismatches = 0;
	let allFinite = true;
	for (let i = 0; i < a.length; i++) {
		const va = a[i]!;
		const vb = b[i]!;
		if (!Number.isFinite(va) || !Number.isFinite(vb)) allFinite = false;
		const d = Math.abs(va - vb);
		if (d > maxAbs) maxAbs = d;
		if (ua[i] !== ub[i]) u32BitMismatches++;
	}
	return { maxAbs, u32BitMismatches, allFinite };
}

function median(xs: number[]): number {
	const s = [...xs].sort((a, b) => a - b);
	const mid = s.length >> 1;
	return s.length % 2 === 1 ? s[mid]! : 0.5 * (s[mid - 1]! + s[mid]!);
}

function gcdBigInt(a: bigint, b: bigint): bigint {
	let x = a < 0n ? -a : a;
	let y = b < 0n ? -b : b;
	while (y !== 0n) {
		const t = x % y;
		x = y;
		y = t;
	}
	return x;
}

/**
 * Allocate a real full-vocab `[201,024, 2304]` BF16 table (`883.406 MiB`) in CPU host RAM
 * filled fast (~120 ms) with high-entropy non-zero finite BF16 patterns + exact edge patterns.
 */
function buildFullPublishedBf16HostTable(): { bytes: Uint8Array; buildMs: number } {
	const t0 = performance.now();
	const bytes = new Uint8Array(INKLING_EMBED_GPU_BYTES);
	const u16 = new Uint16Array(bytes.buffer);
	const rng = makeRngU32(20260405);

	// Build a 1 MiB high-entropy finite non-zero BF16 template (exponent in [116..132], zero NaN/Inf)
	const tplElems = 524_288;
	const tpl = new Uint16Array(tplElems);
	for (let i = 0; i < tplElems; i++) {
		const r = rng();
		const sign = (r & 1) << 15;
		const exp = (116 + ((r >>> 1) % 17)) << 7;
		const mant = (r >>> 8) & 0x7f;
		tpl[i] = sign | exp | mant;
	}

	const H = INKLING_EMBED_HIDDEN;
	for (let v = 0; v < INKLING_EMBED_VOCAB_PADDED; v++) {
		const srcOff = (v * 131) % (tplElems - H);
		u16.set(tpl.subarray(srcOff, srcOff + H), v * H);
	}

	// Stamp deterministic special BF16 edge patterns (+0.0, -0.0, subnormals, max finite) into all edge tokens
	for (let ei = 0; ei < FULL_VOCAB_EDGE_TOKENS.length; ei++) {
		const tok = FULL_VOCAB_EDGE_TOKENS[ei]!;
		const base = tok * H;
		for (let j = 0; j < SPECIAL_BF16_PATTERNS.length; j++) {
			u16[base + j] = SPECIAL_BF16_PATTERNS[(j + ei) % SPECIAL_BF16_PATTERNS.length]!;
		}
		// Tag last column uniquely by edge index so cross-token contamination always fails loudly
		u16[base + H - 1] = 0x3f80 + ((ei + 1) & 0x3f);
	}

	return { bytes, buildMs: performance.now() - t0 };
}

async function runGpuParityAndBench(device: GPUDevice, adapter: GPUAdapter, hasTimestamps: boolean) {
	const H = INKLING_EMBED_HIDDEN;
	const { bytes: hostBf16Bytes, buildMs: hostBuildMs } = buildFullPublishedBf16HostTable();
	const table = new CpuIndexedEmbedTable(hostBf16Bytes, {
		vocabSize: INKLING_EMBED_VOCAB_PADDED,
		hiddenSize: H,
		dtype: "bf16",
		maxBatchTokens: 8,
	});

	const rawUploader = new CpuEmbedGpuUploader(device, table, { mode: "raw_u16_decode" });
	const f32Uploader = new CpuEmbedGpuUploader(device, table, { mode: "direct_f32" });

	const gpuEmbedPipe = device.createComputePipeline({
		label: "ref_bf16_embed_lookup",
		layout: "auto",
		compute: {
			module: device.createShaderModule({ label: "ref_bf16_embed_lookup", code: BF16_EMBED_LOOKUP_WGSL }),
			entryPoint: "main",
		},
	});

	// Test full-table GPU BF16 reference directly if adapter supports >= 883.4 MiB buffer
	const fullGpuTableSupported =
		device.limits.maxBufferSize >= INKLING_EMBED_GPU_BYTES &&
		device.limits.maxStorageBufferBindingSize >= INKLING_EMBED_GPU_BYTES;

	const bDstRaw = device.createBuffer({
		size: 8 * H * 4,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
	});
	const bDstF32 = device.createBuffer({
		size: 8 * H * 4,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
	});
	const bDstRef = device.createBuffer({
		size: H * 4,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
	});
	const bRefParams = device.createBuffer({
		size: 16,
		usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
	});

	let bGpuFullEmbed: GPUBuffer | null = null;
	let bGpuEdgeEmbed: GPUBuffer | null = null;

	try {
		if (fullGpuTableSupported) {
			bGpuFullEmbed = device.createBuffer({
				label: "ref_full_883mib_bf16_embed",
				size: INKLING_EMBED_GPU_BYTES,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			// Upload in 64 MiB chunks to avoid transient peak spikes
			const chunkBytes = 64 * 1024 * 1024;
			for (let off = 0; off < INKLING_EMBED_GPU_BYTES; off += chunkBytes) {
				const len = Math.min(chunkBytes, INKLING_EMBED_GPU_BYTES - off);
				device.queue.writeBuffer(bGpuFullEmbed, off, hostBf16Bytes.buffer, off, len);
			}
			await device.queue.onSubmittedWorkDone();
		} else {
			const packedEdges = new Uint8Array(FULL_VOCAB_EDGE_TOKENS.length * INKLING_EMBED_ROW_BYTES);
			for (let i = 0; i < FULL_VOCAB_EDGE_TOKENS.length; i++) {
				const off = FULL_VOCAB_EDGE_TOKENS[i]! * INKLING_EMBED_ROW_BYTES;
				packedEdges.set(hostBf16Bytes.subarray(off, off + INKLING_EMBED_ROW_BYTES), i * INKLING_EMBED_ROW_BYTES);
			}
			bGpuEdgeEmbed = device.createBuffer({
				label: "ref_edge_bf16_embed",
				size: packedEdges.byteLength,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
			});
			device.queue.writeBuffer(bGpuEdgeEmbed, 0, ownedBuffer(packedEdges));
		}

		const refEmbedBuf = bGpuFullEmbed ?? bGpuEdgeEmbed!;
		const refBg = device.createBindGroup({
			layout: gpuEmbedPipe.getBindGroupLayout(0),
			entries: [
				{ binding: 0, resource: { buffer: bRefParams } },
				{ binding: 1, resource: { buffer: refEmbedBuf } },
				{ binding: 2, resource: { buffer: bDstRef } },
			],
		});

		const runGpuRefToken = async (tokId: number, edgeIdx: number): Promise<Float32Array> => {
			const gpuIdx = bGpuFullEmbed ? tokId : edgeIdx;
			device.queue.writeBuffer(bRefParams, 0, bf16EmbedParams(gpuIdx, H));
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(gpuEmbedPipe);
			pass.setBindGroup(0, refBg);
			pass.dispatchWorkgroups(Math.ceil((H >>> 1) / 64));
			pass.end();
			device.queue.submit([enc.finish()]);
			return readbackF32(device, bDstRef, H * 4);
		};

		// -------- Check 1A: Full-vocab edge-token BF16 parity (0.0e+0, 0 u32 bit mismatches) --------
		const edgeChecks: Array<Record<string, unknown>> = [];
		const bgCache = new Map<GPUBuffer, GPUBindGroup>();
		for (let ei = 0; ei < FULL_VOCAB_EDGE_TOKENS.length; ei++) {
			const tok = FULL_VOCAB_EDGE_TOKENS[ei]!;
			const refOut = await runGpuRefToken(tok, ei);

			const stRaw = rawUploader.uploadAndEncode([tok], bDstRaw, { bindGroupCache: bgCache });
			const outRaw = await readbackF32(device, bDstRaw, H * 4);

			const stF32 = f32Uploader.uploadAndEncode([tok], bDstF32);
			const outF32 = await readbackF32(device, bDstF32, H * 4);

			const cmpRaw = compareExactBits(outRaw, refOut);
			const cmpF32 = compareExactBits(outF32, refOut);
			const pass =
				cmpRaw.allFinite &&
				cmpRaw.maxAbs === 0 &&
				cmpRaw.u32BitMismatches === 0 &&
				cmpF32.allFinite &&
				cmpF32.maxAbs === 0 &&
				cmpF32.u32BitMismatches === 0 &&
				stRaw.uploadedBytes === INKLING_EMBED_ROW_BYTES &&
				stF32.gpuDispatches === 0;

			edgeChecks.push({
				tokenId: tok,
				pass,
				rawBytes: stRaw.uploadedBytes,
				rawMaxAbs: cmpRaw.maxAbs,
				rawBitMismatches: cmpRaw.u32BitMismatches,
				f32MaxAbs: cmpF32.maxAbs,
				f32BitMismatches: cmpF32.u32BitMismatches,
			});
		}

		// -------- Check 1B: K-step batched parity (K=1, 2, 4, 8) + negative controls --------
		const batchChecks: Array<Record<string, unknown>> = [];
		for (const K of [1, 2, 4, 8]) {
			const toks = FULL_VOCAB_EDGE_TOKENS.slice(0, K);
			const expected = new Float32Array(K * H);
			for (let t = 0; t < K; t++) {
				const refRow = await runGpuRefToken(toks[t]!, t);
				expected.set(refRow, t * H);
			}
			const stRaw = rawUploader.uploadAndEncode(toks, bDstRaw, { bindGroupCache: bgCache });
			const outRaw = await readbackF32(device, bDstRaw, K * H * 4);
			const stF32 = f32Uploader.uploadAndEncode(toks, bDstF32);
			const outF32 = await readbackF32(device, bDstF32, K * H * 4);

			const cmpRaw = compareExactBits(outRaw, expected);
			const cmpF32 = compareExactBits(outF32, expected);
			batchChecks.push({
				K,
				pass:
					cmpRaw.maxAbs === 0 &&
					cmpRaw.u32BitMismatches === 0 &&
					cmpF32.maxAbs === 0 &&
					cmpF32.u32BitMismatches === 0 &&
					stRaw.uploadedBytes === K * INKLING_EMBED_ROW_BYTES &&
					stRaw.bytesPerToken === INKLING_EMBED_ROW_BYTES,
				uploadedBytesRaw: stRaw.uploadedBytes,
				bytesPerTokenRaw: stRaw.bytesPerToken,
				rawBitMismatches: cmpRaw.u32BitMismatches,
				f32BitMismatches: cmpF32.u32BitMismatches,
			});
		}

		// Negative control 1: wrong token ID (0 vs 1) must fail loudly
		const refTok0 = await runGpuRefToken(0, 0);
		rawUploader.uploadAndEncode([1], bDstRaw, { bindGroupCache: bgCache });
		const outWrongTok = await readbackF32(device, bDstRaw, H * 4);
		const cmpWrongTok = compareExactBits(outWrongTok, refTok0);
		// Negative control 2: omitted upload on zeroed buffer must fail loudly
		device.queue.writeBuffer(bDstRaw, 0, new ArrayBuffer(H * 4));
		const outOmitted = await readbackF32(device, bDstRaw, H * 4);
		const cmpOmitted = compareExactBits(outOmitted, refTok0);
		const negativeControlsPass = cmpWrongTok.u32BitMismatches > 100 && cmpOmitted.u32BitMismatches > 100;

		// -------- Check 1C: FP16 bit-exact parity vs WGSL unpack2x16float --------
		const f16Vocab = 16;
		const f16Bytes = new Uint8Array(f16Vocab * H * 2);
		const f16U16 = new Uint16Array(f16Bytes.buffer);
		const rng16 = makeRngU32(777);
		for (let i = 0; i < f16U16.length; i++) {
			const r = rng16();
			const sign = (r & 1) << 15;
			const exp = (10 + ((r >>> 1) % 10)) << 10;
			const mant = (r >>> 8) & 0x3ff;
			f16U16[i] = sign | exp | mant;
		}
		for (let j = 0; j < SPECIAL_F16_PATTERNS.length; j++) {
			f16U16[j] = SPECIAL_F16_PATTERNS[j]!;
			f16U16[(f16Vocab - 1) * H + j] = SPECIAL_F16_PATTERNS[(j + 3) % SPECIAL_F16_PATTERNS.length]!;
		}
		const f16Table = new CpuIndexedEmbedTable(f16Bytes, { vocabSize: f16Vocab, hiddenSize: H, dtype: "f16", maxBatchTokens: 4 });
		const f16RawUp = new CpuEmbedGpuUploader(device, f16Table, { mode: "raw_u16_decode" });
		const f16DirUp = new CpuEmbedGpuUploader(device, f16Table, { mode: "direct_f32" });
		const f16Toks = [0, 7, f16Vocab - 1];
		f16RawUp.uploadAndEncode(f16Toks, bDstRaw);
		const outF16GpuUnpack = await readbackF32(device, bDstRaw, f16Toks.length * H * 4);
		f16DirUp.uploadAndEncode(f16Toks, bDstF32);
		const outF16CpuDecode = await readbackF32(device, bDstF32, f16Toks.length * H * 4);
		const cmpF16 = compareExactBits(outF16CpuDecode, outF16GpuUnpack);
		f16RawUp.destroy();
		f16DirUp.destroy();
		const fp16ParityPass = cmpF16.allFinite && cmpF16.maxAbs === 0 && cmpF16.u32BitMismatches === 0;

		// -------- Check 2: Chrome 158 (host_powermode=0) Overhead Benchmark (< 0.05 ms/token) --------
		const stepsPerBlock = 32; // 32 sequential real writeBuffer -> submit steps per timed block
		const numBlocks = 9; // 9 paired blocks (3 full 3x3 rotations across raw_u16_decode / direct_f32 / gpu_bf16)
		const queryCount = stepsPerBlock * 2;
		const querySet = hasTimestamps ? device.createQuerySet({ type: "timestamp", count: queryCount }) : null;
		const bQRes = hasTimestamps
			? device.createBuffer({ size: queryCount * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
			: null;

		const benchCases: Array<Record<string, unknown>> = [];
		const allDeltasNs: bigint[] = [];
		const rngTok = makeRngU32(314159);

		try {
			for (const K of [1, 2, 4, 8]) {
				// Pre-generate high-entropy non-contiguous token IDs spanning all 201,024 rows (cold host cache!)
				const tokenBatches: Uint32Array[] = [];
				for (let s = 0; s < stepsPerBlock; s++) {
					const arr = new Uint32Array(K);
					for (let j = 0; j < K; j++) arr[j] = rngTok() % INKLING_EMBED_VOCAB_PADDED;
					tokenBatches.push(arr);
				}

				const rawHostMs: number[] = [];
				const rawTotalMs: number[] = [];
				const rawGpuMs: number[] = [];
				const f32HostMs: number[] = [];
				const f32TotalMs: number[] = [];
				const gpuRefHostMs: number[] = [];
				const gpuRefTotalMs: number[] = [];
				const gpuRefGpuMs: number[] = [];
				let lastRawEndpoints: { startNs: string | null; endNs: string | null } = { startNs: null, endNs: null };
				let lastRefEndpoints: { startNs: string | null; endNs: string | null } = { startNs: null, endNs: null };

				const readSumGpuMs = async (): Promise<{ ms: number; startNs: string | null; endNs: string | null } | null> => {
					if (!querySet || !bQRes) return null;
					const resEnc = device.createCommandEncoder();
					resEnc.resolveQuerySet(querySet, 0, queryCount, bQRes, 0);
					device.queue.submit([resEnc.finish()]);
					const ts = await readbackU64(device, bQRes, queryCount);
					let sumNs = 0n;
					let validCount = 0;
					let lastS: string | null = null;
					let lastE: string | null = null;
					for (let s = 0; s < stepsPerBlock; s++) {
						const st = ts[s * 2]!;
						const en = ts[s * 2 + 1]!;
						if (en >= st) {
							const d = en - st;
							sumNs += d;
							if (d > 0n) allDeltasNs.push(d);
							validCount++;
							lastS = st.toString();
							lastE = en.toString();
						}
					}
					return validCount > 0 ? { ms: Number(sumNs) / 1e6, startNs: lastS, endNs: lastE } : null;
				};

				const runArm = async (arm: "raw_u16_decode" | "direct_f32" | "gpu_bf16_ref") => {
					const totalTokens = stepsPerBlock * K;
					if (arm === "raw_u16_decode") {
						const tHost0 = performance.now();
						for (let s = 0; s < stepsPerBlock; s++) {
							const batch = rawUploader.beginUploadBatch(
								querySet
									? { timestampWrites: { querySet, beginningOfPassWriteIndex: s * 2, endOfPassWriteIndex: s * 2 + 1 } }
									: {},
							);
							batch.encodeUpload(tokenBatches[s]!, bDstRaw);
							batch.submit();
						}
						const hostPerTok = (performance.now() - tHost0) / totalTokens;
						await device.queue.onSubmittedWorkDone();
						const totalPerTok = (performance.now() - tHost0) / totalTokens;
						rawHostMs.push(hostPerTok);
						rawTotalMs.push(totalPerTok);
						const g = await readSumGpuMs();
						if (g) {
							rawGpuMs.push(g.ms / totalTokens);
							lastRawEndpoints = { startNs: g.startNs, endNs: g.endNs };
						}
					} else if (arm === "direct_f32") {
						const tHost0 = performance.now();
						for (let s = 0; s < stepsPerBlock; s++) {
							f32Uploader.uploadAndEncode(tokenBatches[s]!, bDstF32);
						}
						const hostPerTok = (performance.now() - tHost0) / totalTokens;
						await device.queue.onSubmittedWorkDone();
						const totalPerTok = (performance.now() - tHost0) / totalTokens;
						f32HostMs.push(hostPerTok);
						f32TotalMs.push(totalPerTok);
					} else if (bGpuFullEmbed) {
						const tHost0 = performance.now();
						for (let s = 0; s < stepsPerBlock; s++) {
							device.queue.writeBuffer(bRefParams, 0, bf16EmbedParams(tokenBatches[s]![0]!, H));
							const enc = device.createCommandEncoder();
							const pass = enc.beginComputePass(
								querySet
									? { timestampWrites: { querySet, beginningOfPassWriteIndex: s * 2, endOfPassWriteIndex: s * 2 + 1 } }
									: {},
							);
							for (let j = 0; j < K; j++) {
								pass.setPipeline(gpuEmbedPipe);
								pass.setBindGroup(0, refBg);
								pass.dispatchWorkgroups(Math.ceil((H >>> 1) / 64));
							}
							pass.end();
							device.queue.submit([enc.finish()]);
						}
						const hostPerTok = (performance.now() - tHost0) / totalTokens;
						await device.queue.onSubmittedWorkDone();
						gpuRefHostMs.push(hostPerTok);
						gpuRefTotalMs.push((performance.now() - tHost0) / totalTokens);
						const g = await readSumGpuMs();
						if (g) {
							gpuRefGpuMs.push(g.ms / totalTokens);
							lastRefEndpoints = { startNs: g.startNs, endNs: g.endNs };
						}
					}
				};

				// 1 warmup block per arm
				await runArm("raw_u16_decode");
				await runArm("direct_f32");
				if (bGpuFullEmbed) await runArm("gpu_bf16_ref");
				rawHostMs.length = 0;
				rawTotalMs.length = 0;
				rawGpuMs.length = 0;
				f32HostMs.length = 0;
				f32TotalMs.length = 0;
				gpuRefHostMs.length = 0;
				gpuRefTotalMs.length = 0;
				gpuRefGpuMs.length = 0;

				const orders: Array<Array<"raw_u16_decode" | "direct_f32" | "gpu_bf16_ref">> = [
					["raw_u16_decode", "direct_f32", "gpu_bf16_ref"],
					["direct_f32", "gpu_bf16_ref", "raw_u16_decode"],
					["gpu_bf16_ref", "raw_u16_decode", "direct_f32"],
				];
				for (let b = 0; b < numBlocks; b++) {
					for (const arm of orders[b % 3]!) {
						await runArm(arm);
					}
				}

				const rawHostMed = median(rawHostMs);
				const rawTotalMed = median(rawTotalMs);
				const rawGpuMed = rawGpuMs.length > 0 ? median(rawGpuMs) : null;
				const f32HostMed = median(f32HostMs);
				const f32TotalMed = median(f32TotalMs);
				const gpuRefHostMed = gpuRefHostMs.length > 0 ? median(gpuRefHostMs) : null;
				const gpuRefTotalMed = gpuRefTotalMs.length > 0 ? median(gpuRefTotalMs) : null;
				const gpuRefGpuMed = gpuRefGpuMs.length > 0 ? median(gpuRefGpuMs) : null;

				benchCases.push({
					K,
					bytesPerTokenRaw: INKLING_EMBED_ROW_BYTES,
					bytesPerStepRaw: K * INKLING_EMBED_ROW_BYTES,
					replicates: numBlocks,
					stepsPerBlock,
					raw_u16_decode: {
						hostEnqueueMedianMsPerTok: rawHostMed,
						wallSyncMedianMsPerTok: rawTotalMed,
						gpuMedianMsPerTok: rawGpuMed,
						under005MsGate: rawTotalMed < 0.05 && rawHostMed < 0.05,
						lastRawEndpoints,
					},
					direct_f32: {
						hostEnqueueMedianMsPerTok: f32HostMed,
						wallSyncMedianMsPerTok: f32TotalMed,
						gpuDispatches: 0,
						under005MsGate: f32TotalMed < 0.05 && f32HostMed < 0.05,
					},
					gpu_bf16_ref: {
						full883MiBResident: Boolean(bGpuFullEmbed),
						hostEnqueueMedianMsPerTok: gpuRefHostMed,
						wallSyncMedianMsPerTok: gpuRefTotalMed,
						gpuMedianMsPerTok: gpuRefGpuMed,
						lastRawEndpoints: lastRefEndpoints,
					},
				});
			}
		} finally {
			querySet?.destroy();
			bQRes?.destroy();
		}

		let deltaGcdNs = 0n;
		for (const d of allDeltasNs) deltaGcdNs = gcdBigInt(deltaGcdNs, d);

		// -------- Check 3: Standalone 16 GB Profile Integration (0 OPFS spills @ 32K, maxUploadsPerBatch=2) --------
		const profileIds: Inkling16GbProfileId[] = [
			"16gb-all-resident-hybrid",
			"16gb-all-resident-balanced",
			"16gb-all-resident-q3s",
			"16gb-strict-8.5gib-opfs",
		];
		const profilePlans = profileIds.map((id) => {
			const p = plan16GbWithCpuEmbedAdapter(id, {
				contextTokens: 32_768,
				maxBatchTokens: 8,
				maxUploadsPerBatch: 2,
				mode: "raw_u16_decode",
			});
			return {
				profileId: p.profileId,
				contextTokens: p.contextTokens,
				gpuCeilingGiB: p.basePlan.memory.gpuCeilingGiB,
				effectivePeakVramGiB: p.effectivePeakVramGiB,
				effectiveHeadroomMiB: p.effectiveHeadroomMiB,
				cpuEmbedStagingBytes: p.cpuEmbedStagingBytes,
				vramSavedVsGpuEmbedMiB: p.vramSavedVsGpuEmbedMiB,
				fitsStrictCeiling: p.fitsStrictCeiling,
				all3072ExpertsResident: p.all3072ExpertsResident,
				opfsSpillsAtContext: p.opfsSpillsAtContext,
			};
		});

		const three95ProfilesZeroSpill = profilePlans
			.filter((p) => p.profileId !== "16gb-strict-8.5gib-opfs")
			.every((p) => p.fitsStrictCeiling && p.all3072ExpertsResident && p.opfsSpillsAtContext === 0);

		// -------- Check 4 (2b.13): Multi-Upload Same-Pass Slot Pool, Queued Reuse & Cache Isolation --------
		const multiUploader = new CpuEmbedGpuUploader(device, table, { mode: "raw_u16_decode", maxUploadsPerBatch: 2 });
		const altRawU16 = new Uint16Array(4 * H);
		for (let i = 0; i < altRawU16.length; i++) altRawU16[i] = (0x3f80 ^ ((i * 37) & 0x0fff)) & 0xffff;
		const altTable = new CpuIndexedEmbedTable(new Uint8Array(altRawU16.buffer), {
			vocabSize: 4,
			hiddenSize: H,
			dtype: table.spec.dtype,
			maxBatchTokens: 8,
		});
		const altUploader = new CpuEmbedGpuUploader(device, altTable, { mode: "raw_u16_decode", maxUploadsPerBatch: 2 });
		const bMultiDst = device.createBuffer({
			label: "multi_upload_dst",
			size: (3 * H + 4) * 4,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
		});
		const bIsoDst = device.createBuffer({
			label: "cache_iso_dst",
			size: H * 4,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
		});
		let multiUploadBatchPass = false;
		let samePassMismatches = -1;
		let queued24Mismatches = -1;
		let externalPassMismatches = -1;
		let cacheIsoMismatches = -1;
		let guardRejectsPassed = 0;
		const guardRejectsTotal = 5;
		try {
			// Fill with known canary sentinel
			const sentinelVal = -77.25;
			const sentinelInit = new Float32Array(3 * H + 4);
			sentinelInit.fill(sentinelVal);
			device.queue.writeBuffer(bMultiDst, 0, sentinelInit.buffer.slice(0));

			// 4A. >= 2 distinct uploads inside ONE single compute pass (offsets 0 and H, canary at 2*H..3*H+3)
			const V = table.spec.vocabSize;
			const tokA = [17];
			const tokB = [V - 19];
			const batch1 = multiUploader.beginUploadBatch();
			batch1.encodeUpload(tokA, bMultiDst, { dstOffsetFloats: 0 });
			batch1.encodeUpload(tokB, bMultiDst, { dstOffsetFloats: H });

			// Overcapacity rejection (3rd upload into 2-slot batch) MUST throw synchronously with 0 GPU writes
			try {
				batch1.encodeUpload([0], bMultiDst, { dstOffsetFloats: 2 * H });
			} catch {
				guardRejectsPassed++;
			}
			// Concurrent beginUploadBatch while open MUST throw synchronously
			try {
				multiUploader.beginUploadBatch();
			} catch {
				guardRejectsPassed++;
			}
			batch1.submit();
			// Stale handle after submit MUST throw synchronously
			try {
				batch1.encodeUpload([0], bMultiDst, { dstOffsetFloats: 2 * H });
			} catch {
				guardRejectsPassed++;
			}
			// Legacy raw opts.pass on uploadAndEncode MUST throw synchronously BEFORE any GPU write
			{
				const tmpEnc = device.createCommandEncoder();
				const tmpPass = tmpEnc.beginComputePass();
				try {
					multiUploader.uploadAndEncode([0], bMultiDst, { pass: tmpPass, dstOffsetFloats: 2 * H });
				} catch {
					guardRejectsPassed++;
				}
				tmpPass.end();
				tmpEnc.finish();
			}
			// Cancel + stale handle rejection
			const cancelBatch = multiUploader.beginUploadBatch();
			cancelBatch.encodeUpload([5], bMultiDst, { dstOffsetFloats: 2 * H });
			cancelBatch.cancel();
			try {
				cancelBatch.submit();
			} catch {
				guardRejectsPassed++;
			}

			const gotMulti = await readbackF32(device, bMultiDst, (3 * H + 4) * 4);
			const expA = table.lookupF32(tokA).values.slice();
			const expB = table.lookupF32(tokB).values.slice();
			const cmpA = compareExactBits(gotMulti.subarray(0, H), expA);
			const cmpB = compareExactBits(gotMulti.subarray(H, 2 * H), expB);
			let canaryDiffs = 0;
			for (let i = 2 * H; i < 3 * H + 4; i++) {
				if (gotMulti[i] !== sentinelVal) canaryDiffs++;
			}
			samePassMismatches = cmpA.u32BitMismatches + cmpB.u32BitMismatches + canaryDiffs;

			// 4B. 24 back-to-back multi-upload batches queued WITHOUT awaiting GPU completion between submits
			let lastA = 0;
			let lastB = 0;
			for (let step = 0; step < 24; step++) {
				lastA = (step * 131 + 7) % V;
				lastB = (V - 1 - ((step * 257 + 13) % V)) >>> 0;
				const b = multiUploader.beginUploadBatch();
				b.encodeUpload([lastA], bMultiDst, { dstOffsetFloats: 0 });
				b.encodeUpload([lastB], bMultiDst, { dstOffsetFloats: H });
				b.submit();
			}
			const gotQueued = await readbackF32(device, bMultiDst, 2 * H * 4);
			const qExpA = table.lookupF32([lastA]).values.slice();
			const qExpB = table.lookupF32([lastB]).values.slice();
			queued24Mismatches =
				compareExactBits(gotQueued.subarray(0, H), qExpA).u32BitMismatches +
				compareExactBits(gotQueued.subarray(H, 2 * H), qExpB).u32BitMismatches;

			// 4C. External compute pass batch (>= 2 uploads in caller-owned pass -> submit -> releaseAfterSubmit)
			const extTokA = [42];
			const extTokB = [V - 43];
			const extEnc = device.createCommandEncoder();
			const extPass = extEnc.beginComputePass();
			const extBatch = multiUploader.beginExternalPassBatch(extPass);
			extBatch.encodeUpload(extTokA, bMultiDst, { dstOffsetFloats: 0 });
			extBatch.encodeUpload(extTokB, bMultiDst, { dstOffsetFloats: H });
			extPass.end();
			device.queue.submit([extEnc.finish()]);
			extBatch.releaseAfterSubmit();
			const gotExt = await readbackF32(device, bMultiDst, 2 * H * 4);
			externalPassMismatches =
				compareExactBits(gotExt.subarray(0, H), table.lookupF32(extTokA).values.slice()).u32BitMismatches +
				compareExactBits(gotExt.subarray(H, 2 * H), table.lookupF32(extTokB).values.slice()).u32BitMismatches;

			// 4D. Cross-uploader bindGroupCache isolation targeting the SAME destination GPUBuffer
			multiUploader.uploadAndEncode([1], bIsoDst);
			const gotU1 = await readbackF32(device, bIsoDst, H * 4);
			altUploader.uploadAndEncode([1], bIsoDst);
			const gotU2 = await readbackF32(device, bIsoDst, H * 4);
			const isoDiff1 = compareExactBits(gotU1, table.lookupF32([1]).values.slice()).u32BitMismatches;
			const isoDiff2 = compareExactBits(gotU2, altTable.lookupF32([1]).values.slice()).u32BitMismatches;
			const tablesActuallyDiffer = compareExactBits(gotU1, gotU2).u32BitMismatches > 1000;
			cacheIsoMismatches = isoDiff1 + isoDiff2 + (tablesActuallyDiffer ? 0 : 1);

			multiUploadBatchPass =
				samePassMismatches === 0 &&
				queued24Mismatches === 0 &&
				externalPassMismatches === 0 &&
				cacheIsoMismatches === 0 &&
				guardRejectsPassed === guardRejectsTotal;
		} finally {
			multiUploader.destroy();
			altUploader.destroy();
			bMultiDst.destroy();
			bIsoDst.destroy();
		}

		const allEdgePass = edgeChecks.every((c) => Boolean(c.pass));
		const allBatchPass = batchChecks.every((c) => Boolean(c.pass));
		const allBenchUnder005 = benchCases.every(
			(c) =>
				Boolean((c.raw_u16_decode as { under005MsGate: boolean }).under005MsGate) &&
				Boolean((c.direct_f32 as { under005MsGate: boolean }).under005MsGate),
		);

		return {
			ok:
				allEdgePass &&
				allBatchPass &&
				negativeControlsPass &&
				fp16ParityPass &&
				allBenchUnder005 &&
				three95ProfilesZeroSpill &&
				multiUploadBatchPass,
			hostPowerMode: "0 (Automatic)",
			adapter: {
				vendor: adapter.info.vendor,
				architecture: adapter.info.architecture,
				device: adapter.info.device,
				hasTimestamps,
				fullGpuTableSupported,
			},
			hostBuildMs,
			uploaderMetricsRaw: rawUploader.metrics(),
			uploaderMetricsDirectF32: f32Uploader.metrics(),
			check1_parity: {
				allEdgePass,
				allBatchPass,
				negativeControlsPass,
				wrongTokenMismatches: cmpWrongTok.u32BitMismatches,
				omittedUploadMismatches: cmpOmitted.u32BitMismatches,
				fp16ParityPass,
				fp16MaxAbs: cmpF16.maxAbs,
				fp16BitMismatches: cmpF16.u32BitMismatches,
				edgeChecks,
				batchChecks,
			},
			check2_overheadBench: {
				allUnder005MsPerTok: allBenchUnder005,
				timestampDeltaGcdNs: deltaGcdNs.toString(),
				cases: benchCases,
			},
			check3_16gbProfiles32k: {
				three95ProfilesZeroSpill,
				profiles: profilePlans,
			},
			check4_multiUploadBatch: {
				pass: multiUploadBatchPass,
				samePassMismatches,
				queued24Mismatches,
				externalPassMismatches,
				cacheIsoMismatches,
				guardRejectsPassed,
				guardRejectsTotal,
			},
		};
	} finally {
		rawUploader.destroy();
		f32Uploader.destroy();
		bDstRaw.destroy();
		bDstF32.destroy();
		bDstRef.destroy();
		bRefParams.destroy();
		bGpuFullEmbed?.destroy();
		bGpuEdgeEmbed?.destroy();
	}
}

async function main() {
	const outEl = document.getElementById("out");
	const setStatus = (s: string) => {
		if (outEl) outEl.textContent = s;
	};
	const gpuErrors: string[] = [];
	let device: GPUDevice | null = null;
	try {
		setStatus("Requesting WebGPU adapter...");
		if (!navigator.gpu) throw new Error("navigator.gpu unavailable");
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
		if (!adapter) throw new Error("No WebGPU adapter");

		const requiredFeatures: GPUFeatureName[] = [];
		const hasTimestamps = adapter.features.has("timestamp-query");
		if (hasTimestamps) requiredFeatures.push("timestamp-query");

		const wantBuf = Math.min(1024 * 1024 * 1024, adapter.limits.maxBufferSize);
		const wantBind = Math.min(1024 * 1024 * 1024, adapter.limits.maxStorageBufferBindingSize);
		device = await adapter.requestDevice({
			requiredFeatures,
			requiredLimits: {
				maxBufferSize: wantBuf,
				maxStorageBufferBindingSize: wantBind,
			},
		});
		device.addEventListener("uncapturederror", (ev) => {
			gpuErrors.push((ev as GPUUncapturedErrorEvent).error.message);
		});

		setStatus("Running 2b.10 bit-exact parity + Chrome 158 overhead benchmark...");
		const t0 = performance.now();
		const res = await runGpuParityAndBench(device, adapter, hasTimestamps);
		const report = {
			...res,
			ok: res.ok && gpuErrors.length === 0,
			gpuErrors,
			totalMs: performance.now() - t0,
		};
		setStatus(JSON.stringify(report, null, 2));
		await fetch("./done", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} catch (err) {
		const report = {
			ok: false,
			error: err instanceof Error ? err.stack ?? err.message : String(err),
			gpuErrors,
		};
		setStatus(JSON.stringify(report, null, 2));
		await fetch("./done", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(report),
		});
	} finally {
		device?.destroy();
	}
}

main();
