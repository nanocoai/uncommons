// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// GPU-resident Q4_G64 token-embedding table (2c.12 Route B)
// ==========================================================
// The 16 GB profile keeps the BF16 embedding on the CPU (922 MB of host RAM) because a BF16 GPU copy does not fit the
// 9.5 GiB budget. Speculative decoding needs drafted tokens embedded on the GPU, and a Q4_G64 table is 259 MB:
// 200,064 rows x (1,152 B codes + 144 B metadata).
//
//   - buildQ4EmbedTable: streams BF16 rows in bounded chunks through the deployed QUANTIZE_BF16_TO_Q4_G64_WGSL
//     kernel. Same min/span f16 metadata and nibble layout as dense Q4 weights, bit-identical to
//     quantizeBf16ToQ4G64Cpu. Only one staging chunk (default 8,192 rows = 37.7 MB) is ever on the GPU.
//   - Q4 embed gather: dispatch (ceil(hidden / 256), tokens). Token t reads its id from Ids[idOffset + t], which can
//     be a CPU-written buffer or a GPU buffer (e.g. a drafter's output). It writes f32 row t at Out[t * outStride].
//     value = fma(f32(code), span / 15, min), the same per-group affine map as dequantizeQ4G64Cpu.
//
// Measured on the real 16 GB stack (#4229): replacing BF16 rows by their Q4_G64 round trip changes teacher-forced
// top-1 no more than +-1 BF16-ulp jitter does, because embed_norm follows the lookup.

import { DENSE_QUANT_GROUP, denseQuantBufferSizes, denseQuantizeDispatch, denseQuantizeParams, QUANTIZE_BF16_TO_Q4_G64_WGSL } from "../webgpu/inkling-dense-quant.ts";
import type { CpuEmbedLookupTable } from "./inkling-cpu-embed.ts";

export interface Q4EmbedTable {
	readonly vocab: number;
	readonly hidden: number;
	/** 8 codes per u32 (dense Q4_G64 layout): `vocab * hidden / 8` words. */
	readonly lo4: GPUBuffer;
	/** pack2x16float(span, min) per 64-value group: `vocab * hidden / 64` words. */
	readonly meta: GPUBuffer;
	readonly bytes: number;
}

/** Bytes of a Q4_G64 embedding table on the GPU. */
export function q4EmbedTableBytes(vocab: number, hidden: number): number {
	return denseQuantBufferSizes("q4", vocab, hidden).totalBytes;
}

/**
 * Quantize a BF16 embedding table into a GPU Q4_G64 table, `chunkRows` rows at a time. `readRows(start, count)` must
 * return exactly `count * hidden` BF16 values (2 bytes each, little-endian) for rows [start, start + count).
 * Overlaps chunk `i + 1` reads with chunk `i` GPU quantization while bounding Dawn's in-flight staging queue to one
 * chunk at a time, and supports fail-closed cancellation via `opts.signal`.
 */
export async function buildQ4EmbedTable(
	device: GPUDevice,
	readRows: (start: number, count: number) => Uint8Array | Promise<Uint8Array>,
	vocab: number,
	hidden: number,
	opts: {
		chunkRows?: number;
		quantizePipeline?: GPUComputePipeline;
		label?: string;
		signal?: AbortSignal;
		onChunk?: (byteLength: number) => void;
	} = {},
): Promise<Q4EmbedTable> {
	if (!Number.isSafeInteger(vocab) || vocab < 1) throw new RangeError("vocab must be a positive integer");
	if (!Number.isSafeInteger(hidden) || hidden < DENSE_QUANT_GROUP || hidden % DENSE_QUANT_GROUP !== 0) {
		throw new RangeError(`hidden must be a positive multiple of ${DENSE_QUANT_GROUP}`);
	}
	if (opts.chunkRows !== undefined && (!Number.isSafeInteger(opts.chunkRows) || opts.chunkRows < 1)) {
		throw new RangeError("chunkRows must be a positive integer");
	}
	const signal = opts.signal;
	signal?.throwIfAborted();
	const sizes = denseQuantBufferSizes("q4", vocab, hidden);
	const rowBytes = hidden * 2;
	const maxBuf = Math.min(
		device.limits?.maxBufferSize ?? Number.POSITIVE_INFINITY,
		device.limits?.maxStorageBufferBindingSize ?? Number.POSITIVE_INFINITY,
	);
	if (sizes.lo4Bytes > maxBuf || sizes.metaBytes > maxBuf) {
		throw new RangeError(
			`Q4 embedding table (${Math.max(sizes.lo4Bytes, sizes.metaBytes)} B) exceeds device buffer limit (${maxBuf} B)`,
		);
	}
	const maxStagingRows = Number.isFinite(maxBuf) ? Math.floor(maxBuf / rowBytes) : vocab;
	if (maxStagingRows < 1) {
		throw new RangeError(`Q4 embedding staging row (${rowBytes} B) exceeds device buffer limit (${maxBuf} B)`);
	}
	const chunkRows =
		opts.chunkRows !== undefined
			? Math.min(opts.chunkRows, vocab)
			: Math.min(8192, vocab, maxStagingRows);
	if (chunkRows * rowBytes > maxBuf) {
		throw new RangeError(
			`Q4 embedding staging chunk (${chunkRows * rowBytes} B for ${chunkRows} rows) exceeds device buffer limit (${maxBuf} B)`,
		);
	}
	const label = opts.label ?? "inkling_q4_embed";
	const allocated: GPUBuffer[] = [];
	const temporary: GPUBuffer[] = [];
	const destroyBuffers = (buffers: readonly GPUBuffer[]): void => {
		for (const buffer of buffers) {
			try {
				buffer.destroy();
			} catch {
				// Best-effort GPU buffer teardown; never skip remaining buffers or mask primary errors.
			}
		}
	};
	const awaitWithAbort = <T>(promise: Promise<T>, abortSignal?: AbortSignal): Promise<T> => {
		if (!abortSignal) return promise;
		if (abortSignal.aborted) {
			promise.catch(() => {});
			return Promise.reject(abortSignal.reason);
		}
		return new Promise<T>((resolve, reject) => {
			let settled = false;
			const onAbort = () => {
				if (settled) return;
				settled = true;
				promise.catch(() => {});
				reject(abortSignal.reason);
			};
			abortSignal.addEventListener("abort", onAbort, { once: true });
			promise.then(
				(value) => {
					if (settled) return;
					settled = true;
					abortSignal.removeEventListener("abort", onAbort);
					resolve(value);
				},
				(err) => {
					if (settled) return;
					settled = true;
					abortSignal.removeEventListener("abort", onAbort);
					reject(err);
				},
			);
		});
	};
	const hasErrorScopes =
		typeof device.pushErrorScope === "function" && typeof device.popErrorScope === "function";
	const pushDualScopes = (): boolean => {
		if (!hasErrorScopes) return false;
		device.pushErrorScope("out-of-memory");
		try {
			device.pushErrorScope("validation");
		} catch (err) {
			try {
				device.popErrorScope().catch(() => {});
			} catch {
				// Best-effort outer scope cleanup.
			}
			throw err;
		}
		return true;
	};
	const popDualScopes = (): {
		validation: Promise<GPUError | null> | null;
		oom: Promise<GPUError | null> | null;
		hasPopError: boolean;
		popError: unknown;
	} => {
		let validation: Promise<GPUError | null> | null = null;
		let oom: Promise<GPUError | null> | null = null;
		let hasPopError = false;
		let popError: unknown = undefined;
		try {
			validation = device.popErrorScope();
			validation.catch(() => {});
		} catch (err) {
			hasPopError = true;
			popError = err;
		}
		try {
			oom = device.popErrorScope();
			oom.catch(() => {});
		} catch (err) {
			if (!hasPopError) {
				hasPopError = true;
				popError = err;
			}
		}
		return { validation, oom, hasPopError, popError };
	};
	const allocate = (descriptor: GPUBufferDescriptor, buffers = allocated): GPUBuffer => {
		const buffer = device.createBuffer(descriptor);
		buffers.push(buffer);
		return buffer;
	};
	try {
		const allocScopesPushed = pushDualScopes();
		let lo4: GPUBuffer;
		let meta: GPUBuffer;
		let pipe: GPUComputePipeline;
		let staging: GPUBuffer;
		let params: GPUBuffer;
		let bg: GPUBindGroup;
		let allocScopes: ReturnType<typeof popDualScopes> | null = null;
		try {
			lo4 = allocate({ label: `${label}_lo4`, size: sizes.lo4Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			meta = allocate({ label: `${label}_meta`, size: sizes.metaBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
			pipe = opts.quantizePipeline ?? device.createComputePipeline({
				label: "quantize_bf16_to_q4_g64",
				layout: "auto",
				compute: { module: device.createShaderModule({ code: QUANTIZE_BF16_TO_Q4_G64_WGSL }), entryPoint: "main" },
			});
			staging = allocate({ label: `${label}_staging`, size: chunkRows * rowBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }, temporary);
			params = allocate({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }, temporary);
			bg = device.createBindGroup({
				layout: pipe.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: params } },
					{ binding: 1, resource: { buffer: staging } },
					{ binding: 2, resource: { buffer: lo4 } },
					{ binding: 3, resource: { buffer: meta } },
				],
			});
		} finally {
			if (allocScopesPushed) {
				allocScopes = popDualScopes();
			}
		}
		if (allocScopes) {
			if (allocScopes.hasPopError) throw allocScopes.popError;
			if (allocScopes.validation && allocScopes.oom) {
				const [vErr, oomErr] = await awaitWithAbort(Promise.all([allocScopes.validation, allocScopes.oom]), signal);
				if (oomErr) {
					throw new Error(`${label}: WebGPU out of memory allocating Q4 embedding table: ${oomErr.message}`, { cause: oomErr });
				}
				if (vErr) {
					throw new Error(`${label}: WebGPU validation error allocating Q4 embedding table: ${vErr.message}`, { cause: vErr });
				}
			}
		}
		signal?.throwIfAborted();
		const readChunk = async (start: number, count: number): Promise<Uint8Array> => {
			signal?.throwIfAborted();
			const rows = await awaitWithAbort(Promise.resolve(readRows(start, count)), signal);
			signal?.throwIfAborted();
			if (rows.byteLength !== count * rowBytes) {
				throw new RangeError(`readRows(${start}, ${count}) returned ${rows.byteLength} bytes, expected ${count * rowBytes}`);
			}
			return rows;
		};
		let nextRowsP: Promise<Uint8Array> | null = readChunk(0, Math.min(chunkRows, vocab));
		nextRowsP.catch(() => {});
		let prevGpuDone: Promise<void> | null = null;
		try {
			for (let start = 0; start < vocab; start += chunkRows) {
				const count = Math.min(chunkRows, vocab - start);
				let rows = await awaitWithAbort(nextRowsP!, signal);
				nextRowsP = null;
				signal?.throwIfAborted();
				// Wait for the previous chunk's GPU pass before overwriting staging/params (<= 1 chunk queued in Dawn).
				if (prevGpuDone) {
					await awaitWithAbort(prevGpuDone, signal);
					prevGpuDone = null;
					signal?.throwIfAborted();
				}
				if (!(rows.buffer instanceof ArrayBuffer) || rows.byteOffset % 4 !== 0) {
					rows = rows.slice();
				}
				const stepScopesPushed = pushDualScopes();
				let stepScopes: ReturnType<typeof popDualScopes> | null = null;
				try {
					device.queue.writeBuffer(staging, 0, rows.buffer as ArrayBuffer, rows.byteOffset, rows.byteLength);
					device.queue.writeBuffer(params, 0, denseQuantizeParams(count, hidden, 0, start));
					const enc = device.createCommandEncoder({ label: `${label}_quantize` });
					const pass = enc.beginComputePass();
					pass.setPipeline(pipe);
					pass.setBindGroup(0, bg);
					pass.dispatchWorkgroups(...denseQuantizeDispatch(count, hidden));
					pass.end();
					device.queue.submit([enc.finish()]);
				} finally {
					if (stepScopesPushed) {
						stepScopes = popDualScopes();
					}
				}
				if (stepScopes?.hasPopError) throw stepScopes.popError;
				const workDone = device.queue.onSubmittedWorkDone();
				workDone.catch(() => {});
				prevGpuDone =
					stepScopes?.validation && stepScopes?.oom
						? Promise.all([workDone, stepScopes.validation, stepScopes.oom]).then(([, vErr, oomErr]) => {
								if (oomErr) {
									throw new Error(`${label}: WebGPU out of memory quantizing Q4 embedding rows ${start}..${start + count}: ${oomErr.message}`, { cause: oomErr });
								}
								if (vErr) {
									throw new Error(`${label}: WebGPU validation error quantizing Q4 embedding rows ${start}..${start + count}: ${vErr.message}`, { cause: vErr });
								}
							})
						: workDone;
				prevGpuDone.catch(() => {});
				opts.onChunk?.(rows.byteLength);
				// Overlap chunk i+1 read with chunk i GPU quantization.
				const nextStart = start + chunkRows;
				if (nextStart < vocab) {
					nextRowsP = readChunk(nextStart, Math.min(chunkRows, vocab - nextStart));
					nextRowsP.catch(() => {});
				}
			}
			if (prevGpuDone) {
				await awaitWithAbort(prevGpuDone, signal);
				prevGpuDone = null;
				signal?.throwIfAborted();
			}
		} finally {
			if (nextRowsP && !signal?.aborted) await awaitWithAbort(nextRowsP, signal).catch(() => {});
			if (prevGpuDone && !signal?.aborted) await awaitWithAbort(prevGpuDone, signal).catch(() => {});
		}
		return { vocab, hidden, lo4, meta, bytes: sizes.totalBytes };
	} catch (error) {
		destroyBuffers(allocated);
		throw error;
	} finally {
		destroyBuffers(temporary);
	}
}

/** Gather + dequantize token rows: Out[t * outStride + i] = fma(code, span / 15, min) for Ids[idOffset + t]. */
export const Q4_EMBED_GATHER_WGSL = /* wgsl */ `
struct GatherParams { hidden: u32, tokens: u32, idOffset: u32, outStride: u32, vocab: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: GatherParams;
@group(0) @binding(1) var<storage, read> Ids: array<u32>;
@group(0) @binding(2) var<storage, read> Q4Lo4: array<u32>;
@group(0) @binding(3) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	let t = gid.y;
	if (i >= p.hidden || t >= p.tokens) { return; }
	let row = min(Ids[p.idOffset + t], p.vocab - 1u);
	let groupsPerRow = p.hidden >> 6u;
	let g = i >> 6u;
	let e = i & 63u;
	let grpIdx = row * groupsPerRow + g;
	let within = e & 7u;
	let word = Q4Lo4[grpIdx * 8u + (e >> 3u)];
	let code = (word >> ((within & 3u) * 8u + select(0u, 4u, within >= 4u))) & 15u;
	let sb = unpack2x16float(Q4Meta[grpIdx]);
	Out[t * p.outStride + i] = fma(f32(code), sb.x / 15.0, sb.y);
}`;

/** Uniform (32 bytes) for the gather. Token ids at or past `vocab` are clamped to the last row (never out of bounds). */
export function q4EmbedGatherParams(table: Pick<Q4EmbedTable, "vocab" | "hidden">, tokens: number, opts: { idOffset?: number; outStride?: number } = {}): ArrayBuffer {
	if (!Number.isSafeInteger(tokens) || tokens < 1 || tokens > 65535) throw new RangeError("tokens must be an integer in 1..65535");
	const outStride = opts.outStride ?? table.hidden;
	const idOffset = opts.idOffset ?? 0;
	if (!Number.isSafeInteger(outStride) || outStride < table.hidden || (tokens - 1) * outStride + table.hidden > 0x100000000) {
		throw new RangeError("outStride must be >= hidden and keep the output span in u32");
	}
	if (!Number.isSafeInteger(idOffset) || idOffset < 0 || idOffset + tokens > 0x100000000) throw new RangeError("idOffset out of range");
	const ab = new ArrayBuffer(32);
	new Uint32Array(ab).set([table.hidden, tokens, idOffset, outStride, table.vocab, 0, 0, 0]);
	return ab;
}

/** Dispatch grid for the gather. */
export function q4EmbedGatherWorkgroups(hidden: number, tokens: number): [number, number] {
	return [Math.ceil(hidden / 256), tokens];
}

/**
 * Embeds tokens whose ids the CPU knows, without the full table on the GPU. It writes their BF16 rows, quantizes them
 * with the kernel `buildQ4EmbedTable` uses, and gathers them with `Q4_EMBED_GATHER_WGSL`. Same kernels and same input
 * rows, so the output is bit-identical to a gather from the full table. Holds `table.maxBatchTokens` rows on the GPU.
 */
export class Q4EmbedRowUploader {
	readonly table: CpuEmbedLookupTable;
	private readonly device: GPUDevice;
	private readonly quantizePipe: GPUComputePipeline;
	private readonly gatherPipe: GPUComputePipeline;
	private readonly quantizeBg: GPUBindGroup;
	private readonly rows: GPUBuffer;
	private readonly quantizeParams: GPUBuffer;
	private readonly gatherParams: GPUBuffer;
	private readonly gatherEntries: GPUBindGroupEntry[];
	private readonly gatherBgs = new WeakMap<GPUBuffer, GPUBindGroup>();
	private readonly buffers: GPUBuffer[] = [];
	private paramTokens = 0;

	constructor(device: GPUDevice, table: CpuEmbedLookupTable) {
		const maxRows = table.maxBatchTokens;
		const { hiddenSize, rowBytes, dtype } = table.spec;
		if (dtype !== "bf16") throw new RangeError("Q4EmbedRowUploader needs BF16 rows");
		const sizes = denseQuantBufferSizes("q4", maxRows, hiddenSize);
		this.device = device;
		this.table = table;
		const buffer = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
			const b = device.createBuffer({ label: `q4_embed_rows_${label}`, size, usage });
			this.buffers.push(b);
			return b;
		};
		const pipeline = (label: string, code: string): GPUComputePipeline =>
			device.createComputePipeline({
				label,
				layout: "auto",
				compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
			});
		this.quantizePipe = pipeline("quantize_bf16_to_q4_g64", QUANTIZE_BF16_TO_Q4_G64_WGSL);
		this.gatherPipe = pipeline("inkling_q4_embed_gather", Q4_EMBED_GATHER_WGSL);
		this.rows = buffer("bf16", maxRows * rowBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		this.quantizeParams = buffer("quantize_params", 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
		this.gatherParams = buffer("gather_params", 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
		const lo4 = buffer("lo4", sizes.lo4Bytes, GPUBufferUsage.STORAGE);
		const meta = buffer("meta", sizes.metaBytes, GPUBufferUsage.STORAGE);
		// Row t of the small table belongs to token t, so the ids never change.
		const ids = buffer("ids", Math.max(16, maxRows * 4), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
		device.queue.writeBuffer(ids, 0, Uint32Array.from({ length: maxRows }, (_, t) => t));
		const entries = (...buffers: GPUBuffer[]): GPUBindGroupEntry[] =>
			buffers.map((b, binding) => ({ binding, resource: { buffer: b } }));
		this.quantizeBg = device.createBindGroup({
			layout: this.quantizePipe.getBindGroupLayout(0),
			entries: entries(this.quantizeParams, this.rows, lo4, meta),
		});
		this.gatherEntries = entries(this.gatherParams, ids, lo4, meta);
	}

	/**
	 * Submit the embedding of `tokenIds` into `dst` at `dstOffsetFloats` (a multiple of `hiddenSize`). Throws before any
	 * GPU write if a row is not loaded.
	 */
	uploadAndEncode(tokenIds: ArrayLike<number>, dst: GPUBuffer, opts: { dstOffsetFloats?: number } = {}): void {
		const { device, table } = this;
		const H = table.spec.hiddenSize;
		const tokens = tokenIds.length;
		const offset = (opts.dstOffsetFloats ?? 0) * 4;
		const raw = table.gatherRawRows(tokenIds);
		device.queue.writeBuffer(this.rows, 0, raw.buffer, 0, raw.byteLength);
		if (tokens !== this.paramTokens) {
			device.queue.writeBuffer(this.quantizeParams, 0, denseQuantizeParams(tokens, H));
			device.queue.writeBuffer(this.gatherParams, 0, q4EmbedGatherParams({ vocab: table.maxBatchTokens, hidden: H }, tokens));
			this.paramTokens = tokens;
		}
		let gatherBg = offset === 0 ? this.gatherBgs.get(dst) : undefined;
		if (!gatherBg) {
			gatherBg = device.createBindGroup({
				layout: this.gatherPipe.getBindGroupLayout(0),
				entries: [...this.gatherEntries, { binding: 4, resource: { buffer: dst, offset } }],
			});
			if (offset === 0) this.gatherBgs.set(dst, gatherBg);
		}
		const enc = device.createCommandEncoder({ label: "q4_embed_rows" });
		const pass = enc.beginComputePass();
		pass.setPipeline(this.quantizePipe);
		pass.setBindGroup(0, this.quantizeBg);
		pass.dispatchWorkgroups(...denseQuantizeDispatch(tokens, H));
		pass.setPipeline(this.gatherPipe);
		pass.setBindGroup(0, gatherBg);
		pass.dispatchWorkgroups(...q4EmbedGatherWorkgroups(H, tokens));
		pass.end();
		device.queue.submit([enc.finish()]);
	}

	destroy(): void {
		for (const b of this.buffers.splice(0)) b.destroy();
	}
}
