// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Zero-dependency Browser/Bun streaming Safetensors HTTP 206 Range parser,
// Inkling 2 Mini hf_quant_config validator, and 256-byte-aligned multi-GPUBuffer bank planner.
// Allows zero-conversion WebGPU runtimes to read raw published Inkling 2 Mini safetensors
// (18.89 GB LLM tensors, skipping 0.64 GB vision weights) directly without offline Python repack.

export type SafetensorsDType =
	| "BOOL"
	| "U8"
	| "I8"
	| "F8_E5M2"
	| "F8_E4M3"
	| "I16"
	| "U16"
	| "F16"
	| "BF16"
	| "I32"
	| "U32"
	| "F32"
	| "F64"
	| "I64"
	| "U64";

export const SAFETENSORS_DTYPE_BYTES: Record<SafetensorsDType, number> = {
	BOOL: 1,
	U8: 1,
	I8: 1,
	F8_E5M2: 1,
	F8_E4M3: 1,
	I16: 2,
	U16: 2,
	F16: 2,
	BF16: 2,
	I32: 4,
	U32: 4,
	F32: 4,
	F64: 8,
	I64: 8,
	U64: 8,
};

export interface SafetensorsTensorEntry {
	name: string;
	dtype: SafetensorsDType;
	shape: number[];
	numel: number;
	dataStart: number; // byte offset relative to start of tensor data section
	dataEnd: number;
	fileOffset: number; // absolute byte offset in the .safetensors file (8 + headerLen + dataStart)
	byteLength: number;
}

export interface ParsedSafetensorsHeader {
	headerByteLength: number;
	dataBaseOffset: number;
	totalFileBytes: number | null;
	metadata: Record<string, string>;
	tensors: Map<string, SafetensorsTensorEntry>;
}

export interface GpuBankSlice {
	name: string;
	dtype: SafetensorsDType;
	shape: number[];
	fileOffset: number;
	byteLength: number;
	bankIndex: number;
	bankOffset: number;
}

export interface GpuBankPlan {
	maxBufferBytes: number;
	alignBytes: number;
	includedCount: number;
	skippedCount: number;
	includedBytes: number;
	skippedBytes: number;
	paddedGpuBytes: number;
	banks: {
		bankIndex: number;
		byteLength: number;
		slices: GpuBankSlice[];
	}[];
	byName: Map<string, GpuBankSlice>;
}

export const MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024;
/**
 * Published Inkling 2 Mini `mlp.experts.w13_weight` and `w13_weight_scale` rows alternate
 * `[gate_0, up_0, gate_1, up_1, ...]` (`row 2n = gate n`, `row 2n+1 = up n`), matching
 * `thinkingmachines/Inkling-2-Mini @ fcd43a4` and `llama.cpp` conversion/inkling2.py.
 */
export const INKLING_W13_ROW_LAYOUT = "interleaved_gate_up" as const;
const FORBIDDEN_KEYS = new Set(["__proto__", "constructor", "prototype"]);

function alignUp(n: number, align: number): number {
	return Math.ceil(n / align) * align;
}

// JSON.parse keeps only the last duplicate key. Reject duplicates at every object depth.
function rejectDuplicateKeys(text: string): void {
	const stack: ({ keys: Set<string>; keyNext: boolean } | null)[] = [];
	for (const match of text.matchAll(/"(?:\\[\s\S]|[^"\\])*"|[{}\[\],:]/g)) {
		const token = match[0];
		if (token === "{") stack.push({ keys: new Set(), keyNext: true });
		else if (token === "[") stack.push(null);
		else if (token === "}" || token === "]") stack.pop();
		else {
			const object = stack[stack.length - 1];
			if (object && token === ",") object.keyNext = true;
			else if (object?.keyNext && token.startsWith('"')) {
				const key = JSON.parse(token) as string;
				if (object.keys.has(key)) throw new Error(`Duplicate safetensors JSON key "${key}"`);
				object.keys.add(key);
				object.keyNext = false;
			}
		}
	}
}

/** Parse and strictly validate a `.safetensors` JSON header. */
export function parseSafetensorsHeader(
	headerJsonText: string,
	headerByteLength: number,
	totalFileBytes: number | null = null,
): ParsedSafetensorsHeader {
	if (!Number.isInteger(headerByteLength) || headerByteLength < 2 || headerByteLength > MAX_SAFETENSORS_HEADER_BYTES) {
		throw new RangeError(`Invalid safetensors header length: ${headerByteLength}`);
	}
	if (!headerJsonText.startsWith("{") || new TextEncoder().encode(headerJsonText).byteLength !== headerByteLength) throw new Error("Safetensors JSON must begin with '{' and match its declared UTF-8 header length");
	if (totalFileBytes !== null && (!Number.isSafeInteger(totalFileBytes) || totalFileBytes < 8 + headerByteLength)) throw new RangeError("Invalid safetensors total file length");
	rejectDuplicateKeys(headerJsonText);
	const raw = JSON.parse(headerJsonText);
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
		throw new Error("Safetensors header must be a JSON object");
	}
	const dataBaseOffset = 8 + headerByteLength;
	const metadata: Record<string, string> = {};
	const tensors = new Map<string, SafetensorsTensorEntry>();

	for (const [name, val] of Object.entries(raw)) {
		if (FORBIDDEN_KEYS.has(name)) continue;
		if (name === "__metadata__") {
			if (val === null) continue;
			if (val && typeof val === "object" && !Array.isArray(val)) {
				for (const [mk, mv] of Object.entries(val as Record<string, unknown>)) {
					if (typeof mv !== "string") throw new Error("Safetensors metadata values must be strings");
					if (!FORBIDDEN_KEYS.has(mk)) metadata[mk] = mv;
				}
			} else throw new Error("Safetensors metadata must be a string map");
			continue;
		}
		if (!val || typeof val !== "object" || Array.isArray(val)) {
			throw new Error(`Invalid tensor metadata for "${name}"`);
		}
		const rec = val as { dtype?: unknown; shape?: unknown; data_offsets?: unknown };
		const dtype = rec.dtype as SafetensorsDType;
		const elemBytes = SAFETENSORS_DTYPE_BYTES[dtype];
		if (typeof dtype !== "string" || !Object.hasOwn(SAFETENSORS_DTYPE_BYTES, dtype)) throw new Error(`Unsupported dtype "${String(rec.dtype)}" for tensor "${name}"`);
		if (!Array.isArray(rec.shape)) throw new Error(`Invalid shape for tensor "${name}"`);
		let numel = 1;
		const shape: number[] = [];
		for (const dim of rec.shape) {
			if (typeof dim !== "number" || !Number.isSafeInteger(dim) || dim < 0) {
				throw new RangeError(`Invalid dimension ${String(dim)} in tensor "${name}"`);
			}
			shape.push(dim);
			numel *= dim;
			if (!Number.isSafeInteger(numel)) throw new RangeError(`Unsafe element count for tensor "${name}"`);
		}
		if (!Array.isArray(rec.data_offsets) || rec.data_offsets.length !== 2) {
			throw new Error(`Invalid data_offsets for tensor "${name}"`);
		}
		const [dataStart, dataEnd] = rec.data_offsets as [unknown, unknown];
		if (
			typeof dataStart !== "number" ||
			typeof dataEnd !== "number" ||
			!Number.isSafeInteger(dataStart) ||
			!Number.isSafeInteger(dataEnd) ||
			dataStart < 0 ||
			dataEnd < dataStart
		) {
			throw new RangeError(`Out-of-bounds data_offsets [${String(dataStart)}, ${String(dataEnd)}] for "${name}"`);
		}
		const byteLength = dataEnd - dataStart;
		const expectedBytes = numel * elemBytes;
		if (!Number.isSafeInteger(expectedBytes)) throw new RangeError(`Unsafe tensor byte length for "${name}"`);
		if (byteLength !== expectedBytes) {
			throw new RangeError(
				`Tensor "${name}" byte length ${byteLength} != expected ${expectedBytes} (${dtype} ${JSON.stringify(shape)})`,
			);
		}
		const fileOffset = dataBaseOffset + dataStart;
		if (!Number.isSafeInteger(fileOffset + byteLength)) throw new RangeError(`Unsafe absolute offset for "${name}"`);
		if (totalFileBytes !== null && fileOffset + byteLength > totalFileBytes) {
			throw new RangeError(`Tensor "${name}" exceeds file length ${totalFileBytes}`);
		}
		tensors.set(name, { name, dtype, shape, numel, dataStart, dataEnd, fileOffset, byteLength });
	}
	let end = 0;
	for (const tensor of [...tensors.values()].filter((t) => t.byteLength > 0).sort((a, b) => a.dataStart - b.dataStart)) {
		if (tensor.dataStart !== end) throw new Error(`Overlapping or unindexed safetensors bytes before "${tensor.name}"`);
		end = tensor.dataEnd;
	}
	if ([...tensors.values()].some((t) => t.dataEnd > end) || (totalFileBytes !== null && dataBaseOffset + end !== totalFileBytes)) throw new Error("Safetensors data buffer must be fully indexed without trailing bytes");
	return { headerByteLength, dataBaseOffset, totalFileBytes, metadata, tensors };
}

/** Parse a `.safetensors` header directly from an in-memory buffer. */
export function parseSafetensorsBuffer(bytes: Uint8Array): ParsedSafetensorsHeader {
	if (bytes.byteLength < 10) throw new RangeError("Safetensors buffer too small");
	const dv = new DataView(bytes.buffer, bytes.byteOffset, 8);
	const headerLenBig = dv.getBigUint64(0, true);
	if (headerLenBig > BigInt(MAX_SAFETENSORS_HEADER_BYTES)) {
		throw new RangeError(`Safetensors header length ${headerLenBig} exceeds limit`);
	}
	const headerLen = Number(headerLenBig);
	if (8 + headerLen > bytes.byteLength) {
		throw new RangeError(`Safetensors header (${headerLen} B) truncated by buffer (${bytes.byteLength} B)`);
	}
	const headerText = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes.subarray(8, 8 + headerLen));
	return parseSafetensorsHeader(headerText, headerLen, bytes.byteLength);
}

function abortReason(signal: AbortSignal): unknown {
	return signal.reason !== undefined ? signal.reason : new DOMException("The operation was aborted.", "AbortError");
}

function cancelResponseBody(response: Response, signal?: AbortSignal): void {
	if (response.body && !response.body.locked) {
		void response.body.cancel(signal?.aborted ? abortReason(signal) : undefined).catch(() => {});
	}
}

function awaitWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
	if (!signal) return promise;
	if (signal.aborted) {
		promise.catch(() => {});
		return Promise.reject(abortReason(signal));
	}
	return new Promise<T>((resolve, reject) => {
		let settled = false;
		const onAbort = () => {
			if (settled) return;
			settled = true;
			reject(abortReason(signal));
		};
		signal.addEventListener("abort", onAbort, { once: true });
		promise.then(
			(val) => {
				if (settled) return;
				settled = true;
				signal.removeEventListener("abort", onAbort);
				resolve(val);
			},
			(err) => {
				if (settled) return;
				settled = true;
				signal.removeEventListener("abort", onAbort);
				reject(signal.aborted ? abortReason(signal) : err);
			},
		);
	});
}

/** Read a validated range body without buffering bytes beyond the requested length. Reuses `scratch.subarray(0, count)` when provided and large enough. */
export async function readExactSafetensorsRangeBody(
	response: Response,
	count: number,
	signal?: AbortSignal,
	scratch?: Uint8Array,
): Promise<Uint8Array> {
	if (!Number.isSafeInteger(count) || count < 0) {
		cancelResponseBody(response, signal);
		throw new RangeError(`Invalid safetensors range byte count: ${count}`);
	}
	if (signal?.aborted) {
		cancelResponseBody(response, signal);
		throw abortReason(signal);
	}
	if (!response.body) {
		if (count === 0) return new Uint8Array(0);
		throw new Error("Missing safetensors range body");
	}
	const bytes =
		count === 0
			? new Uint8Array(0)
			: scratch instanceof Uint8Array && scratch.buffer instanceof ArrayBuffer && scratch.byteLength >= count
				? scratch.subarray(0, count)
				: new Uint8Array(count);
	const reader = response.body.getReader();
	let offset = 0;
	let complete = false;
	let cancelled = false;
	let wakeRead: ((err: unknown) => void) | undefined;
	const cancelOnce = () => {
		if (cancelled || complete) return;
		cancelled = true;
		void reader.cancel(signal?.aborted ? abortReason(signal) : undefined).catch(() => {});
	};
	const onAbort = () => {
		cancelOnce();
		const wake = wakeRead;
		wakeRead = undefined;
		wake?.(abortReason(signal!));
	};
	if (signal) {
		if (signal.aborted) {
			cancelOnce();
			try {
				reader.releaseLock();
			} catch {
				// Best-effort lock release.
			}
			throw abortReason(signal);
		}
		signal.addEventListener("abort", onAbort, { once: true });
	}
	try {
		while (true) {
			const next = await new Promise<ReadableStreamReadResult<Uint8Array>>((resolve, reject) => {
				if (signal?.aborted) {
					reject(abortReason(signal));
					return;
				}
				wakeRead = reject;
				reader.read().then(
					(res) => {
						wakeRead = undefined;
						resolve(res);
					},
					(err) => {
						wakeRead = undefined;
						reject(signal?.aborted ? abortReason(signal) : err);
					},
				);
			});
			if (signal?.aborted) throw abortReason(signal);
			if (next.done) {
				complete = true;
				break;
			}
			const chunk = next.value;
			if (!chunk || chunk.byteLength === 0) continue;
			if (chunk.byteLength > count - offset) throw new Error("Safetensors range body exceeds requested bytes");
			bytes.set(chunk, offset);
			offset += chunk.byteLength;
		}
		if (offset !== count) throw new Error(`Safetensors range body truncated: got ${offset}, expected ${count}`);
	} finally {
		signal?.removeEventListener("abort", onAbort);
		wakeRead = undefined;
		if (!complete) cancelOnce();
		try {
			reader.releaseLock();
		} catch {
			// Best-effort lock release; never mask primary abort or stream error.
		}
	}
	return bytes;
}

/** Read exactly one inclusive byte range, optionally pinned to the file size from its header. */
export async function fetchExactRange(
	url: string,
	start: number,
	end: number,
	doFetch: typeof fetch,
	expectedTotal?: number | null,
	signal?: AbortSignal,
	scratch?: Uint8Array,
): Promise<{ bytes: Uint8Array; total: number }> {
	if (typeof url !== "string" || url.trim().length === 0) {
		throw new RangeError("Safetensors URL must be a non-empty string");
	}
	if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || !Number.isSafeInteger(end - start + 1) || start < 0 || end < start) {
		throw new RangeError("Invalid safetensors byte range");
	}
	if (expectedTotal != null && (!Number.isSafeInteger(expectedTotal) || expectedTotal < 0)) {
		throw new RangeError(`Invalid safetensors expected total length: ${expectedTotal}`);
	}
	if (signal?.aborted) throw abortReason(signal);
	let gotResponse = false;
	const fetchP = new Promise<Response>((resolve, reject) => {
		try {
			doFetch(url, {
				headers: { range: `bytes=${start}-${end}` },
				...(signal ? { signal } : {}),
			}).then(resolve, reject);
		} catch (err) {
			reject(err);
		}
	});
	fetchP.then(
		(lateRes) => {
			if (!gotResponse && signal?.aborted) cancelResponseBody(lateRes, signal);
		},
		() => {},
	);
	const response = await awaitWithAbort(fetchP, signal);
	gotResponse = true;
	let bodyConsumed = false;
	try {
		if (signal?.aborted) throw abortReason(signal);
		if (response.status !== 206) throw new Error(`Safetensors requires HTTP206 Range support (got HTTP ${response.status})`);
		const match = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(response.headers.get("content-range") ?? "");
		const first = Number(match?.[1]), last = Number(match?.[2]), total = Number(match?.[3]);
		if (!match || ![first, last, total].every(Number.isSafeInteger) || first !== start || last !== end || total <= end || (expectedTotal != null && total !== expectedTotal)) {
			throw new Error("Safetensors Content-Range does not match the requested interval or file length");
		}
		const count = end - start + 1;
		const length = response.headers.get("content-length");
		const trimmedLength = length?.trim() ?? null;
		if (trimmedLength !== null && (!/^\d+$/.test(trimmedLength) || Number(trimmedLength) !== count)) {
			throw new Error("Safetensors Content-Length does not match requested bytes");
		}
		bodyConsumed = true;
		const bytes = await readExactSafetensorsRangeBody(response, count, signal, scratch);
		return { bytes, total };
	} catch (error) {
		// A reader already handled cleanup if body consumption started.
		if (!bodyConsumed) cancelResponseBody(response, signal);
		throw error;
	}
}

/**
 * Fetch ONLY the 8-byte length prefix + JSON header of a remote `.safetensors` file
 * via two tiny HTTP 206 Range requests (~148 KB out of 19.53 GB for Inkling 2 Mini).
 */
export async function fetchSafetensorsHeader(
	url: string,
	opts: { fetchFn?: typeof fetch; signal?: AbortSignal } = {},
): Promise<ParsedSafetensorsHeader> {
	if (opts.signal?.aborted) throw abortReason(opts.signal);
	const doFetch = opts.fetchFn ?? fetch;
	const { bytes: buf0, total } = await fetchExactRange(url, 0, 7, doFetch, null, opts.signal);
	const headerLenBig = new DataView(buf0.buffer, buf0.byteOffset, 8).getBigUint64(0, true);
	if (headerLenBig < 2n || headerLenBig > BigInt(MAX_SAFETENSORS_HEADER_BYTES)) {
		throw new RangeError(`Invalid remote safetensors header length ${headerLenBig}`);
	}
	const headerLen = Number(headerLenBig);
	if (8 + headerLen > total) {
		throw new RangeError(`Remote safetensors header (${headerLen} B) exceeds total file length (${total} B)`);
	}
	const { bytes: headerBytes } = await fetchExactRange(url, 8, 8 + headerLen - 1, doFetch, total, opts.signal);
	if (opts.signal?.aborted) throw abortReason(opts.signal);
	return parseSafetensorsHeader(new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(headerBytes), headerLen, total);
}

/** Stream one tensor's raw bytes from a remote `.safetensors` file via HTTP 206 Range. */
export async function fetchSafetensorsTensor(
	url: string,
	header: ParsedSafetensorsHeader,
	tensorName: string,
	opts: { fetchFn?: typeof fetch; signal?: AbortSignal; scratch?: Uint8Array } = {},
): Promise<{ entry: SafetensorsTensorEntry; bytes: Uint8Array }> {
	if (opts.signal?.aborted) throw abortReason(opts.signal);
	const entry = header.tensors.get(tensorName);
	if (!entry) throw new Error(`Tensor "${tensorName}" not found in safetensors header`);
	if (
		!Number.isSafeInteger(entry.fileOffset) ||
		entry.fileOffset < 0 ||
		!Number.isSafeInteger(entry.byteLength) ||
		entry.byteLength < 0 ||
		!Number.isSafeInteger(entry.fileOffset + entry.byteLength) ||
		(header.totalFileBytes != null && entry.fileOffset + entry.byteLength > header.totalFileBytes)
	) {
		throw new RangeError(`Tensor "${tensorName}" byte range exceeds safetensors file length`);
	}
	if (entry.byteLength === 0) return { entry, bytes: new Uint8Array(0) };
	const doFetch = opts.fetchFn ?? fetch;
	const end = entry.fileOffset + entry.byteLength - 1;
	const { bytes } = await fetchExactRange(url, entry.fileOffset, end, doFetch, header.totalFileBytes, opts.signal, opts.scratch);
	return { entry, bytes };
}

/** Parse Inkling 2 Mini `hf_quant_config.json` expert precision map (`layer -> "nvfp4" | "mxfp8"`). */
export function parseInklingQuantConfig(json: unknown): Map<number, "nvfp4" | "mxfp8"> {
	if (!json || typeof json !== "object") throw new Error("Invalid hf_quant_config.json");
	const rec = json as { quant_method?: unknown; model?: { parameter_groups?: unknown[] } };
	if (rec.quant_method !== "inkling2") {
		throw new Error(`Unexpected quant_method "${String(rec.quant_method)}" (expected "inkling2")`);
	}
	const modes = new Map<number, "nvfp4" | "mxfp8">();
	for (const grp of rec.model?.parameter_groups ?? []) {
		const g = grp as { weight_transform?: string; tensors?: string[] };
		const mode =
			g.weight_transform === "nvfp4_nearest"
				? "nvfp4"
				: g.weight_transform === "mxfp8_nearest"
					? "mxfp8"
					: null;
		if (!mode) continue;
		for (const name of g.tensors ?? []) {
			const m = /layers\.(\d+)\./.exec(name);
			if (!m) continue;
			const layer = Number(m[1]);
			const prev = modes.get(layer);
			if (prev && prev !== mode) throw new Error(`Layer ${layer} mixes expert precision (${prev} vs ${mode})`);
			modes.set(layer, mode);
		}
	}
	return modes;
}

/**
 * Plan 256-byte-aligned multi-GPUBuffer banks for a filtered subset of safetensors entries
 * (e.g. `includePrefixes: ["model.llm."]` skips the 0.64 GB vision tower for text inference).
 */
export function planSafetensorsGpuBanks(
	header: ParsedSafetensorsHeader,
	opts: {
		includePrefixes?: string[];
		excludePrefixes?: string[];
		/** Tensors to leave out of the GPU banks by exact name test (e.g. weights the caller streams elsewhere). */
		exclude?: (name: string) => boolean;
		maxBufferBytes: number;
		alignBytes?: number;
		/**
		 * Tensors to plan after all others, in banks of their own, so a caller can destroy those banks once the
		 * tensors are no longer needed (e.g. BF16 sources that were re-quantized on the GPU).
		 */
		placeLast?: (name: string) => boolean;
	},
): GpuBankPlan {
	const alignBytes = opts.alignBytes ?? 256;
	if (!Number.isSafeInteger(alignBytes) || alignBytes < 4 || (BigInt(alignBytes) & (BigInt(alignBytes) - 1n)) !== 0n) {
		throw new RangeError(`alignBytes must be a power of 2 >= 4 (got ${alignBytes})`);
	}
	if (!Number.isSafeInteger(opts.maxBufferBytes) || opts.maxBufferBytes < alignBytes) {
		throw new RangeError(`maxBufferBytes (${opts.maxBufferBytes}) must be >= alignBytes (${alignBytes})`);
	}
	const inc = opts.includePrefixes ?? [];
	const exc = opts.excludePrefixes ?? [];
	const selected: SafetensorsTensorEntry[] = [];
	let skippedCount = 0;
	let skippedBytes = 0;

	for (const entry of header.tensors.values()) {
		const keep =
			(inc.length === 0 || inc.some((p) => entry.name.startsWith(p))) &&
			!exc.some((p) => entry.name.startsWith(p)) &&
			!(opts.exclude?.(entry.name) ?? false);
		if (keep) {
			selected.push(entry);
		} else {
			skippedCount++;
			skippedBytes += entry.byteLength;
		}
	}
	// Preserve file offset order so sequential HTTP 206 streaming coalesces contiguous ranges.
	selected.sort((a, b) => a.fileOffset - b.fileOffset);
	const placeLast = opts.placeLast;
	if (placeLast) {
		const first = selected.filter((t) => !placeLast(t.name));
		const last = selected.filter((t) => placeLast(t.name));
		selected.length = 0;
		selected.push(...first, ...last);
	}

	const banks: { bankIndex: number; byteLength: number; slices: GpuBankSlice[] }[] = [];
	const byName = new Map<string, GpuBankSlice>();
	let includedBytes = 0;
	let paddedGpuBytes = 0;
	let curBank: { bankIndex: number; byteLength: number; slices: GpuBankSlice[] } | null = null;

	let inLastGroup = false;
	for (const t of selected) {
		if (placeLast && !inLastGroup && placeLast(t.name)) {
			inLastGroup = true;
			curBank = null; // late tensors never share a bank with the rest
		}
		const alignedLen = Math.max(alignBytes, alignUp(t.byteLength, alignBytes));
		if (alignedLen > opts.maxBufferBytes) {
			throw new RangeError(`Tensor "${t.name}" (${alignedLen} B aligned) exceeds maxBufferBytes (${opts.maxBufferBytes} B)`);
		}
		if (!curBank || curBank.byteLength + alignedLen > opts.maxBufferBytes) {
			curBank = { bankIndex: banks.length, byteLength: 0, slices: [] };
			banks.push(curBank);
		}
		const slice: GpuBankSlice = {
			name: t.name,
			dtype: t.dtype,
			shape: t.shape,
			fileOffset: t.fileOffset,
			byteLength: t.byteLength,
			bankIndex: curBank.bankIndex,
			bankOffset: curBank.byteLength,
		};
		curBank.slices.push(slice);
		curBank.byteLength += alignedLen;
		byName.set(t.name, slice);
		includedBytes += t.byteLength;
		paddedGpuBytes += alignedLen;
		if (!Number.isSafeInteger(paddedGpuBytes)) throw new RangeError("GPU bank plan exceeds safe total byte accounting");
	}

	return {
		maxBufferBytes: opts.maxBufferBytes,
		alignBytes,
		includedCount: selected.length,
		skippedCount,
		includedBytes,
		skippedBytes,
		paddedGpuBytes,
		banks,
		byName,
	};
}

const _f32Tmp = new Float32Array(1);
const _u32Tmp = new Uint32Array(_f32Tmp.buffer);

/** Round a single JS number to IEEE-754 BF16 (round-to-nearest-even) and return it as F32. */
export function roundToBf16AsF32(x: number): number {
	_f32Tmp[0] = x;
	const u = _u32Tmp[0]!;
	if ((u & 0x7f800000) === 0x7f800000) return x; // NaN / Inf
	const lsb = (u >>> 16) & 1;
	const rounded = (u + 0x7fff + lsb) & 0xffff0000;
	_u32Tmp[0] = rounded >>> 0;
	return _f32Tmp[0]!;
}

/** Decode raw little-endian BF16 bytes into a Float32Array. */
export function decodeBf16ToF32(bytes: Uint8Array): Float32Array {
	if (bytes.byteLength % 2 !== 0) throw new RangeError("BF16 byte length must be even");
	const n = bytes.byteLength >>> 1;
	const out = new Float32Array(n);
	const outU32 = new Uint32Array(out.buffer);
	const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	for (let i = 0; i < n; i++) {
		outU32[i] = dv.getUint16(i * 2, true) << 16;
	}
	return out;
}

/** Encode a Float32Array into packed little-endian BF16 bytes (round-to-nearest-even). */
export function encodeF32ToBf16(src: Float32Array): Uint8Array {
	const out = new Uint8Array(src.length * 2);
	const dv = new DataView(out.buffer);
	const u32 = new Uint32Array(src.buffer, src.byteOffset, src.length);
	for (let i = 0; i < src.length; i++) {
		const u = u32[i]!;
		const bf16 =
			(u & 0x7f800000) === 0x7f800000
				? ((u >>> 16) | ((u & 0xffff) !== 0 ? 1 : 0)) & 0xffff
				: ((u + 0x7fff + ((u >>> 16) & 1)) >>> 16) & 0xffff;
		dv.setUint16(i * 2, bf16, true);
	}
	return out;
}

/**
 * Interleave raw published Inkling 2 Mini cross-pass queries into `[numLoopLayers, 4, hiddenSize]`
 * (`[Q, K, V, MLP]` per loop layer), matching `inkling2_mini/loader.py`:
 *   q, mlp = middle_cycle_cross_pass_queries[0::2], [1::2]
 *   k, v   = middle_cycle_cross_pass_kv_queries[0::2], [1::2]
 */
export function extractInklingMessageQueries(
	crossPassQueries: Float32Array,
	crossPassKvQueries: Float32Array,
	numLoopLayers: number,
	hiddenSize: number,
): Float32Array {
	if (!Number.isSafeInteger(numLoopLayers) || numLoopLayers < 0 || !Number.isSafeInteger(hiddenSize) || hiddenSize < 0) {
		throw new RangeError(`Invalid cross-pass query dimensions (${numLoopLayers}, ${hiddenSize})`);
	}
	const expected = 2 * numLoopLayers * hiddenSize;
	if (crossPassQueries.length !== expected || crossPassKvQueries.length !== expected) {
		throw new RangeError(
			`Expected ${expected} floats per cross-pass query tensor, got ${crossPassQueries.length} and ${crossPassKvQueries.length}`,
		);
	}
	const out = new Float32Array(numLoopLayers * 4 * hiddenSize);
	for (let j = 0; j < numLoopLayers; j++) {
		const qOff = 2 * j * hiddenSize;
		const mlpOff = (2 * j + 1) * hiddenSize;
		const kOff = 2 * j * hiddenSize;
		const vOff = (2 * j + 1) * hiddenSize;
		const dst = j * 4 * hiddenSize;
		out.set(crossPassQueries.subarray(qOff, qOff + hiddenSize), dst);
		out.set(crossPassKvQueries.subarray(kOff, kOff + hiddenSize), dst + hiddenSize);
		out.set(crossPassKvQueries.subarray(vOff, vOff + hiddenSize), dst + 2 * hiddenSize);
		out.set(crossPassQueries.subarray(mlpOff, mlpOff + hiddenSize), dst + 3 * hiddenSize);
	}
	return out;
}

