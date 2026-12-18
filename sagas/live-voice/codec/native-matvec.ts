// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors

// Keep synchronous setup in the worker. Both modules use wat2wasm (wabt 1.0.39).
// The original SIMD fallback comes from native-matvec.wat at 2e7e0f46.
const kernel = "AGFzbQEAAAABCAFgBH9/f38AAwIBAAUDAQACBxECBm1lbW9yeQIABGdlbXYAAAqPAwGMAwIDfwl7QQAhBEGAgAQgA0ECdGohBQNAIAH9XQMA/V8hCCAB/V0DCP1fIQkgAf1dAxD9XyEKIAH9XQMY/V8hCyAB/V0DIP1fIQwgAf1dAyj9XyENIAH9XQMw/V8hDiAB/V0DOP1fIQ9BgIAEIQYDQCAGKgIAu/0UIQcgCCAHIAD9XQMA/V/98gH98AEhCCAJIAcgAP1dAwj9X/3yAf3wASEJIAogByAA/V0DEP1f/fIB/fABIQogCyAHIAD9XQMY/V/98gH98AEhCyAMIAcgAP1dAyD9X/3yAf3wASEMIA0gByAA/V0DKP1f/fIB/fABIQ0gDiAHIAD9XQMw/V/98gH98AEhDiAPIAcgAP1dAzj9X/3yAf3wASEPIABBwABqIQAgBkEEaiEGIAYgBUkNAAsgBCAI/QsEACAEIAn9CwQQIAQgCv0LBCAgBCAL/QsEMCAEIAz9CwRAIAQgDf0LBFAgBCAO/QsEYCAEIA/9CwRwIAFBwABqIQEgBEGAAWohBCAEIAJBA3RJDQALCw==";
// Build native-matvec.wat with --enable-relaxed-simd for the fused module.
// Both factors are promoted from FP32. Every finite product is exact in FP64,
// so fusing the addition preserves all rounding in the original order.
const fused = "AGFzbQEAAAABCAFgBH9/f38AAwIBAAUDAQACBxECBm1lbW9yeQIABGdlbXYAAAr3AgH0AgIDfwl7QQAhBEGAgAQgA0ECdGohBQNAIAH9XQMA/V8hCCAB/V0DCP1fIQkgAf1dAxD9XyEKIAH9XQMY/V8hCyAB/V0DIP1fIQwgAf1dAyj9XyENIAH9XQMw/V8hDiAB/V0DOP1fIQ9BgIAEIQYDQCAGKgIAu/0UIQcgByAA/V0DAP1fIAj9hwIhCCAHIAD9XQMI/V8gCf2HAiEJIAcgAP1dAxD9XyAK/YcCIQogByAA/V0DGP1fIAv9hwIhCyAHIAD9XQMg/V8gDP2HAiEMIAcgAP1dAyj9XyAN/YcCIQ0gByAA/V0DMP1fIA79hwIhDiAHIAD9XQM4/V8gD/2HAiEPIABBwABqIQAgBkEEaiEGIAYgBUkNAAsgBCAI/QsEACAEIAn9CwQQIAQgCv0LBCAgBCAL/QsEMCAEIAz9CwRAIAQgDf0LBFAgBCAO/QsEYCAEIA/9CwRwIAFBwABqIQEgBEGAAWohBCAEIAJBA3RJDQALCw==";
type Row = Float32Array;

function instantiate(size: number) {
	try {
		const code = (src: string) => Uint8Array.from(atob(src), c => c.charCodeAt(0));
		let module: WebAssembly.Module;
		try { module = new WebAssembly.Module(code(fused)); }
		catch { module = new WebAssembly.Module(code(kernel)); }
		const { memory, gemv } = new WebAssembly.Instance(module).exports as {
			memory: WebAssembly.Memory;
			gemv: (weights: number, bias: number, rows: number, cols: number) => void;
		};
		// First two pages hold results and input. Page three is zero bias.
		memory.grow(1 + Math.ceil(size / 65536));
		return { memory, gemv };
	} catch {
		// SIMD unavailable, WebAssembly blocked by page policy, or insufficient memory.
		return undefined;
	}
}

/** Retain one private copy of the adapter. Only dense matrices change layout. */
export function packNativeWeights(source: Uint8Array) {
	const storage = allocateNativeWeights(source.byteLength);
	if (storage) storage.bytes.set(source);
	return storage;
}

/** Decode directly into the SIMD buffer when the on-disk format differs. */
export function allocateNativeWeights(size: number) {
	if (!Number.isSafeInteger(size) || size < 0) throw new RangeError("Invalid native weight size");
	const instance = instantiate(size);
	if (!instance) return undefined;
	const { memory, gemv } = instance;
	const bytes = new Uint8Array(memory.buffer, 3 * 65536, size);

	function linear(w: Row, b: Row | null, rows: number, cols: number) {
		// Unaligned safetensors use the caller's existing aligned copy and scalar loop.
		if (!rows || !cols || rows % 16 || rows > 8192 || cols > 16384 ||
			w.buffer !== memory.buffer || (b && b.buffer !== memory.buffer)) return undefined;
		const tile = new Float32Array(16 * cols);
		for (let base = 0; base < w.length; base += tile.length) {
			for (let j = 0; j < cols; j++) for (let i = 0; i < 16; i++)
				tile[j * 16 + i] = w[base + i * cols + j]!;
			w.set(tile, base);
		}
		const input = new Float32Array(memory.buffer, 65536, cols);
		const sums = new Float64Array(memory.buffer, 0, rows);
		return (x: Row, out: Row, residual = false) => {
			if (x.length !== cols || out.length !== rows) throw new RangeError("Invalid native vector size");
			input.set(x);
			gemv(w.byteOffset, b?.byteOffset ?? 131072, rows, cols);
			// Preserve JavaScript's final FP64 residual addition before rounding once.
			if (residual) for (let i = 0; i < rows; i++) out[i] = out[i]! + sums[i]!;
			else out.set(sums);
			return out;
		};
	}
	return { bytes, linear };
}
