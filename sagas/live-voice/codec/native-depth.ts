// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Greedy DepthTransformer.decode_step from recipe/duplex_training.py. The engine
// already returns the last hidden state on the CPU. Keep all eight steps there.
import { packNativeWeights } from "./native-matvec.ts";
import { parseSafetensorsBuffer } from "../../../inference/loader/safetensors.ts";

const BOOKS = 8, VOCAB = 2048, HEADS = 4;

// Gaussian CDF (Abramowitz & Stegun 26.2.17) for PyTorch's default GELU.
function gelu(x: number) {
	const t = 1 / (1 + 0.2316419 * Math.abs(x));
	const tail = 0.3989422804014327 * Math.exp(-0.5 * x * x) * t *
		(0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
	return x * (x < 0 ? tail : 1 - tail);
}

/** Load the FP32 depth.* subset of heads.pt. Keep the underlying bytes immutable. */
export function createNativeDepth(bytes: Uint8Array) {
	const { tensors, metadata } = parseSafetensorsBuffer(bytes);
	const packed = packNativeWeights(bytes);
	if (packed) bytes = packed.bytes;
	const [dim, hidden] = tensors.get("depth.in_proj.weight")?.shape ?? [];
	if (metadata.heads !== String(HEADS) || !dim || dim % HEADS || !hidden) {
		throw new Error("Expected a four-head native depth checkpoint");
	}
	function read(name: string, ...shape: number[]) {
		const key = "depth." + name, t = tensors.get(key);
		if (!t || t.dtype !== "F32" || t.shape.length !== shape.length || shape.some((n, i) => n !== t.shape[i])) {
			throw new Error(`Expected FP32 ${key} [${shape}]`);
		}
		tensors.delete(key);
		const offset = bytes.byteOffset + t.fileOffset;
		const a = offset % 4 === 0 ? new Float32Array(bytes.buffer, offset, t.numel)
			: new Float32Array(new Uint8Array(bytes.subarray(t.fileOffset, t.fileOffset + t.byteLength)).buffer);
		if (!a.every(Number.isFinite)) throw new Error(`Non-finite ${key}`);
		return a;
	}
	function linear(name: string, rows: number, cols: number, sep = ".") {
		const w = read(name + sep + "weight", rows, cols), b = read(name + sep + "bias", rows);
		const run = packed?.linear(w, b, rows, cols);
		if (run) return run;
		return (input: Float32Array, out: Float32Array, residual = false) => {
			// All outputs are multiples of four (dim, 3*dim, 4*dim or VOCAB).
			// Share each input load across four independent dot products.
			for (let i = 0; i < rows; i += 4) {
				let s0 = b[i], s1 = b[i + 1], s2 = b[i + 2], s3 = b[i + 3];
				for (let j = 0, k = i * cols; j < cols; j++, k++) {
					const v = input[j];
					s0 += v * w[k];
					s1 += v * w[k + cols];
					s2 += v * w[k + 2 * cols];
					s3 += v * w[k + 3 * cols];
				}
				out[i] = residual ? out[i] + s0 : s0;
				out[i + 1] = residual ? out[i + 1] + s1 : s1;
				out[i + 2] = residual ? out[i + 2] + s2 : s2;
				out[i + 3] = residual ? out[i + 3] + s3 : s3;
			}
		};
	}
	const project = linear("in_proj", dim, hidden), embed = read("embed.weight", VOCAB, dim);
	const x = new Float32Array(dim), normed = new Float32Array(dim), qkv = new Float32Array(3 * dim);
	const attended = new Float32Array(dim), ff = new Float32Array(4 * dim), scores = new Float32Array(VOCAB);
	const width = dim / HEADS, scale = 1 / Math.sqrt(width), attention = new Float32Array(BOOKS);
	function norm(name: string) {
		const w = read(name + ".weight", dim), b = read(name + ".bias", dim);
		return () => {
			let mean = 0, variance = 0;
			for (let j = 0; j < dim; j++) mean += x[j];
			mean /= dim;
			for (let j = 0; j < dim; j++) variance += (x[j] - mean) ** 2;
			const inv = 1 / Math.sqrt(variance / dim + 1e-5);
			for (let j = 0; j < dim; j++) normed[j] = (x[j] - mean) * inv * w[j] + b[j];
		};
	}
	function block(name: string) {
		const norm1 = norm(name + ".norm1"), norm2 = norm(name + ".norm2");
		const input = linear(name + ".attn.in_proj", 3 * dim, dim, "_");
		const output = linear(name + ".attn.out_proj", dim, dim);
		const up = linear(name + ".mlp.0", 4 * dim, dim), down = linear(name + ".mlp.2", dim, 4 * dim);
		const keys = new Float32Array(BOOKS * dim), values = new Float32Array(BOOKS * dim);
		return (book: number) => {
			norm1();
			input(normed, qkv);
			// Each row starts at book zero and overwrites the prefix before reading it.
			for (let j = 0; j < dim; j++) {
				keys[book * dim + j] = qkv[dim + j];
				values[book * dim + j] = qkv[2 * dim + j];
			}
			for (let h = 0; h < dim; h += width) {
				let max = -Infinity, total = 0;
				for (let t = 0; t <= book; t++) {
					let dot = 0;
					for (let j = h; j < h + width; j++) dot += qkv[j] * keys[t * dim + j];
					attention[t] = dot * scale;
					max = Math.max(max, attention[t]);
				}
				for (let t = 0; t <= book; t++) {
					attention[t] = Math.exp(attention[t] - max);
					total += attention[t];
				}
				for (let j = h; j < h + width; j++) {
					let sum = 0;
					for (let t = 0; t <= book; t++) sum += attention[t] * values[t * dim + j];
					attended[j] = sum / total;
				}
			}
			output(attended, x, true);
			norm2();
			up(normed, ff);
			for (let j = 0; j < ff.length; j++) ff[j] = gelu(ff[j]);
			down(ff, x, true);
		};
	}
	const blocks = [block("blocks.0")];
	while (tensors.has(`depth.blocks.${blocks.length}.norm1.weight`)) blocks.push(block("blocks." + blocks.length));
	const heads = Array.from({ length: BOOKS }, (_, i) => linear("heads." + i, VOCAB, dim));
	if (tensors.size) throw new Error(`Unexpected depth tensor ${tensors.keys().next().value}`);

	/** One 80 ms row. Optional book-major [8, 2048] logits support parity checks. */
	function decodeRow(state: Float32Array, logits?: Float32Array): Uint32Array {
		if (!(state instanceof Float32Array) || state.length !== hidden || !state.every(Number.isFinite)) {
			throw new Error(`Expected ${hidden} finite FP32 hidden values`);
		}
		if (logits !== undefined && (!(logits instanceof Float32Array) || logits.length !== BOOKS * VOCAB)) {
			throw new Error("Expected 8 × 2048 FP32 logits");
		}
		const codes = new Uint32Array(BOOKS);
		project(state, x);
		for (let i = 0; i < BOOKS; i++) {
			if (i) {
				const offset = codes[i - 1] * dim;
				for (let j = 0; j < dim; j++) x[j] = embed[offset + j];
			}
			for (const step of blocks) step(i);
			heads[i](x, scores);
			let best = 0;
			for (let j = 0; j < VOCAB; j++) {
				if (!Number.isFinite(scores[j])) throw new Error("Non-finite depth logits");
				if (scores[j] > scores[best]) best = j;
			}
			codes[i] = best;
			logits?.set(scores, i * VOCAB);
		}
		return codes;
	}
	/** Read one code vector without exposing a writable view of the weights. */
	function copyBookEmbedding(code: number, out: Float32Array) {
		if (!Number.isInteger(code) || code < 0 || code >= VOCAB ||
			!(out instanceof Float32Array) || out.length !== dim)
			throw new RangeError("Invalid depth code or embedding width");
		out.set(embed.subarray(code * out.length, (code + 1) * out.length));
	}
	return { hidden, decodeRow, copyBookEmbedding };
}
