// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Continuous speech inputs for frozen Inkling 2 Mini (pack_48e9bc03dffd).
import { parseSafetensorsBuffer } from "../../../inference/loader/safetensors.ts";
import { fromF16Bits } from "../../../inference/webgpu/q4.ts";
import { allocateNativeWeights } from "./native-matvec.ts";

type Row = Float32Array;
const INPUT = 4 * 620, WIDTH = 1024, OUTPUT = 2304, VOCAB = 2800;
const CLASSES = VOCAB + 1, PAD = 16 - CLASSES % 16;

function check(x: Row, size: number) {
	if (!(x instanceof Float32Array) || x.length !== size || !x.every(Number.isFinite))
		throw new RangeError(`Expected ${size} finite floats`);
}

// Same erf GELU as native-rows.ts (Abramowitz & Stegun 7.1.26).
function gelu(x: number) {
	const a = Math.abs(x) * Math.SQRT1_2, t = 1 / (1 + 0.3275911 * a);
	const p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
	const tail = 0.5 * p * Math.exp(-a * a);
	return x * (x < 0 ? tail : 1 - tail);
}

/**
 * Pass authenticated F16 weights and the raw embedding rows in config.sub_inkling_ids
 * order (no blank). Each step accepts four consecutive, time-major encoder frames.
 * The caller owns encoder lookahead, masking and final padding. Reset between utterances.
 */
export function createManifoldProjector(weights: Uint8Array, subEmbeddings: Row) {
	const { tensors, dataBaseOffset } = parseSafetensorsBuffer(weights);
	const count = 17_253_458;
	if (weights.byteLength - dataBaseOffset !== 2 * count || tensors.size !== 36)
		throw new Error("Expected the F16 manifold projector");
	check(subEmbeddings, VOCAB * OUTPUT);
	// One private F32 allocation, including zero padding to a 16-row SIMD tile.
	const size = count + PAD * (WIDTH + 1) + VOCAB * OUTPUT;
	const packed = allocateNativeWeights(4 * size);
	const arena = packed ? new Float32Array(packed.bytes.buffer, packed.bytes.byteOffset, size) : new Float32Array(size);
	let cursor = 0;
	function take(n: number) {
		const start = cursor;
		cursor += n;
		return arena.subarray(start, cursor);
	}
	const data = new DataView(weights.buffer, weights.byteOffset, weights.byteLength);
	const half = Float32Array.from({ length: 65536 }, (_, i) => fromF16Bits(i));
	function tensor(key: string, shape: number[], pad = 0) {
		const t = tensors.get(key);
		if (!t || t.dtype !== "F16" || t.shape.length !== shape.length || !shape.every((n, i) => n === t.shape[i]))
			throw new Error("Missing or incompatible manifold tensor " + key);
		tensors.delete(key);
		const y = take(t.numel + pad);
		for (let i = 0; i < t.numel; i++) {
			const v = half[data.getUint16(t.fileOffset + 2 * i, true)]!;
			if (!Number.isFinite(v)) throw new RangeError("Nonfinite manifold tensor " + key);
			y[i] = v;
		}
		return y;
	}
	function matvec(w: Row, b: Row | null, rows: number, cols: number) {
		const run = packed?.linear(w, b, rows, cols);
		if (run) return (x: Row) => run(x, new Float32Array(rows));
		return (x: Row) => {
			const y = new Float32Array(rows);
			for (let i = 0, k = 0; i < rows; i++) {
				let s = b ? b[i]! : 0;
				for (let j = 0; j < cols; j++) s += x[j]! * w[k++]!;
				y[i] = s;
			}
			return y;
		};
	}
	function linear(key: string, cols: number, rows: number, pad = 0) {
		return matvec(tensor(key + ".weight", [rows, cols], pad * cols), tensor(key + ".bias", [rows], pad), rows + pad, cols);
	}
	function norm(key: string, n: number) {
		const w = tensor(key + ".weight", [n]), b = tensor(key + ".bias", [n]);
		return (x: Row) => {
			let sum = 0, ss = 0;
			for (const v of x) sum += v;
			const mean = sum / n;
			for (const v of x) ss += (v - mean) ** 2;
			const scale = 1 / Math.sqrt(ss / n + 1e-5);
			return x.map((v, i) => (v - mean) * scale * w[i]! + b[i]!);
		};
	}
	const inputNorm = norm("in_norm", INPUT), project = linear("in_proj", INPUT, WIDTH);
	const blocks = Array.from({ length: 3 }, (_, i) => {
		const key = "blocks." + i, normalize = norm(key + ".norm", WIDTH);
		const kernel = tensor(key + ".dw.weight", [WIDTH, 1, 5]), bias = tensor(key + ".dw.bias", [WIDTH]);
		const up = linear(key + ".pw1", WIDTH, 2 * WIDTH), down = linear(key + ".pw2", WIDTH, WIDTH);
		const history: Row[] = Array.from({ length: 4 }, () => new Float32Array(WIDTH));
		return { normalize, history, run(x: Row, frame: Row) {
			const y = new Float32Array(WIDTH);
			for (let c = 0; c < WIDTH; c++) {
				let v = bias[c]!;
				for (let k = 0; k < 4; k++) v += kernel[5 * c + k]! * history[k]![c]!;
				y[c] = v + kernel[5 * c + 4]! * frame[c]!;
			}
			const pair = up(y);
			for (let c = 0; c < WIDTH; c++) {
				const b = pair[WIDTH + c]!;
				y[c] = pair[c]! * (b / (1 + Math.exp(-b)));
			}
			const out = down(y);
			for (let c = 0; c < WIDTH; c++) out[c] = x[c]! + out[c]!;
			return out;
		} };
	});
	const outputNorm = norm("out_norm", WIDTH);
	const lex = linear("lex_head", WIDTH, CLASSES, PAD), prosody = linear("prosody_head", WIDTH, OUTPUT);
	const blank = tensor("e_blank", [1, OUTPUT]);
	const tau = Math.max(0.25, Math.min(4, Math.exp(tensor("log_tau", [])[0]!)));
	const table = take(VOCAB * OUTPUT);
	for (let i = 0; i < VOCAB; i++) for (let j = 0; j < OUTPUT; j++)
		table[j * VOCAB + i] = subEmbeddings[i * OUTPUT + j]!;
	const mix = matvec(table, null, OUTPUT, VOCAB);
	if (cursor !== size || tensors.size) throw new Error("Unexpected manifold weights");
	return {
		step(input: Row) {
			check(input, INPUT);
			let x: Row = project(inputNorm(input)).map(gelu);
			const frames: Row[] = [];
			for (const block of blocks) {
				const frame = block.normalize(x);
				frames.push(frame);
				x = block.run(x, frame);
			}
			const h = outputNorm(x);
			// Class zero is learned silence. Never include tile padding in softmax.
			const p = lex(h).subarray(0, CLASSES);
			let max = -Infinity, sum = 0;
			for (const v of p) max = Math.max(max, v);
			for (let i = 0; i < CLASSES; i++) sum += p[i] = Math.exp((p[i]! - max) / tau);
			for (let i = 0; i < CLASSES; i++) p[i] = p[i]! / sum;
			const z = mix(p.subarray(1)), r = prosody(h);
			for (let i = 0; i < OUTPUT; i++) z[i] = z[i]! + p[0]! * blank[i]! + r[i]!;
			check(z, OUTPUT);
			// A rejected row must not move any of the three histories.
			blocks.forEach(({ history }, i) => {
				history.shift();
				history.push(frames[i]!);
			});
			return z;
		},
		reset() {
			for (const { history } of blocks) for (const row of history) row.fill(0);
		},
	};
}
