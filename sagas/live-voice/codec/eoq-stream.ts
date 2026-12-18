// SPDX-License-Identifier: MIT
// EoQ v1, pack_4ecd2a238744. One independent binary logit per output.
// This model scores observed audio. It has no authority to send or play a turn.
import { parseSafetensorsBuffer } from "../../../inference/loader/safetensors.ts";
import { f16BitsToFloat } from "../../../inference/webgpu/inkling-prefill.ts";
import { allocateNativeWeights } from "./native-matvec.ts";

const digest = "ff28fc1cd30040e57e575dc9177f2be78af55baea60d14d590c3bbdbdeadfb70";
const width = 3506, dim = 256, heads = 4, span = dim / heads;
type Row = Float32Array;

// erf form of GELU, as in native-rows.
function gelu(x: number) {
	const a = Math.abs(x) * Math.SQRT1_2, t = 1 / (1 + 0.3275911 * a);
	const p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
	const tail = 0.5 * p * Math.exp(-a * a);
	return x * (x < 0 ? tail : 1 - tail);
}

function weights(bytes: Uint8Array) {
	const { tensors } = parseSafetensorsBuffer(bytes);
	const expected = 3_085_671;
	const simd = allocateNativeWeights(4 * expected);
	const bank = simd ? new Float32Array(simd.bytes.buffer, simd.bytes.byteOffset, expected) : new Float32Array(expected);
	const seen = new Set<string>();
	let pos = 0;
	function tensor(key: string, ...shape: number[]) {
		const entry = tensors.get(key);
		if (!entry || seen.has(key) || entry.dtype !== "F16" || shape.join() !== entry.shape.join())
			throw new Error("Expected EoQ tensor " + key);
		seen.add(key);
		const src = new Uint16Array(bytes.buffer, bytes.byteOffset + entry.fileOffset, entry.byteLength / 2);
		const out = bank.subarray(pos, pos + src.length);
		if (src.length !== out.length) throw new RangeError("EoQ weight overflow");
		for (let i = 0; i < src.length; i++) out[i] = f16BitsToFloat(src[i]!);
		pos += out.length;
		return out;
	}
	function linear(key: string, input: number, output: number) {
		const w = tensor(key + ".weight", output, input), b = tensor(key + ".bias", output);
		const fast = simd?.linear(w, b, output, input);
		return (x: Row) => {
			const out = new Float32Array(output);
			if (fast) return fast(x, out);
			for (let i = 0; i < output; i++) {
				let y = b[i]!;
				for (let j = 0; j < input; j++) y += x[j]! * w[i * input + j]!;
				out[i] = y;
			}
			return out;
		};
	}
	function norm(key: string, n = dim) {
		const gain = tensor(key + ".weight", n), bias = tensor(key + ".bias", n);
		return (x: Row) => {
			let sum = 0, variance = 0;
			for (let i = 0; i < n; i++) sum += x[i]!;
			const mean = sum / n;
			for (let i = 0; i < n; i++) variance += (x[i]! - mean) ** 2;
			const inv = 1 / Math.sqrt(variance / n + 1e-5);
			const out = new Float32Array(n);
			for (let i = 0; i < n; i++) out[i] = (x[i]! - mean) * inv * gain[i]! + bias[i]!;
			return out;
		};
	}
	function finish() {
		if (seen.size !== tensors.size || pos !== expected) throw new Error("Unexpected EoQ tensor set");
	}
	return { linear, norm, tensor, finish };
}

function add(x: Row, residual: Row) {
	for (let j = 0; j < dim; j++) x[j] = x[j]! + residual[j]!;
}

function block(index: number, { linear, norm, tensor }: ReturnType<typeof weights>) {
	const k = "blocks." + index + ".";
	const convNorm = norm(k + "norm_conv"), attnNorm = norm(k + "norm_attn"), ffNorm = norm(k + "norm_ffn");
	const dw = tensor(k + "dw.weight", dim, 1, 5), bias = tensor(k + "dw.bias", dim);
	const gate = linear(k + "pw1", dim, dim * 2), project = linear(k + "pw2", dim, dim);
	const qkv = linear(k + "qkv", dim, 3 * dim), merge = linear(k + "o_proj", dim, dim);
	const expand = linear(k + "fc1", dim, dim * 2), reduce = linear(k + "fc2", dim * 2, dim);
	// Keep the normalized convolution inputs and keys/values at each
	// position so a revised prefix can discard its entire invalid suffix.
	const conv: Row[] = [], keys: Row[] = [], values: Row[] = [];
	function truncate(n: number) {
		conv.length = keys.length = values.length = n;
	}
	function step(x: Row) {
		conv.push(convNorm(x));
		const local = bias.slice();
		for (let lag = 0; lag < Math.min(5, conv.length); lag++) {
			const prev = conv[conv.length - lag - 1]!;
			for (let j = 0; j < dim; j++) local[j] = local[j]! + dw[j * 5 + 4 - lag]! * prev[j]!;
		}
		const ab = gate(local);
		for (let j = 0; j < dim; j++) {
			const b = ab[j + dim]!;
			local[j] = ab[j]! * b / (1 + Math.exp(-b));
		}
		add(x, project(local));
		const q = qkv(attnNorm(x));
		keys.push(q.slice(dim, 2 * dim));
		values.push(q.slice(2 * dim));
		const y = new Float32Array(dim);
		const scores = new Float64Array(keys.length);
		for (let h = 0; h < heads; h++) {
			const start = h * span, end = start + span;
			let max = -Infinity;
			for (let t = 0; t < keys.length; t++) {
				const key = keys[t]!;
				let v = 0;
				for (let j = start; j < end; j++) v += q[j]! * key[j]!;
				scores[t] = v / Math.sqrt(span);
				max = Math.max(max, scores[t]!);
			}
			let mass = 0;
			for (let t = 0; t < scores.length; t++) mass += (scores[t] = Math.exp(scores[t]! - max));
			for (let j = start; j < end; j++) {
				let z = 0;
				for (let t = 0; t < scores.length; t++) z += values[t]![j]! * scores[t]!;
				y[j] = z / mass;
			}
		}
		add(x, merge(y));
		add(x, reduce(expand(ffNorm(x)).map(gelu)));
	}
	return { step, truncate };
}

/** Load one pinned FP16 readout per caller. A reset drops all history. */
export async function createEoqStream(source: Uint8Array) {
	if (!(source instanceof Uint8Array) || source.length !== 6177174) throw new RangeError("Unexpected EoQ length");
	const bytes = source.slice();
	const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
	if (Array.from(hash, x => x.toString(16).padStart(2, "0")).join("") !== digest)
		throw new Error("Unexpected EoQ digest");
	const w = weights(bytes);
	const normIn = w.norm("in_norm", width), input = w.linear("in_proj", width, dim);
	const blocks = [0, 1, 2].map(i => block(i, w));
	const normOut = w.norm("out_norm"), output = w.linear("head", dim, 3);
	w.finish();
	const observed: Uint32Array[] = [], saved: Row[] = [];
	function truncate(n: number) {
		for (const layer of blocks) layer.truncate(n);
		observed.length = saved.length = n;
	}
	function reset() { truncate(0); }

	/**
	 * Supply the entire observed prefix. Each row contains the 2,480 Moonshine
	 * values, 1,024 post-normalization listener values, blank probability and
	 * word entropy in nats. Two optional alignment zeros bypass normalization.
	 * Return flat triples of raw speech-tail, incomplete-pause and end logits.
	 * An earlier revision (e.g. new input gain) invalidates all later rows.
	 */
	function read(features: Row, stride: 3506 | 3508 = width) {
		if (!(features instanceof Float32Array) || (stride !== width && stride !== 3508)
			|| !features.length || features.length % stride) throw new RangeError("Invalid EoQ input");
		const n = features.length / stride;
		const bits = new Uint32Array(features.buffer, features.byteOffset, features.length);
		let same = 0;
		for (let i = 0; i < n; i++) {
			const off = i * stride;
			if (stride === 3508 && (features[off + width] !== 0 || features[off + width + 1] !== 0))
				throw new RangeError("Nonzero EoQ padding");
			const before = observed[i];
			if (before && i === same) {
				let j = 0;
				while (j < width && before[j] === bits[off + j]) j++;
				if (j === width) { same++; continue; }
			}
			if (!features.subarray(off, off + width).every(Number.isFinite)) throw new Error("Invalid EoQ features");
		}
		truncate(same);
		const logits = new Float32Array(n * 3);
		for (let i = 0; i < same; i++) logits.set(saved[i]!, 3 * i);
		try {
			for (let i = same; i < n; i++) {
				const offset = i * stride;
				const row = bits.slice(offset, offset + width);
				const x = input(normIn(new Float32Array(row.buffer))).map(gelu);
				for (const layer of blocks) layer.step(x);
				const last = normOut(x);
				const z = output(last);
				if (!z.every(Number.isFinite)) throw new Error("Invalid EoQ logits");
				observed.push(row);
				saved.push(z);
				logits.set(z, i * 3);
			}
			return { reused: same, logits };
		} catch (error) {
			reset();
			throw error;
		}
	}
	return { read, reset };
}
