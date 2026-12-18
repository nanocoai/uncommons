// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// NativeDuplex input projection and two turn scores, for a frozen Inkling 2 Mini.
// Keep the 2,304-wide token and microphone inputs on the same side of embed_norm.
import { packNativeWeights } from "./native-matvec.ts";
import { parseSafetensorsBuffer } from "../../../inference/loader/safetensors.ts";

const H = 2304, F = 1024;
type Row = Float32Array;

function check(x: Row, width: number) {
	if (!(x instanceof Float32Array) || x.length !== width || !x.every(Number.isFinite))
		throw new RangeError(`Expected ${width} finite floats`);
}

// PyTorch uses the erf form of GELU. Abramowitz & Stegun 7.1.26.
function gelu(x: number) {
	const a = Math.abs(x) * Math.SQRT1_2, t = 1 / (1 + 0.3275911 * a);
	const p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
	const tail = 0.5 * p * Math.exp(-a * a);
	return x * (x < 0 ? tail : 1 - tail);
}

function readTurnWeights(bytes: Uint8Array, audioOnly: boolean) {
	const { tensors } = parseSafetensorsBuffer(bytes);
	const packed = packNativeWeights(bytes);
	if (packed) bytes = packed.bytes;
	function tensor(key: string, ...shape: number[]) {
		const t = tensors.get(key);
		if (!t || t.dtype !== "F32" || t.shape.length !== shape.length || !shape.every((n, i) => n === t.shape[i]))
			throw new Error("Missing or incompatible native tensor " + key);
		const offset = bytes.byteOffset + t.fileOffset;
		const x = offset % 4 === 0 ? new Float32Array(bytes.buffer, offset, t.numel)
			: new Float32Array(new Uint8Array(bytes.subarray(t.fileOffset, t.fileOffset + t.byteLength)).buffer);
		tensors.delete(key);
		check(x, t.numel);
		if (audioOnly && key === "yield_head.proj.weight") {
			// A nonzero hidden column would silently change the score without Inkling.
			for (let i = 0; i < x.length; i += F + H)
				if (x.subarray(i + F, i + F + H).some(v => v !== 0))
					throw new Error("Turn weights require the engine state");
		}
		return x;
	}
	function linear(key: string, input: number, output: number, bias = true, kernel = 1) {
		const w = kernel === 1 && !key.startsWith("yield_head.layers.") ? tensor(key + ".weight", output, input)
			: tensor(key + ".weight", output, input, kernel);
		const b = bias ? tensor(key + ".bias", output) : null;
		const width = input * kernel;
		const run = packed?.linear(w, b, output, width);
		if (run) return (x: Row) => run(x, new Float32Array(output));
		return (x: Row) => {
			const y = new Float32Array(output);
			for (let o = 0, k = 0; o < output; o++) {
				let s = b ? b[o]! : 0;
				for (let i = 0; i < width; i++) s += x[i]! * w[k++]!;
				y[o] = s;
			}
			return y;
		};
	}
	const inner = tensors.get("yield_head.proj.weight")?.shape[0];
	if (!inner) throw new Error("Missing native overlap head");
	const proj = linear("yield_head.proj", H + F, inner);
	const out = linear("yield_head.out", inner, 1);
	const layers = [...tensors.keys()].filter(k => /^yield_head\.layers\.\d+\.weight$/.test(k));
	if (!layers.length) throw new Error("Missing causal overlap layers");
	const conv = layers.map((_, i) => {
		const key = "yield_head.layers." + i;
		const window = tensors.get(key + ".weight")?.shape[2];
		if (!window) throw new Error("Missing causal overlap kernel " + key);
		return { window, history: new Float32Array(inner * window), run: linear(key, inner, inner, true, window) };
	});
	return {
		tensors, tensor, linear, inner, out,
		features(frame: Row, hidden?: Row) {
			const joint = new Float32Array(F + H);
			joint.set(frame);
			if (hidden) joint.set(hidden, F);
			let z = proj(joint).map(gelu);
			for (const { window, history, run } of conv) {
				// Flatten in [channel, time] order to match the causal Conv1d kernel.
				for (let i = 0; i < inner; i++) {
					const p = i * window;
					history.copyWithin(p, p + 1, p + window);
					history[p + window - 1] = z[i]!;
				}
				z = run(history).map(gelu);
			}
			return z;
		},
		reset() { for (const { history } of conv) history.fill(0); },
		finish() {
			if (tensors.size) throw new Error("Unexpected native row tensor " + tensors.keys().next().value);
		},
	};
}

/**
 * Load the joint audio-only checkpoint. Supply one causal Mimi feature row
 * (512 pre-RVQ values and their delta) per 80 ms. Both scores are raw logits.
 * Use one instance per stream and reset alongside the encoder between calls.
 */
export function createTurnHeads(bytes: Uint8Array) {
	const { linear, inner, out, features, reset, finish } = readTurnWeights(bytes, true);
	const end = linear("eot_head.out", inner, 1);
	finish();
	return {
		step(frame: Row) {
			check(frame, F);
			const z = features(frame);
			const y = out(z)[0]!, eot = end(z)[0]!;
			if (!Number.isFinite(y) || !Number.isFinite(eot)) throw new Error("Nonfinite native turn score");
			return { yield: y, eot };
		},
		reset,
	};
}

/** Legacy rows share depth embeddings. The decoupled listener has no feedback tensors. */
export function createNativeRows(bytes: Uint8Array, feedback: "shared" | "speaker" = "shared") {
	if (feedback !== "shared" && feedback !== "speaker") throw new Error("Unknown native feedback mode");
	const { tensors, tensor, linear, out, features, reset, finish } = readTurnWeights(bytes, false);
	const scale = tensor("projector.norm.weight", F), bias = tensor("projector.norm.bias", F);
	const up = linear("projector.up", F, H), down = linear("projector.down", H, H);
	const blank = tensor("blank", H), blankHead = linear("blank_head", H, 1);
	function sharedFeedback() {
		const dim = tensors.get("depth.embed.weight")?.shape[1];
		if (!dim) throw new Error("Missing native feedback");
		const book = tensor("depth.embed.weight", 2048, dim);
		const lift = linear("code_up", dim, H, false);
		return (codes: Uint32Array) => {
			const summary = new Float32Array(dim);
			for (const code of codes) for (let i = 0; i < dim; i++)
				summary[i] = summary[i]! + book[code * dim + i]!;
			return lift(summary);
		};
	}
	const previousAudio = feedback === "shared" ? sharedFeedback() : null;
	finish();
	return {
		// A row with no playback receipt omits feedback. Eight zeros are real codes.
		project(frame: Row, previousToken: Row | null, previousCodes: Uint32Array, includeAudio = true) {
			check(frame, F);
			if (previousToken !== null) check(previousToken, H);
			if (!(previousCodes instanceof Uint32Array) || previousCodes.length !== 8 || previousCodes.some(v => v >= 2048))
				throw new RangeError("Expected eight previous Mimi codes");
			const mean = frame.reduce((a, v) => a + v, 0) / F;
			const inv = 1 / Math.sqrt(frame.reduce((a, v) => a + (v - mean) ** 2, 0) / F + 1e-5);
			const normed = frame.map((v, i) => (v - mean) * inv * scale[i]! + bias[i]!);
			const row = down(up(normed).map(gelu));
			const text = previousToken ?? blank;
			for (let i = 0; i < H; i++) row[i] = row[i]! + text[i]!;
			if (previousAudio && includeAudio) {
				const fb = previousAudio(previousCodes);
				for (let i = 0; i < H; i++) row[i] = row[i]! + fb[i]!;
			}
			check(row, H);
			return row;
		},
		turn(frame: Row, hidden: Row) {
			check(frame, F); check(hidden, H);
			const z = features(frame, hidden);
			const b = blankHead(hidden)[0]!, y = out(z)[0]!;
			if (!Number.isFinite(b) || !Number.isFinite(y)) throw new Error("Nonfinite native turn score");
			return { blank: b, yield: y };
		},
		reset,
	};
}

/** One session owns the engine, codec and turn history. The caller owns their lifetimes. */
export function createNativeStream(
	rows: ReturnType<typeof createNativeRows>,
	codec: {
		encode(pcm: Row): Promise<Row>;
		decode(codes: Uint32Array): Promise<Row>;
		reset(): void;
		resetDecoder(): void;
	},
	engine: {
		reset(): void;
		readonly currentPosition: number;
		forwardToken(x: Row, opts: { captureTaps: true; readLogits: true; onFinalTap?: (hidden: Row) => void }): Promise<{
			tokenId: number; logits: Row | null; taps: Map<number, Row>;
		}>;
	},
	depth: { decodeRow(hidden: Row, logits?: Row): Uint32Array },
	embed: (id: number) => Promise<Row>,
) {
	let text: Row | null = null, previous = new Uint32Array(8);
	let busy = false, position = -1;
	function reset() {
		if (busy) throw new Error("Cannot reset during a frame");
		position = -1;
		engine.reset(); codec.reset(); rows.reset();
		text = null; previous.fill(0); position = 0;
	}
	reset();
	return {
		reset,
		/** Omitting the threshold keeps all predictions, including overlaps. */
		async step(pcm: Row, yieldThreshold?: number, depthLogits?: Row) {
			if (busy || position < 0) throw new Error("Native stream is busy or needs a reset");
			if (yieldThreshold !== undefined && !(yieldThreshold >= 0 && yieldThreshold <= 1))
				throw new RangeError("Invalid yield threshold");
			check(pcm, 1920);
			busy = true;
			try {
				const frame = await codec.encode(pcm);
				const input = rows.project(frame, text, previous);
				// Depth depends only on the final hidden state. Run it on the CPU
				// while the GPU projects vocabulary scores. Keep results private
				// until forwardToken and all normal row checks have succeeded.
				let early: { state: Row; codes: Uint32Array; scores?: Row } | undefined;
				const { tokenId, logits, taps } = await engine.forwardToken(input, {
					captureTaps: true, readLogits: true,
					onFinalTap(state) {
						if (early) throw new Error("Duplicate final tap");
						const scores = depthLogits?.slice();
						early = { state, codes: depth.decodeRow(state, scores), scores };
					},
				});
				const hidden = taps.get(48);
				if (tokenId !== -1 || engine.currentPosition !== position + 1 || !hidden || logits?.length !== 200058)
					throw new Error("Missing projected Inkling row, final state or vocabulary");
				if (early && (early.state.length !== hidden.length || !early.state.every((x, i) => Object.is(x, hidden[i]))))
					throw new Error("Inconsistent final tap");
				const turn = rows.turn(frame, hidden);
				// Reject invalid scores before starting either operation. A finite winner
				// contributes exactly one to the sum. Masked scores (-Infinity) contribute zero.
				let top = 0, max = logits[0]!;
				for (let i = 1; i < logits.length; i++) {
					const v = logits[i]!;
					if (v > max) { top = i; max = v; }
					else if (Number.isNaN(v)) throw new Error("Invalid vocabulary scores");
				}
				if (!Number.isFinite(max)) throw new Error("Invalid vocabulary scores");
				const logSum = () => {
					let mass = 0;
					for (let i = 0; i < logits.length; i++) mass += Math.exp(logits[i]! - max);
					return max + Math.log(mass);
				};
				const token = turn.blank > max ? -1 : top;
				const yieldProb = 1 / (1 + Math.exp(-turn.yield));
				const yielded = yieldThreshold !== undefined && yieldProb >= yieldThreshold;
				const codes = early?.codes ?? depth.decodeRow(hidden, depthLogits);
				if (early?.scores) depthLogits!.set(early.scores);
				let audio: Row, lse: number;
				if (yielded) {
					lse = logSum();
					// Keep listening and retain the turn history, as in stream_duplex.py.
					codec.resetDecoder(); text = null; previous.fill(0); audio = new Float32Array(1920);
				} else {
					// Only the end probability needs the full sum. Let the decoder and
					// lookup start first and drain both even if either rejects.
					const [decoded, word, sum] = await Promise.allSettled([
						codec.decode(codes), token < 0 ? null : Promise.resolve().then(() => embed(token)),
						Promise.resolve().then(logSum),
					]);
					if (decoded.status === "rejected") throw decoded.reason;
					if (word.status === "rejected") throw word.reason;
					if (sum.status === "rejected") throw sum.reason;
					lse = sum.value;
					audio = decoded.value;
					text = word.value;
					previous.set(codes);
				}
				return { row: position++, audio, codes, token, yieldProb, yielded,
					eotProb: 1 / (1 + Math.exp(turn.blank - lse)),
					trace: { frame, input, hidden, top, max, lse, ...turn } };
			} catch (error) {
				position = -1; // A history may already have advanced. Never mix partially consumed rows.
				throw error;
			} finally { busy = false; }
		},
	};
}
