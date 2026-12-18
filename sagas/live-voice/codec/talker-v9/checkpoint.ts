// SPDX-License-Identifier: Apache-2.0
// Adapted from blixt/phonon (Copyright 2026 Blixt) for Uncommons TalkerV9.
// Unpacks pre-quantized phonon-31m-en.int8.bin and reads safetensors voice prompts.

import type { PaceWeights } from "./pace.ts";

export interface Tensor {
	offset: number;
	count: number;
	scales?: number;
}

export interface PhononModel {
	blob: Uint8Array<ArrayBuffer>;
	tensors: Record<string, Tensor>;
	pace: PaceWeights;
}

export const lmLayers = (m: PhononModel): number =>
	Object.keys(m.tensors).filter((n) => /^l\d+\.qkv$/.test(n)).length;

export function readSafetensors(
	buffer: ArrayBuffer,
): Map<string, { shape: number[]; data: Float32Array }> {
	const view = new DataView(buffer);
	const headerSize = Number(view.getBigUint64(0, true));
	const header = JSON.parse(
		new TextDecoder().decode(new Uint8Array(buffer, 8, headerSize)),
	) as Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>;
	const base = 8 + headerSize;
	const out = new Map<string, { shape: number[]; data: Float32Array }>();
	for (const [name, t] of Object.entries(header)) {
		if (name === "__metadata__") continue;
		const [start, end] = t.data_offsets;
		const bytes = buffer.slice(base + start, base + end);
		let data: Float32Array;
		if (t.dtype === "F32") data = new Float32Array(bytes);
		else if (t.dtype === "BF16") {
			const src = new Uint16Array(bytes);
			const bits = new Uint32Array(src.length);
			for (let i = 0; i < src.length; i++) bits[i] = src[i]! << 16;
			data = new Float32Array(bits.buffer);
		} else throw new Error(`Unexpected tensor type ${t.dtype} for ${name}`);
		out.set(name, { shape: t.shape, data });
	}
	return out;
}

export function toF16(values: Float32Array): Uint16Array<ArrayBuffer> {
	const f = new Float32Array(1);
	const u = new Uint32Array(f.buffer);
	const out = new Uint16Array(values.length);
	for (let i = 0; i < values.length; i++) {
		f[0] = values[i]!;
		const x = u[0]!;
		const sign = (x >>> 16) & 0x8000;
		const exp = (x >>> 23) & 0xff;
		let mant = x & 0x7fffff;
		if (exp === 0xff) {
			out[i] = sign | 0x7c00 | (mant ? 0x200 : 0);
			continue;
		}
		const e = exp - 127 + 15;
		if (e >= 31) {
			out[i] = sign | 0x7c00;
			continue;
		}
		if (e <= 0) {
			if (e < -10) {
				out[i] = sign;
				continue;
			}
			mant |= 0x800000;
			const shift = 14 - e;
			let half = mant >> shift;
			const rest = mant & ((1 << shift) - 1);
			const mid = 1 << (shift - 1);
			if (rest > mid || (rest === mid && half & 1)) half++;
			out[i] = sign | half;
			continue;
		}
		let half = (e << 10) | (mant >> 13);
		const rest = mant & 0x1fff;
		if (rest > 0x1000 || (rest === 0x1000 && half & 1)) half++;
		out[i] = sign | half;
	}
	return out;
}

export function unpackModel(buffer: ArrayBuffer): PhononModel {
	const length = new DataView(buffer).getUint32(0, true);
	const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length))) as {
		tensors: Record<string, Tensor>;
		pace: [keyof PaceWeights, number][];
	};
	let o = Math.ceil((4 + length) / 4) * 4;
	const pace = {} as PaceWeights;
	for (const [k, n] of header.pace) {
		pace[k] = new Float32Array(buffer, o, n);
		o += n * 4;
	}
	return { tensors: header.tensors, pace, blob: new Uint8Array(buffer, o) };
}

export function withoutWeights(m: PhononModel): PhononModel {
	const pace = Object.fromEntries(
		Object.entries(m.pace).map(([k, v]) => [k, v.slice()]),
	) as PhononModel["pace"];
	return { tensors: m.tensors, pace, blob: new Uint8Array(0) };
}

export function readVoice(buffer: ArrayBuffer): Float32Array<ArrayBuffer> {
	const t = readSafetensors(buffer).get("speaker_wavs");
	if (!t) throw new Error("The voice file has no speaker_wavs");
	const [, channels, frames] = t.shape;
	if (!channels || !frames) throw new Error(`Invalid speaker_wavs shape: ${JSON.stringify(t.shape)}`);
	const out = new Float32Array(frames * channels);
	for (let c = 0; c < channels; c++) {
		for (let f = 0; f < frames; f++) out[f * channels + c] = t.data[c * frames + f]!;
	}
	return out;
}
