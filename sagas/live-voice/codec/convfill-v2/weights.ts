// SPDX-License-Identifier: MIT
import { parseSafetensorsBuffer } from "../../../../inference/loader/safetensors.ts";
import { parts } from "./pack.ts";

export type ConvFillRead = (file: string) => Promise<Uint8Array>;

// The host chooses the storage layer. Only pass a private copy of pinned bytes to the GPU.
export async function readPart(read: ConvFillRead, file: string) {
	const pin = parts.find(item => item.path === file);
	if (!pin) throw new Error("Unknown ConvFill file");
	const raw = await read(file);
	if (raw.byteLength !== pin.bytes) throw new Error("Wrong ConvFill size " + file);
	const bytes = new Uint8Array(raw);
	const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
	if (Array.from(hash, n => n.toString(16).padStart(2, "0")).join("") !== pin.sha256) {
		throw new Error("Wrong ConvFill digest " + file);
	}
	return bytes;
}

export async function upload(read: ConvFillRead, put: (name: string, v: Uint8Array<ArrayBuffer>) => void) {
	for (const { path } of parts) {
		if (!path.endsWith(".safetensors") || path === "gate.safetensors") continue;
		const b = await readPart(read, path);
		for (const [name, t] of parseSafetensorsBuffer(b).tensors) {
			put(name, b.subarray(t.fileOffset, t.fileOffset + t.byteLength));
		}
	}
}

function normalize(x: Float32Array) {
	let sum = 0;
	for (const v of x) sum += v * v;
	const scale = 1 / Math.sqrt(sum / x.length + 1e-6);
	return x.map(v => v * scale);
}

// Same normal CDF approximation as the prefix kernel. The gate alone is small enough
// to run in the model Worker without queuing a GPU operation on short turns.
function gelu(v: number) {
	const t = 1 / (1 + 0.2316419 * Math.abs(v));
	const p = 0.39894228 * Math.exp(-v * v / 2) * t *
		(0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
	return v * (v >= 0 ? 1 - p : p);
}

export async function createGate(read: ConvFillRead) {
	const b = await readPart(read, "gate.safetensors");
	const entries = parseSafetensorsBuffer(b).tensors;
	function get(k: string) {
		const t = entries.get("gate_" + k);
		if (!t || t.dtype !== "F32") throw new Error("Missing gate tensor " + k);
		return new Float32Array(b.buffer, t.fileOffset, t.byteLength / 4);
	}
	if (get("think_threshold")[0] !== 85) throw new Error("Wrong gate calibration");
	const gain = get("ln.weight"), bias = get("ln.bias");
	function linear(k: string, x: Float32Array) {
		const w = get(k + ".weight");
		return get(k + ".bias").map((v, i) => {
			const offset = i * x.length;
			for (let j = 0; j < x.length; j++) v += w[offset + j]! * x[j]!;
			return v;
		});
	}
	return (h: Float32Array) => {
		const n = h.length / 2304;
		if (!Number.isInteger(n) || n < 1 || n > 24 || !h.every(Number.isFinite)) {
			throw new Error("ConvFill needs 1..24 finite layer-48 states");
		}
		const average = new Float32Array(2304);
		for (let i = 0; i < h.length; i++) average[i % 2304]! += h[i]! / n;
		const feature = new Float32Array(4608);
		feature.set(normalize(h.subarray(-2304)));
		feature.set(normalize(average), 2304);
		const z = linear("fc1", feature);
		const center = z.reduce((a, v) => a + v, 0) / z.length;
		const scale = 1 / Math.sqrt(z.reduce((a, v) => a + (v - center) ** 2, 0) / z.length + 1e-5);
		const active = z.map((v, i) => gelu((v - center) * scale * gain[i]! + bias[i]!));
		const out = linear("fc2", active);
		if (!out.every(Number.isFinite)) throw new Error("Non-finite gate output");
		return {
			probability: 1 / (1 + Math.exp(-out[0]!)),
			predictedTokens: Math.expm1(Math.max(-2, Math.min(6, out[1]!))),
		};
	};
}

// SmolLM2 uses byte-level BPE. Decode on token boundaries, including split UTF-8.
export async function createDecoder(read: ConvFillRead) {
	const bytes = await readPart(read, "tokenizer.json");
	const { model, added_tokens } = JSON.parse(new TextDecoder().decode(bytes));
	const special = new Set<number>(added_tokens.filter((x: { special: boolean }) => x.special)
		.map((x: { id: number }) => x.id));
	const raw = new Map<string, number>();
	let next = 256;
	for (let i = 0; i < 256; i++) {
		const visible = (33 <= i && i <= 126) || (161 <= i && i <= 172) || i >= 174;
		raw.set(String.fromCharCode(visible ? i : next++), i);
	}
	const tokens: Uint8Array[] = [];
	for (const [piece, id] of Object.entries(model.vocab as Record<string, number>)) {
		if (special.has(id)) continue;
		tokens[id] = Uint8Array.from(piece, c => {
			const v = raw.get(c);
			if (v === undefined) throw new Error("Non-byte token");
			return v;
		});
	}
	return () => {
		const text = new TextDecoder("utf-8", { fatal: true });
		return (id?: number) => {
			if (id === undefined) return text.decode();
			if (!tokens[id]) throw new Error("Unexpected bridge token " + id);
			return text.decode(tokens[id], { stream: true });
		};
	};
}
