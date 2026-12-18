import { assert, importFrom } from "../lib.ts";
type T = { dtype: "F32" | "U32"; shape: number[]; data: number[] };
function st(tensors: Record<string, T>): Uint8Array {
	const hdr: Record<string, unknown> = {}; const parts: Uint8Array[] = []; let off = 0;
	for (const [name, t] of Object.entries(tensors)) {
		const arr = t.dtype === "F32" ? new Float32Array(t.data) : new Uint32Array(t.data);
		const b = new Uint8Array(arr.buffer.slice(0));
		hdr[name] = { dtype: t.dtype, shape: t.shape, data_offsets: [off, off + b.byteLength] }; parts.push(b); off += b.byteLength;
	}
	let json = JSON.stringify(hdr); while ((8 + json.length) % 8) json += " ";
	const jb = new TextEncoder().encode(json); const out = new Uint8Array(8 + jb.length + off);
	new DataView(out.buffer).setBigUint64(0, BigInt(jb.length), true); out.set(jb, 8);
	let p = 8 + jb.length; for (const b of parts) { out.set(b, p); p += b.length; } return out;
}
const range = (n: number, s = 0) => Array.from({ length: n }, (_, i) => s + i);
function good(): Record<string, T> {
	return {
		features: { dtype: "F32", shape: [2, 3], data: [0.5, 1, -2, 3, 4, 5] },
		logits: { dtype: "F32", shape: [2, 4], data: range(8).map((x) => x / 4) },
		labels: { dtype: "U32", shape: [2, 8], data: range(16) },
		input_tokens: { dtype: "U32", shape: [2], data: [7, 9] },
		greedy_tokens: { dtype: "U32", shape: [9], data: range(9, 100) },
	};
}
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/runtime/inkling-real-types.ts");
	const parse = m.parseInklingNativeCapture; assert(typeof parse === "function", "Missing parseInklingNativeCapture");
	const c = parse(st(good()));
	assert(c.steps === 2 && c.featureWidth === 3 && c.unpaddedVocab === 4, `valid capture dims wrong: ${c.steps}/${c.featureWidth}/${c.unpaddedVocab}`);
	assert(c.features[3] === 3 && c.logits[7] === 1.75 && c.labels[15] === 15 && c.inputTokens[1] === 9 && c.greedyTokens[8] === 108, "valid capture values not preserved");
	const bad = (mut: (t: Record<string, T>) => void, what: string) => {
		const t = good(); mut(t);
		try { parse(st(t)); } catch (e) { assert(e instanceof RangeError, `${what}: expected RangeError, got ${e}`); return; }
		throw new Error(`${what}: accepted`);
	};
	bad((t) => { t.logits.data[5] = NaN; }, "NaN logit");
	bad((t) => { t.features.data[0] = Infinity; }, "infinite feature");
	bad((t) => { t.labels = { dtype: "U32", shape: [2, 7], data: range(14) }; }, "labels with 7 horizons");
	bad((t) => { t.greedy_tokens = { dtype: "U32", shape: [8], data: range(8) }; }, "greedy_tokens length steps+6");
	bad((t) => { t.input_tokens = { dtype: "U32", shape: [2, 1], data: [7, 9] }; }, "rank-2 input_tokens");
	bad((t) => { t.greedy_tokens = { dtype: "U32", shape: [9, 1], data: range(9) }; }, "rank-2 greedy_tokens");
	bad((t) => { t.features = { dtype: "F32", shape: [2, 0], data: [] }; }, "zero-width features");
	bad((t) => { delete (t as any).logits; }, "missing logits");
}
