import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/quant/inkling-mixed-moe-quant.ts");
	const fp = await importFrom(wt, "inference/webgpu/fp-formats.ts");
	const bytes = m.expertMatrixBytes; assert(typeof bytes === "function", "Missing expertMatrixBytes");
	const size = (t: Record<string, any>) => Object.values(t).reduce((s: number, v: any) => s + (ArrayBuffer.isView(v) ? v.byteLength : 0), 0);
	for (const [e, r, c] of [[1, 4, 128], [3, 2, 128], [5, 8, 256]] as const) {
		const w = new Float32Array(e * r * c).map((_, i) => Math.sin(i * 0.37) * (1 + (i % 5)));
		const nv = fp.quantizeNVFP4(w, e, r, c), mx = fp.quantizeMXFP8(w, e, r, c);
		assert(bytes("nvfp4", e, r, c) === size(nv), `nvfp4 ${e}x${r}x${c}: expertMatrixBytes=${bytes("nvfp4", e, r, c)}, encoded buffers=${size(nv)}`);
		assert(bytes("mxfp8", e, r, c) === size(mx), `mxfp8 ${e}x${r}x${c}: expertMatrixBytes=${bytes("mxfp8", e, r, c)}, encoded buffers=${size(mx)}`);
		const q = m.quantizeQ25Cpu(w, e, r, c);
		assert(bytes("q25", e, r, c) === q.packed.byteLength + q.scales.byteLength, `q25 size changed for ${e}x${r}x${c}`);
	}
	// Full 128-expert layer matrix: payload + block scales + one f32 outer scale per expert.
	const t = 128 * 2304 * 1152;
	assert(bytes("nvfp4", 128, 2304, 1152) === t / 2 + t / 16 + 128 * 4, `nvfp4 layer bytes ${bytes("nvfp4", 128, 2304, 1152)}`);
	assert(bytes("q2_naive", 2, 64, 128) === (2 * 64 * 128) / 4 + ((2 * 64 * 128) / 64) * 4, "q2_naive size changed");
	let threw = false; try { bytes("bogus", 1, 1, 128); } catch (e) { threw = e instanceof RangeError; }
	assert(threw, "unknown precision must still throw RangeError");
}
