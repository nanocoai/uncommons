import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/quant/inkling-mixed-moe-quant.ts");
	const q = m.quantizeQ25Cpu, dq = m.dequantizeQ25Cpu;
	assert(typeof q === "function" && typeof dq === "function", "Missing quantizeQ25Cpu/dequantizeQ25Cpu");
	// One row, 128 cols = two 64-wide groups. Group 0: normal weights. Group 1: tiny weights whose FP16 scales all underflow.
	const src = new Float32Array(256);
	for (let i = 0; i < 64; i++) src[i] = Math.sin(i * 0.7) * 0.05;
	for (let i = 64; i < 128; i++) src[i] = (i % 2 ? 1 : -1) * 1e-8 * ((i % 7) + 1) / 7;
	// Row 2: group 2 all zeros, group 3 normal.
	for (let i = 192; i < 256; i++) src[i] = Math.cos(i * 0.3) * 0.02;
	const t = q(src, 1, 2, 128);
	const W = 5, g = (k: number) => Array.from(t.packed.slice(k * W, k * W + W));
	assert(t.packed.length === 4 * W && t.scales.length === 2, "unexpected packed/scales layout");
	assert(g(1).every((w) => w === 0), `underflowing group must pack zero payload words, got ${g(1)}`);
	assert((t.scales[0] >>> 16) === 0, "underflowing group must have zero scale");
	assert(g(2).every((w) => w === 0) && (t.scales[1] & 0xffff) === 0, "all-zero group must pack zero words and scale");
	// Controls: normal groups still quantize and dequantize close to source.
	assert(g(0).some((w) => w !== 0) && g(3).some((w) => w !== 0), "normal groups must have nonzero payload");
	assert((t.scales[0] & 0xffff) !== 0 && (t.scales[1] >>> 16) !== 0, "normal groups must have nonzero scale");
	const d = dq(t);
	for (const [lo, hi, tol] of [[0, 64, 0.02], [192, 256, 0.008]] as const)
		for (let i = lo; i < hi; i++) assert(Math.abs(d[i]! - src[i]!) <= tol, `dequant error at ${i}: ${d[i]} vs ${src[i]}`);
	for (let i = 64; i < 192; i++) assert(d[i] === 0, `zero-payload groups must dequantize to 0 at ${i}, got ${d[i]}`);
}
