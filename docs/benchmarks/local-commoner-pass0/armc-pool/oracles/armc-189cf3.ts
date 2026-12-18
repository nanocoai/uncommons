import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/loader/inkling-stage2-real-streamer.ts");
	const f = m.weightFidelityMetrics;
	assert(typeof f === "function", "Missing export weightFidelityMetrics");
	const F = (...a: number[]) => Float32Array.from(a);
	const near = (a: number, b: number) => Math.abs(a - b) < 1e-6;
	const same = f(F(1, 2, 3), F(1, 2, 3));
	assert(near(same.cosSim, 1) && same.sqnrDb === 99, "identical vectors");
	const ortho = f(F(1, 0), F(0, 1));
	assert(near(ortho.cosSim, 0), "orthogonal vectors cosSim 0");
	const scaled = f(F(1, 2, 3), F(2, 4, 6));
	assert(near(scaled.cosSim, 1) && Math.abs(scaled.sqnrDb - 10 * Math.log10(14 / 14)) < 1e-6, "scaled vectors");
	assert(f(F(0, 0), F(0, 0)).cosSim === 1, "both zero keeps cosSim 1");
	assert(f(F(0, 0, 0), F(1, 2, 3)).cosSim === 0, "zero reference vs signal must be 0");
	assert(f(F(1, 2, 3), F(0, 0, 0)).cosSim === 0, "signal vs zero approx must be 0");
	const throwsRange = (r: Float32Array, a: Float32Array, what: string) => {
		try { f(r, a); } catch (e) { assert(e instanceof RangeError, `${what}: expected RangeError, got ${e}`); return; }
		throw new Error(`${what}: accepted`);
	};
	throwsRange(F(1, NaN, 3), F(1, 2, 3), "NaN in reference");
	throwsRange(F(1, 2, 3), F(1, Infinity, 3), "Infinity in approx");
	throwsRange(F(1, 2, 3), F(1, -Infinity, 3), "-Infinity in approx");
	throwsRange(F(NaN, 0), F(0, 0), "NaN with zero partner");
	throwsRange(F(1, 2), F(1, 2, 3), "length mismatch");
	throwsRange(F(), F(), "empty");
}
