import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/loader/inkling-expert-prewarm-manifest.ts");
	const f = m.isInkling2MiniPublishedGeometry;
	assert(typeof f === "function", "Missing export isInkling2MiniPublishedGeometry");
	const cfg = { hiddenSize: 2304, numHiddenLayers: 24, nRoutedExperts: 128, numExpertsPerTok: 8, intermediateSize: 1152, loopStart: 6, loopEnd: 18 };
	assert(f(cfg) === true, "published top-8 geometry must match");
	for (const k of [1, 4, 6, 12]) assert(f({ ...cfg, numExpertsPerTok: k }) === true, `top-${k} override must still match`);
	assert(f({ ...cfg, hiddenSize: 2048 }) === false, "hiddenSize mismatch");
	assert(f({ ...cfg, numHiddenLayers: 23 }) === false, "layer mismatch");
	assert(f({ ...cfg, nRoutedExperts: 64 }) === false, "expert count mismatch");
	assert(f({ ...cfg, intermediateSize: 1024 }) === false, "intermediate mismatch");
	assert(f({ ...cfg, loopStart: 5 }) === false, "loopStart mismatch");
	assert(f({ ...cfg, loopEnd: 17 }) === false, "loopEnd mismatch");
}
