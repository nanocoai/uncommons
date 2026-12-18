import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/quant/inkling-mixed-moe-eval.ts");
	const f = m.variantFromBudgetPlan;
	assert(typeof f === "function", "Missing export variantFromBudgetPlan");
	const layer = (layerIdx: number, w13Precision: string, w2Precision: string, hotExpertsAtQ3: number) => ({
		layerIdx, publishedFormat: "nvfp4", loopVisits: 1, isGlobalAttention: false, w13Precision, w2Precision, hotExpertsAtQ3, layerExpertBytes: 0,
	});
	const plan = (layers: any[]) => ({
		profile: "custom", maxBudgetBytes: 1, withinBudget: true, headroomBytes: 0, embedPrecision: "q4", unembedPrecision: "q6", attentionPrecision: "bf16",
		nonExpertBytes: { routersNormsControlBf16: 0, attention: 0, embed: 0, unembed: 0, total: 0 }, expertBytesTotal: 0, totalWeightBytes: 0, totalWeightGiB: 9.3,
		effectiveExpertBpw: 0, perExpertBytes: { nvfp4: 0, mxfp8: 0, q3: 0, q25: 0, mixedQ25W13Q3W2: 0 }, layers,
	});
	const ok = f("v", "V", plan([layer(0, "q25", "q3", 0), layer(1, "q25", "q25", 128), layer(2, "nvfp4", "nvfp4", 0)]));
	assert(ok.id === "v" && ok.label === "V" && ok.publishedGiB === 9.3 && ok.within95GiB === true, "metadata must be preserved");
	assert(ok.embedPrec === "q4" && ok.unembedPrec === "q6" && ok.attnPrec === "bf16", "dense precisions must be preserved");
	const p0 = ok.layerExpertPrec(0), p1 = ok.layerExpertPrec(1), p2 = ok.layerExpertPrec(2);
	assert(p0.w13 === "q25" && p0.w2 === "q3", "uniform layer keeps own precisions");
	assert(p1.w13 === "q3" && p1.w2 === "q3", "fully hot layer evaluates as q3/q3");
	assert(p2.w13 === "nvfp4" && p2.w2 === "nvfp4", "published layer keeps precisions");
	for (const hot of [1, 64, 127]) {
		let err: unknown;
		try {
			const v = f("v", "V", plan([layer(0, "q25", "q3", 0), layer(1, "q25", "q3", hot)]));
			v.layerExpertPrec(0); v.layerExpertPrec(1);
		} catch (e) { err = e; }
		assert(err instanceof RangeError, `partial hot count ${hot} must throw RangeError, got ${err}`);
	}
}
