import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/runtime/inkling-dynamic-spec.ts");
	const C = m.InklingDynamicKController; assert(typeof C === "function", "Missing InklingDynamicKController");
	const near = (a: number, b: number, what: string) => assert(Math.abs(a - b) <= 1e-6 * Math.max(1, Math.abs(b)), `${what}: got ${a}, want ${b}`);
	const P: number[] = []; { const c = new C(); for (let k = 1; k <= 8; k++) P[k] = c.estimateVerifyMs(k); }
	assert(P[2]! < P[4]! && P[4]! < P[6]!, "prior curve should increase with K");
	// Bracketed width: interpolate measured lo/hi along the prior curve.
	const s = new C(); s.seedVerifyCurve({ 2: 10, 6: 30 });
	near(s.estimateVerifyMs(2), 10, "seeded K=2");
	near(s.estimateVerifyMs(6), 30, "seeded K=6");
	const t4 = (P[4]! - P[2]!) / (P[6]! - P[2]!);
	near(s.estimateVerifyMs(4), 10 + t4 * 20, "bracketed K=4");
	// Single-sided: nearest observed neighbor's measured/prior ratio.
	near(s.estimateVerifyMs(8), P[8]! * (30 / P[6]!), "K=8 above highest observed");
	near(s.estimateVerifyMs(1), P[1]! * (10 / P[2]!), "K=1 below lowest observed");
	// A wildly different K=1 sample must not distort widths above another observed anchor.
	const h = new C(); h.seedVerifyCurve({ 1: 500, 4: P[4]! * 0.5 });
	near(h.estimateVerifyMs(7), P[7]! * 0.5, "K=7 anchored on K=4 only");
	// Order invariance of online observations.
	const a = new C(), b = new C();
	a.observe({ K: 2, verifyMs: 0.6 * P[2]!, accepted: 1 }); a.observe({ K: 6, verifyMs: 0.8 * P[6]!, accepted: 1 });
	b.observe({ K: 6, verifyMs: 0.8 * P[6]!, accepted: 1 }); b.observe({ K: 2, verifyMs: 0.6 * P[2]!, accepted: 1 });
	for (const k of [3, 4, 5, 7, 8, 1]) near(a.estimateVerifyMs(k), b.estimateVerifyMs(k), `order-dependent estimate at K=${k}`);
	// Slow-sample clamping is active right after a partial seed.
	const c = new C(); c.seedVerifyCurve({ 2: 10, 6: 30 });
	const est4 = c.estimateVerifyMs(4);
	c.observe({ K: 4, verifyMs: 100000, accepted: 0 });
	assert(c.estimateVerifyMs(4) <= 1.5 * est4 + 1e-6, `stall after partial seed set K=4 to ${c.estimateVerifyMs(4)} (estimate was ${est4})`);
	// Controls: fresh controller uses prior; reset restores it; stats agree with estimates.
	near(c.getStats().emaVerifyMs[6], 30, "stats for seeded width");
	c.resetVerifyLatencyModel();
	for (let k = 1; k <= 8; k++) near(c.estimateVerifyMs(k), P[k]!, `reset K=${k}`);
}
