import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/runtime/inkling-dynamic-spec.ts");
	const C = m.InklingDynamicKController; assert(typeof C === "function", "Missing InklingDynamicKController");
	const ema = (c: any, k: number) => c.getStats().emaVerifyMs[k] as number;
	// First observation of the session is used as-is.
	const first = new C();
	first.observe({ K: 2, verifyMs: 500, accepted: 0 });
	assert(Math.abs(ema(first, 2) - 500) < 1e-9, `first observation should be used as-is, got ${ema(first, 2)}`);
	// A stall on an already-measured width counts as at most 1.5x its estimate.
	const c = new C();
	for (let i = 0; i < 5; i++) c.observe({ K: 4, verifyMs: 10, accepted: 1 });
	const before4 = ema(c, 4);
	c.observe({ K: 4, verifyMs: 1000, accepted: 1 });
	assert(ema(c, 4) <= 1.5 * before4 + 1e-9, `stall inflated K=4 estimate to ${ema(c, 4)} (was ${before4})`);
	assert(ema(c, 4) >= before4 - 1e-9, "slow sample must not lower the estimate");
	// After the prior is calibrated, the first sample of another width is capped too.
	const before6 = ema(c, 6);
	c.observe({ K: 6, verifyMs: 100000, accepted: 0 });
	assert(ema(c, 6) <= 1.5 * before6 + 1e-6, `first K=6 stall set estimate to ${ema(c, 6)} (prior ${before6})`);
	// Fast samples are not clamped.
	const f = new C();
	for (let i = 0; i < 3; i++) f.observe({ K: 3, verifyMs: 20, accepted: 0 });
	f.observe({ K: 3, verifyMs: 25, accepted: 0 });
	assert(ema(f, 3) > 20 && ema(f, 3) < 25, `normal sample handling changed: ${ema(f, 3)}`);
}
