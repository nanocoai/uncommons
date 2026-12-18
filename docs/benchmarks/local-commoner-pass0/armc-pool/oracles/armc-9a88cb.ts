import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/loader/inkling-stage2-real-streamer.ts");
	const make = m.createHttpRangeFetcher;
	assert(typeof make === "function", "Missing export createHttpRangeFetcher");
	type Gate = { total?: number; status?: number; wait?: Promise<void> };
	const mkFetch = (script: Gate[]) => {
		let n = 0;
		return (async (_url: any, init: any) => {
			const g = script[n++] ?? {};
			const mm = /bytes=(\d+)-(\d+)/.exec(init.headers.range ?? init.headers.get?.("range"))!;
			const s = Number(mm[1]), e = Number(mm[2]);
			if (g.wait) await g.wait;
			if (g.status && g.status !== 206) return new Response("err", { status: g.status });
			const body = new Uint8Array(e - s + 1).fill(s & 255);
			return new Response(body, { status: 206, headers: { "content-range": `bytes ${s}-${e}/${g.total}`, "content-length": String(e - s + 1) } });
		}) as unknown as typeof fetch;
	};
	const settle = (p: Promise<Uint8Array>) => p.then((v) => ({ ok: true as const, v }), (e) => ({ ok: false as const, e }));
	const url = "http://x.test/model.safetensors";

	// control: agreeing totals incl. exact last byte
	{
		const f = make(url, mkFetch([{ total: 1000 }, { total: 1000 }, { total: 1000 }]));
		const a = await f(0, 100, "a");
		assert(a.byteLength === 100, "first read length");
		const last = await f(900, 100, "last");
		assert(last.byteLength === 100, "exact last-byte read must succeed");
		const c = await f(10, 5, "c");
		assert(c.byteLength === 5, "third agreeing read");
	}
	// sequential disagreement
	{
		const f = make(url, mkFetch([{ total: 1000 }, { total: 2000 }]));
		await f(0, 10, "a");
		const r = await settle(f(0, 10, "b"));
		assert(!r.ok, "sequential read with different total must reject");
	}
	// concurrent disagreement, both completion orders
	for (const firstDone of ["A", "B"] as const) {
		let relA!: () => void, relB!: () => void;
		const wa = new Promise<void>((r) => (relA = r)), wb = new Promise<void>((r) => (relB = r));
		const f = make(url, mkFetch([{ total: 1000, wait: wa }, { total: 2000, wait: wb }]));
		const pA = settle(f(0, 10, "A")), pB = settle(f(0, 10, "B"));
		if (firstDone === "A") { relA(); const ra = await pA; relB(); const rb = await pB; assert(ra.ok && !rb.ok, "A finished first: A ok, B must reject"); }
		else { relB(); const rb = await pB; relA(); const ra = await pA; assert(rb.ok && !ra.ok, "B finished first: B ok, A must reject"); }
	}
	// failed read does not pin; retry works; later mismatch rejects
	{
		const f = make(url, mkFetch([{ status: 500 }, { total: 5000 }, { total: 5000 }, { total: 6000 }]));
		assert(!(await settle(f(0, 10, "x"))).ok, "HTTP 500 must reject");
		assert((await settle(f(0, 10, "retry"))).ok, "retry after failure must succeed");
		assert((await settle(f(20, 10, "same"))).ok, "same total still works");
		assert(!(await settle(f(0, 10, "diff"))).ok, "different total after pinning must reject");
	}
}
