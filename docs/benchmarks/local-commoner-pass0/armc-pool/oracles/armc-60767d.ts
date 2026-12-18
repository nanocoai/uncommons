import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/loader/inkling-expert-prewarm-manifest.ts");
	const build = m.buildExpertPrewarmManifest, parse = m.parseExpertPrewarmManifest;
	assert(typeof parse === "function", "Missing export parseExpertPrewarmManifest");
	const base = () => ({ version: 1, experts: 8, layers: 2, sourceCases: 3, totalPicks: 9, ranked: [[2, 0, 5], [1, 3]], counts: [[3, 2, 1], [2, 1]] });
	parse(base()); // consistent manifest must parse
	const throwsRange = (raw: unknown, what: string) => { try { parse(raw); } catch (e) { assert(e instanceof RangeError, `${what}: expected RangeError, got ${e}`); return; } throw new Error(`${what}: accepted`); };
	throwsRange({ ...base(), totalPicks: 10 }, "totalPicks larger than summed counts");
	throwsRange({ ...base(), totalPicks: 8 }, "totalPicks smaller than summed counts");
	throwsRange({ ...base(), sourceCases: 0 }, "picks with sourceCases 0");
	throwsRange({ ...base(), ranked: [[2, 5, 0], [1, 3]], counts: [[3, 1, 1], [2, 1]], totalPicks: 8 }, "tie in descending id order");
	parse({ ...base(), ranked: [[2, 0, 5], [1, 3]], counts: [[3, 1, 1], [2, 1]], totalPicks: 8 }); // tie ascending is fine
	parse({ version: 1, experts: 4, layers: 1, sourceCases: 0, totalPicks: 0, ranked: [[]], counts: [[]] }); // empty manifest
	assert(typeof build === "function", "Missing export buildExpertPrewarmManifest");
	const cases = [
		{ expertIds: Uint8Array.from([3, 1, 0, 2, 1, 2, 2, 3]), positions: 2, visitToLayer: [0, 1], topK: 2 },
		{ expertIds: Uint8Array.from([1, 3, 2, 0]), positions: 1, visitToLayer: [0, 1], topK: 2 },
	];
	parse(JSON.parse(JSON.stringify(build(cases, { experts: 4, layers: 2 })))); // builder output must round-trip
}
