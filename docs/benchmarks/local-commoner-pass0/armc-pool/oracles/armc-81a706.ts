import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "sagas/live-voice/eval/real-eval.ts");
	const parse = m.parsePredictionsJsonl; assert(typeof parse === "function", "Missing parsePredictionsJsonl");
	const J = (...rs: unknown[]) => rs.map((r) => JSON.stringify(r)).join("\n");
	const throws = (txt: string, what: string) => { try { parse(txt); } catch { return; } throw new Error(`${what}: accepted`); };
	// Controls: valid inputs.
	const ok = parse(J({ conv: "c", side: "a", eot: [0.1, 0.2], int: [0.3, 0.4] }));
	const s = ok.get("c:a"); assert(s && s.eot[1] === 0.2 && s.int[0] === 0.3, "dense parse broken");
	const sp = parse(J({ conv: "c", side: "b", row: 0, eot: 0.5 }, { conv: "c", side: "b", row: 2, eot: 0.7 }, { conv: "c", side: "b", row: 1, int: 0.9 })).get("c:b");
	assert(sp.eot[0] === 0.5 && sp.eot[2] === 0.7 && sp.int[1] === 0.9, "sparse parse broken");
	// Identical duplicates are fine.
	const d1 = parse(J({ conv: "c", side: "a", eot: [0.1, 0.2] }, { conv: "c", side: "a", eot: [0.1, 0.2] })).get("c:a");
	assert(d1.eot.length === 2 && d1.eot[1] === 0.2, "identical dense duplicate changed result");
	parse(J({ conv: "c", side: "a", row: 3, eot: 0.4 }, { conv: "c", side: "a", row: 3, eot: 0.4 }));
	// Disjoint data merges.
	const mix = parse(J({ conv: "c", side: "a", row: 0, eot: 0.6 }, { conv: "c", side: "a", int: [0.2, 0.3] })).get("c:a");
	assert(mix.eot?.[0] === 0.6 && mix.int?.[1] === 0.3, "sparse eot + dense int not merged");
	const mix2 = parse(J({ conv: "c", side: "a", eot: [0.1, 0.2] }, { conv: "c", side: "a", int: [0.3] })).get("c:a");
	assert(mix2.eot?.[1] === 0.2 && mix2.int?.[0] === 0.3, "dense eot + dense int not merged");
	// Conflicts rejected.
	throws(J({ conv: "c", side: "a", row: 1, eot: 0.1 }, { conv: "c", side: "a", row: 1, eot: 0.9 }), "sparse eot conflict");
	throws(J({ conv: "c", side: "a", row: 1, int: 0.1 }, { conv: "c", side: "a", row: 1, int: 0.9 }), "sparse int conflict");
	throws(J({ conv: "c", side: "a", eot: [0.1, 0.2] }, { conv: "c", side: "a", eot: [0.1, 0.3] }), "dense eot conflict");
	throws(J({ conv: "c", side: "a", int: [0.1, 0.2] }, { conv: "c", side: "a", int: [0.4, 0.2] }), "dense int conflict");
	throws(J({ conv: "c", side: "a", eot: [0.1, 0.2] }, { conv: "c", side: "a", row: 1, eot: 0.8 }), "dense then sparse conflict");
	throws(J({ conv: "c", side: "a", row: 1, eot: 0.8 }, { conv: "c", side: "a", eot: [0.1, 0.2] }), "sparse then dense conflict");
	// Different conv/side never conflict.
	parse(J({ conv: "c", side: "a", row: 1, eot: 0.1 }, { conv: "c", side: "b", row: 1, eot: 0.9 }, { conv: "d", side: "a", row: 1, eot: 0.5 }));
}
