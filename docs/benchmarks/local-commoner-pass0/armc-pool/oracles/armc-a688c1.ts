import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/loader/inkling-stage2-real-streamer.ts");
	const f = m.replayFull24LayerLooTraceStats;
	assert(typeof f === "function", "Missing export replayFull24LayerLooTraceStats");
	const mk = (caseId: string, positions: number, first: number) => {
		const ids = new Uint8Array(Math.max(0, positions) * 48 * 8);
		for (let i = 0; i < ids.length; i++) ids[i] = (i * 5 + positions) % 128;
		return { caseId, expertIds: ids, positions, firstGeneratedPosition: first, visitToLayer: Array.from({ length: 48 }, (_, v) => (v < 24 ? v : v - 24)), topK: 8, sha256Verified: true, sha256Hex: caseId };
	};
	const opts = { label: "t", maxTotalGpuBytes: Math.floor(9.5 * 2 ** 30) };
	const ok = f([mk("a", 5, 2), mk("b", 4, 1)], opts);
	assert(ok && ok.label === "t" && ok.totalHotSlots > 0 && Array.isArray(ok.perCase) && ok.perCase.length === 2, "valid replay must return a summary");
	const one = f([mk("a", 5, 2), mk("b", 3, 2)], opts); // exactly one generated position is fine
	assert(one.perCase.length === 2, "single generated position must replay");
	const throwsRange = (cases: any[], what: string) => {
		try { f(cases, opts); } catch (e) { assert(e instanceof RangeError, `${what}: expected RangeError, got ${e}`); return; }
		throw new Error(`${what}: accepted`);
	};
	throwsRange([mk("a", 5, 2), mk("e", 3, 3)], "zero generated positions");
	throwsRange([mk("e", 3, 3), mk("a", 5, 2)], "zero generated positions first");
	throwsRange([mk("a", 5, 2), mk("n", 3, 5)], "firstGeneratedPosition beyond positions");
}
