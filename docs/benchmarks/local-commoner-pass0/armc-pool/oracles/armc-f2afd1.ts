import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/loader/inkling-stage2-real-streamer.ts");
	const f = m.buildLooPrewarmManifest;
	assert(typeof f === "function", "Missing export buildLooPrewarmManifest");
	const mk = (caseId: string, seed: number, hash: string, verified = true) => {
		const positions = 3, visits = 2, topK = 8;
		const ids = new Uint8Array(positions * visits * topK);
		for (let i = 0; i < ids.length; i++) ids[i] = (seed * 7 + i * 5) % 128;
		return { caseId, expertIds: ids, positions, firstGeneratedPosition: 1, visitToLayer: [0, 1], topK, sha256Verified: verified, sha256Hex: hash };
	};
	const good = () => [mk("a", 1, "h1"), mk("b", 2, "h2"), mk("c", 3, "h3")];
	const man = f(good(), 1);
	assert(man && man.version === 1 && man.experts === 128 && man.layers === 24, "valid cases must yield a manifest");
	assert(JSON.stringify(f(good(), 0)) !== JSON.stringify(f(good(), 2)), "held-out choice must change training set");
	const throwsRange = (fn: () => unknown, what: string) => {
		try { fn(); } catch (e) { assert(e instanceof RangeError, `${what}: expected RangeError, got ${e}`); return; }
		throw new Error(`${what}: accepted`);
	};
	throwsRange(() => f([mk("a", 1, "h1"), mk("a", 2, "h2"), mk("c", 3, "h3")], 2), "duplicate caseId among training cases");
	throwsRange(() => f([mk("a", 1, "h1"), mk("b", 2, "h2"), mk("a", 3, "h3")], 2), "duplicate caseId involving held-out case");
	throwsRange(() => f([mk("a", 1, "h1", false), mk("b", 2, "h2", false), mk("a", 3, "h3", false)], 0), "duplicate caseId unverified");
	throwsRange(() => f([mk("a", 1, "same"), mk("b", 2, "h2"), mk("c", 1, "same")], 0), "duplicate verified hash with held-out copy");
	throwsRange(() => f([mk("a", 1, "same"), mk("b", 2, "same"), mk("c", 3, "h3")], 2), "duplicate verified hash in training");
	f([mk("a", 1, "same", false), mk("b", 2, "same", false), mk("c", 3, "h3")], 2); // unverified equal hashes are fine
	throwsRange(() => f([mk("a", 1, "h1")], 0), "fewer than 2 cases");
	throwsRange(() => f(good(), 3), "heldOutIndex out of range");
}
