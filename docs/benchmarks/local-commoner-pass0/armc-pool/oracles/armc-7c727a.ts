import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/research/qwen4-feasibility.ts");
	const choose = m.chooseQwen4EngramResidency, pb = m.qwen4EngramParamBuffer;
	assert(typeof choose === "function" && typeof pb === "function", "Missing exports");
	const GiB = 1024 ** 3;
	const inp = (o: any = {}) => ({ mode: "on", bits: 4, modelBytes: 10 * GiB, tableBytes: 1000, kvBytes: 2 * GiB, headroomBytes: 1 * GiB, ramBytes: 64 * GiB, workingSetBytes: 100 * GiB, maxBufferSize: 4 * GiB, maxStorageBufferBindingSize: 4 * GiB, ...o });
	// fits: padded table size is reported
	const ok = choose(inp({ tableBytes: 1001 }));
	assert(ok.arm === "resident" && ok.reason === "fits", `expected resident fit, got ${JSON.stringify(ok)}`);
	assert(ok.residentBytes === 1004, `residentBytes must be padded to 1004, got ${ok.residentBytes}`);
	assert(ok.requiredBytes === 10 * GiB + 1004 + 2 * GiB + 1 * GiB, `requiredBytes must include padded table and kv, got ${ok.requiredBytes}`);
	assert(choose(inp({ tableBytes: 1000 })).residentBytes === 1000, "aligned table unchanged");
	// KV counts against the hard working-set budget
	const need = 10 * GiB + 1000 + 2 * GiB + 1 * GiB;
	assert(choose(inp({ workingSetBytes: need })).arm === "resident", "exactly at budget fits");
	const low = choose(inp({ workingSetBytes: need - 1 }));
	assert(low.arm === "opfs" && low.reason === "low_memory", `kv must push into low_memory, got ${JSON.stringify(low)}`);
	const low2 = choose(inp({ workingSetBytes: 12 * GiB + 2000, kvBytes: 5 * GiB }));
	assert(low2.reason === "low_memory", "large kv declines");
	// padded size against binding limits
	const big = choose(inp({ tableBytes: 1001, maxStorageBufferBindingSize: 1001 }));
	assert(big.arm === "opfs" && big.reason === "too_large", `padded table over binding limit, got ${JSON.stringify(big)}`);
	const big2 = choose(inp({ tableBytes: 1001, maxBufferSize: 1003 }));
	assert(big2.reason === "too_large", "padded table over maxBufferSize");
	assert(choose(inp({ tableBytes: 1001, maxBufferSize: 1004, maxStorageBufferBindingSize: 1004 })).reason === "fits", "padded size exactly at limits fits");
	// other controls
	assert(choose(inp({ mode: "off" })).reason === "off", "off");
	assert(choose(inp({ bits: 7 })).reason === "bits", "bits");
	assert(choose(inp({ mode: "auto", ramBytes: 12 * GiB })).reason === "auto_tight", "auto_tight");
	assert(choose(inp({ tableBytes: 0x100000000 })).reason === "too_large", "tableBytes over 4 GiB-1");

	// param buffer head-count guard
	const hashOf = (ngramSize: number, headsPerNgram: number) => {
		const numHeads = (ngramSize - 1) * headsPerNgram;
		return { numHeads, headsPerNgram, ngramSize, eos: 2, multipliers: Array.from({ length: 8 }, (_, i) => BigInt(i + 3)), vocab: Array.from({ length: Math.max(numHeads, 1) }, (_, i) => 100 + i), offsets: Array.from({ length: Math.max(numHeads, 1) }, (_, i) => i * 10) };
	};
	const table = { data: new Uint8Array(8), rows: 4, dim: 8, bits: 4, groupSize: 64, weightCols: 1, scaleCols: 1, weightOffset: 0, scaleOffset: 0, biasOffset: 0 };
	const plan = { batchSize: 1, seqLen: 1, rowCount: 1, outputPairs: 4, outputBytes: 16, workgroups: 1 };
	const ab = pb(hashOf(5, 8), table, plan) as ArrayBuffer; // 32 heads: allowed
	const u = new Uint32Array(ab);
	assert(u[2] === 32 && u[32 + 31] === 131 && u[64 + 31] === 310, "32-head serialization");
	assert(new Uint32Array(pb(hashOf(2, 1), table, plan))[2] === 1, "1-head serialization");
	for (const bad of [hashOf(5, 10), hashOf(4, 11), { ...hashOf(2, 1), numHeads: 0 }, { ...hashOf(2, 1), numHeads: 2.5 }]) {
		let err: unknown;
		try { pb(bad, table, plan); } catch (e) { err = e; }
		assert(err instanceof RangeError, `numHeads ${bad.numHeads} must throw RangeError, got ${err}`);
	}
}
