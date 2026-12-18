import { assert } from "../lib.ts";
import fs from "node:fs"; import os from "node:os"; import path from "node:path"; import { spawnSync } from "node:child_process";
export default async function (wt: string) {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "armc12e50c-"));
	try {
		const script = path.join(wt, "sagas/live-voice/codec/judge-rows.ts");
		const bun = (...a: string[]) => spawnSync("bun", [script, ...a], { encoding: "utf8", timeout: 20000 });
		const rec = (p50: number, extra: any = {}) => ({ result: { model_id: "inkling", parts: "all", rows: 120, pace_ms: 0, row_ms_p50: p50, row_ms_p95: p50 + 5, gpu_ms_p50: 3, late_rows_over_75ms: 0, gpu_errors: 0 }, timing_env: { record_eligible: true, record_blockers: [], build: { tabCommit: "abc" }, host: {} }, ...extra });
		const put = (name: string, o: unknown) => { const p = path.join(dir, name); fs.writeFileSync(p, typeof o === "string" ? o : JSON.stringify(o)); return p; };
		const gate = (o: unknown) => bun("--gate", put("g.json", o)).status;
		// Gate controls.
		assert(gate(rec(100)) === 0, "valid receipt should pass gate");
		assert(gate({ result: { error: "boom" } }) === 0, "plain error receipt should pass gate");
		assert(gate("not json") === 2, "unparseable receipt must stop");
		assert(gate({ result: { row_ms_p50: 5 }, timing_env: { record_blockers: ["tab hidden"] } }) === 2, "hidden blocker must stop");
		assert(gate({ result: { error: "no adapter" } }) === 2, "adapter error must stop");
		// Gate: malformed receipts stop.
		const badGate: [string, unknown][] = [
			["empty result", { result: {} }],
			["blank error only", { result: { error: "  " } }],
			["string p50", { result: { row_ms_p50: "5" } }],
			["zero p50", { result: { row_ms_p50: 0 } }],
			["non-string error", { result: { error: 5, row_ms_p50: 5 } }],
			["string blockers", { result: { row_ms_p50: 5 }, timing_env: { record_blockers: "hidden" } }],
			["non-string blocker entry", { result: { row_ms_p50: 5 }, timing_env: { record_blockers: [1] } }],
			["timing_env array", { result: { row_ms_p50: 5 }, timing_env: [] }],
			["result array", { result: [] }],
			["top-level array", []],
		];
		for (const [n, o] of badGate) assert(gate(o) === 2, `gate accepted malformed receipt: ${n}`);
		// Directory mode.
		const round = (p50s: number[]) => { for (const f of fs.readdirSync(dir)) fs.rmSync(path.join(dir, f)); p50s.forEach((p, i) => put(`inkling-all-${i + 1}.json`, rec(p))); };
		round([100, 100, 110]);
		let r = bun(dir, "--chip", "Apple M1");
		assert(r.status === 0 && /RECORDABLE/.test(r.stdout) && !/NOT RECORDABLE/.test(r.stdout), `exact 10% spread should be recordable: ${r.stdout.slice(-200)}`);
		round([100, 100, 111]);
		r = bun(dir, "--chip", "Apple M1"); assert(r.status === 1 && /NOT RECORDABLE/.test(r.stdout), "11% spread must not be recordable");
		for (const [n, bad] of [["string blockers", rec(100, { timing_env: { record_eligible: false, record_blockers: "x" } })], ["empty result", { result: {}, timing_env: { record_eligible: true } }], ["result string", { result: "x" }]] as [string, unknown][]) {
			round([100, 100, 100]); put("inkling-all-2.json", bad);
			r = bun(dir, "--chip", "Apple M1");
			assert(r.status === 1 && /NOT RECORDABLE/.test(r.stdout), `${n}: expected NOT RECORDABLE exit 1, got ${r.status} ${r.stderr.slice(0, 150)}`);
			const s = JSON.parse(fs.readFileSync(path.join(dir, "summary.json"), "utf8")); assert(s.verdict === "NOT RECORDABLE", `${n}: summary verdict ${s.verdict}`);
		}
	} finally { fs.rmSync(dir, { recursive: true, force: true }); }
}
