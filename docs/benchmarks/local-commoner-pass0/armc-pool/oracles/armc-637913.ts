import { assert, importFrom } from "../lib.ts";
import fs from "node:fs"; import os from "node:os"; import path from "node:path"; import { spawnSync } from "node:child_process";
export default async function (wt: string) {
	const m = await importFrom(wt, "sagas/live-voice/eval/real-eval.ts");
	const score = m.scoreExternalPredictions; assert(typeof score === "function", "Missing scoreExternalPredictions");
	// API: HOLD event with constant 0.5 scores; threshold decides false EOT.
	const ev = { conv: "c", split: "dev", side: "a", label: "HOLD", unitStart: 0, pauseStart: 1.0, nextEventAt: 1.6, gapMs: 600, unitDurMs: 1000, unitWords: 3, priorPauses: 0, nextSameStart: 1.6 };
	const events = { eots: [ev], overlaps: [] };
	const preds = new Map([["c:a", { conv: "c", side: "a", rowMs: 80, eot: Array(40).fill(0.5), int: Array(40).fill(0.5) }]]);
	const fe = (o: any) => score(events, preds, o).eot.all.false_eot_rate;
	assert(fe({ eotThreshold: 0.4 }) === 1, "threshold 0.4 should trigger false EOT");
	assert(fe({ eotThreshold: 0.6 }) === 0, "threshold 0.6 should not trigger");
	assert(fe({}) === 1 && fe({ eotThreshold: undefined }) === 1, "default threshold 0.31 should trigger");
	fe({ eotThreshold: 0 }); fe({ eotThreshold: 1 }); score(events, preds, { intThreshold: 0 }); score(events, preds, { intThreshold: 1 });
	for (const bad of [NaN, -0.01, 1.01, Infinity, -Infinity, 5]) {
		for (const k of ["eotThreshold", "intThreshold"]) {
			let err: unknown; try { score(events, preds, { [k]: bad }); } catch (e) { err = e; }
			assert(err instanceof RangeError, `${k}=${bad} should throw RangeError, got ${err}`);
		}
	}
	// CLI.
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "armc637913-"));
	try {
		fs.writeFileSync(path.join(dir, "conv_zz.json"), JSON.stringify({ duration_seconds: 10, sample_rate: 48000, transcripts: { a: { words: [] }, b: { words: [] } } }));
		const pf = path.join(dir, "p.jsonl"); fs.writeFileSync(pf, JSON.stringify({ conv: "conv_zz", side: "a", eot: [0.1], int: [0.1] }) + "\n");
		const run = (...extra: string[]) => spawnSync("bun", [path.join(wt, "sagas/live-voice/eval/real-eval.ts"), "score", "--src", dir, "--only", "conv_zz", "--predictions", pf, ...extra], { encoding: "utf8", timeout: 15000 });
		const okRuns: string[][] = [[], ["--eot-thresh", "0.5", "--int-thresh", "0.1"], ["--eot-thresh", "0"], ["--int-thresh", "1"]];
		for (const a of okRuns) { const r = run(...a); assert(r.status === 0 && /"report"/.test(r.stdout), `valid CLI ${a.join(" ")} failed: ${r.status} ${r.stderr.slice(0, 200)}`); }
		const bad: string[][] = [["--eot-thresh", "abc"], ["--int-thresh", "abc"], ["--eot-thresh"], ["--int-thresh"], ["--eot-thresh", "--int-thresh", "0.2"],
			["--eot-thresh", "1.5"], ["--int-thresh", "-0.1"], ["--eot-thresh", ""], ["--int-thresh", "  "], ["--eot-thresh", "NaN"]];
		for (const a of bad) { const r = run(...a); assert(r.status !== 0 && !/"report"/.test(r.stdout), `invalid CLI ${JSON.stringify(a)} accepted (status ${r.status})`); }
	} finally { fs.rmSync(dir, { recursive: true, force: true }); }
}
