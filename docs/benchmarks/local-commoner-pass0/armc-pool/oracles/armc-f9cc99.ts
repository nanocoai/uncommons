import { assert } from "../lib.ts";
import fs from "node:fs"; import os from "node:os"; import path from "node:path"; import { spawnSync } from "node:child_process";
export default async function (wt: string) {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "armcf9cc99-"));
	try {
		const meta = JSON.stringify({ duration_seconds: 10, sample_rate: 48000, transcripts: { a: { words: [] }, b: { words: [] } } });
		for (const c of ["conv_zz", "conv_yy"]) fs.writeFileSync(path.join(dir, c + ".json"), meta);
		const pf = path.join(dir, "p.jsonl"); fs.writeFileSync(pf, JSON.stringify({ conv: "conv_zz", side: "a", eot: [0.1], int: [0.1] }) + "\n");
		const run = (cmd: string, only: string) => spawnSync("bun", [path.join(wt, "sagas/live-voice/eval/real-eval.ts"), cmd, "--src", dir, "--only", only, ...(cmd === "score" ? ["--predictions", pf] : [])], { encoding: "utf8", timeout: 15000 });
		// Control: distinct IDs, order preserved.
		const ok = run("score", "conv_zz,conv_yy");
		assert(ok.status === 0, `distinct score failed: ${ok.stderr.slice(0, 200)}`);
		const j = JSON.parse(ok.stdout);
		assert(JSON.stringify(j.convs) === JSON.stringify(["conv_zz", "conv_yy"]), `convs order changed: ${JSON.stringify(j.convs)}`);
		for (const cmd of ["score", "baseline"]) for (const only of ["conv_zz,conv_zz", "conv_zz,conv_yy,conv_zz"]) {
			const r = run(cmd, only);
			const dupId = only.split(",")[0]!;
			assert(r.status !== 0, `${cmd} ${only} accepted (exit 0)`);
			assert(!/"report"/.test(r.stdout), `${cmd} ${only} printed a report`);
			assert(/duplicate/i.test(r.stderr) && r.stderr.includes(dupId), `${cmd} ${only}: stderr lacks duplicate/id: ${r.stderr.slice(0, 200)}`);
		}
	} finally { fs.rmSync(dir, { recursive: true, force: true }); }
}
