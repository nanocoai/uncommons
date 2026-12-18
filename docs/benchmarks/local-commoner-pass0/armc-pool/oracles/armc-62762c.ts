import { assert } from "../lib.ts";
import fs from "node:fs"; import os from "node:os"; import path from "node:path"; import { spawnSync } from "node:child_process";
export default async function (wt: string) {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "armc62762c-"));
	try {
		const script = path.join(wt, "sagas/live-voice/eval/run-eval.ts");
		const bun = (...a: string[]) => spawnSync("bun", [script, ...a], { encoding: "utf8", timeout: 30000, maxBuffer: 1 << 26 });
		const fx = path.join(dir, "fx"), outs = path.join(dir, "outs");
		let r = bun("fixtures", "--out", fx, "--per-level", "1"); assert(r.status === 0, `fixtures failed: ${r.stderr.slice(0, 200)}`);
		r = bun("respond", "--responder", "ideal", "--fixtures", fx, "--out", outs); assert(r.status === 0, `respond failed: ${r.stderr.slice(0, 200)}`);
		const clean = bun("score", "--fixtures", fx, "--outputs", outs); assert(clean.status === 0 && clean.stdout.length > 10, "clean score failed");
		const mpath = path.join(fx, "manifest.json"), orig = fs.readFileSync(mpath, "utf8"), man = JSON.parse(orig);
		// Duplicate an existing case (same id, same WAV, same sha).
		man.cases.push({ ...man.cases[0] });
		fs.writeFileSync(mpath, JSON.stringify(man, null, 2));
		const s = bun("score", "--fixtures", fx, "--outputs", outs);
		assert(s.status !== 0 && s.stdout.trim() === "", `score accepted duplicate id (status ${s.status})`);
		const out2 = path.join(dir, "outs2");
		const rr = bun("respond", "--responder", "ideal", "--fixtures", fx, "--out", out2);
		assert(rr.status !== 0, "respond accepted duplicate id");
		assert(!fs.existsSync(out2) || fs.readdirSync(out2).length === 0, "respond wrote outputs for duplicate manifest");
		// Duplicate in the middle also rejected.
		const man2 = JSON.parse(orig); man2.cases.splice(2, 0, { ...man2.cases[1] });
		fs.writeFileSync(mpath, JSON.stringify(man2, null, 2));
		assert(bun("score", "--fixtures", fx, "--outputs", outs).status !== 0, "mid-list duplicate accepted by score");
		// Restored manifest scores as before.
		fs.writeFileSync(mpath, orig);
		const again = bun("score", "--fixtures", fx, "--outputs", outs);
		assert(again.status === 0 && again.stdout === clean.stdout, "restored manifest score changed");
		// SHA tamper still rejected.
		const wav = path.join(fx, man.cases[0].id + ".user.wav"), buf = fs.readFileSync(wav); buf[buf.length - 3] ^= 0x55; fs.writeFileSync(wav, buf);
		assert(bun("score", "--fixtures", fx, "--outputs", outs).status !== 0, "tampered WAV accepted");
	} finally { fs.rmSync(dir, { recursive: true, force: true }); }
}
