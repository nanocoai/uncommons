#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Arm C pool oracle entry point, same CLI contract as docs/benchmarks/local-commoner-pass0/oracles.ts:
//   bun oracles.ts --worktree <dir> --oracle <id>   (exit 0 PASS, 1 FAIL)
import path from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const opt = (flag: string) => {
	const i = args.indexOf(flag);
	return i >= 0 ? args[i + 1] : undefined;
};
const worktree = opt("--worktree");
const id = opt("--oracle");
if (!worktree || !id || !/^armc-[0-9a-f]{6}$/.test(id)) {
	console.error("usage: bun oracles.ts --worktree <dir> --oracle armc-xxxxxx");
	process.exit(2);
}
try {
	const mod = await import(pathToFileURL(path.join(import.meta.dir, "oracles", `${id}.ts`)).href);
	await mod.default(path.resolve(worktree));
	console.log(`PASS ${id}`);
	process.exit(0);
} catch (err) {
	console.error(`FAIL ${id}: ${err instanceof Error ? err.message : String(err)}`);
	process.exit(1);
}
