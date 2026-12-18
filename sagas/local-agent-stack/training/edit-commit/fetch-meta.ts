// SPDX-License-Identifier: MIT
// Usage: bun fetch-meta.ts meta.json rows_*.json
import { rename, rm } from "node:fs/promises";

const [outPath, ...pages] = process.argv.slice(2);
if (!outPath || !pages.length) throw new Error("usage: bun fetch-meta.ts meta.json rows_*.json");
const requested = new Set<string>();
for (const f of pages) for (const r of (await Bun.file(f).json()).rows) requested.add(r.row.task_id);
const ids = [...requested];
type Meta = { repo: string; base_commit: string; gold_files: string[] };
const out = new Map<string, Meta>();
const partial = outPath + ".partial";
if (await Bun.file(partial).exists()) {
	const saved = await Bun.file(partial).json();
	if (JSON.stringify(saved.ids) === JSON.stringify(ids)) {
		for (const [id, meta] of saved.entries) out.set(id, meta);
	}
}

async function writeAtomic(path: string, value: unknown) {
	const tmp = path + "." + process.pid + ".tmp";
	await Bun.write(tmp, JSON.stringify(value));
	await rename(tmp, path);
}

async function collect(chunk: string[], split: boolean): Promise<void> {
	const where = chunk.map((id) => `"instance_id"='${id.replace(/'/g, "''")}'`).join(" OR ");
	const url = `https://datasets-server.huggingface.co/filter?dataset=nebius/SWE-rebench-V2&config=default&split=train&where=${encodeURIComponent(where)}&length=100`;
	let page;
	try {
		const response = await fetch(url, { signal: AbortSignal.timeout(30000) });
		if (response.status >= 400 && response.status < 500) split = false;
		if (!response.ok) throw new Error(`HTTP ${response.status}`);
		page = await response.json();
		if (page?.error || !Array.isArray(page?.rows)) throw new Error(page?.error ?? "missing rows");
	} catch (error) {
		if (!split) throw new Error(`metadata fetch failed at ${chunk[0]}. Rerun to resume.`, { cause: error });
		const mid = Math.ceil(chunk.length / 2);
		console.warn(`Retrying ${chunk.length} IDs in smaller batches`);
		await collect(chunk.slice(0, mid), false);
		await collect(chunk.slice(mid), false);
		return;
	}
	for (const { row } of page.rows) {
		if (!chunk.includes(row.instance_id) || !row.repo || !row.base_commit || typeof row.patch !== "string") {
			throw new Error(`Invalid metadata for ${row.instance_id}`);
		}
		out.set(row.instance_id, { repo: row.repo, base_commit: row.base_commit,
			gold_files: [...row.patch.matchAll(/^diff --git a\/(\S+)/gm)].map((m) => m[1]) });
	}
	await writeAtomic(partial, { ids, entries: [...out] });
}

const pending = ids.filter((id) => !out.has(id));
for (let i = 0; i < pending.length; i += 20) {
	const chunk = pending.slice(i, i + 20);
	await collect(chunk, chunk.length > 1);
}
if (out.size !== ids.length || ids.some((id) => !out.has(id))) throw new Error(`Found ${out.size} of ${ids.length} tasks. Rerun to resume.`);
await writeAtomic(outPath, Object.fromEntries(ids.map((id) => [id, out.get(id)])));
await rm(partial, { force: true });
console.log("found", out.size, "of", ids.length);
