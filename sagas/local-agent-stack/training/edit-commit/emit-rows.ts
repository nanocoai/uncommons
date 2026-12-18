// SPDX-License-Identifier: MIT
// Emit edit-commit SFT rows: pi-agent SWE-rebench traces (T2 prefixes) re-rendered with the Wave-1 runner's own tool outputs.
// Each row: system (FROZEN_EDIT_SYSTEM_PROMPT) + issue text + action-only assistant turns (content "", reasoning dropped)
// + tool results replayed at the task's base commit, ending with the first (commit) edit turn.
// Rows are kept only if every edit_file in the commit turn applies exactly once, no prefix read/list errors, and the commit
// turn is one of the runner's 10 edit-mode replies.
// usage: bun emit-rows.ts [--runner <run-wave1.ts>] --rows rows_*.json --meta meta.json --ids t2.jsonl --out rows.jsonl [--limit N]
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createHash } from "node:crypto";
import { gunzipSync } from "node:zlib";
import { mapCall } from "./map-traces.ts";

const argv = process.argv.slice(2);
const opt = (k: string) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : undefined; };
// every path after each occurrence of the flag, up to the next --flag (so a shell-expanded --rows rows_*.json works)
const multi = (k: string) => argv.flatMap((a, i) => { if (a !== k) return []; const v: string[] = []; for (let j = i + 1; j < argv.length && !argv[j].startsWith("--"); j++) v.push(argv[j]); return v; });
const runnerPath = path.resolve(opt("--runner") ?? path.join(import.meta.dir, "../../eval/run-wave1.ts"));
const navPath = path.join(path.dirname(runnerPath), "../nav-aids.ts");
const { buildWave1Tools } = await import(runnerPath);
const { GrepContextCollector } = await import(navPath);
const runnerSrc = fs.readFileSync(runnerPath, "utf8");
// The prompt is not exported; evaluate its array literal from the runner source so the text is never copied by hand.
const lit = runnerSrc.match(/const FROZEN_EDIT_SYSTEM_PROMPT = (\[[\s\S]*?\])\.join\(" "\);/);
if (!lit) throw new Error("FROZEN_EDIT_SYSTEM_PROMPT not found in runner");
const SYSTEM: string = (JSON.parse(lit[1].replace(/,\s*\]$/, "]")) as string[]).join(" ");
const TOOLS = buildWave1Tools("edit");
const MAX_COMMIT_ROUND = 10; // edit mode runs rounds 0..9: the 10th reply is still in budget (bramble #23292)

const meta = JSON.parse(fs.readFileSync(opt("--meta")!, "utf8"));
const wantIds = new Set(fs.readFileSync(opt("--ids")!, "utf8").split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l).task_id));
const raw = new Map<string, any>();
for (const f of multi("--rows")) for (const r of JSON.parse(fs.readFileSync(f, "utf8")).rows ?? []) if (wantIds.has(r.row.task_id) && !raw.has(r.row.task_id)) raw.set(r.row.task_id, r.row);
const limit = Number(opt("--limit") ?? Infinity);
const WORK = fs.mkdtempSync(path.join(process.env.EMIT_WORK ?? os.tmpdir(), "emit-"));

// Download a codeload tarball and extract regular files in-process (no child processes), stripping the top folder.
// Symlinks are skipped: the runner never follows them.
async function fetchTree(url: string, dest: string): Promise<boolean> {
	let buf: Buffer;
	try { const res = await fetch(url, { signal: AbortSignal.timeout(180_000) }); if (!res.ok) return false; buf = gunzipSync(Buffer.from(await res.arrayBuffer())); } catch { return false; }
	const str = (o: number, n: number) => buf.toString("utf8", o, o + n).replace(/\0[\s\S]*$/, "");
	let off = 0; let longName: string | null = null;
	while (off + 512 <= buf.length && buf[off] !== 0) {
		const size = parseInt(str(off + 124, 12).trim() || "0", 8); const type = String.fromCharCode(buf[off + 156] || 48);
		const prefix = str(off + 345, 155); const body = off + 512;
		let name = longName ?? (prefix ? `${prefix}/${str(off, 100)}` : str(off, 100)); longName = null;
		if (type === "x") { const m = buf.toString("utf8", body, body + size).match(/\d+ path=([^\n]*)\n/); if (m) longName = m[1]; }
		else if (type === "L") longName = buf.toString("utf8", body, body + size).replace(/\0+$/, "");
		else if (type === "0" || type === "5") {
			const rel = name.split("/").slice(1).join("/");
			if (rel && !rel.split("/").includes("..")) {
				const abs = path.join(dest, rel);
				if (type === "5") fs.mkdirSync(abs, { recursive: true });
				else { fs.mkdirSync(path.dirname(abs), { recursive: true }); fs.writeFileSync(abs, buf.subarray(body, body + size)); }
			}
		}
		off = body + Math.ceil(size / 512) * 512;
	}
	return true;
}

// Path rules mirror run-wave1.ts resolveSafeWorktreePath (no absolute, no .., no hidden segments).
function resolve(root: string, raw: string, allowRoot = false): { abs: string; rel: string } | null {
	const t = String(raw ?? "").trim();
	if (t.startsWith("/") || t.includes("\0") || t.includes("\\")) return null;
	const cleaned = t.replace(/^(?:\.\/)+/, "") || (allowRoot && (t === "" || t === "." || /^\.\/+$/.test(t)) ? "." : "");
	if (!cleaned) return null;
	const abs = path.resolve(root, cleaned); const rel = path.relative(root, abs);
	if (!rel) return allowRoot ? { abs: root, rel: "." } : null;
	if (rel === ".." || rel.startsWith("../") || rel.split("/").some((p) => p.startsWith("."))) return null;
	if (fs.existsSync(abs) && path.relative(root, fs.realpathSync(abs)).startsWith("..")) return null;
	return { abs, rel };
}
function walk(root: string, dir: string, visit: (abs: string, rel: string) => boolean) {
	for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
		if (e.isSymbolicLink() || e.name.startsWith(".") || e.name === "node_modules") continue;
		const p = path.join(dir, e.name);
		if (e.isDirectory()) { if (!walk(root, p, visit)) return false; } else if (e.isFile() && !visit(p, path.relative(root, p))) return false;
	}
	return true;
}
type Out = { text: string; err?: string; edit?: "ok" | "missing" | "multi" | "invalid" };
function run(root: string, tool: string, a: any): Out {
	if (tool === "read_file") {
		const r = resolve(root, a.path);
		if (!r || !fs.existsSync(r.abs) || !fs.statSync(r.abs).isFile()) return { text: `ERROR: File not found: ${String(a.path || "")}`, err: "read" };
		const lines = fs.readFileSync(r.abs, "utf8").split("\n");
		const start = Math.max(1, Math.floor(Number(a.start_line ?? 1)) || 1);
		if (start > lines.length) return { text: `File: ${r.rel} has ${lines.length} lines (requested start_line=${start} is past EOF).` };
		const reqEnd = Math.floor(Number(a.end_line ?? start + 199)) || start + 199;
		const end = Math.min(lines.length, Math.max(start, Math.min(start + 249, reqEnd)));
		return { text: `File: ${r.rel} (lines ${start}-${end} of ${lines.length})\n${lines.slice(start - 1, end).map((l, i) => `${start + i}: ${l}`).join("\n")}` };
	}
	if (tool === "grep_search") {
		const q = String(a.query || ""); const r = resolve(root, a.path || ".", true);
		if (!q) return { text: "ERROR: grep_search requires non-empty query", err: "grep" };
		if (!r || !fs.existsSync(r.abs)) return { text: `ERROR: Path not found: ${String(a.path || "")}`, err: "grep" };
		const c = new GrepContextCollector({ contextLines: 2 });
		const scan = (abs: string, rel: string) => { if (c.capped) return false; c.scanLines(rel, fs.readFileSync(abs, "utf8").split("\n"), q); return !c.capped; };
		fs.statSync(r.abs).isFile() ? scan(r.abs, r.rel) : walk(root, r.abs, scan);
		return { text: c.format(q, r.rel) };
	}
	if (tool === "list_files") {
		const r = resolve(root, a.dir || ".", true);
		if (!r || !fs.existsSync(r.abs) || !fs.statSync(r.abs).isDirectory()) return { text: `ERROR: Directory not found: ${String(a.dir || "")}`, err: "list" };
		const ents = fs.readdirSync(r.abs, { withFileTypes: true }).filter((e) => !e.isSymbolicLink() && !e.name.startsWith(".") && e.name !== "node_modules");
		return { text: ents.slice(0, 80).map((e) => `${e.name}${e.isDirectory() ? "/" : ""}`).join("\n") };
	}
	if (tool === "edit_file") {
		const r = resolve(root, a.path);
		if (!r || !fs.existsSync(r.abs) || !fs.statSync(r.abs).isFile()) return { text: `ERROR: File not found: ${String(a.path || "")}`, edit: "missing" };
		if (typeof a.old_string !== "string" || !a.old_string || typeof a.new_string !== "string") return { text: "ERROR: edit_file requires string old_string and new_string", edit: "invalid" };
		const s = fs.readFileSync(r.abs, "utf8"); const i = s.indexOf(a.old_string);
		if (i < 0) return { text: "ERROR: old_string not found", edit: "missing" };
		if (s.indexOf(a.old_string, i + 1) >= 0) return { text: "ERROR: old_string matched multiple locations", edit: "multi" };
		fs.writeFileSync(r.abs, s.slice(0, i) + a.new_string + s.slice(i + a.old_string.length));
		return { text: `OK: Updated ${r.rel}`, edit: "ok" };
	}
	throw new Error(`unmapped tool ${tool}`);
}

// Rebuild kept turns from the raw trace (same rules as the T2 census: drop exec/git_read/noop calls, stop at first edit).
function turnsOf(row: any): { calls: { tool: string; args: any }[] }[] | null {
	const st = { root: "" }; const seen = new Set<string>(); const turns: { calls: { tool: string; args: any }[] }[] = [];
	for (const m of JSON.parse(row.messages)) {
		if (m.role !== "assistant" || !m.tool_calls?.length) continue;
		const cs = m.tool_calls.flatMap((tc: any) => mapCall(tc, st));
		// no edits before the commit turn, so an exact repeat of a read-only call returns identical output: drop it (runner counts repeats)
		const fresh = (c: any) => { const k = c.tool + JSON.stringify(c.args); return seen.has(k) ? false : (seen.add(k), true); };
		const commit = cs.some((c: any) => /^(edit|edit_empty|write|bash_edit)$/.test(c.kind));
		if (cs.some((c: any) => !(commit ? /^(map|noop|exec|git_read|edit)$/ : /^(map|noop|exec|git_read)$/).test(c.kind))) return null;
		if (commit) {
			const kept = cs.filter((c: any) => c.tool && (c.kind === "edit" || (c.kind === "map" && fresh(c))));
			turns.push({ calls: kept.map((c: any) => ({ tool: c.tool, args: c.args })) });
			return turns;
		}
		const kept = cs.filter((c: any) => c.kind === "map" && c.tool && fresh(c));
		if (kept.length) turns.push({ calls: kept.map((c: any) => ({ tool: c.tool, args: c.args })) });
	}
	return null;
}
const issueOf = (row: any) => {
	const u = JSON.parse(row.messages).find((m: any) => m.role === "user");
	const s = typeof u.content === "string" ? u.content : u.content.map((p: any) => p.text ?? "").join("");
	const i = s.indexOf("\n# Task\n");
	return (i >= 0 ? s.slice(i + "\n# Task\n".length) : s).trim();
};

const isGlobRead = (c: { tool: string; args: any }) => c.tool === "read_file" && /[*?[]/.test(c.args.path);
const out: string[] = []; const tally: Record<string, number> = {};
const bump = (k: string) => (tally[k] = (tally[k] ?? 0) + 1);
let n = 0;
for (const [id, row] of raw) {
	if (n++ >= limit) break;
	const turns0 = turnsOf(row);
	if (!turns0) { bump("drop_unmappable"); continue; }
	// Only skip the download when expansion cannot remove a repeated read turn.
	if (turns0.length > MAX_COMMIT_ROUND && !turns0.some((t) => t.calls.some(isGlobRead))) { bump("drop_commit_after_r10"); continue; }
	const mt = meta[id];
	if (!mt?.repo || !mt?.base_commit) { bump("drop_no_meta"); continue; }
	const dir = path.join(WORK, "repo");
	fs.rmSync(dir, { recursive: true, force: true }); fs.mkdirSync(dir);
	if (!(await fetchTree(`https://codeload.github.com/${mt.repo}/tar.gz/${mt.base_commit}`, dir))) { bump("drop_fetch"); continue; }
	const root = fs.realpathSync(dir);
	// shell globs (cat dir/*.py) read every match: expand them against the checkout, one read_file per file (cap 8).
	// A glob with no match drops the row; exact repeats created by expansion are removed like any other repeat.
	let globMiss = false; const seen = new Set<string>();
	const turns = turns0.map((t0) => ({ calls: t0.calls.flatMap((c) => {
		if (!isGlobRead(c)) return [c];
		const hits = [...new Bun.Glob(c.args.path).scanSync({ cwd: root, onlyFiles: true })].sort().slice(0, 8);
		if (!hits.length) globMiss = true;
		return hits.map((p) => ({ tool: c.tool, args: { ...c.args, path: p } }));
	}).filter((c) => { if (c.tool === "edit_file") return true; const key = c.tool + JSON.stringify(c.args); return seen.has(key) ? false : (seen.add(key), true); }) }))
		.filter((t) => t.calls.length);
	const msgs: any[] = [{ role: "system", content: SYSTEM }, { role: "user", content: issueOf(row) }];
	let bad = globMiss ? "prefix_glob_error" : turns.length > MAX_COMMIT_ROUND ? "commit_after_r10" : ""; let k = 0;
	for (const t of bad ? [] : turns) {
		const calls = t.calls.map((c) => ({ id: `call_${++k}`, type: "function", function: { name: c.tool, arguments: JSON.stringify(c.args) } }));
		msgs.push({ role: "assistant", content: "", tool_calls: calls });
		for (const [ci, c] of t.calls.entries()) {
			const o = run(root, c.tool, c.args);
			if (o.err && o.err !== "grep") bad ||= `prefix_${o.err}_error`;
			if (o.edit && o.edit !== "ok") bad ||= `edit_${o.edit}`;
			msgs.push({ role: "tool", tool_call_id: calls[ci].id, name: c.tool, content: o.text });
		}
	}
	fs.rmSync(dir, { recursive: true, force: true });
	if (bad) { bump(`drop_${bad}`); continue; }
	bump("kept");
	out.push(JSON.stringify({ task_id: id, repo: mt.repo, base_commit: mt.base_commit, commit_round: turns.length, messages: msgs, tools: TOOLS }));
	console.error(`kept ${id} r${turns.length}`);
}
fs.rmSync(WORK, { recursive: true, force: true });
fs.writeFileSync(opt("--out")!, out.join("\n") + (out.length ? "\n" : ""));
const sha = (f: string) => createHash("sha256").update(fs.readFileSync(f)).digest("hex").slice(0, 16);
console.log(JSON.stringify({ considered: Math.min(raw.size, limit), tally, runner_sha256_16: sha(runnerPath), nav_aids_sha256_16: sha(navPath), system_prompt: SYSTEM }, null, 1));
