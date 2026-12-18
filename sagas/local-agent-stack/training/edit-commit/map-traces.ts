// SPDX-License-Identifier: MIT
// Map pi-agent (read/bash/edit/write) SWE-rebench traces onto Commons Wave-1 tools
// (read_file, grep_search, list_files, edit_file, check_syntax). CPU-only census.
// usage: META=meta.json bun map-traces.ts rows_*.json [--dump t2.jsonl]   (census; also imported by emit-rows.ts)
type Call = { kind: string; tool?: string; args?: any; raw: string };
const argv = process.argv.slice(2);
const dumpAt = argv.indexOf("--dump");
const dumpPath = dumpAt >= 0 ? argv[dumpAt + 1] : null;
const files = argv.filter((a, i) => a.endsWith(".json") && (dumpAt < 0 || i !== dumpAt + 1));

const isTestPath = (p: string) => /(^|\/)(tests?|testing)(\/|$)|(^|\/)test_[^/]*\.py$|_test\.py$|conftest\.py$/.test(p);
const META = /[.*+?^${}()|[\]\\]/;

function rel(p: string, root: string): string {
	let s = p.replace(/^['"]|['"]$/g, "");
	if (root && s.startsWith(root + "/")) s = s.slice(root.length + 1);
	else if (/^\/[^/]+\//.test(s)) s = s.replace(/^\/[^/]+\//, "");
	return s.replace(/^\.\//, "") || ".";
}
// naive shell tokenizer (quotes aware, no expansion)
function toks(s: string): string[] {
	const out: string[] = []; let cur = ""; let q: string | null = null; let any = false;
	for (let i = 0; i < s.length; i++) {
		const c = s[i];
		if (q) { if (c === q) q = null; else if (c === "\\" && q === '"' && i + 1 < s.length && /[$`"\\\n]/.test(s[i + 1])) cur += s[++i]; else cur += c; }
		else if (c === "'" || c === '"') { q = c; any = true; }
		else if (/\s/.test(c)) { if (cur || any) out.push(cur); cur = ""; any = false; }
		else cur += c;
	}
	if (cur || any) out.push(cur);
	return out;
}
function splitTop(cmd: string, seps: RegExp): string[] {
	// split on separators outside quotes
	const parts: string[] = []; let cur = ""; let q: string | null = null;
	for (let i = 0; i < cmd.length; i++) {
		const c = cmd[i];
		if (q) { cur += c; if (c === q) q = null; else if (c === "\\" && i + 1 < cmd.length) cur += cmd[++i]; continue; }
		if (c === "'" || c === '"') { q = c; cur += c; continue; }
		const rest = cmd.slice(i); const m = rest.match(seps);
		if (m && m.index === 0) { parts.push(cur); cur = ""; i += m[0].length - 1; continue; }
		cur += c;
	}
	parts.push(cur);
	return parts.map((p) => p.trim()).filter(Boolean);
}
const GREX: string[] = [];
const OTHER = new Map<string, number>(); const OTHER_EX: string[] = [];
const COSMETIC = /^(head|tail|sort|uniq|wc|nl|cut|tr|cat|sed\s+-n)(\s|$)/;

function mapSegment(seg: string, st: { root: string }): Call[] {
	const pipe = splitTop(seg, /^\|(?!\|)/);
	const head = pipe[0]; const t = toks(head.replace(/\s+2>&1|\s+2>\/dev\/null/g, ""));
	const cosmeticTail = pipe.slice(1).every((p) => COSMETIC.test(p));
	const c0 = t[0] ?? "";
	if (c0 === "cd") { st.root = t[1] ?? st.root; return [{ kind: "noop", raw: seg }]; }
	if (/^(echo|printf|true|pwd|clear)$/.test(c0)) return [{ kind: "noop", raw: seg }];
	if (c0 === "cat" && !/<<|>/.test(head)) {
		const fs = t.slice(1).filter((x) => !x.startsWith("-"));
		if (fs.length && cosmeticTail) return fs.map((f) => ({ kind: "map", tool: "read_file", args: { path: rel(f, st.root) }, raw: seg }));
	}
	if (c0 === "nl" || c0 === "sed" || c0 === "head" || c0 === "tail" || c0 === "awk") {
		if (c0 === "sed" && t.includes("-i")) return [{ kind: "bash_edit", raw: seg }];
		const f = t.slice(1).filter((x) => !x.startsWith("-") && !/^\d+$/.test(x) && !/^'?\d+,\d+p'?$/.test(x) && !/^\d+,\d+p$/.test(x)).pop();
		const rng = head.match(/(\d+),(\d+)p/);
		if (f && cosmeticTail && c0 !== "awk") {
			const args: any = { path: rel(f, st.root) };
			if (rng) { args.start_line = +rng[1]; args.end_line = +rng[2]; }
			return [{ kind: "map", tool: "read_file", args, raw: seg }];
		}
		if (c0 === "nl") { // nl -ba f | sed -n 'a,bp'
			const r2 = seg.match(/(\d+),(\d+)p/); const f2 = t.slice(1).filter((x) => !x.startsWith("-")).pop();
			if (f2) return [{ kind: "map", tool: "read_file", args: { path: rel(f2, st.root), ...(r2 ? { start_line: +r2[1], end_line: +r2[2] } : {}) }, raw: seg }];
		}
	}
	if (c0 === "grep" || c0 === "rg") {
		const flags = t.slice(1).filter((x) => x.startsWith("-"));
		const pos = t.slice(1).filter((x, i, a) => !x.startsWith("-") && !(a[i - 1] && /^(-e|--include|-A|-B|-C|-m|--max-count)$/.test(a[i - 1])));
		const pats = t.flatMap((x, i) => (t[i - 1] === "-e" ? [x] : []));
		const pat = pats.length ? null : pos[0];
		const paths = (pats.length ? pos : pos.slice(1)).map((p) => rel(p, st.root));
		const ext = c0 === "rg" || flags.some((f) => /E|P/.test(f.replace(/^--.*/, "")) && /^-[a-zA-Z]+$/.test(f));
		let alts: string[] = pats.length ? pats : pat ? (ext ? pat.split("|") : pat.split("\\|")) : [];
		alts = alts.map((x) => x.replace(/^\^|\$/g, "").replace(/\\b/g, "").replace(/\\([.()[\]{}+?*])/g, "$1"));
		if (ext) alts = alts.map((x) => x.replace(/\\s\+|\\s\*/g, " ").replace(/^\((.*)\)$/, "$1"));
		const literal = alts.length > 0 && alts.every((x) => x.length >= 2 && !(ext ? /[*+?{}()|[\]\\]|\.\*/ : /\.\*|\[[^\]]*\]|\\[swd(]|[^\\]\*/).test(x));
		if (!literal) { GREX.push(seg.slice(0, 140)); return [{ kind: "grep_regex", raw: seg }]; }
		const ps = [...new Set((paths.length ? paths : ["."]).map((x) => (/[*?]/.test(x) ? x.replace(/\/?[^/]*[*?].*$/, "") || "." : x)))];
		// multiple paths -> their common parent dir (one search per alternative)
		const common = (xs: string[]) => { if (xs.length === 1) return xs[0]; const parts = xs.map((x) => x.split("/")); const out: string[] = []; for (let i = 0; ; i++) { const v = parts[0][i]; if (v === undefined || !parts.every((q) => q[i] === v) || parts.some((q) => q.length === i + 1)) break; out.push(v); } return out.join("/") || "."; };
		const target = common(ps);
		const calls: Call[] = alts.map((q) => ({ kind: "map", tool: "grep_search", args: { query: q, path: target }, raw: seg }));
		return calls.length <= 8 ? calls : [{ kind: "grep_fanout", raw: seg }];
	}
	if (c0 === "ls" || c0 === "find" || c0 === "tree") {
		const d = t.slice(1).find((x) => !x.startsWith("-") && !/^\d+$/.test(x) && !/[*]/.test(x)) ?? ".";
		return [{ kind: "map", tool: "list_files", args: { dir: rel(d, st.root) }, raw: seg }];
	}
	if (c0 === "git") return [{ kind: /\b(diff|status|log|show)\b/.test(head) ? "git_read" : "git_other", raw: seg }];
	if (/(apply_patch|patch\s+-p|git apply|perl -pi|cat\s*>|cat\s*<<|tee\s|write_text\(|open\([^)]*["'][wa]["'])/.test(seg)) return [{ kind: "bash_edit", raw: seg }];
	if (/^(python3?|pytest|timeout|tox|pip|uv|\.\/|[A-Z_]+=|env|make|npm|node|go|cargo|bash|sh)/.test(c0)) return [{ kind: "exec", raw: seg }];
	OTHER.set(c0, (OTHER.get(c0) ?? 0) + 1); if (OTHER.get(c0) === 1) OTHER_EX.push(seg.slice(0, 160));
	return [{ kind: "other", raw: seg }];
}

function pyStr(src: string, i: number): [string, number] | null {
	const m = src.slice(i).match(/^\s*[rbu]?(\'\'\'|"""|'|")/);
	if (!m) return null; const q = m[1]; const raw = /^\s*r/.test(m[0]); let j = i + m[0].length; let out = "";
	while (j < src.length) {
		if (src.startsWith(q, j)) return [out, j + q.length];
		const c = src[j];
		if (c === "\\" && !raw) { const n = src[j + 1]; out += n === "n" ? "\n" : n === "t" ? "\t" : n === "\n" ? "" : n; j += 2; continue; }
		if (c === "\\" && raw) { out += c + src[j + 1]; j += 2; continue; }
		out += c; j++;
	}
	return null;
}
function pyEdits(body: string, st: { root: string }): Call[] | null {
	if (!/read_text\(|\.read\(\)/.test(body) || !/write_text\(|\.write\(/.test(body)) return null;
	const pm = body.match(/Path\(\s*(['"])(.+?)\1\s*\)/) ?? body.match(/open\(\s*(['"])(.+?)\1/);
	if (!pm || pm[2].startsWith("/tmp")) return null;
	const pathLits = [...body.matchAll(/(?:Path\(|open\()\s*(['"])(.+?)\1/g)].map((m) => ({ at: m.index!, p: m[2] }));
	const pathAt = (i: number) => { let best = pathLits[0]; for (const x of pathLits) if (x.at < i) best = x; return rel(best.p, st.root); };
	const calls: Call[] = [];
	// a variable may be reassigned (row 186: old/new reused for a second file): resolve by the last assignment before the use
	const assigns: { name: string; at: number; val: string }[] = [];
	for (const vm of body.matchAll(/^\s*(\w+)\s*=\s*(?=[rbu]?('''|"""|'|"))/gm)) { const r = pyStr(body, vm.index! + vm[0].length); if (r) assigns.push({ name: vm[1], at: vm.index!, val: r[0] }); }
	const varAt = (name: string, at: number) => { let v: string | undefined; for (const x of assigns) if (x.name === name && x.at < at) v = x.val; return v; };
	for (const rm of body.matchAll(/\.replace\(/g)) {
		let i = rm.index! + rm[0].length; const args: string[] = [];
		for (let k = 0; k < 2; k++) {
			const lit = pyStr(body, i);
			if (lit) { args.push(lit[0]); i = lit[1]; }
			else { const id = body.slice(i).match(/^\s*(\w+)/); const v = id ? varAt(id[1], rm.index!) : undefined; if (v === undefined) return null; args.push(v); i += id![0].length; }
			const sep = body.slice(i).match(/^\s*,?/); i += sep ? sep[0].length : 0;
		}
		if (!args[0]) return null;
		const ep = pathAt(rm.index!);
		if (!calls.some((c) => c.args.path === ep && c.args.old_string === args[0])) calls.push({ kind: "edit", tool: "edit_file", args: { path: ep, old_string: args[0], new_string: args[1] }, raw: "py_replace" });
	}
	return calls.length ? calls : null;
}
function seenIn(obs: string, old: string): string {
	const norm = (x: string) => x.replace(/^\s*\d+[:\t-]\s?/gm, "").replace(/^[\w./-]+:\d+:/gm, "");
	if (obs.includes(old)) return "exact";
	const o = norm(obs); if (o.includes(old)) return "exact_after_lineno_strip";
	const lines = old.split("\n").map((l) => l.trim()).filter((l) => l.length > 3);
	const hit = lines.filter((l) => o.includes(l)).length;
	return lines.length && hit === lines.length ? "all_lines" : hit > 0 ? "partial" : "unseen";
}
function mapCall(tc: any, st: { root: string }): Call[] {
	const n = tc.function?.name ?? tc.name;
	let a = tc.function?.arguments ?? tc.arguments; if (typeof a === "string") try { a = JSON.parse(a); } catch { a = {}; }
	if (n === "read") {
		const args: any = { path: rel(a.path, st.root) };
		if (a.offset) { args.start_line = a.offset; args.end_line = a.offset + (a.limit ?? 200) - 1; }
		return [{ kind: "map", tool: "read_file", args, raw: "read" }];
	}
	if (n === "edit") return (a.edits ?? [{ oldText: a.oldText, newText: a.newText }]).map((e: any) => ({
		kind: e.oldText ? "edit" : "edit_empty", tool: "edit_file", args: { path: rel(a.path, st.root), old_string: e.oldText, new_string: e.newText }, raw: "edit" }));
	if (n === "write") return [{ kind: "write", args: { path: rel(a.path, st.root) }, raw: "write" }];
	if (n === "bash") {
		const out: Call[] = [];
		const cmd: string = a.command ?? "";
		const hd = cmd.search(/<<-?\s*['"]?\w+/);
		const before = hd < 0 ? cmd : cmd.slice(0, hd);
		const segs = splitTop(before, /^(&&|;|\|\||\n)/);
		if (hd >= 0) { // heredoc: last pre-heredoc segment owns the body
			const last = (segs.pop() ?? "") + cmd.slice(hd);
			if (/^cd\s/.test(last)) segs.push(last);
			else { for (const seg of segs) out.push(...mapSegment(seg, st)); const pe = pyEdits(last, st); if (pe) { out.push(...pe); return out; } if (/(cat\s*>|tee\s+|open\(\s*['"])\s*\/tmp\/|repro|scratch/.test(last.split("\n")[0]) || (!/write_text|open\([^)]*['"][wa]|\.write\(/.test(last) && /cat\s*>\s*\/tmp/.test(last))) { out.push({ kind: "exec", raw: last.slice(0, 200) }); return out; } out.push({ kind: /write_text\(|open\([^)]*['"][wa]|cat\s*>|tee\s|\.write\(|apply_patch|patch\s/.test(last) ? "bash_edit" : "exec", raw: last.slice(0, 200) }); return out; }
		}
		for (const seg of segs) out.push(...mapSegment(seg, st));
		return out;
	}
	return [{ kind: "other", raw: n }];
}

export { mapCall, pyEdits, rel, isTestPath };
if (import.meta.main) {
if (process.env.DBG) { const st={root:""}; for (const c of [process.env.DBG]) console.log(JSON.stringify(mapCall({function:{name:"bash",arguments:{command:c}}}, st))); process.exit(0); }
const META_J: any = await Bun.file(process.env.META ?? "meta.json").json().catch(() => ({}));
const rows: any[] = [];
for (const f of files) for (const r of (await Bun.file(f).json()).rows ?? []) rows.push(r.row);
const seen = new Set<string>(); const uniq = rows.filter((r) => (seen.has(r.task_id) ? false : (seen.add(r.task_id), true)));
const kindCount = new Map<string, number>(); const prefixBlock = new Map<string, number>();
const res: any[] = []; const dump: string[] = [];
for (const r of uniq) {
	const msgs = JSON.parse(r.messages); const st = { root: "" };
	let round = 0; let firstEdit: any = null; const prefixKinds: string[] = []; const prefixTurns: any[] = [];
	let obs = "";
	for (const m of msgs) {
		if (m.role === "tool") { obs += "\n" + String(typeof m.content === "string" ? m.content : JSON.stringify(m.content)); continue; }
		if (m.role !== "assistant" || !(m.tool_calls?.length)) continue;
		round++;
		const calls = m.tool_calls.flatMap((tc: any) => mapCall(tc, st));
		for (const c of calls) kindCount.set(c.kind, (kindCount.get(c.kind) ?? 0) + 1);
		const ed = calls.find((c: Call) => /^(edit|edit_empty|write|bash_edit)$/.test(c.kind));
		if (ed && !firstEdit) { firstEdit = { round, ...ed, seen: ed.kind === "edit" ? seenIn(obs, ed.args.old_string) : null }; prefixTurns.push(calls.filter((c: Call) => c.kind !== "noop")); break; }
		prefixKinds.push(...calls.map((c: Call) => c.kind).filter((k: string) => k !== "noop"));
		prefixTurns.push(calls.filter((c: Call) => c.kind !== "noop"));
	}
	const rounds = msgs.filter((m: any) => m.role === "assistant" && m.tool_calls?.length).length;
	const blockers = [...new Set(prefixKinds.filter((k) => k !== "map"))];
	const mappedRoundsToEdit = firstEdit ? prefixTurns.filter((t: Call[]) => t.some((c) => c.kind === "map" || c.tool === "edit_file")).length : -1;
	res.push({ id: r.task_id, rounds, fe: firstEdit?.round ?? -1, feKind: firstEdit?.kind, seen: firstEdit?.seen, inGold: firstEdit?.args?.path && META_J[r.task_id] ? META_J[r.task_id].gold_files.includes(firstEdit.args.path) : null, via: firstEdit?.raw, feSrc: firstEdit?.args?.path ? !isTestPath(firstEdit.args.path) : null, blockers, mappedRoundsToEdit });
	for (const b of blockers) prefixBlock.set(b, (prefixBlock.get(b) ?? 0) + 1);
	if (dumpPath && firstEdit?.kind === "edit" && blockers.every((b) => /^(exec|git_read)$/.test(b)))
		dump.push(JSON.stringify({ task_id: r.task_id, first_edit_round: firstEdit.round, turns: prefixTurns.map((t: Call[]) => t.map((c) => ({ tool: c.tool, args: c.args }))) }));
}
const N = res.length; const pct = (x: number) => `${x} (${((100 * x) / N).toFixed(1)}%)`;
const q = (a: number[], p: number) => (a.length ? [...a].sort((x, y) => x - y)[Math.floor(p * (a.length - 1))] : NaN);
console.log("unique tasks", N, "of", rows.length, "rows");
console.log("call kinds (all turns):", Object.fromEntries([...kindCount].sort((a, b) => b[1] - a[1])));
const withEdit = res.filter((x) => x.fe > 0);
console.log("has any edit:", pct(withEdit.length), " first-edit kind:", Object.fromEntries(["edit", "write", "bash_edit", "edit_empty"].map((k) => [k, withEdit.filter((x) => x.feKind === k).length])));
console.log("first edit targets non-test file:", withEdit.filter((x) => x.feSrc).length, "/", withEdit.length);
console.log("prefix blockers (tasks containing kind before first edit):", Object.fromEntries([...prefixBlock].sort((a, b) => b[1] - a[1])));
const clean = res.filter((x) => x.feKind === "edit" && x.blockers.length === 0);
const cleanSrc = clean.filter((x) => x.feSrc);
const t1 = res.filter((x) => x.feKind === "edit" && x.blockers.every((b: string) => /^(git_read)$/.test(b)));
console.log("T1 clean after dropping git status/log/diff orientation turns:", pct(t1.length), " fe<=9:", t1.filter((x) => x.mappedRoundsToEdit <= 9).length, " src:", t1.filter((x) => x.feSrc).length);
const dropExec = res.filter((x) => x.feKind === "edit" && x.blockers.every((b: string) => /^(exec|git_read)$/.test(b)));
const t3 = res.filter((x) => x.feKind === "edit" && x.blockers.every((b: string) => /^(exec|git_read|grep_regex|grep_fanout)$/.test(b)));
console.log("T3 clean if regex greps also reduced/dropped:", pct(t3.length), " fe<=9:", t3.filter((x) => x.mappedRoundsToEdit <= 9).length, " fe<=13:", t3.filter((x) => x.mappedRoundsToEdit <= 13).length, " src:", t3.filter((x) => x.feSrc).length, " rounds-to-edit p25/50/75:", [0.25,0.5,0.75].map((p) => q(t3.map((x) => x.mappedRoundsToEdit), p)).join("/"));
console.log("CLEAN prefix (all pre-edit calls map + first edit is edit_file):", pct(clean.length), " of which src-file edit:", cleanSrc.length);
console.log("  + clean if exec/git_read turns dropped:", pct(dropExec.length));
for (const lim of [10, 14]) {
	const c = clean.filter((x) => x.fe <= lim - 1); const d = dropExec.filter((x) => x.mappedRoundsToEdit <= lim - 1);
	console.log(`  first edit by round ${lim - 1} (leaves >=1 check round of ${lim}): clean ${c.length}, drop-exec ${d.length}`);
}
console.log("clean first-edit round p25/50/75:", [0.25, 0.5, 0.75].map((p) => q(clean.map((x) => x.fe), p)).join("/"));
console.log("drop-exec mapped rounds-to-edit p25/50/75:", [0.25, 0.5, 0.75].map((p) => q(dropExec.map((x) => x.mappedRoundsToEdit), p)).join("/"));
if (dumpPath) { await Bun.write(dumpPath, dump.join("\n") + "\n"); console.log("dumped", dump.length, "clean prefixes ->", dumpPath); }
console.log("OTHER heads", [...OTHER].sort((a,b)=>b[1]-a[1]).slice(0,15)); console.log(OTHER_EX.slice(0,12).join("\n"));
console.log("GREX", GREX.length); for (let i=0;i<GREX.length;i+=Math.floor(GREX.length/15)+1) console.log("  ", GREX[i]);
const ce = res.filter((x) => x.seen); const tally = (xs: any[]) => { const m: any = {}; for (const x of xs) m[x.seen] = (m[x.seen] ?? 0) + 1; return m; };
console.log("first-edit old_string seen in prior observations — via edit tool:", tally(ce.filter((x) => x.via === "edit")), " via py_replace:", tally(ce.filter((x) => x.via === "py_replace")));
{ const g = (xs: any[]) => `${xs.filter((x) => x.inGold).length}/${xs.length}`; const conv = res.filter((x) => x.feKind === "edit");
console.log("first edit lands in a gold-patch file — all convertible:", g(conv), " T1:", g(t1), " T2:", g(dropExec), " T3:", g(t3), " T2 & fe<=9:", g(dropExec.filter((x) => x.mappedRoundsToEdit <= 9))); }
}
