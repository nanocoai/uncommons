// SPDX-License-Identifier: MIT
// Freeze the out-of-domain prompt set for the KL replay pool (CoT-Proxy, src_10b3377ab2, Table 10):
// 1,000 pool + 100 drift-probe prompts, half OpenR1-Math, half English OpenAssistant roots.
// Usage: bun replay-prompts.ts --meta meta.json --out replay-prompts.jsonl
// No model calls: the base model's own generations on these prompts form the pool.
export {};
const arg = (k: string, d?: string) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const outPath = arg("--out", "replay-prompts.jsonl")!;
const SEED = Number(arg("--seed", "20261214"));
const PER_SOURCE = { probe: 50, pool: 500 };
const NEED = PER_SOURCE.probe + PER_SOURCE.pool;
const DS = "https://datasets-server.huggingface.co";
const SOURCES = {
	math: { dataset: "open-r1/OpenR1-Math-220k", revision: "e4e141ec9dea9f8326f4d347be56105859b2bd68", config: "default", split: "train", license: "apache-2.0" },
	chat: { dataset: "OpenAssistant/oasst2", revision: "179dd21fc55192153d94adb0e0ce8f69e222bf75", config: "default", split: "train", license: "apache-2.0" },
};

function mulberry32(a: number) {
	return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const rand = mulberry32(SEED);
const norm = (s: string) => s.toLowerCase().replace(/\s+/g, " ").trim();
const words = (s: string) => norm(s).replace(/[^a-z0-9_./-]+/g, " ").split(" ").filter(Boolean);
const sha = (s: string) => new Bun.CryptoHasher("sha256").update(s).digest("hex");
async function get(url: string, revision: string, tries = 5): Promise<any> {
	for (let i = 0; ; i++) {
		const r = await fetch(url);
		if (r.ok) {
			// A later Hub lookup can describe a different revision than the cached rows.
			if (r.headers.get("x-revision") !== revision) throw new Error(`Unexpected dataset revision for ${url}`);
			const page = await r.json() as any;
			if (page.partial) throw new Error(`Partial dataset response for ${url}`);
			return page;
		}
		if (i >= tries) throw new Error(`${r.status} ${url}`);
		await Bun.sleep(r.status === 429 ? 30_000 : 1000 * 2 ** i);
	}
}

// Exclusions: any 6-word run shared with an Eval v1 task, a SWE-rebench repo name or GitHub URL, or a Commons name.
const GRAM = 6;
const evalDir = new URL("../../eval/", import.meta.url);
const evalGrams = new Set<string>();
for (const f of ["pass0-tasks.json", "wave1-tasks.json"]) {
	(function walk(x: any) {
		if (typeof x === "string") { const w = words(x); for (let i = 0; i + GRAM <= w.length; i++) evalGrams.add(w.slice(i, i + GRAM).join(" ")); }
		else if (x && typeof x === "object") for (const v of Object.values(x)) walk(v);
	})(await Bun.file(new URL(f, evalDir)).json());
}
const metaPath = arg("--meta");
if (!metaPath) throw new Error("Provide --meta meta.json to exclude SWE-rebench repos");
const meta: Record<string, { repo: string }> = await Bun.file(metaPath).json();
const repos = [...new Set(Object.values(meta).map((m) => m.repo.trim().toLowerCase()))];
if (!repos.length || repos.includes("")) throw new Error("Missing SWE-rebench repo names in --meta");
const drops: Record<string, number> = {};
function reject(text: string): string | null {
	if (text.length < 12 || text.length > 2000) return "length";
	const n = norm(text);
	if (/github\.com\/|\buncommons\b|\binkling\b/.test(n) || repos.some((r) => n.includes(r))) return "swe_or_commons_name";
	if (/!\[|<img|\.(png|jpe?g|gif)\b/.test(n)) return "image";
	const w = words(text);
	for (let i = 0; i + GRAM <= w.length; i++) if (evalGrams.has(w.slice(i, i + GRAM).join(" "))) return "eval_v1_overlap";
	return null;
}
const seen = new Set<string>();
function accept(text: string): boolean {
	const why = reject(text) ?? (seen.has(norm(text)) ? "duplicate" : null);
	if (why) { drops[why] = (drops[why] ?? 0) + 1; return false; }
	seen.add(norm(text));
	return true;
}

type Row = { source: keyof typeof SOURCES; source_row: string; text: string };
const picked: Row[] = [];

// Chat: all English, reviewed, undeleted root prompts, shuffled with the seed.
{
	const s = SOURCES.chat;
	const where = encodeURIComponent(`"parent_id" IS NULL AND "lang"='en' AND "role"='prompter' AND "deleted"=false AND "review_result"=true`);
	const base = `${DS}/filter?dataset=${s.dataset}&config=${s.config}&split=${s.split}&where=${where}`;
	const all: Row[] = [];
	for (let off = 0, total = Infinity; off < total; off += 100) {
		const j = await get(`${base}&offset=${off}&length=100`, s.revision);
		total = j.num_rows_total;
		if (!Number.isSafeInteger(total) || j.rows.length !== Math.min(100, total - off)) throw new Error("Incomplete chat page");
		for (const { row } of j.rows) all.push({ source: "chat", source_row: row.message_id, text: row.text });
	}
	all.sort((a, b) => (a.source_row < b.source_row ? -1 : 1)); // stable order before the seeded shuffle
	for (let i = all.length - 1; i > 0; i--) { const k = Math.floor(rand() * (i + 1)); [all[i], all[k]] = [all[k], all[i]]; }
	let n = 0;
	for (const r of all) if (n < NEED && accept(r.text)) { picked.push(r); n++; }
	if (n < NEED) throw new Error(`chat: only ${n} of ${NEED} kept`);
	console.log(`chat: ${all.length} candidates, ${n} kept`);
}

// Math: 12 seeded 100-row pages (per-row requests hit the datasets-server rate limit), shuffled with the seed.
{
	const s = SOURCES.math;
	const size = await get(`${DS}/size?dataset=${s.dataset}`, s.revision);
	const total = size.size.splits.find((x: any) => x.config === s.config && x.split === s.split).num_rows;
	if (!Number.isSafeInteger(total) || total < 1200) throw new Error("Math needs 12 full pages of 100 rows");
	const pages = new Set<number>();
	while (pages.size < 12) pages.add(Math.floor(rand() * Math.floor(total / 100)));
	const all: Row[] = [];
	for (const p of [...pages].sort((a, b) => a - b)) {
		const j = await get(`${DS}/rows?dataset=${s.dataset}&config=${s.config}&split=${s.split}&offset=${p * 100}&length=100`, s.revision);
		if (j.rows.length !== 100) throw new Error("Incomplete math page");
		j.rows.forEach(({ row }: any, k: number) => all.push({ source: "math", source_row: String(p * 100 + k), text: row.problem }));
	}
	for (let i = all.length - 1; i > 0; i--) { const k = Math.floor(rand() * (i + 1)); [all[i], all[k]] = [all[k], all[i]]; }
	let n = 0;
	for (const r of all) if (n < NEED && accept(r.text)) { picked.push(r); n++; }
	if (n < NEED) throw new Error(`math: only ${n} of ${NEED} kept`);
	console.log(`math: pages ${[...pages].sort((a, b) => a - b).join(",")} of ${total} rows, ${all.length} candidates, ${n} kept`);
}

const lines: string[] = [];
for (const src of ["math", "chat"] as const) {
	picked.filter((r) => r.source === src).forEach((r, i) => {
		const split = i < PER_SOURCE.probe ? "probe" : "pool";
		const s = SOURCES[src];
		lines.push(JSON.stringify({ id: `${src}-${String(i).padStart(3, "0")}`, split, dataset: s.dataset, revision: s.revision, license: s.license, source_row: r.source_row, prompt_sha256: sha(r.text), messages: [{ role: "user", content: r.text }] }));
	});
}
const body = lines.join("\n") + "\n";
await Bun.write(outPath, body);
console.log(JSON.stringify({ out: outPath, sha256: sha(body), rows: lines.length, seed: SEED, revisions: { math: SOURCES.math.revision, chat: SOURCES.chat.revision }, eval_v1_6grams: evalGrams.size, swe_repos: repos.length, drops }));
