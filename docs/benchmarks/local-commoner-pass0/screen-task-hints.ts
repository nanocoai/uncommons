// Mechanical screen for MinCPSD g / g′ pairs (#25694). Flags only. Never rewrites the hints file.
//
//   bun run screen-task-hints.ts --hints hints.json --reference-diff file.diff
//   bun run screen-task-hints.ts --hints hints.json --oracle-strings strings.json
//   bun run screen-task-hints.ts --hints hints.json --oracle-strings '["expected token"]'
//
// hints.json maps an armc-xxxxxx id to { g, gprime } (optional type and turn are ignored).
// A period, question mark, or exclamation point ends a sentence, including abbreviations.
// A 12-character run is checked per added diff line and per oracle string, not across them.
// Failure lines name the task and the rule. They do not print the hint or the matched run.
// Exit 0 when every pair passes, 1 when a pair fails, 2 on bad arguments.

import fs from "node:fs";

const RUN = 12;
const MAX_WORDS = 60;
const MAX_SENTENCES = 3;
const TASK_ID = /^armc-[0-9a-f]{6}$/;

type Pair = { id: string; g: string; gprime: string };

const argv = process.argv.slice(2);
const known = new Set(["--hints", "--reference-diff", "--oracle-strings"]);

function die(message: string): never {
	console.error(`screen-task-hints: ${message}`);
	process.exit(2);
	throw new Error("exit");
}

function flagValue(flag: string): string | undefined {
	let found: string | undefined;
	for (let i = 0; i < argv.length; i++) {
		const arg = argv[i];
		if (!arg.startsWith("--")) die(`unexpected argument ${arg}`);
		if (!known.has(arg)) die(`unknown argument ${arg}`);
		const value = argv[i + 1];
		if (value === undefined || value.trim() === "" || value.startsWith("--")) die(`${arg} needs a value`);
		if (arg === flag) {
			if (found !== undefined) die(`${flag} is set more than once`);
			found = value;
		}
		i++;
	}
	return found;
}

function readText(file: string, label: string): string {
	let st: ReturnType<typeof fs.statSync>;
	try {
		st = fs.statSync(file);
	} catch {
		die(`${label} file is missing`);
	}
	if (!st.isFile()) die(`${label} must be a file`);
	return fs.readFileSync(file, "utf8");
}

function wordCount(text: string): number {
	const trimmed = text.trim();
	if (!trimmed) return 0;
	return trimmed.split(/\s+/).length;
}

function sentenceCount(text: string): number {
	return text.split(/[.!?]+/).map((part) => part.trim()).filter((part) => part.length > 0).length;
}

function hasBacktick(text: string): boolean {
	return text.includes("`");
}

function hasDiffMarker(text: string): boolean {
	if (text.includes("@@") || text.includes("diff --git")) return true;
	for (const line of text.split(/\r?\n/)) {
		if (line.startsWith("+++") || line.startsWith("---")) return true;
	}
	return false;
}

function sharesRun(haystack: string, needle: string): boolean {
	if (needle.length < RUN) return false;
	for (let i = 0; i <= needle.length - RUN; i++) {
		if (haystack.includes(needle.slice(i, i + RUN))) return true;
	}
	return false;
}

function withinTwenty(gWords: number, otherWords: number): boolean {
	return otherWords >= gWords * 0.8 && otherWords <= gWords * 1.2;
}

function newSideCount(header: string): number {
	const match = /\+(\d+)(?:,(\d+))?/.exec(header);
	if (!match || match[2] === undefined) return 1;
	const count = Number(match[2]);
	return Number.isInteger(count) && count >= 0 ? count : 1;
}

function addedLines(diff: string): string[] {
	const lines: string[] = [];
	let pending = 0;
	for (const line of diff.split(/\r?\n/)) {
		if (line.startsWith("@@")) {
			pending = newSideCount(line);
			continue;
		}
		// A file header ("+++ path") is outside the hunk. An added line may
		// itself start with "+", so strip exactly one plus while the new-side
		// count is still open. Removals and "\ No newline" do not use a slot.
		if (pending <= 0) continue;
		if (line.startsWith("+")) {
			lines.push(line.slice(1));
			pending--;
			continue;
		}
		if (line.startsWith(" ")) pending--;
	}
	return lines;
}

function loadOracleStrings(raw: string): string[] {
	let text = raw;
	if (!raw.startsWith("[")) text = readText(raw, "--oracle-strings");
	let parsed: unknown;
	try {
		parsed = JSON.parse(text);
	} catch {
		die("--oracle-strings is not a JSON array of strings");
	}
	if (!Array.isArray(parsed) || parsed.some((item) => typeof item !== "string")) {
		die("--oracle-strings is not a JSON array of strings");
	}
	return parsed as string[];
}

function loadHints(file: string): Pair[] {
	let parsed: unknown;
	try {
		parsed = JSON.parse(readText(file, "--hints"));
	} catch (err) {
		if (err && typeof err === "object" && "code" in err) throw err;
		die("--hints file is not valid JSON");
	}
	if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) die("--hints must be a JSON object");
	const entries = Object.entries(parsed as Record<string, unknown>);
	if (entries.length === 0) die("--hints has no pairs");
	const pairs: Pair[] = [];
	for (const [id, value] of entries) {
		if (!TASK_ID.test(id)) die("a hints key is not an armc-xxxxxx task id");
		if (value === null || typeof value !== "object" || Array.isArray(value)) die(`${id} is not an object`);
		const row = value as Record<string, unknown>;
		for (const key of Object.keys(row)) {
			if (key !== "g" && key !== "gprime" && key !== "type" && key !== "turn") die(`${id} has an unknown field`);
		}
		if (typeof row.g !== "string" || typeof row.gprime !== "string") die(`${id} needs string g and gprime`);
		if (row.type !== undefined && row.type !== "impl" && row.type !== "approach") die(`${id} type must be impl or approach`);
		if (row.turn !== undefined && (typeof row.turn !== "number" || !Number.isSafeInteger(row.turn) || row.turn < 0)) {
			die(`${id} turn must be a non-negative integer`);
		}
		pairs.push({ id, g: row.g, gprime: row.gprime });
	}
	pairs.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
	return pairs;
}

function screenField(
	id: string,
	field: "g" | "gprime",
	text: string,
	added: string[],
	oracle: string[],
): string[] {
	const flags: string[] = [];
	if (wordCount(text) === 0) flags.push(`${id} ${field}: empty`);
	if (field === "g" && wordCount(text) > MAX_WORDS) flags.push(`${id} g: over 60 words`);
	if (field === "g" && sentenceCount(text) > MAX_SENTENCES) flags.push(`${id} g: over 3 sentences`);
	if (hasBacktick(text)) flags.push(`${id} ${field}: backtick`);
	if (hasDiffMarker(text)) flags.push(`${id} ${field}: diff marker`);
	if (added.some((line) => sharesRun(text, line))) flags.push(`${id} ${field}: 12-character run in reference added line`);
	if (oracle.some((line) => sharesRun(text, line))) flags.push(`${id} ${field}: 12-character run in oracle string`);
	return flags;
}

const hintsPath = flagValue("--hints");
const diffPath = flagValue("--reference-diff");
const oracleArg = flagValue("--oracle-strings");
if (!hintsPath) die("--hints is required");
if (!diffPath && !oracleArg) die("pass --reference-diff or --oracle-strings");

const added = diffPath ? addedLines(readText(diffPath, "--reference-diff")) : [];
const oracle = oracleArg ? loadOracleStrings(oracleArg) : [];
const pairs = loadHints(hintsPath);

let flags = 0;
for (const pair of pairs) {
	const found = [
		...screenField(pair.id, "g", pair.g, added, oracle),
		...screenField(pair.id, "gprime", pair.gprime, added, oracle),
	];
	const gWords = wordCount(pair.g);
	const gpWords = wordCount(pair.gprime);
	if (gWords > 0 && gpWords > 0 && !withinTwenty(gWords, gpWords)) {
		found.push(`${pair.id} gprime: word count outside ±20% of g`);
	}
	flags += found.length;
	for (const line of found) console.error(line);
}
console.log(`screened ${pairs.length} pairs, ${flags} flags`);
process.exit(flags === 0 ? 0 : 1);
