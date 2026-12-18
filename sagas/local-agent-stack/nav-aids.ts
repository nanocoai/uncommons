// SPDX-License-Identifier: MIT
// Opt-in navigation, edit-recovery, and final-round review flush helpers (--nav-aids)
// shared by docs/benchmarks/local-commoner-pass0/runner.ts and sagas/local-agent-stack/eval/run-wave1.ts.

export interface GrepContextOptions {
	contextLines?: number;
	maxHunks?: number;
	maxMatchesShown?: number;
	maxOutputChars?: number;
	maxLineChars?: number;
	countCap?: number;
}

interface GrepHunk {
	rel: string;
	startIdx: number;
	endIdx: number;
	matchCount: number;
	text: string;
}

const CONTROL_FLOW_RE = /^(?:if|for|while|switch|catch|else|try|return|throw|case|default|do|new|await|yield)\b/;
const ENCLOSING_DECL_RE =
	/^(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?(?:function\s+[A-Za-z_$][\w$]*|class\s+[A-Za-z_$][\w$]*|interface\s+[A-Za-z_$][\w$]*|type\s+[A-Za-z_$][\w$]*\s*=|enum\s+[A-Za-z_$][\w$]*|(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>|(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*=\s*async\s*\(|def\s+[A-Za-z_]\w*\s*\(|(?:public\s+|private\s+|protected\s+|static\s+|readonly\s+|override\s+|async\s+|get\s+|set\s+)*#?[A-Za-z_$][\w$]*\s*(?:<[^>]+>)?\s*\([^)]*\)\s*(?::\s*[^={]+)?\{)/;

function indentWidth(line: string): number {
	let width = 0;
	for (let i = 0; i < line.length; i++) {
		const ch = line.charCodeAt(i);
		if (ch === 32) width += 1;
		else if (ch === 9) width += 4;
		else break;
	}
	return width;
}

function findEnclosingHeader(lines: readonly string[], matchIdx: number): { lineNo: number; label: string } | null {
	const matchIndent = indentWidth(lines[matchIdx] ?? "");
	const minIdx = Math.max(0, matchIdx - 120);
	// The 2-line context window often contains the real header. Starting above
	// that window names the previous declaration instead.
	for (let i = matchIdx; i >= minIdx; i--) {
		const raw = lines[i] ?? "";
		const trimmed = raw.trim();
		if (!trimmed || trimmed.startsWith("//") || trimmed.startsWith("*") || trimmed.startsWith("/*")) continue;
		const ind = indentWidth(raw);
		if (ind >= matchIndent && matchIndent > 0) continue;
		if (CONTROL_FLOW_RE.test(trimmed)) continue;
		if (ENCLOSING_DECL_RE.test(trimmed)) {
			const clean = trimmed.replace(/\s*\{\s*$/, "").replace(/\s+/g, " ");
			// A cut on the first half of a character drops that split half.
			const clipEnd = clean.length > 72 && clean.codePointAt(70)! > 0xffff ? 70 : 71;
			const label = clean.length > 72 ? `${clean.slice(0, clipEnd)}…` : clean;
			return { lineNo: i + 1, label };
		}
	}
	return null;
}

/**
 * A match past the prefix stays visible inside the same character budget.
 * Matches that already fit in the prefix keep the old prefix slice.
 * A windowed cut that lands inside a character drops that split half.
 */
function clipLineAroundMatch(line: string, query: string, maxChars: number): string {
	if (maxChars <= 0) return "";
	if (line.length <= maxChars) return line;
	const at = query ? line.indexOf(query) : -1;
	if (at < 0 || at + query.length <= maxChars) return line.slice(0, maxChars);
	if (query.length === maxChars) return query;
	const ellipsis = "…";
	const budget = maxChars - ellipsis.length;
	let from = at;
	if (query.length < budget) {
		const spare = budget - query.length;
		from = at - Math.floor(spare / 2);
		if (from < 0) from = 0;
		const maxFrom = Math.max(0, line.length - budget);
		if (from > maxFrom) from = maxFrom;
		if (from > at) from = at;
		const queryEnd = at + query.length;
		if (from + budget < queryEnd) from = queryEnd - budget;
		if (from < 0) from = 0;
	}
	const prefix = from === 0 || maxChars <= ellipsis.length ? "" : ellipsis;
	let end = from + maxChars - prefix.length;
	if (from < at && line.codePointAt(from - 1)! > 0xffff) from++;
	if (line.codePointAt(end - 1)! > 0xffff) end--;
	return prefix + line.slice(from, end);
}

export class GrepContextCollector {
	readonly #contextLines: number;
	readonly #maxHunks: number;
	readonly #maxMatchesShown: number;
	readonly #maxOutputChars: number;
	readonly #maxLineChars: number;
	readonly #countCap: number;
	readonly #hunks: GrepHunk[] = [];
	#totalMatches = 0;
	#shownMatches = 0;
	#filesWithMatches = 0;
	#usedChars = 0;

	constructor(opts: GrepContextOptions = {}) {
		this.#contextLines = opts.contextLines ?? 2;
		this.#maxHunks = opts.maxHunks ?? 12;
		this.#maxMatchesShown = opts.maxMatchesShown ?? 20;
		this.#maxOutputChars = opts.maxOutputChars ?? 6_000;
		this.#maxLineChars = opts.maxLineChars ?? 180;
		this.#countCap = opts.countCap ?? 2_000;
	}

	get capped(): boolean {
		return this.#totalMatches >= this.#countCap;
	}

	scanLines(rel: string, lines: readonly string[], query: string): void {
		if (this.#totalMatches >= this.#countCap) return;
		const matchIndices: number[] = [];
		for (let i = 0; i < lines.length && this.#totalMatches < this.#countCap; i++) {
			if (lines[i]!.includes(query)) {
				this.#totalMatches += 1;
				matchIndices.push(i);
			}
		}
		if (matchIndices.length === 0) return;
		this.#filesWithMatches += 1;
		if (this.#hunks.length >= this.#maxHunks || this.#shownMatches >= this.#maxMatchesShown) return;

		const remainingMatchBudget = this.#maxMatchesShown - this.#shownMatches;
		const selectedMatches = matchIndices.slice(0, remainingMatchBudget);

		// Merge overlapping or adjacent context windows within the same file.
		const merged: Array<{ start: number; end: number; matches: Set<number>; firstMatch: number }> = [];
		for (const idx of selectedMatches) {
			const start = Math.max(0, idx - this.#contextLines);
			const end = Math.min(lines.length - 1, idx + this.#contextLines);
			const prev = merged[merged.length - 1];
			if (prev && start <= prev.end + 1) {
				prev.end = Math.max(prev.end, end);
				prev.matches.add(idx);
			} else {
				merged.push({ start, end, matches: new Set([idx]), firstMatch: idx });
			}
		}

		for (const win of merged) {
			if (this.#hunks.length >= this.#maxHunks || this.#shownMatches >= this.#maxMatchesShown) break;
			const enclosing = findEnclosingHeader(lines, win.firstMatch);
			const enclosingTag = enclosing ? ` (in ${enclosing.label} @ L${enclosing.lineNo})` : "";
			const header = `=== ${rel}:${win.start + 1}-${win.end + 1}${enclosingTag} ===`;
			const bodyLines: string[] = [header];
			let charsInHunk = header.length;
			let shownInHunk = 0;
			let actualEnd = win.start - 1;
			const sepChars = this.#hunks.length > 0 ? 2 : 0;
			for (let i = win.start; i <= win.end; i++) {
				const prefix = win.matches.has(i) ? ">" : " ";
				const rawLine = lines[i] ?? "";
				const clipped = win.matches.has(i)
					? clipLineAroundMatch(rawLine, query, this.#maxLineChars)
					: rawLine.slice(0, this.#maxLineChars);
				const row = `${prefix} ${i + 1}: ${clipped}`;
				if (bodyLines.length > 1 && this.#usedChars + sepChars + charsInHunk + 1 + row.length > this.#maxOutputChars) {
					break;
				}
				bodyLines.push(row);
				charsInHunk += 1 + row.length;
				actualEnd = i;
				if (win.matches.has(i)) shownInHunk += 1;
			}
			if (shownInHunk === 0) break;
			if (actualEnd < win.end) {
				bodyLines[0] = `=== ${rel}:${win.start + 1}-${actualEnd + 1}${enclosingTag} ===`;
			}
			const text = bodyLines.join("\n");
			const addedChars = text.length + sepChars;
			if (this.#hunks.length > 0 && this.#usedChars + addedChars > this.#maxOutputChars) {
				break;
			}
			this.#hunks.push({
				rel,
				startIdx: win.start,
				endIdx: actualEnd,
				matchCount: shownInHunk,
				text,
			});
			this.#shownMatches += shownInHunk;
			this.#usedChars += addedChars;
		}
	}

	format(query: string, targetRel: string): string {
		if (this.#totalMatches === 0) {
			return `No matches for "${query}" in ${targetRel}`;
		}
		let out = this.#hunks.map((h) => h.text).join("\n\n");
		if (this.#totalMatches > this.#shownMatches) {
			const totalLabel = this.#totalMatches >= this.#countCap ? `${this.#countCap}+` : String(this.#totalMatches);
			const fileLabel = `${this.#filesWithMatches} file${this.#filesWithMatches === 1 ? "" : "s"}`;
			out += `\n[showing ${this.#shownMatches} of ${totalLabel} matches across ${fileLabel}: narrow the query or path]`;
		}
		return out;
	}
}

function tokenizeLine(line: string): Set<string> {
	const tokens = line.match(/[A-Za-z0-9_$]{3,}/g);
	return new Set(tokens ?? []);
}

function lineSimilarity(aTrim: string, aTokens: ReadonlySet<string>, bTrim: string, bTokens: ReadonlySet<string>): number {
	if (!aTrim && !bTrim) return 0.5;
	if (!aTrim || !bTrim) return 0;
	if (aTrim === bTrim) return 1.0;
	if (aTrim.length >= 6 && (bTrim.includes(aTrim) || aTrim.includes(bTrim))) {
		const shorter = Math.min(aTrim.length, bTrim.length);
		const longer = Math.max(aTrim.length, bTrim.length);
		return 0.65 + 0.3 * (shorter / longer);
	}
	if (aTokens.size === 0 || bTokens.size === 0) return 0;
	let shared = 0;
	for (const tok of aTokens) {
		if (bTokens.has(tok)) shared += 1;
	}
	if (shared === 0) return 0;
	return shared / (aTokens.size + bTokens.size - shared);
}

function detectIndentHint(oldLines: readonly string[], fileSlice: readonly string[]): string {
	const oldHasTabs = oldLines.some((l) => l.startsWith("\t"));
	const oldHasSpaces = oldLines.some((l) => /^ {2,}/.test(l));
	const fileHasTabs = fileSlice.some((l) => l.startsWith("\t"));
	const fileHasSpaces = fileSlice.some((l) => /^ {2,}/.test(l));
	if (oldHasSpaces && !oldHasTabs && fileHasTabs) return "; file uses tabs";
	if (oldHasTabs && !oldHasSpaces && fileHasSpaces && !fileHasTabs) return "; file uses spaces";
	return "";
}

function formatNumberedWindow(fileLines: readonly string[], startIdx: number, endIdx: number, maxLines = 20, maxChars = 2_000): string {
	const ctxStart = Math.max(0, startIdx - 3);
	const ctxEnd = Math.min(fileLines.length - 1, Math.min(endIdx + 3, ctxStart + maxLines - 1));
	const rows = fileLines.slice(ctxStart, ctxEnd + 1).map((line, i) => `${ctxStart + i + 1}: ${line}`);
	const excerpt = rows.join("\n");
	if (excerpt.length <= maxChars) return excerpt;

	// Leave room for every numbered row, including the match after long context lines.
	// A cut on the first half of a character drops that split half.
	const rowBudget = Math.floor((maxChars - rows.length + 1) / rows.length);
	return rows.map((row) => {
		if (row.length <= rowBudget) return row;
		const clipEnd = rowBudget > 1 && row.codePointAt(rowBudget - 2)! > 0xffff ? rowBudget - 2 : rowBudget - 1;
		return `${row.slice(0, clipEnd)}…`;
	}).join("\n");
}

export function formatEditMismatchHint(fileContent: string, oldStr: string, relPath: string): string {
	const fileLines = fileContent.split("\n");
	const oldRawLines = oldStr.split("\n");
	const oldTrimmed = oldRawLines.map((l) => l.trim());
	const nonEmptyOld = oldTrimmed.filter((l) => l.length > 0);
	if (nonEmptyOld.length === 0) {
		return "ERROR: old_string not found in file; read exact surrounding lines first.";
	}

	const fileTrimmed = fileLines.map((l) => l.trim());

	// Pass 1: exact sequence match ignoring leading/trailing whitespace (catches tabs-vs-spaces or indent drift).
	const winLen = oldTrimmed.length;
	for (let i = 0; i <= fileTrimmed.length - winLen; i++) {
		let allMatch = true;
		for (let j = 0; j < winLen; j++) {
			if (fileTrimmed[i + j] !== oldTrimmed[j]) {
				allMatch = false;
				break;
			}
		}
		if (allMatch) {
			const endIdx = i + winLen - 1;
			const indentNote = detectIndentHint(oldRawLines, fileLines.slice(i, endIdx + 1));
			const snippet = formatNumberedWindow(fileLines, i, endIdx);
			return `ERROR: old_string not found in ${relPath} (whitespace/indentation differs at lines ${i + 1}-${endIdx + 1}${indentNote}). File excerpt:\n${snippet}`;
		}
	}

	// Pass 2: fuzzy window match anchored on non-empty old_string lines.
	const anchorLines = oldRawLines
		.map((raw, idx) => ({ raw, trim: raw.trim(), offset: idx, tokens: tokenizeLine(raw.trim()) }))
		.filter((a) => a.trim.length > 0)
		.slice(0, 12);
	const fileTokens = fileTrimmed.map((t) => tokenizeLine(t));

	// Build candidate start indices where at least one anchor shares a trimmed line or distinctive token.
	const candidateStarts = new Set<number>();
	const tokenIndex = new Map<string, number[]>();
	for (let i = 0; i < fileTokens.length; i++) {
		for (const tok of fileTokens[i]!) {
			const bucket = tokenIndex.get(tok);
			if (bucket) {
				if (bucket.length < 40) bucket.push(i);
			} else {
				tokenIndex.set(tok, [i]);
			}
		}
	}
	for (const anchor of anchorLines) {
		for (let i = 0; i < fileTrimmed.length; i++) {
			if (fileTrimmed[i] === anchor.trim) {
				candidateStarts.add(Math.max(0, i - anchor.offset));
			}
		}
		for (const tok of anchor.tokens) {
			const hits = tokenIndex.get(tok);
			if (!hits || hits.length >= 40) continue;
			for (const hitLine of hits) {
				candidateStarts.add(Math.max(0, hitLine - anchor.offset));
			}
		}
	}

	let bestStart = -1;
	let bestEnd = -1;
	let bestScore = 0;
	for (const start of candidateStarts) {
		let score = 0;
		for (const anchor of anchorLines) {
			const target = start + anchor.offset;
			if (target < 0 || target >= fileTrimmed.length) continue;
			// Allow +/-1 line drift inside the window for inserted/deleted lines.
			let bestLineSim = lineSimilarity(anchor.trim, anchor.tokens, fileTrimmed[target]!, fileTokens[target]!);
			if (bestLineSim < 1 && target > 0) {
				bestLineSim = Math.max(bestLineSim, 0.9 * lineSimilarity(anchor.trim, anchor.tokens, fileTrimmed[target - 1]!, fileTokens[target - 1]!));
			}
			if (bestLineSim < 1 && target + 1 < fileTrimmed.length) {
				bestLineSim = Math.max(bestLineSim, 0.9 * lineSimilarity(anchor.trim, anchor.tokens, fileTrimmed[target + 1]!, fileTokens[target + 1]!));
			}
			score += bestLineSim;
		}
		const norm = score / anchorLines.length;
		if (norm > bestScore) {
			bestScore = norm;
			bestStart = start;
			bestEnd = Math.min(fileLines.length - 1, start + Math.max(0, oldRawLines.length - 1));
		}
	}

	if (bestStart >= 0 && bestScore >= 0.4) {
		const indentNote = detectIndentHint(oldRawLines, fileLines.slice(bestStart, bestEnd + 1));
		const snippet = formatNumberedWindow(fileLines, bestStart, bestEnd);
		return `ERROR: old_string not found in ${relPath} (nearest match near lines ${bestStart + 1}-${bestEnd + 1}${indentNote}). File excerpt:\n${snippet}`;
	}

	return "ERROR: old_string not found in file; no close match found — read exact surrounding lines first.";
}

export function formatEditMultiMatchHint(fileContent: string, oldStr: string, relPath: string): string {
	if (!oldStr) {
		return "ERROR: old_string matched multiple locations; include more unique context.";
	}
	const matchLines: number[] = [];
	let searchFrom = 0;
	let total = 0;
	while (searchFrom <= fileContent.length) {
		const idx = fileContent.indexOf(oldStr, searchFrom);
		if (idx < 0) break;
		total += 1;
		if (matchLines.length < 8) {
			let lineNo = 1;
			for (let i = 0; i < idx; i++) {
				if (fileContent.charCodeAt(i) === 10) lineNo += 1;
			}
			matchLines.push(lineNo);
		}
		searchFrom = idx + Math.max(1, oldStr.length);
	}
	const extra = total > matchLines.length ? `, ... (+${total - matchLines.length} more)` : "";
	return `ERROR: old_string matched ${total} locations in ${relPath} (lines ${matchLines.join(", ")}${extra}); include more unique context.`;
}

export const FINAL_REVIEW_FLUSH_PASS0 =
	"Final round: do not read or search any more files — immediately call submit_review with your grounded verdict now.";

/** Static (no counters or paths) so it never names the target or defeats the handler's loop detector. */
export const EDIT_COMMIT_NUDGE =
	"You have been reading for several rounds without editing. If you have found the code to change, call edit_file now; you can refine the edit afterwards.";

export const FINAL_REVIEW_FLUSH_WAVE1 =
	"Final round: do not call any more tools — write your complete, evidence-anchored final review answer now.";
