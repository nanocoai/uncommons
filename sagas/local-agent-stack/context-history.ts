// SPDX-License-Identifier: MIT

export interface ContextHistoryMessage {
	role: "system" | "user" | "assistant" | "tool";
	content: string | null;
	[key: string]: unknown;
}

export interface ContextHistorySearchResult {
	handle: string;
	role: ContextHistoryMessage["role"];
	folded: boolean;
	excerpt: string;
}

export interface CompactionPolicy {
	/** Trigger incremental epoch compaction only when visible text exceeds this watermark (default 96_000). Visible text is message content plus tool-call arguments. */
	highWatermarkChars?: number;
	/** Target visible chars after an epoch fold; must be < highWatermarkChars (default 48_000). */
	lowWatermarkChars?: number;
	/** Leading messages kept untouched (default 2: system prompt + initial user task). */
	pinHeadCount?: number;
	/** Trailing messages protected as active working window (default 12). */
	keepTailMessages?: number;
	/** Minimum tool output length eligible for epoch folding (default 512). */
	minFoldableChars?: number;
	/** Minimum net character savings required before paying an epoch KV-prefix invalidation (default max(4096, (high-low)/4), capped at high-low). */
	minEpochCharsSaved?: number;
	/** Include the first non-empty line header inside the compacted stub (default true). */
	includeHeader?: boolean;
	/** Whether search_history recovery outputs may be folded once outside the active tail (default true). */
	foldSearchHistory?: boolean;
}

export interface CompactionResult {
	compacted: boolean;
	foldedHandles: string[];
	charsSaved: number;
	visibleCharsBefore: number;
	visibleCharsAfter: number;
	prefixInvalidatedAtIndex: number | null;
	preservedSignalsCount: number;
}

export interface ContextHistoryStats {
	folds: number;
	exactFolds: number;
	epochFolds: number;
	compactionEvents: number;
	compactionCharsSaved: number;
	preservedSignals: number;
	searchHistoryCalls: number;
	rawToolChars: number;
	visibleToolChars: number;
}

/** Parse optional `--compact-high-chars`, `--compact-low-chars`, and `--compact-tail` CLI flags. */
export function parseCompactionPolicyFlags(
	args: readonly string[],
	contextHistoryEnabled: boolean,
): CompactionPolicy | undefined {
	// Both runners clear the prior trace after validation. Check every occurrence.
	const values = new Map<string, number>();
	for (const [idx, flag] of args.entries()) {
		if (!flag.startsWith("--compact-")) continue;
		if (flag !== "--compact-high-chars" && flag !== "--compact-low-chars" && flag !== "--compact-tail") {
			throw new RangeError(`Unknown compaction option ${flag}. Supply the integer as a separate argument.`);
		}
		const raw = args[idx + 1];
		if (!raw || raw.startsWith("--")) {
			throw new RangeError(`${flag} requires an integer value`);
		}
		if (!/^-?\d+$/.test(raw.trim())) {
			throw new RangeError(`${flag} must be an integer, got "${raw}"`);
		}
		const num = Number(raw);
		if (!Number.isSafeInteger(num)) {
			throw new RangeError(`${flag} must be a finite integer, got "${raw}"`);
		}
		if (values.has(flag) && values.get(flag) !== num) {
			throw new RangeError(`Conflicting values for ${flag}`);
		}
		values.set(flag, num);
	}
	if (values.size === 0) return undefined;
	if (!contextHistoryEnabled) {
		throw new RangeError("--compact-high-chars, --compact-low-chars, and --compact-tail require --context-history");
	}
	const highWatermarkChars = values.get("--compact-high-chars");
	const lowWatermarkChars = values.get("--compact-low-chars");
	const keepTailMessages = values.get("--compact-tail");
	const effectiveHigh = highWatermarkChars ?? 96_000;
	const effectiveLow = lowWatermarkChars ?? Math.floor(effectiveHigh / 2);
	if (effectiveHigh <= 0) {
		throw new RangeError("--compact-high-chars must be > 0");
	}
	if (effectiveLow < 0 || effectiveLow >= effectiveHigh) {
		throw new RangeError(`--compact-low-chars (${effectiveLow}) must be >= 0 and < --compact-high-chars (${effectiveHigh})`);
	}
	if (keepTailMessages !== undefined && keepTailMessages < 0) {
		throw new RangeError("--compact-tail must be >= 0");
	}
	return {
		...(highWatermarkChars !== undefined ? { highWatermarkChars } : {}),
		...(lowWatermarkChars !== undefined ? { lowWatermarkChars } : {}),
		...(keepTailMessages !== undefined ? { keepTailMessages } : {}),
	};
}

export const SEARCH_HISTORY_TOOL = {
	type: "function",
	function: {
		name: "search_history",
		description: "Search the complete raw session history, including folded tool outputs, or recover one entry exactly by handle.",
		parameters: {
			type: "object",
			properties: {
				query: { type: "string", description: "Case-insensitive literal text to find." },
				handle: { type: "string", description: "Exact history handle to read instead of searching." },
				max_results: {
					type: "integer",
					minimum: 1,
					maximum: 20,
					default: 5,
					description: "Maximum matches. Each matching tool call counts. When more exist, the newest are kept, oldest of that window first.",
				},
			},
			additionalProperties: false,
		},
	},
} as const;

interface Entry {
	index: number;
	pinnedWhenSent?: boolean;
	handle: string;
	message: ContextHistoryMessage;
}

interface FoldRecord {
	recoveryHandle: string;
	marker: string;
}

const DIAGNOSTIC_RE =
	/\b(?:error|err|warn(?:ing)?|fail(?:ed|ure)?|panic|exception|fatal|timeout|timed out|truncated|omitted|skipped|deprecated|rollback|fallback|aborted|denied|refused|oom|segfault|unmeasured|mismatch|corrupt|invalid|unsafe|exit(?:[^\S\n]+code)?[^\S\n]*[=:]?[^\S\n]*[1-9]\d*|http[^\S\n]+[45]\d\d)\b|\b(?:timing|gpu|ms|metric|result|adapter)\b[^.\n]{0,60}\bnull\b/gi;

const cloneMessage = (message: ContextHistoryMessage): ContextHistoryMessage => structuredClone(message);

type ToolCallArgs = { arguments?: unknown; args?: unknown };

/** Argument strings in the same order visibleTextChars and search() use. */
function toolArgumentTexts(message: ContextHistoryMessage): string[] {
	if (!Array.isArray(message.tool_calls)) return [];
	const texts: string[] = [];
	for (const call of message.tool_calls) {
		if (typeof call !== "object" || call === null) continue;
		const record = call as ToolCallArgs & { function?: ToolCallArgs };
		const args = record.function?.arguments ?? record.function?.args ?? record.arguments ?? record.args;
		if (typeof args === "string") texts.push(args);
		else if (args != null) texts.push(JSON.stringify(args));
	}
	return texts;
}

type TextHit = { text: string; index: number; length: number };

/**
 * Search the newest calls first so a full window can stop within a message.
 * The final reversal puts the message body before its calls. Prefer a matching
 * argument to a call name, and use the result name only if nothing else matched.
 */
function locateHits(message: ContextHistoryMessage, needle: string, remaining: number): TextHit[] {
	const hits: TextHit[] = [];
	function add(text: unknown) {
		if (typeof text !== "string" || text.length === 0) return false;
		const found = locateCaseInsensitive(text, needle);
		if (!found) return false;
		hits.push({ text, ...found });
		return true;
	}
	const calls = message.tool_calls;
	if (Array.isArray(calls)) {
		for (let i = calls.length - 1; i >= 0; i--) {
			const call = calls[i];
			if (typeof call !== "object" || call === null) continue;
			const record = call as ToolCallArgs & { name?: unknown; function?: ToolCallArgs & { name?: unknown } };
			const args = record.function?.arguments ?? record.function?.args ?? record.arguments ?? record.args;
			const argText = typeof args === "string" ? args : args != null ? JSON.stringify(args) : null;
			if (!add(argText)) {
				const name = record.function?.name;
				add(typeof name === "string" && name.length > 0 ? name : record.name);
			}
			if (hits.length === remaining) return hits;
		}
	}
	add(message.content);
	if (hits.length === 0) add(message.name);
	return hits;
}

/**
 * Exact search_history handle payload.
 * Tool calls are present only when this entry has them, so a tool result stays the old shape.
 */
function recoveredHandlePayload(handle: string, message: ContextHistoryMessage): {
	handle: string;
	role: ContextHistoryMessage["role"];
	content: ContextHistoryMessage["content"];
	tool_calls?: unknown;
} {
	const payload: {
		handle: string;
		role: ContextHistoryMessage["role"];
		content: ContextHistoryMessage["content"];
		tool_calls?: unknown;
	} = {
		handle,
		role: message.role,
		content: message.content,
	};
	if (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) {
		payload.tool_calls = message.tool_calls;
	}
	return payload;
}

/** Content plus tool arguments, in the same character units for every compaction strategy. */
export function visibleTextChars(message: ContextHistoryMessage): number {
	let total = typeof message.content === "string" ? message.content.length : 0;
	for (const args of toolArgumentTexts(message)) total += args.length;
	return total;
}

const excerptAround = (text: string, index: number, queryLength: number): string => {
	let start = Math.max(0, index - 100);
	let end = Math.min(text.length, index + queryLength + 100);
	const matchEnd = index + queryLength;
	// A cut that lands inside a character drops that split half. The match stays whole.
	if (start > 0 && start < index && text.codePointAt(start - 1)! > 0xffff) start++;
	if (end < text.length && end > matchEnd && text.codePointAt(end - 1)! > 0xffff) end--;
	return `${start > 0 ? "…" : ""}${text.slice(start, end)}${end < text.length ? "…" : ""}`;
};

/**
 * Map the first whole-string lowercase match back onto the original text.
 * toLocaleLowerCase can grow a character (İ becomes i plus a combining dot),
 * and a final sigma depends on the characters around it. The match is decided
 * on the whole string, then mapped back by lowercase prefix length.
 * `lowerQuery` is already lowercased.
 */
function locateCaseInsensitive(text: string, lowerQuery: string): { index: number; length: number } | null {
	const lower = text.toLocaleLowerCase();
	const at = lower.indexOf(lowerQuery);
	if (at < 0 || !lowerQuery) return null;
	if (lower.length === text.length) return { index: at, length: lowerQuery.length };

	// Prefix lengths keep the whole-string decision even for a contextual final Σ.
	// Include the full source unit when the match ends inside an expansion such as İ.
	const sourceUnit = (offset: number) => {
		let lo = 0, hi = text.length;
		while (hi - lo > 1) {
			const mid = Math.floor((lo + hi) / 2);
			if (text.slice(0, mid).toLocaleLowerCase().length <= offset) lo = mid;
			else hi = mid;
		}
		return lo;
	};
	const index = sourceUnit(at);
	return { index, length: sourceUnit(at + lowerQuery.length - 1) + 1 - index };
}

/** A cut on the second half of a character drops that split half. */
const skipSplitStart = (text: string, start: number, limit: number): number =>
	start > 0 && start < limit && text.codePointAt(start - 1)! > 0xffff ? start + 1 : start;

/** A cut on the first half of a character drops that split half. */
const skipSplitEnd = (text: string, end: number, limit: number): number =>
	end > 0 && end < limit && text.codePointAt(end - 1)! > 0xffff ? end - 1 : end;

const compactLine = (line: string, maxChars: number): string => {
	const cleaned = line.replace(/\s+/g, " ").trim();
	if (cleaned.length <= maxChars) return cleaned;
	return `${cleaned.slice(0, Math.max(1, maxChars - 1))}…`;
};

function diagnosticLines(text: string): string[] {
	const signals = new Set<string>();
	DIAGNOSTIC_RE.lastIndex = 0;
	let match: RegExpExecArray | null;
	while ((match = DIAGNOSTIC_RE.exec(text)) !== null) {
		const start = text.lastIndexOf("\n", match.index) + 1;
		const end = text.indexOf("\n", match.index);
		signals.add(text.slice(start, end < 0 ? text.length : end).trim());
		if (end < 0) break;
		DIAGNOSTIC_RE.lastIndex = end + 1;
	}
	return [...signals];
}

/** Keep separate excerpts when diagnostics on the same line are too far apart. */
function diagnosticExcerpts(text: string, maxChars = 160): string[] {
	const seen = new Set<string>();
	const excerpts: string[] = [];
	DIAGNOSTIC_RE.lastIndex = 0;
	let match: RegExpExecArray | null;
	while ((match = DIAGNOSTIC_RE.exec(text)) !== null) {
		const start = text.lastIndexOf("\n", match.index) + 1;
		const newline = text.indexOf("\n", match.index);
		const end = newline < 0 ? text.length : newline;
		const rawLine = text.slice(start, end);
		const line = rawLine.trim();
		if (!seen.has(line)) {
			seen.add(line);
			if (line.length <= maxChars) {
				excerpts.push(line);
			} else {
				const first = start + rawLine.length - rawLine.trimStart().length;
				const last = first + line.length;
				let coveredThrough = first;
				do {
					const matchEnd = Math.min(last, match.index + match[0].length);
					if (matchEnd <= coveredThrough) continue;
					const center = match.index + Math.floor(Math.min(match[0].length, maxChars) / 2);
					let left = Math.max(first, Math.min(last - maxChars, center - Math.floor(maxChars / 2)));
					let right = left + maxChars;
					left = skipSplitStart(text, left, last);
					right = skipSplitEnd(text, right, last);
					excerpts.push(`${left > first ? "…" : ""}${text.slice(left, right).trim()}${right < last ? "…" : ""}`);
					coveredThrough = right;
				} while ((match = DIAGNOSTIC_RE.exec(text)) !== null && match.index < end);
			}
		}
		if (newline < 0) break;
		DIAGNOSTIC_RE.lastIndex = end + 1;
	}
	return excerpts;
}

export function extractDiagnosticSignals(
	text: string,
	maxLines = 3,
	maxLineChars = 160,
): string[] {
	if (maxLines <= 0 || maxLineChars <= 0 || !text) return [];
	// Leave room for both ellipses when the excerpt comes from the middle of a line.
	const windowChars = Math.max(1, maxLineChars - 2);
	const perLine = diagnosticLines(text).map((line) => {
		const cleaned = compactLine(line, Number.POSITIVE_INFINITY);
		if (cleaned.length <= maxLineChars) return [cleaned];
		const windows = diagnosticExcerpts(cleaned, windowChars).map((excerpt) => compactLine(excerpt, maxLineChars).slice(0, maxLineChars));
		return windows.length > 0 ? windows : [compactLine(cleaned, maxLineChars)];
	});
	// First excerpt of every line before second ones, so one noisy line cannot crowd out later diagnostics.
	const signals = new Set<string>();
	for (let rank = 0; signals.size < maxLines && perLine.some((windows) => rank < windows.length); rank++) {
		for (const windows of perLine) {
			if (signals.size >= maxLines) break;
			if (rank < windows.length) signals.add(windows[rank]!);
		}
	}
	return [...signals];
}

const firstHeaderLine = (text: string, maxChars = 100): string | null => {
	let start = 0;
	while (start < text.length) {
		const nl = text.indexOf("\n", start);
		const end = nl < 0 ? text.length : nl;
		const header = text.slice(start, end).trim();
		if (header) {
			if (header.length <= maxChars) return header;
			const clipEnd = skipSplitEnd(header, maxChars - 1, header.length);
			return `${header.slice(0, clipEnd)}…`;
		}
		if (nl < 0) break;
		start = nl + 1;
	}
	return null;
};

const validateNonNegativeInt = (value: number, name: string): void => {
	if (!Number.isInteger(value) || value < 0) {
		throw new RangeError(`${name} must be a non-negative integer`);
	}
};

export class ContextHistory {
	readonly #entries: Entry[] = [];
	readonly #byHandle = new Map<string, Entry>();
	readonly #folded = new Map<string, FoldRecord>();
	readonly #exactFolded = new Set<string>();
	readonly #epochFolded = new Set<string>();
	readonly #pinned = new Set<string>();
	readonly #toolOutputs: Array<{ handle: string; name: string; serializedArgs: string; output: string }> = [];
	#visibleChars = 0;
	#compactionEvents = 0;
	#compactionCharsSaved = 0;
	#preservedSignals = 0;
	#searchHistoryCalls = 0;
	/** Earliest folded index in a prompt that has not been sent yet. */
	#pendingPrefixIndex: number | null = null;
	/** First change in the most recent sent batch that folded anything. */
	#sentPrefixIndex: number | null = null;

	/** Length of the unchanged prefix before the most recent sent fold. */
	get sentPrefixLength(): number {
		return this.#sentPrefixIndex ?? 0;
	}

	get size(): number {
		return this.#entries.length;
	}

	append(message: ContextHistoryMessage): string {
		const handle = `h${this.#entries.length + 1}`;
		const entry = { index: this.#entries.length, handle, message: cloneMessage(message) };
		const chars = visibleTextChars(entry.message);
		this.#entries.push(entry);
		this.#byHandle.set(handle, entry);
		this.#visibleChars += chars;
		return handle;
	}

	pin(handle: string): void {
		this.#require(handle);
		this.#pinned.add(handle);
	}

	unpin(handle: string): void {
		this.#require(handle);
		this.#pinned.delete(handle);
	}

	isPinned(handle: string): boolean {
		return this.#pinned.has(handle);
	}

	/** An explicit pin at send time protects that tool even after the caller releases the pin. */
	isSentProtected(handle: string): boolean {
		const entry = this.#require(handle);
		return entry.index < this.sentPrefixLength || !!entry.pinnedWhenSent;
	}

	isFolded(handle: string): boolean {
		return this.#folded.has(handle);
	}

	rawChars(): number {
		let total = 0;
		for (const entry of this.#entries) total += visibleTextChars(entry.message);
		return total;
	}

	visibleChars(): number {
		return this.#visibleChars;
	}

	fold(handle: string, recoveryHandle = handle): string {
		const entry = this.#require(handle);
		this.#require(recoveryHandle);
		if (entry.message.role !== "tool" || typeof entry.message.content !== "string") {
			throw new RangeError(`${handle} is not a textual tool output`);
		}
		const marker = this.#exactFoldMarker(entry, recoveryHandle);
		const current = this.#folded.get(handle);
		const currentText = current?.marker ?? entry.message.content;
		if (this.isSentProtected(handle)) return currentText;
		// The epoch path already refuses a longer stub. Exact fold must too:
		// a 25-character duplicate was being replaced by a ~106-character marker.
		if (marker.length >= currentText.length) return currentText;
		this.#visibleChars += marker.length - currentText.length;
		this.#folded.set(handle, { recoveryHandle, marker });
		this.#notePrefixBreak(entry.index);
		this.#exactFolded.add(handle);
		this.#epochFolded.delete(handle);
		return marker;
	}

	/**
	 * Deduplicate an identical tool output only when the earlier copy is still visible.
	 * If the earlier copy was already epoch-folded, keep the fresh re-read visible and
	 * point future duplicates at this live handle.
	 */
	recordToolOutput(handle: string, name: string, args: Record<string, unknown>, output: string): boolean {
		this.#require(handle);
		if (name === "search_history") return false;
		const serializedArgs = JSON.stringify(args);
		const previous = this.#toolOutputs.find(
			(candidate) => candidate.name === name && candidate.serializedArgs === serializedArgs && candidate.output === output,
		);
		if (previous) {
			if (!this.#folded.has(previous.handle)) {
				this.fold(handle, previous.handle);
				return this.#folded.has(handle);
			}
			previous.handle = handle;
			return false;
		}
		this.#toolOutputs.push({ handle, name, serializedArgs, output });
		return false;
	}

	compactIfNeeded(policy: CompactionPolicy = {}): CompactionResult {
		const highWatermarkChars = policy.highWatermarkChars ?? 96_000;
		const lowWatermarkChars = policy.lowWatermarkChars ?? Math.floor(highWatermarkChars / 2);
		const pinHeadCount = policy.pinHeadCount ?? 2;
		const keepTailMessages = policy.keepTailMessages ?? 12;
		const minFoldableChars = policy.minFoldableChars ?? 512;
		const includeHeader = policy.includeHeader ?? true;
		const foldSearchHistory = policy.foldSearchHistory ?? true;

		if (!Number.isFinite(highWatermarkChars) || highWatermarkChars <= 0) {
			throw new RangeError("highWatermarkChars must be a positive finite number");
		}
		if (!Number.isFinite(lowWatermarkChars) || lowWatermarkChars < 0 || lowWatermarkChars >= highWatermarkChars) {
			throw new RangeError("lowWatermarkChars must be finite, >= 0, and strictly less than highWatermarkChars");
		}
		const defaultMinEpoch = Math.min(
			Math.max(1, highWatermarkChars - lowWatermarkChars),
			Math.max(4_096, Math.floor((highWatermarkChars - lowWatermarkChars) / 4)),
		);
		const minEpochCharsSaved = policy.minEpochCharsSaved ?? defaultMinEpoch;
		validateNonNegativeInt(pinHeadCount, "pinHeadCount");
		validateNonNegativeInt(keepTailMessages, "keepTailMessages");
		validateNonNegativeInt(minFoldableChars, "minFoldableChars");
		validateNonNegativeInt(minEpochCharsSaved, "minEpochCharsSaved");

		const visibleCharsBefore = this.visibleChars();
		if (visibleCharsBefore <= highWatermarkChars) {
			return {
				compacted: false,
				foldedHandles: [],
				charsSaved: 0,
				visibleCharsBefore,
				visibleCharsAfter: visibleCharsBefore,
				prefixInvalidatedAtIndex: null,
				preservedSignalsCount: 0,
			};
		}

		let scanEnd = Math.max(pinHeadCount, this.#entries.length - keepTailMessages);
		if (keepTailMessages > 0) {
			// The handler compares three complete consecutive tool rounds, including parallel results.
			let rounds = 0;
			for (let i = this.#entries.length - 1; i >= pinHeadCount && rounds < 3; i--) {
				const message = this.#entries[i]!.message;
				if (message.role === "user") break;
				if (message.role === "assistant" && Array.isArray(message.tool_calls) && message.tool_calls.length > 0) {
					scanEnd = Math.min(scanEnd, i);
					rounds++;
				}
			}
		}
		let projectedVisible = visibleCharsBefore;
		const planned: Array<{ index: number; handle: string; marker: string; signalsCount: number }> = [];

		for (let i = Math.max(pinHeadCount, this.sentPrefixLength); i < scanEnd && projectedVisible > lowWatermarkChars; i++) {
			const entry = this.#entries[i]!;
			// CliffCompaction invariant: never re-fold an already-folded handle, and never fold pinned handles.
			if (entry.pinnedWhenSent || this.#folded.has(entry.handle) || this.#pinned.has(entry.handle)) continue;
			if (entry.message.role !== "tool" || typeof entry.message.content !== "string") continue;
			if (!foldSearchHistory && entry.message.name === "search_history") continue;

			const rawContent = entry.message.content;
			if (rawContent.length < minFoldableChars) continue;

			const source = entry.message.name === "search_history" ? this.#recoveredMessage(rawContent) ?? entry.message : entry.message;
			const sourceContent = source.content as string;
			const header = includeHeader ? firstHeaderLine(sourceContent) : null;
			// A source-file listing contains code, not command diagnostics.
			const isCleanFileRead = source.name === "read_file" && !sourceContent.startsWith("ERROR:");
			const signals = isCleanFileRead ? [] : diagnosticExcerpts(sourceContent);
			const selected = this.#selectSignals(rawContent.length, entry.handle, header, signals);
			const marker = this.#epochFoldMarker(rawContent.length, entry.handle, header, selected.kept, selected.omitted);
			// Guarantee strict net savings; never replace a message with a longer stub.
			if (marker.length >= rawContent.length) continue;

			const savings = rawContent.length - marker.length;
			projectedVisible -= savings;
			planned.push({ index: i, handle: entry.handle, marker, signalsCount: selected.kept.length });
		}

		const totalPlannedSavings = visibleCharsBefore - projectedVisible;
		// Batch-amortization guard: do not pay a KV-prefix invalidation to reclaim a tiny trickle;
		// wait until either we reach lowWatermarkChars or reclaim at least minEpochCharsSaved.
		if (planned.length === 0 || (projectedVisible > lowWatermarkChars && totalPlannedSavings < minEpochCharsSaved)) {
			return {
				compacted: false,
				foldedHandles: [],
				charsSaved: 0,
				visibleCharsBefore,
				visibleCharsAfter: visibleCharsBefore,
				prefixInvalidatedAtIndex: null,
				preservedSignalsCount: 0,
			};
		}

		this.#visibleChars = projectedVisible;
		this.#compactionEvents += 1;
		this.#compactionCharsSaved += totalPlannedSavings;
		this.#notePrefixBreak(planned[0]!.index);
		const foldedHandles: string[] = [];
		let preservedSignalsCount = 0;
		for (const item of planned) {
			this.#folded.set(item.handle, { recoveryHandle: item.handle, marker: item.marker });
			this.#epochFolded.add(item.handle);
			foldedHandles.push(item.handle);
			preservedSignalsCount += item.signalsCount;
		}
		this.#preservedSignals += preservedSignalsCount;

		return {
			compacted: true,
			foldedHandles,
			charsSaved: totalPlannedSavings,
			visibleCharsBefore,
			visibleCharsAfter: projectedVisible,
			prefixInvalidatedAtIndex: planned[0]!.index,
			preservedSignalsCount,
		};
	}

	read(handle: string): ContextHistoryMessage {
		return cloneMessage(this.#require(handle).message);
	}

	visible(): ContextHistoryMessage[] {
		return this.#entries.map((entry) => {
			const record = this.#folded.get(entry.handle);
			return record === undefined
				? cloneMessage(entry.message)
				: { ...cloneMessage(entry.message), content: record.marker };
		});
	}

	/**
	 * Mark the current fold boundary as sent. A later fold cannot change a message before it.
	 * Peeking with visible() does not send the prompt.
	 */
	commitSentPrefix(): number | null {
		// The rolling tail must remain eligible once it ages out. Only explicit pins follow it.
		for (const handle of this.#pinned) this.#require(handle).pinnedWhenSent = true;
		// Only the folds since the last send share a minimum. An empty send keeps the prior boundary.
		if (this.#pendingPrefixIndex !== null) {
			this.#sentPrefixIndex = this.#pendingPrefixIndex;
			this.#pendingPrefixIndex = null;
		}
		return this.#sentPrefixIndex;
	}

	/** Run epoch-aligned incremental compaction if over watermark and return the visible prompt messages. */
	prepareMessages(policy?: CompactionPolicy): { messages: ContextHistoryMessage[]; compaction: CompactionResult } {
		const compaction = this.compactIfNeeded(policy);
		this.commitSentPrefix();
		return { messages: this.visible(), compaction };
	}

	/** Aggregate folding, epoch compaction, and search_history recovery stats for this session. */
	stats(): ContextHistoryStats {
		let rawToolChars = 0;
		let visibleToolChars = 0;
		for (const entry of this.#entries) {
			if (entry.message.role !== "tool" || typeof entry.message.content !== "string") continue;
			rawToolChars += entry.message.content.length;
			visibleToolChars += this.#folded.get(entry.handle)?.marker.length ?? entry.message.content.length;
		}
		return {
			folds: this.#folded.size,
			exactFolds: this.#exactFolded.size,
			epochFolds: this.#epochFolded.size,
			compactionEvents: this.#compactionEvents,
			compactionCharsSaved: this.#compactionCharsSaved,
			preservedSignals: this.#preservedSignals,
			searchHistoryCalls: this.#searchHistoryCalls,
			rawToolChars,
			visibleToolChars,
		};
	}

	search(query: string, maxResults = 5): ContextHistorySearchResult[] {
		if (!query.trim()) throw new RangeError("query must not be empty");
		if (!Number.isInteger(maxResults) || maxResults < 1 || maxResults > 20) {
			throw new RangeError("maxResults must be an integer from 1 to 20");
		}
		const needle = query.toLocaleLowerCase();
		const results: ContextHistorySearchResult[] = [];
		// Stop after the newest matches, then present just that window in chronological order.
		// Each matching call is its own match, so a later edit in the same message stays visible.
		for (let i = this.#entries.length - 1; i >= 0 && results.length < maxResults; i--) {
			const entry = this.#entries[i]!;
			for (const found of locateHits(entry.message, needle, maxResults - results.length)) {
				results.push({
					handle: entry.handle,
					role: entry.message.role,
					folded: this.#folded.has(entry.handle),
					excerpt: excerptAround(found.text, found.index, found.length),
				});
			}
		}
		return results.reverse();
	}

	executeTool(args: unknown): string {
		this.#searchHistoryCalls += 1;
		try {
			if (typeof args !== "object" || args === null || Array.isArray(args)) {
				throw new TypeError("arguments must be an object");
			}
			const input = args as Record<string, unknown>;
			const hasHandle = typeof input.handle === "string";
			const hasQuery = typeof input.query === "string";
			if (hasHandle === hasQuery) throw new RangeError("provide exactly one of handle or query");
			if (hasHandle) {
				const message = this.read(input.handle as string);
				return JSON.stringify(recoveredHandlePayload(input.handle as string, message));
			}
			const maxResults = input.max_results ?? 5;
			if (typeof maxResults !== "number") throw new TypeError("max_results must be a number");
			return JSON.stringify({ matches: this.search(input.query as string, maxResults) });
		} catch (error) {
			return JSON.stringify({ error: error instanceof Error ? error.message : String(error) });
		}
	}

	/**
	 * Net visible characters one epoch fold of this handle would reclaim.
	 * Uses the same recovered source, header, excerpts, and recovery handle as
	 * compactIfNeeded. Does not mutate history. Returns 0 when the fold is not shorter.
	 */
	epochFoldSavings(
		handle: string,
		policy: Pick<CompactionPolicy, "includeHeader" | "minFoldableChars"> = {},
	): number {
		const entry = this.#byHandle.get(handle);
		if (!entry || this.#folded.has(handle) || this.#pinned.has(handle)) return 0;
		if (this.isSentProtected(handle)) return 0;
		if (entry.message.role !== "tool" || typeof entry.message.content !== "string") return 0;
		const minFoldableChars = policy.minFoldableChars ?? 512;
		const rawContent = entry.message.content;
		if (rawContent.length < minFoldableChars) return 0;
		const includeHeader = policy.includeHeader ?? true;
		const source =
			entry.message.name === "search_history" ? this.#recoveredMessage(rawContent) ?? entry.message : entry.message;
		const sourceContent = source.content as string;
		const header = includeHeader ? firstHeaderLine(sourceContent) : null;
		const isCleanFileRead = source.name === "read_file" && !sourceContent.startsWith("ERROR:");
		const signals = isCleanFileRead ? [] : diagnosticExcerpts(sourceContent);
		const recoveryHandle = entry.handle;
		const selected = this.#selectSignals(rawContent.length, recoveryHandle, header, signals);
		const marker = this.#epochFoldMarker(rawContent.length, recoveryHandle, header, selected.kept, selected.omitted);
		return marker.length < rawContent.length ? rawContent.length - marker.length : 0;
	}

	#notePrefixBreak(index: number): void {
		if (this.#pendingPrefixIndex === null || index < this.#pendingPrefixIndex) {
			this.#pendingPrefixIndex = index;
		}
	}

	#recoveredMessage(output: string): ContextHistoryMessage | undefined {
		try {
			const recovered = JSON.parse(output);
			const original = this.#byHandle.get(recovered?.handle)?.message;
			if (original && typeof original.content === "string" &&
				output === JSON.stringify(recoveredHandlePayload(recovered.handle, original))) {
				return original;
			}
		} catch {
			// Other search results still use ordinary diagnostic scanning.
		}
	}

	#require(handle: string): Entry {
		const entry = this.#byHandle.get(handle);
		if (!entry) throw new RangeError(`unknown history handle ${handle}`);
		return entry;
	}

	#exactFoldMarker(entry: Entry, recoveryHandle: string): string {
		return `[Tool output folded. ${(entry.message.content as string).length} characters preserved in raw history. Recover with search_history {"handle":"${recoveryHandle}"}.]`;
	}

	#selectSignals(
		rawLength: number,
		recoveryHandle: string,
		header: string | null,
		signals: readonly string[],
	): { kept: string[]; omitted: number } {
		// Keep every diagnostic excerpt when it achieves >=4x compression within a compact ceiling;
		// otherwise treat the output as diagnostic-dense and cap head+tail excerpts to <=384 chars
		// so 150-turn sessions of dense or mixed logs stay strictly bounded <= 96K.
		const allBudget = Math.min(rawLength - 1, Math.max(480, Math.floor(rawLength / 4)), 1_600);
		if (this.#epochFoldMarker(rawLength, recoveryHandle, header, signals, 0).length <= allBudget) {
			return { kept: [...signals], omitted: 0 };
		}
		const cappedBudget = Math.min(rawLength - 1, 384);
		// Prefer emitted severity lines over incidental diagnostic words in surrounding output.
		const severityLine = /^(?:error|warn(?:ing)?|fatal|panic)\s*:/i;
		const explicit = signals.filter((signal) => severityLine.test(signal));
		const incidental = signals.filter((signal) => !severityLine.test(signal));
		const headTail = (group: readonly string[], count: number): string[] => {
			if (count >= group.length) return [...group];
			const head = Math.ceil(count / 2);
			const tail = count - head;
			return [...group.slice(0, head), ...(tail > 0 ? group.slice(-tail) : [])];
		};
		for (let n = Math.min(8, signals.length); n >= 0; n--) {
			const explicitCount = Math.min(n, explicit.length);
			const kept = [...headTail(explicit, explicitCount), ...headTail(incidental, n - explicitCount)];
			const omitted = signals.length - kept.length;
			if (this.#epochFoldMarker(rawLength, recoveryHandle, header, kept, omitted).length <= cappedBudget) {
				return { kept, omitted };
			}
		}
		return { kept: [], omitted: signals.length };
	}

	#epochFoldMarker(
		rawLength: number,
		recoveryHandle: string,
		header: string | null,
		signals: readonly string[],
		omitted = 0,
	): string {
		const title = header ? ` (${JSON.stringify(header)})` : "";
		const diagnostics = signals.length ? ` Signals: ${signals.map((signal) => JSON.stringify(signal)).join("; ")}.` : "";
		const more = omitted > 0 ? ` ${omitted} more diagnostic excerpt${omitted === 1 ? "" : "s"} omitted.` : "";
		return `[Folded ${recoveryHandle}: ${rawLength} chars${title}.${diagnostics}${more} Recover: search_history {"handle":"${recoveryHandle}"}.]`;
	}
}
