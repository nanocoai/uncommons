// SPDX-License-Identifier: MIT
// Runtime #2 Keep/Fold/Drop Selector Protocol, Deterministic Safety Guardrails,
// Hindsight Oracle Teacher, and OpenAI-Compatible Selector Client.
//
// Builds directly on ContextHistory (Track 3a) without mutating it, implementing
// the CarryOn / DMC-5 / Folio / MobileLLM-R2 selector pattern for Track 3b.

import {
	ContextHistory,
	extractDiagnosticSignals,
	type CompactionPolicy,
	type ContextHistoryMessage,
} from "./context-history.ts";
import { readChatCompletion, withLiveStream } from "./eval/sse-chat-completion.ts";

export const SELECTOR_SCHEMA_VERSION = "runtime2-selector-v1" as const;

export type SelectorAction = "keep" | "fold" | "drop";

export const SELECTOR_ACTIONS: readonly SelectorAction[] = ["keep", "fold", "drop"] as const;

export type SelectorReasonTag =
	| "active_diagnostic"
	| "needed_for_edit"
	| "task_constraint"
	| "stale_read"
	| "duplicate_read"
	| "broad_dump"
	| "superseded_by_edit"
	| "routine_read";

export const SELECTOR_REASON_TAGS: readonly SelectorReasonTag[] = [
	"active_diagnostic",
	"needed_for_edit",
	"task_constraint",
	"stale_read",
	"duplicate_read",
	"broad_dump",
	"superseded_by_edit",
	"routine_read",
] as const;

export interface SelectorSegmentView {
	handle: string;
	index: number;
	toolName: string;
	chars: number;
	header: string | null;
	filePath: string | null;
	lineRange: [number, number] | null;
	hasDiagnosticSignal: boolean;
	diagnosticExcerpts: string[];
	hasRetractionOrDecision: boolean;
	isDuplicateOfHandle: string | null;
	isSupersededByEditHandle: string | null;
	preview: string;
}

export interface SelectorInputView {
	schemaVersion: typeof SELECTOR_SCHEMA_VERSION;
	taskSummary: string;
	recentContextSummary: string;
	visibleChars: number;
	highWatermarkChars: number;
	lowWatermarkChars: number;
	charsToReclaim: number;
	candidates: SelectorSegmentView[];
}

export interface SelectorDecision {
	handle: string;
	action: SelectorAction;
	reasonTag: SelectorReasonTag;
	signalExcerpt?: string;
}

export interface SelectorResponse {
	decisions: SelectorDecision[];
}

export interface SelectorSafetyOverride {
	handle: string;
	from: SelectorAction;
	to: SelectorAction;
	reason: string;
}

export interface SelectorValidationResult {
	strictJsonValid: boolean;
	parsedJsonValid: boolean;
	valid: boolean;
	violations: string[];
	safetyOverrides: SelectorSafetyOverride[];
	decisions: SelectorDecision[];
	usedFallback: boolean;
}

export interface SelectorEpochApplication {
	compacted: boolean;
	keptHandles: string[];
	foldedHandles: string[];
	droppedHandles: string[];
	emergencyDemotedHandles: string[];
	charsSaved: number;
	visibleCharsBefore: number;
	visibleCharsAfter: number;
	prefixInvalidatedAtIndex: number | null;
	preservedSignalsCount: number;
}

export interface OpenAiSelectorOptions {
	baseUrl: string;
	model: string;
	apiKey?: string;
	timeoutMs?: number;
	maxTokens?: number;
	rejectRedirects?: boolean;
	responseFormatJson?: boolean;
}

export interface OpenAiSelectorCallResult {
	/** Upstream finish_reason when supplied as a string; not inferred from validation. */
	finishReason?: string;
	lengthFinish?: true;
	rawText: string;
	validation: SelectorValidationResult;
	latencyMs: number;
	promptTokens: number | null;
	completionTokens: number | null;
	error: string | null;
}

const RETRACTION_OR_CONSTRAINT_RE =
	/\b(?:retract(?:ed|ing|ion)?|supersed(?:ed|es|ing)|unconfirmed|dead[- ]end|do not (?:retry|use|edit|mutate)|must preserve|correction:|locked by|withdrawn|stale build|frozen)\b/i;

const FILE_HEADER_RE =
	/^(?:\[seg_\d+\]\s*)?File:\s+([^\s(]+)\s+\((?:showing\s+L(\d+)-L(\d+)|lines\s+(\d+)-(\d+))/i;

const GREP_LINE_RE = /^([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+):(\d+)[:>]/;

const GREP_HUNK_HEADER_RE =
	/^===\s+([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+):(\d+)-(\d+)(?:\s+\(in\s+.*\s+@\s+L\d+\))?\s+===\s*$/;

const EDIT_OK_RE = /^OK:\s+Updated\s+([^\s]+)/;

const COMPACT_SPACES = (s: string, maxChars: number): string => {
	const cleaned = s.replace(/\s+/g, " ").trim();
	if (cleaned.length <= maxChars) return cleaned;
	return `${cleaned.slice(0, Math.max(1, maxChars - 1))}…`;
};

/** The 380-char summary can cut a second target path the worker prompt already contains. */
function summarizeTaskPrompt(content: string): string {
	const clean = content.replace(/\s+/g, " ").trim();
	const prefix = clean.length > 380 ? clean.slice(0, 379) : clean;
	const summary = prefix === clean ? clean : `${prefix}…`;
	const re = /(?:^|[\s`'"(])((?:[A-Za-z0-9_.-]+\/)+[A-Za-z0-9_.-]+\.(?:ts|tsx|js|mjs|py|md|json|wgsl|html|css|rs|go|toml|yml|yaml|sh))(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_.-])/g;
	const missing: string[] = [];
	const seen = new Set<string>();
	for (const match of clean.matchAll(re)) {
		const path = match[1];
		if (!path || seen.has(path)) continue;
		seen.add(path);
		if (match.index + match[0].length > prefix.length) missing.push(path);
	}
	if (missing.length === 0) return summary;
	return `${summary} | files: ${missing.slice(0, 8).join(", ")}`;
}

const firstNonEmptyLine = (text: string, maxChars = 110): string | null => {
	let start = 0;
	while (start < text.length) {
		const nl = text.indexOf("\n", start);
		const end = nl < 0 ? text.length : nl;
		const line = text.slice(start, end).trim();
		if (line) return line.length <= maxChars ? line : `${line.slice(0, maxChars - 1)}…`;
		if (nl < 0) break;
		start = nl + 1;
	}
	return null;
};

export function extractFileMetadata(
	content: string,
): { filePath: string | null; lineRange: [number, number] | null; isEditSuccess: boolean } {
	const header = firstNonEmptyLine(content, 240) ?? "";
	const fileMatch = FILE_HEADER_RE.exec(header);
	if (fileMatch) {
		const filePath = fileMatch[1] ?? null;
		const start = Number(fileMatch[2] ?? fileMatch[4]);
		const end = Number(fileMatch[3] ?? fileMatch[5]);
		const lineRange: [number, number] | null =
			Number.isFinite(start) && Number.isFinite(end) ? [start, end] : null;
		return { filePath, lineRange, isEditSuccess: false };
	}
	const editMatch = EDIT_OK_RE.exec(header);
	if (editMatch) {
		return { filePath: editMatch[1] ?? null, lineRange: null, isEditSuccess: true };
	}
	const hunkMatch = GREP_HUNK_HEADER_RE.exec(header);
	if (hunkMatch) {
		const start = Number(hunkMatch[2]);
		const end = Number(hunkMatch[3]);
		const lineRange: [number, number] | null =
			Number.isFinite(start) && Number.isFinite(end) ? [start, end] : null;
		return { filePath: hunkMatch[1] ?? null, lineRange, isEditSuccess: false };
	}
	const grepMatch = GREP_LINE_RE.exec(header);
	if (grepMatch) {
		const lineNo = Number(grepMatch[2]);
		return {
			filePath: grepMatch[1] ?? null,
			lineRange: Number.isFinite(lineNo) ? [lineNo, lineNo] : null,
			isEditSuccess: false,
		};
	}
	return { filePath: null, lineRange: null, isEditSuccess: false };
}

function buildCompactPreview(text: string, maxChars = 220): string {
	const normalized = text.replace(/\r\n/g, "\n").trim();
	if (normalized.length <= maxChars) return normalized;
	const headChars = Math.floor(maxChars * 0.6);
	const tailChars = Math.max(24, maxChars - headChars - 7);
	return `${normalized.slice(0, headChars).trimEnd()} […] ${normalized.slice(-tailChars).trimStart()}`;
}

function resolveScanEnd(messages: readonly ContextHistoryMessage[], pinHeadCount: number, keepTailMessages: number): number {
	let scanEnd = Math.max(pinHeadCount, messages.length - keepTailMessages);
	if (keepTailMessages > 0) {
		let rounds = 0;
		for (let i = messages.length - 1; i >= pinHeadCount && rounds < 3; i--) {
			const msg = messages[i]!;
			if (msg.role === "user") break;
			if (msg.role === "assistant" && Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0) {
				scanEnd = Math.min(scanEnd, i);
				rounds++;
			}
		}
	}
	return scanEnd;
}

function summarizeRecentTail(messages: readonly ContextHistoryMessage[], scanEnd: number): string {
	const parts: string[] = [];
	for (let i = Math.max(0, scanEnd); i < messages.length; i++) {
		const msg = messages[i]!;
		if (msg.role === "assistant") {
			const calls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
			if (calls.length > 0) {
				const names = calls
					.map((c) => {
						if (typeof c !== "object" || c === null) return "tool";
						const rec = c as Record<string, unknown>;
						const fn = typeof rec.function === "object" && rec.function !== null
							? (rec.function as Record<string, unknown>)
							: rec;
						const name = typeof fn.name === "string" ? fn.name : "tool";
						const rawArgs = typeof fn.arguments === "string" ? fn.arguments : typeof fn.args === "string" ? fn.args : "";
						return rawArgs ? `${name}(${COMPACT_SPACES(rawArgs, 70)})` : name;
					})
					.join(", ");
				parts.push(`assistant->${names}`);
			} else if (typeof msg.content === "string" && msg.content.trim()) {
				parts.push(`assistant:${COMPACT_SPACES(msg.content, 100)}`);
			}
		} else if (msg.role === "user" && typeof msg.content === "string" && msg.content.trim()) {
			parts.push(`user:${COMPACT_SPACES(msg.content, 100)}`);
		}
	}
	return COMPACT_SPACES(parts.slice(-5).join(" | "), 380);
}

function inferToolName(msg: ContextHistoryMessage, content: string): string {
	if (typeof msg.name === "string" && msg.name.trim()) return msg.name.trim();
	const header = firstNonEmptyLine(content, 240) ?? "";
	if (FILE_HEADER_RE.test(header)) return "read_file";
	if (EDIT_OK_RE.test(header)) return "edit_file";
	if (GREP_LINE_RE.test(header)) return "grep_search";
	return "tool";
}

/**
 * Build a compact, deterministic decision view for Runtime #2 over the foldable
 * candidate window of a ContextHistory instance (matching ContextHistory.compactIfNeeded).
 */
export function buildSelectorInputView(
	history: ContextHistory,
	policy: CompactionPolicy = {},
): SelectorInputView {
	const highWatermarkChars = policy.highWatermarkChars ?? 96_000;
	const lowWatermarkChars = policy.lowWatermarkChars ?? Math.floor(highWatermarkChars / 2);
	const pinHeadCount = policy.pinHeadCount ?? 2;
	const keepTailMessages = policy.keepTailMessages ?? 12;
	const minFoldableChars = policy.minFoldableChars ?? 512;
	const foldSearchHistory = policy.foldSearchHistory ?? true;

	const visible = history.visible();
	const visibleChars = history.visibleChars();
	const scanEnd = resolveScanEnd(visible, pinHeadCount, keepTailMessages);

	// Extract task summary from the initial user message (or fallback to first user message).
	let taskSummary = "";
	for (let i = 0; i < Math.min(visible.length, Math.max(pinHeadCount, 4)); i++) {
		const m = visible[i]!;
		if (m.role === "user" && typeof m.content === "string" && m.content.trim()) {
			taskSummary = summarizeTaskPrompt(m.content);
			break;
		}
	}

	// Scan all entries to detect edit supersession and duplicate/contained reads.
	const editedFileHandles = new Map<string, string[]>();
	const visibleReadsByFile = new Map<
		string,
		Array<{ handle: string; index: number; lineRange: [number, number] | null; content: string }>
	>();

	for (let i = 0; i < visible.length; i++) {
		const handle = `h${i + 1}`;
		const rawMsg = history.read(handle);
		if (rawMsg.role !== "tool" || typeof rawMsg.content !== "string") continue;
		const meta = extractFileMetadata(rawMsg.content);
		const toolName = inferToolName(rawMsg, rawMsg.content);
		if ((toolName === "edit_file" || meta.isEditSuccess) && meta.filePath) {
			const list = editedFileHandles.get(meta.filePath) ?? [];
			list.push(handle);
			editedFileHandles.set(meta.filePath, list);
		}
		if (!history.isFolded(handle) && toolName === "read_file" && meta.filePath) {
			const list = visibleReadsByFile.get(meta.filePath) ?? [];
			list.push({ handle, index: i, lineRange: meta.lineRange, content: rawMsg.content });
			visibleReadsByFile.set(meta.filePath, list);
		}
	}

	const candidates: SelectorSegmentView[] = [];
	for (let i = Math.max(pinHeadCount, history.sentPrefixLength); i < scanEnd; i++) {
		const handle = `h${i + 1}`;
		if (history.isFolded(handle) || history.isPinned(handle) || history.isSentProtected(handle)) continue;
		const rawMsg = history.read(handle);
		if (rawMsg.role !== "tool" || typeof rawMsg.content !== "string") continue;
		const toolName = inferToolName(rawMsg, rawMsg.content);
		if (!foldSearchHistory && toolName === "search_history") continue;
		const content = rawMsg.content;
		if (content.length < minFoldableChars) continue;

		const header = firstNonEmptyLine(content, 110);
		const meta = extractFileMetadata(content);
		const isCleanFileRead = toolName === "read_file" && !content.startsWith("ERROR:");
		const diagnosticExcerpts = isCleanFileRead ? [] : extractDiagnosticSignals(content, 3, 140);
		const hasDiagnosticSignal = diagnosticExcerpts.length > 0;
		const hasRetractionOrDecision = !isCleanFileRead && RETRACTION_OR_CONSTRAINT_RE.test(content);

		// Check if superseded by a later edit on the same file.
		let isSupersededByEditHandle: string | null = null;
		if (meta.filePath && toolName === "read_file") {
			const edits = editedFileHandles.get(meta.filePath) ?? [];
			for (const editHandle of edits) {
				const editIdx = Number(editHandle.slice(1)) - 1;
				if (editIdx > i) {
					isSupersededByEditHandle = editHandle;
					break;
				}
			}
		}

		// Check if duplicated or strictly contained within another visible read of the same file.
		let isDuplicateOfHandle: string | null = null;
		if (meta.filePath && toolName === "read_file") {
			const peers = visibleReadsByFile.get(meta.filePath) ?? [];
			for (const peer of peers) {
				if (peer.handle === handle) continue;
				const sameText = peer.content === content && peer.index > i;
				const containedInPeer =
					meta.lineRange !== null &&
					peer.lineRange !== null &&
					peer.lineRange[0] <= meta.lineRange[0] &&
					peer.lineRange[1] >= meta.lineRange[1] &&
					(peer.index > i ||
						peer.lineRange[1] - peer.lineRange[0] > meta.lineRange[1] - meta.lineRange[0]);
				if (sameText || containedInPeer) {
					isDuplicateOfHandle = peer.handle;
					break;
				}
			}
		}

		candidates.push({
			handle,
			index: i,
			toolName,
			chars: content.length,
			header,
			filePath: meta.filePath,
			lineRange: meta.lineRange,
			hasDiagnosticSignal,
			diagnosticExcerpts,
			hasRetractionOrDecision,
			isDuplicateOfHandle,
			isSupersededByEditHandle,
			preview: buildCompactPreview(content, 220),
		});
	}

	return {
		schemaVersion: SELECTOR_SCHEMA_VERSION,
		taskSummary,
		recentContextSummary: summarizeRecentTail(visible, scanEnd),
		visibleChars,
		highWatermarkChars,
		lowWatermarkChars,
		charsToReclaim: Math.max(0, visibleChars - lowWatermarkChars),
		candidates,
	};
}

/**
 * Heuristic Track 3a baseline selector: folds every eligible candidate oldest-first
 * until charsToReclaim is met (preserving diagnostics via ContextHistory's fold marker).
 */
export function heuristicBaselineSelector(view: SelectorInputView): SelectorResponse {
	let remainingToReclaim = view.charsToReclaim;
	const decisions: SelectorDecision[] = [];
	for (const c of view.candidates) {
		if (remainingToReclaim > 0) {
			const estimatedSavings = Math.max(0, c.chars - (c.hasDiagnosticSignal ? 260 : 130));
			remainingToReclaim -= estimatedSavings;
			decisions.push({
				handle: c.handle,
				action: "fold",
				reasonTag: c.hasDiagnosticSignal
					? "active_diagnostic"
					: c.hasRetractionOrDecision
						? "task_constraint"
						: c.isSupersededByEditHandle
							? "superseded_by_edit"
							: c.isDuplicateOfHandle
								? "duplicate_read"
								: "routine_read",
				...(c.diagnosticExcerpts[0] ? { signalExcerpt: c.diagnosticExcerpts[0] } : {}),
			});
		} else {
			decisions.push({
				handle: c.handle,
				action: "keep",
				reasonTag: c.hasDiagnosticSignal
					? "active_diagnostic"
					: c.hasRetractionOrDecision
						? "task_constraint"
						: "routine_read",
			});
		}
	}
	return { decisions };
}

function extractSearchTokens(text: string): Set<string> {
	const tokens = new Set<string>();
	const matches = text.match(/\b[A-Za-z_][A-Za-z0-9_]{4,48}\b/g);
	if (!matches) return tokens;
	const stopwords = new Set([
		"const",
		"return",
		"function",
		"export",
		"import",
		"async",
		"await",
		"string",
		"number",
		"boolean",
		"object",
		"undefined",
		"length",
		"index",
		"value",
		"result",
		"error",
		"false",
		"lines",
		"showing",
	]);
	for (const m of matches) {
		if (!stopwords.has(m)) tokens.add(m);
	}
	return tokens;
}

function editDestinationPath(rawArgs: string): string | null {
	let parsed: unknown;
	try {
		parsed = JSON.parse(rawArgs);
	} catch {
		return null;
	}
	if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
	const rec = parsed as Record<string, unknown>;
	const raw = rec.path ?? rec.file_path;
	if (typeof raw !== "string") return null;
	const path = raw.trim().replace(/^(?:\.\/)+/, "");
	return /^(?:inference|sagas|docs|training|skills)\/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+$/.test(path) ? path : null;
}

function serializeFutureMessages(futureMessages: readonly ContextHistoryMessage[]): {
	text: string;
	editedPaths: Set<string>;
	referencedPaths: Set<string>;
	assistantReferencedPaths: Set<string>;
	tokens: Set<string>;
	assistantTokens: Set<string>;
} {
	const chunks: string[] = [];
	const assistantChunks: string[] = [];
	const editedPaths = new Set<string>();
	const referencedPaths = new Set<string>();
	const assistantReferencedPaths = new Set<string>();
	const pathRe = /\b(?:inference|sagas|docs|training|skills)\/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+\b/g;

	for (const m of futureMessages) {
		const isFinalAssistant = m.role === "assistant" && (!Array.isArray(m.tool_calls) || m.tool_calls.length === 0);
		if (typeof m.content === "string" && m.content) {
			chunks.push(m.content);
			if (isFinalAssistant) assistantChunks.push(m.content);
			for (const hit of m.content.matchAll(pathRe)) {
				referencedPaths.add(hit[0]!);
				if (isFinalAssistant) assistantReferencedPaths.add(hit[0]!);
			}
		}
		if (Array.isArray(m.tool_calls)) {
			for (const tc of m.tool_calls) {
				if (typeof tc !== "object" || tc === null) continue;
				const rec = tc as Record<string, unknown>;
				const fn =
					typeof rec.function === "object" && rec.function !== null
						? (rec.function as Record<string, unknown>)
						: rec;
				const name = typeof fn.name === "string" ? fn.name : "";
				const rawArgs =
					typeof fn.arguments === "string"
						? fn.arguments
						: typeof fn.args === "string"
							? fn.args
							: "";
				chunks.push(`${name} ${rawArgs}`);
				if (name === "edit_file") {
					assistantChunks.push(rawArgs);
					const dest = editDestinationPath(rawArgs);
					if (dest) {
						editedPaths.add(dest);
						referencedPaths.add(dest);
						assistantReferencedPaths.add(dest);
					}
				} else {
					for (const hit of rawArgs.matchAll(pathRe)) referencedPaths.add(hit[0]!);
				}
			}
		}
	}
	const text = chunks.join("\n");
	return {
		text,
		editedPaths,
		referencedPaths,
		assistantReferencedPaths,
		tokens: extractSearchTokens(text),
		assistantTokens: extractSearchTokens(assistantChunks.join("\n")),
	};
}

/**
 * Deterministic hindsight Oracle Teacher for Track 3b SFT/OPD data generation &
 * offline benchmark upper-bound scoring. Uses future trajectory turns to label
 * which segments were actually needed vs safely foldable vs droppable noise,
 * while strictly satisfying budget and zero-omission constraints.
 */
export function oracleTraceTeacherSelector(
	view: SelectorInputView,
	futureMessages: readonly ContextHistoryMessage[],
	rawContentsByHandle?: ReadonlyMap<string, string>,
): SelectorResponse {
	const future = serializeFutureMessages(futureMessages);

	interface ScoredCandidate {
		candidate: SelectorSegmentView;
		action: SelectorAction;
		reasonTag: SelectorReasonTag;
		priority: number; // higher = keep harder
		signalExcerpt?: string;
	}

	const scored: ScoredCandidate[] = view.candidates.map((c) => {
		const rawText = rawContentsByHandle?.get(c.handle) ?? c.preview;
		const rawTokens = extractSearchTokens(rawText);
		let sharedTokenHits = 0;
		let sharedAssistantHits = 0;
		for (const tok of rawTokens) {
			if (future.tokens.has(tok)) sharedTokenHits++;
			if (future.assistantTokens.has(tok)) sharedAssistantHits++;
		}
		const futureEditsFile = c.filePath !== null && future.editedPaths.has(c.filePath);
		const futureRefsFile = c.filePath !== null && future.referencedPaths.has(c.filePath);
		const futureAssistantRefsFile = c.filePath !== null && future.assistantReferencedPaths.has(c.filePath);

		// 1. Pure duplicates or reads superseded by a later edit (zero diagnostics/retractions) -> drop.
		if (!c.hasDiagnosticSignal && !c.hasRetractionOrDecision) {
			if (c.isSupersededByEditHandle) {
				return {
					candidate: c,
					action: "drop",
					reasonTag: "superseded_by_edit",
					priority: 1,
				};
			}
			if (c.isDuplicateOfHandle) {
				return {
					candidate: c,
					action: "drop",
					reasonTag: "duplicate_read",
					priority: 2,
				};
			}
		}

		// 2. Retractions / task constraints -> keep if future-referenced or small, otherwise fold with excerpt.
		if (c.hasRetractionOrDecision) {
			const excerpt = c.diagnosticExcerpts[0] ?? c.header ?? undefined;
			const needed = sharedTokenHits >= 2 || futureRefsFile || futureMessages.length === 0;
			return {
				candidate: c,
				action: needed ? "keep" : "fold",
				reasonTag: "task_constraint",
				priority: needed ? 95 : 80,
				...(excerpt ? { signalExcerpt: excerpt } : {}),
			};
		}

		// 3. Active buried diagnostics -> never drop! Keep if future references the warning/file, else fold with excerpt.
		if (c.hasDiagnosticSignal) {
			const excerpt = c.diagnosticExcerpts[0];
			const diagTokens = extractSearchTokens(c.diagnosticExcerpts.join(" "));
			let diagFutureHit = false;
			for (const dt of diagTokens) {
				if (future.tokens.has(dt)) {
					diagFutureHit = true;
					break;
				}
			}
			const keepDiag = diagFutureHit || futureEditsFile;
			return {
				candidate: c,
				action: keepDiag ? "keep" : "fold",
				reasonTag: "active_diagnostic",
				priority: keepDiag ? 90 : 75,
				...(excerpt ? { signalExcerpt: excerpt } : {}),
			};
		}

		// 4. Clean code read directly edited or cited in a future assistant answer -> keep!
		if ((futureEditsFile && c.toolName === "read_file") || (futureAssistantRefsFile && sharedAssistantHits >= 3)) {
			return {
				candidate: c,
				action: "keep",
				reasonTag: "needed_for_edit",
				priority: futureEditsFile ? 85 : 65,
			};
		}

		// 5. Broad unreferenced grep dump -> drop.
		if (c.toolName === "grep_search" && sharedTokenHits < 2 && !futureEditsFile) {
			return {
				candidate: c,
				action: "drop",
				reasonTag: "broad_dump",
				priority: 5,
			};
		}

		// 6. Routine clean read not needed in future turns -> fold (recoverable if needed later).
		return {
			candidate: c,
			action: "fold",
			reasonTag: c.filePath && !futureRefsFile ? "stale_read" : "routine_read",
			priority: 20,
		};
	});

	// Enforce budget feasibility: if total savings from non-keep actions < charsToReclaim,
	// demote lowest-priority "keep" items to "fold" (NEVER to "drop"!).
	const estimateSavings = (item: ScoredCandidate): number => {
		if (item.action === "keep") return 0;
		const stubLen = item.action === "drop" ? 115 : item.candidate.hasDiagnosticSignal ? 260 : 145;
		return Math.max(0, item.candidate.chars - stubLen);
	};

	let projectedSavings = scored.reduce((sum, item) => sum + estimateSavings(item), 0);
	if (view.charsToReclaim > 0 && projectedSavings < view.charsToReclaim) {
		const demotable = scored
			.filter((item) => item.action === "keep")
			.sort((a, b) => a.priority - b.priority || a.candidate.index - b.candidate.index);
		for (const item of demotable) {
			if (projectedSavings >= view.charsToReclaim) break;
			item.action = "fold";
			projectedSavings += estimateSavings(item);
		}
	}

	return {
		decisions: scored.map((item) => ({
			handle: item.candidate.handle,
			action: item.action,
			reasonTag: item.reasonTag,
			...(item.signalExcerpt ? { signalExcerpt: item.signalExcerpt } : {}),
		})),
	};
}

export const SELECTOR_SYSTEM_PROMPT = [
	"You are Runtime #2, a compact context-hygiene selector for a local coding agent.",
	"For EVERY candidate handle in candidates[], choose exactly one action: \"keep\", \"fold\", or \"drop\".",
	"Rules:",
	"- \"keep\": retain verbatim (code actively needed for upcoming edits, unresolved task constraints, or high-priority diagnostics when budget allows).",
	"- \"fold\": replace with a recoverable handle stub preserving header and diagnostic excerpts (use for buried warnings/errors/retractions or routine completed reads).",
	"- \"drop\": replace with a minimal 1-line recoverable tombstone ONLY for clean duplicate reads, edit-superseded reads, or broad unreferenced dumps with hasDiagnosticSignal=false and hasRetractionOrDecision=false.",
	"- NEVER drop any handle where hasDiagnosticSignal=true, hasRetractionOrDecision=true, or toolName=\"search_history\".",
	"- Output ONLY valid JSON matching {\"decisions\":[{\"handle\":\"hK\",\"action\":\"keep|fold|drop\",\"reasonTag\":\"...\",\"signalExcerpt\":\"optional\"}]}. No prose, no markdown fences.",
].join("\n");

export function buildSelectorPromptMessages(view: SelectorInputView): ContextHistoryMessage[] {
	return [
		{ role: "system", content: SELECTOR_SYSTEM_PROMPT },
		{ role: "user", content: JSON.stringify(view) },
	];
}

function tryExtractJson(rawText: string): { parsed: unknown; strictJsonValid: boolean; parsedJsonValid: boolean } {
	const trimmed = rawText.trim();
	if (!trimmed) return { parsed: null, strictJsonValid: false, parsedJsonValid: false };
	try {
		return { parsed: JSON.parse(trimmed), strictJsonValid: true, parsedJsonValid: true };
	} catch {
		// Fall through to single fenced JSON block extraction.
	}
	const fenced = /^```(?:json)?\s*\n([\s\S]*?)\n```$/i.exec(trimmed);
	if (fenced) {
		try {
			return { parsed: JSON.parse(fenced[1]!.trim()), strictJsonValid: false, parsedJsonValid: true };
		} catch {
			return { parsed: null, strictJsonValid: false, parsedJsonValid: false };
		}
	}
	return { parsed: null, strictJsonValid: false, parsedJsonValid: false };
}

const VALID_ACTIONS = new Set<string>(SELECTOR_ACTIONS);
const VALID_REASON_TAGS = new Set<string>(SELECTOR_REASON_TAGS);

/**
 * Strictly validate a Runtime #2 JSON response against the candidate window and
 * deterministically enforce zero-omission safety invariants.
 */
export function validateSelectorResponse(
	rawText: string,
	view: SelectorInputView,
): SelectorValidationResult {
	const { parsed, strictJsonValid, parsedJsonValid } = tryExtractJson(rawText);
	const violations: string[] = [];
	const safetyOverrides: SelectorSafetyOverride[] = [];

	const candidateByHandle = new Map<string, SelectorSegmentView>();
	for (const c of view.candidates) candidateByHandle.set(c.handle, c);

	const fallbackDecision = (c: SelectorSegmentView): SelectorDecision => ({
		handle: c.handle,
		action: "fold",
		reasonTag: c.hasDiagnosticSignal
			? "active_diagnostic"
			: c.hasRetractionOrDecision
				? "task_constraint"
				: "routine_read",
		...(c.diagnosticExcerpts[0] ? { signalExcerpt: c.diagnosticExcerpts[0] } : {}),
	});

	if (!parsedJsonValid || typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
		violations.push("invalid_json_root");
		const fallback = heuristicBaselineSelector(view).decisions;
		return {
			strictJsonValid,
			parsedJsonValid,
			valid: false,
			violations,
			safetyOverrides,
			decisions: fallback,
			usedFallback: true,
		};
	}

	const root = parsed as Record<string, unknown>;
	if (!Array.isArray(root.decisions)) {
		violations.push("missing_decisions_array");
		const fallback = heuristicBaselineSelector(view).decisions;
		return {
			strictJsonValid,
			parsedJsonValid,
			valid: false,
			violations,
			safetyOverrides,
			decisions: fallback,
			usedFallback: true,
		};
	}

	const seen = new Set<string>();
	const accepted = new Map<string, SelectorDecision>();

	for (let i = 0; i < root.decisions.length; i++) {
		const item = root.decisions[i];
		if (typeof item !== "object" || item === null || Array.isArray(item)) {
			violations.push(`decision[${i}]_not_object`);
			continue;
		}
		const rec = item as Record<string, unknown>;
		const handle = typeof rec.handle === "string" ? rec.handle.trim() : "";
		if (!handle || !candidateByHandle.has(handle)) {
			violations.push(`unknown_handle:${handle || "<empty>"}`);
			continue;
		}
		if (seen.has(handle)) {
			violations.push(`duplicate_handle:${handle}`);
			continue;
		}
		seen.add(handle);

		const rawAction = typeof rec.action === "string" ? rec.action.trim() : "";
		if (!VALID_ACTIONS.has(rawAction)) {
			violations.push(`invalid_action:${handle}:${rawAction || "<empty>"}`);
			continue;
		}
		let action = rawAction as SelectorAction;

		const rawReason = typeof rec.reasonTag === "string" ? rec.reasonTag.trim() : "";
		const reasonTag: SelectorReasonTag = VALID_REASON_TAGS.has(rawReason)
			? (rawReason as SelectorReasonTag)
			: (violations.push(`invalid_reason_tag:${handle}:${rawReason || "<empty>"}`), "routine_read");

		const candidate = candidateByHandle.get(handle)!;

		// Hard zero-omission safety guardrails (enforced deterministically outside the small model).
		if (action === "drop" && candidate.hasDiagnosticSignal) {
			safetyOverrides.push({
				handle,
				from: "drop",
				to: "fold",
				reason: "protected_diagnostic_signal",
			});
			action = "fold";
		} else if (action === "drop" && candidate.hasRetractionOrDecision) {
			safetyOverrides.push({
				handle,
				from: "drop",
				to: "fold",
				reason: "protected_retraction_or_constraint",
			});
			action = "fold";
		} else if (action === "drop" && candidate.toolName === "search_history") {
			safetyOverrides.push({
				handle,
				from: "drop",
				to: "fold",
				reason: "protected_search_history_recovery",
			});
			action = "fold";
		}

		const signalExcerpt =
			typeof rec.signalExcerpt === "string" && rec.signalExcerpt.trim()
				? COMPACT_SPACES(rec.signalExcerpt, 160)
				: candidate.diagnosticExcerpts[0];

		accepted.set(handle, {
			handle,
			action,
			reasonTag,
			...(signalExcerpt ? { signalExcerpt } : {}),
		});
	}

	const finalDecisions: SelectorDecision[] = [];
	for (const c of view.candidates) {
		const dec = accepted.get(c.handle);
		if (!dec) {
			violations.push(`missing_handle:${c.handle}`);
			finalDecisions.push(fallbackDecision(c));
		} else {
			finalDecisions.push(dec);
		}
	}

	const valid = violations.length === 0 && safetyOverrides.length === 0;
	const usedFallback = violations.some((violation) => violation.startsWith("missing_handle:"));
	return {
		strictJsonValid,
		parsedJsonValid,
		valid,
		violations,
		safetyOverrides,
		decisions: usedFallback ? heuristicBaselineSelector(view).decisions : finalDecisions,
		usedFallback,
	};
}

/**
 * Execute a validated set of keep/fold/drop decisions against ContextHistory as one
 * atomic epoch, honoring CliffCompaction, zero-omission diagnostics, and strict
 * bounded visibleChars <= highWatermarkChars.
 */
export function applySelectorDecisions(
	history: ContextHistory,
	decisions: readonly SelectorDecision[],
	policy: CompactionPolicy = {},
): SelectorEpochApplication {
	const highWatermarkChars = policy.highWatermarkChars ?? 96_000;
	const lowWatermarkChars = policy.lowWatermarkChars ?? Math.floor(highWatermarkChars / 2);

	const visibleCharsBefore = history.visibleChars();
	if (visibleCharsBefore <= highWatermarkChars || decisions.length === 0) {
		return {
			compacted: false,
			keptHandles: [],
			foldedHandles: [],
			droppedHandles: [],
			emergencyDemotedHandles: [],
			charsSaved: 0,
			visibleCharsBefore,
			visibleCharsAfter: visibleCharsBefore,
			prefixInvalidatedAtIndex: null,
			preservedSignalsCount: 0,
		};
	}

	// Build candidate map from live ContextHistory state to guarantee safety even if called directly.
	const view = buildSelectorInputView(history, policy);
	const candidateMap = new Map(view.candidates.map((c) => [c.handle, c]));
	const decisionByHandle = new Map(decisions.map((d) => [d.handle, d]));

	const keepList: SelectorSegmentView[] = [];
	const foldList: SelectorSegmentView[] = [];
	const dropList: SelectorSegmentView[] = [];

	for (const c of view.candidates) {
		const dec = decisionByHandle.get(c.handle);
		let action: SelectorAction = dec?.action ?? "fold";
		if (action === "drop" && (c.hasDiagnosticSignal || c.hasRetractionOrDecision || c.toolName === "search_history")) {
			action = "fold";
		}
		if (action === "keep") keepList.push(c);
		else if (action === "drop") dropList.push(c);
		else foldList.push(c);
	}

	// Size each fold from the marker compactIfNeeded would write, including headers and diagnostic excerpts.
	const foldPolicy = { includeHeader: policy.includeHeader, minFoldableChars: policy.minFoldableChars };
	const estimateDropSavings = (c: SelectorSegmentView): number =>
		Math.max(0, c.chars - (`[Tool output folded. ${c.chars} characters preserved in raw history. Recover with search_history {"handle":"${c.handle}"}.]`.length));
	const estimateFoldSavings = (c: SelectorSegmentView): number => history.epochFoldSavings(c.handle, foldPolicy);

	const plannedSavings =
		dropList.reduce((s, c) => s + estimateDropSavings(c), 0) +
		foldList.reduce((s, c) => s + estimateFoldSavings(c), 0);

	const emergencyDemotedHandles: string[] = [];
	let effectiveKeep = [...keepList];
	let effectiveFold = [...foldList];

	// Emergency budget valve: demote kept handles oldest-first to "fold" (recoverable),
	// reclaiming to the normal low-water target in one batch instead of thrashing every turn.
	if (visibleCharsBefore - plannedSavings > highWatermarkChars && effectiveKeep.length > 0) {
		let runningSavings = plannedSavings;
		const orderedDemote = [...effectiveKeep].sort((a, b) => {
			const score = (x: SelectorSegmentView) => (x.hasDiagnosticSignal ? 2 : x.hasRetractionOrDecision ? 1 : 0);
			return score(a) - score(b) || a.index - b.index;
		});
		const demotedSet = new Set<string>();
		for (const c of orderedDemote) {
			if (visibleCharsBefore - runningSavings <= lowWatermarkChars) break;
			const save = estimateFoldSavings(c);
			if (save <= 0) continue;
			demotedSet.add(c.handle);
			emergencyDemotedHandles.push(c.handle);
			runningSavings += save;
		}
		if (demotedSet.size > 0) {
			effectiveKeep = effectiveKeep.filter((c) => !demotedSet.has(c.handle));
			effectiveFold = [...effectiveFold, ...orderedDemote.filter((c) => demotedSet.has(c.handle))];
		}
	}

	if (dropList.length === 0 && effectiveFold.length === 0) {
		return {
			compacted: false,
			keptHandles: effectiveKeep.map((c) => c.handle),
			foldedHandles: [],
			droppedHandles: [],
			emergencyDemotedHandles: [],
			charsSaved: 0,
			visibleCharsBefore,
			visibleCharsAfter: visibleCharsBefore,
			prefixInvalidatedAtIndex: null,
			preservedSignalsCount: 0,
		};
	}

	// Execute drops (minimal 1-line recoverable stubs) in ascending index order until lowWatermarkChars,
	// then run ContextHistory.compactIfNeeded() with kept handles temporarily pinned for all folds.
	const droppedHandles: string[] = [];
	let earliestInvalidatedIndex: number | null = null;
	for (const c of dropList) {
		if (history.visibleChars() <= lowWatermarkChars) break;
		if (!candidateMap.has(c.handle) || history.isFolded(c.handle) || history.isPinned(c.handle)) continue;
		history.fold(c.handle, c.handle);
		if (!history.isFolded(c.handle)) continue;
		droppedHandles.push(c.handle);
		if (earliestInvalidatedIndex === null || c.index < earliestInvalidatedIndex) {
			earliestInvalidatedIndex = c.index;
		}
	}

	const tempPinned: string[] = [];
	let foldedHandles: string[] = [];
	let preservedSignalsCount = 0;

	try {
		for (const c of effectiveKeep) {
			if (!history.isPinned(c.handle)) {
				history.pin(c.handle);
				tempPinned.push(c.handle);
			}
		}
		const visibleAfterDrops = history.visibleChars();
		if (effectiveFold.length > 0 && visibleAfterDrops > lowWatermarkChars) {
			// If drops already brought visibleChars <= highWatermarkChars but still > lowWatermarkChars,
			// finish the same epoch cleanly in one batch so we don't trigger a second invalidation later.
			const adjustedHigh =
				droppedHandles.length > 0
					? Math.min(highWatermarkChars, Math.max(lowWatermarkChars + 1, visibleAfterDrops - 1))
					: highWatermarkChars;
			// The selector runs only above the high watermark, so safety overrides batch amortization.
			const foldRes = history.compactIfNeeded({
				...policy,
				highWatermarkChars: adjustedHigh,
				lowWatermarkChars,
				minEpochCharsSaved: 1,
			});
			foldedHandles = foldRes.foldedHandles;
			preservedSignalsCount = foldRes.preservedSignalsCount;
			if (
				foldRes.prefixInvalidatedAtIndex !== null &&
				(earliestInvalidatedIndex === null || foldRes.prefixInvalidatedAtIndex < earliestInvalidatedIndex)
			) {
				earliestInvalidatedIndex = foldRes.prefixInvalidatedAtIndex;
			}
		}
	} finally {
		for (const h of tempPinned) {
			history.unpin(h);
		}
	}

	// If the planned batch still misses the cap, fold one more eligible keep at a time.
	const protectedKeeps = new Set(effectiveKeep.map((c) => c.handle));
	while (history.visibleChars() > highWatermarkChars) {
		const again = buildSelectorInputView(history, policy);
		const ordered = [...again.candidates].sort((a, b) => {
			const score = (x: SelectorSegmentView) => (x.hasDiagnosticSignal ? 2 : x.hasRetractionOrDecision ? 1 : 0);
			return score(a) - score(b) || a.index - b.index;
		});
		const next = ordered.find((c) => estimateFoldSavings(c) > 0);
		if (!next) break;
		const hold: string[] = [];
		for (const c of again.candidates) {
			if (c.handle !== next.handle && !history.isPinned(c.handle)) {
				history.pin(c.handle);
				hold.push(c.handle);
			}
		}
		let extra: ReturnType<ContextHistory["compactIfNeeded"]>;
		try {
			extra = history.compactIfNeeded({
				...policy,
				highWatermarkChars,
				lowWatermarkChars,
				minEpochCharsSaved: 1,
			});
		} finally {
			for (const h of hold) history.unpin(h);
		}
		if (!extra.foldedHandles.includes(next.handle)) break;
		if (!foldedHandles.includes(next.handle)) foldedHandles.push(next.handle);
		preservedSignalsCount += extra.preservedSignalsCount;
		if (
			extra.prefixInvalidatedAtIndex !== null &&
			(earliestInvalidatedIndex === null || extra.prefixInvalidatedAtIndex < earliestInvalidatedIndex)
		) {
			earliestInvalidatedIndex = extra.prefixInvalidatedAtIndex;
		}
		if (protectedKeeps.has(next.handle) && !emergencyDemotedHandles.includes(next.handle)) {
			emergencyDemotedHandles.push(next.handle);
			effectiveKeep = effectiveKeep.filter((c) => c.handle !== next.handle);
		}
	}

	const visibleCharsAfter = history.visibleChars();
	const charsSaved = Math.max(0, visibleCharsBefore - visibleCharsAfter);
	return {
		compacted: droppedHandles.length > 0 || foldedHandles.length > 0,
		keptHandles: effectiveKeep.map((c) => c.handle),
		foldedHandles,
		droppedHandles,
		emergencyDemotedHandles,
		charsSaved,
		visibleCharsBefore,
		visibleCharsAfter,
		prefixInvalidatedAtIndex: earliestInvalidatedIndex,
		preservedSignalsCount,
	};
}

/**
 * Call an OpenAI-compatible small model endpoint (Qwen3.5-2B, Qwen3.5-0.8B, Olmicro-810M,
 * Raon-1-nano, or local inkling.local) to produce Runtime #2 keep/fold/drop decisions.
 */
export async function runOpenAiSelector(
	view: SelectorInputView,
	opts: OpenAiSelectorOptions,
): Promise<OpenAiSelectorCallResult> {
	const t0 = performance.now();
	const url = `${opts.baseUrl.replace(/\/+$/, "")}/chat/completions`;
	const timeoutMs = opts.timeoutMs ?? 60_000;
	const headers: Record<string, string> = { "content-type": "application/json" };
	if (opts.apiKey) headers.authorization = `Bearer ${opts.apiKey}`;

	const body: Record<string, unknown> = {
		model: opts.model,
		temperature: 0,
		max_tokens: opts.maxTokens ?? 1024,
		messages: buildSelectorPromptMessages(view),
	};
	if (opts.responseFormatJson) {
		body.response_format = { type: "json_object" };
	}

	try {
		const res = await fetch(url, {
			method: "POST",
			headers,
			body: JSON.stringify(withLiveStream(body)),
			signal: AbortSignal.timeout(timeoutMs),
			redirect: opts.rejectRedirects ? "error" : "follow",
			// timeout:false disables Bun's idle timer. Streaming keeps a quiet guest
			// connection alive. A JSON body is still accepted.
			timeout: false,
		} as RequestInit & { timeout?: boolean });

		// Fetch can resolve at headers; measure only after the response body has been consumed.
		if (!res.ok) {
			const errText = await res.text().catch(() => "");
			const err = `HTTP ${res.status}: ${COMPACT_SPACES(errText, 160)}`;
			const fallback = heuristicBaselineSelector(view).decisions;
			return {
				rawText: "",
				validation: {
					strictJsonValid: false,
					parsedJsonValid: false,
					valid: false,
					violations: [`http_error:${res.status}`],
					safetyOverrides: [],
					decisions: fallback,
					usedFallback: true,
				},
				latencyMs: Number((performance.now() - t0).toFixed(2)),
				promptTokens: null,
				completionTokens: null,
				error: err,
			};
		}

		const data = await readChatCompletion(res) as {
			choices?: Array<{ message?: { content?: string | null }; finish_reason?: unknown }>;
			usage?: { prompt_tokens?: number; completion_tokens?: number };
		};
		const rawText = typeof data.choices?.[0]?.message?.content === "string" ? data.choices[0]!.message!.content! : "";
		const validation = validateSelectorResponse(rawText, view);
		const finishReason = data.choices?.[0]?.finish_reason;
		return {
			rawText,
			...(typeof finishReason === "string" ? { finishReason } : {}),
			...(finishReason === "length" ? { lengthFinish: true } : {}),
			validation,
			latencyMs: Number((performance.now() - t0).toFixed(2)),
			promptTokens: typeof data.usage?.prompt_tokens === "number" ? data.usage.prompt_tokens : null,
			completionTokens: typeof data.usage?.completion_tokens === "number" ? data.usage.completion_tokens : null,
			error: null,
		};
	} catch (error) {
		const latencyMs = Number((performance.now() - t0).toFixed(2));
		const msg = error instanceof Error ? error.message : String(error);
		const fallback = heuristicBaselineSelector(view).decisions;
		return {
			rawText: "",
			validation: {
				strictJsonValid: false,
				parsedJsonValid: false,
				valid: false,
				violations: [`network_error:${COMPACT_SPACES(msg, 80)}`],
				safetyOverrides: [],
				decisions: fallback,
				usedFallback: true,
			},
			latencyMs,
			promptTokens: null,
			completionTokens: null,
			error: msg,
		};
	}
}

export interface SelectorRunTelemetry {
	model: string;
	turnsOverHighWatermark: number;
	calls: number;
	epochsApplied: number;
	fallbackEpochsApplied: number;
	fallbacks: number;
	strictJsonCalls: number;
	/** Endpoint reported finish_reason="length", independent of JSON validity. */
	lengthFinishCalls: number;
	safetyOverrides: number;
	emergencyDemotions: number;
	keptCount: number;
	foldedCount: number;
	droppedCount: number;
	charsSaved: number;
	totalLatencyMs: number;
	errors: string[];
}

export function createSelectorTelemetry(model: string): SelectorRunTelemetry {
	return {
		model,
		turnsOverHighWatermark: 0,
		calls: 0,
		epochsApplied: 0,
		fallbackEpochsApplied: 0,
		fallbacks: 0,
		strictJsonCalls: 0,
		lengthFinishCalls: 0,
		safetyOverrides: 0,
		emergencyDemotions: 0,
		keptCount: 0,
		foldedCount: 0,
		droppedCount: 0,
		charsSaved: 0,
		totalLatencyMs: 0,
		errors: [],
	};
}

export function validateSelectorBaseUrl(baseUrl: string, flagName = "--selector-endpoint"): string {
	let parsed: URL;
	try {
		parsed = new URL(baseUrl);
	} catch {
		throw new Error(`Invalid ${flagName}: ${baseUrl}`);
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
		throw new Error(`${flagName} must use http:// or https:// (got ${parsed.protocol})`);
	}
	return baseUrl.replace(/\/+$/, "");
}

/**
 * Parse optional Runtime #2 selector CLI flags (`--selector-endpoint`, `--selector-model`,
 * `--selector-api-key`, `--selector-timeout-ms`, `--selector-max-tokens`, `--selector-json-mode`).
 * Validates every occurrence strictly before any `--trace-out` cleanup so invalid runs never
 * clobber prior traces and an earlier valid flag cannot mask a later error.
 */
export function parseSelectorFlags(
	args: readonly string[],
	contextHistoryEnabled: boolean,
): OpenAiSelectorOptions | undefined {
	const valueFlags = new Set([
		"--selector-endpoint",
		"--selector-model",
		"--selector-api-key",
		"--selector-timeout-ms",
		"--selector-max-tokens",
	]);
	const values = new Map<string, string>();
	let responseFormatJson = false;
	for (let i = 0; i < args.length; i++) {
		const flag = args[i]!;
		if (!flag.startsWith("--selector-")) continue;
		if (!contextHistoryEnabled) throw new RangeError("--selector-* flags require --context-history");
		if (flag === "--selector-json-mode") {
			if (args[i + 1] !== undefined && !args[i + 1]!.startsWith("--")) {
				throw new RangeError("--selector-json-mode does not take a value");
			}
			responseFormatJson = true;
			continue;
		}
		if (!valueFlags.has(flag)) throw new RangeError("Unknown --selector-* option. Supply flags and values separately.");
		const raw = args[++i]?.trim();
		if (!raw || raw.startsWith("--")) throw new RangeError(`${flag} requires a value`);
		if (values.has(flag) && values.get(flag) !== raw) throw new RangeError(`Conflicting values for ${flag}`);
		values.set(flag, raw);
	}
	if (!values.size && !responseFormatJson) return undefined;
	const readPosIntFlag = (flag: string): number | undefined => {
		const raw = values.get(flag);
		if (raw === undefined) return undefined;
		if (!/^\d+$/.test(raw)) {
			throw new RangeError(`${flag} must be a positive integer, got "${raw}"`);
		}
		const num = Number(raw);
		if (!Number.isSafeInteger(num) || num <= 0) {
			throw new RangeError(`${flag} must be a positive integer, got "${raw}"`);
		}
		return num;
	};

	const endpointRaw = values.get("--selector-endpoint");
	const model = values.get("--selector-model");
	if (!endpointRaw || !model) {
		throw new RangeError("--selector-endpoint and --selector-model must both be provided");
	}
	const baseUrl = validateSelectorBaseUrl(endpointRaw, "--selector-endpoint");
	const apiKey = values.get("--selector-api-key") ?? process.env.SELECTOR_API_KEY ?? undefined;
	const timeoutMs = readPosIntFlag("--selector-timeout-ms") ?? 30_000;
	const maxTokens = readPosIntFlag("--selector-max-tokens") ?? 512;

	return {
		baseUrl,
		model,
		...(apiKey ? { apiKey } : {}),
		timeoutMs,
		maxTokens,
		...(responseFormatJson ? { responseFormatJson: true } : {}),
	};
}

/**
 * When `history.visibleChars()` exceeds `policy.highWatermarkChars` (default 96,000),
 * invoke Runtime #2 on the compactable candidate window, enforce fail-closed validation
 * and zero-omission safety overrides, apply one atomic epoch, and record telemetry.
 */
export async function maybeRunSelectorEpoch(
	history: ContextHistory,
	selectorOpts: OpenAiSelectorOptions,
	telemetry: SelectorRunTelemetry,
	policy?: CompactionPolicy,
): Promise<void> {
	const effectiveHigh = policy?.highWatermarkChars ?? 96_000;
	if (history.visibleChars() <= effectiveHigh) {
		history.commitSentPrefix();
		return;
	}
	const view = buildSelectorInputView(history, policy);
	if (view.candidates.length === 0) {
		telemetry.turnsOverHighWatermark += 1;
		history.commitSentPrefix();
		return;
	}
	const callRes = await runOpenAiSelector(view, selectorOpts);
	const applied = applySelectorDecisions(history, callRes.validation.decisions, policy);
	if (history.visibleChars() > effectiveHigh) telemetry.turnsOverHighWatermark += 1;
	telemetry.calls += 1;
	telemetry.totalLatencyMs = Number((telemetry.totalLatencyMs + callRes.latencyMs).toFixed(2));
	if (callRes.validation.strictJsonValid) telemetry.strictJsonCalls += 1;
	if (callRes.lengthFinish) telemetry.lengthFinishCalls += 1;
	if (callRes.validation.usedFallback) telemetry.fallbacks += 1;
	telemetry.safetyOverrides += callRes.validation.safetyOverrides.length;
	telemetry.emergencyDemotions += applied.emergencyDemotedHandles.length;
	if (callRes.error && telemetry.errors.length < 16) telemetry.errors.push(callRes.error);
	if (applied.compacted) {
		telemetry.epochsApplied += 1;
		if (callRes.validation.usedFallback) telemetry.fallbackEpochsApplied += 1;
		telemetry.keptCount += applied.keptHandles.length;
		telemetry.foldedCount += applied.foldedHandles.length;
		telemetry.droppedCount += applied.droppedHandles.length;
		telemetry.charsSaved += applied.charsSaved;
	}
	history.commitSentPrefix();
}

export function formatSelectorTelemetryMarkdown(items: readonly SelectorRunTelemetry[]): string | null {
	if (items.length === 0) return null;
	const selModel = items[0]!.model;
	const calls = items.reduce((s, t) => s + t.calls, 0);
	const epochs = items.reduce((s, t) => s + t.epochsApplied, 0);
	const strict = items.reduce((s, t) => s + t.strictJsonCalls, 0);
	const fallbacks = items.reduce((s, t) => s + t.fallbacks, 0);
	const overrides = items.reduce((s, t) => s + t.safetyOverrides, 0);
	const kept = items.reduce((s, t) => s + t.keptCount, 0);
	const folded = items.reduce((s, t) => s + t.foldedCount, 0);
	const dropped = items.reduce((s, t) => s + t.droppedCount, 0);
	const saved = items.reduce((s, t) => s + t.charsSaved, 0);
	const latMs = Number(items.reduce((s, t) => s + t.totalLatencyMs, 0).toFixed(1));
	return `- **Runtime #2 Selector:** \`${selModel}\` · calls=${calls} (epochs=${epochs}, strictJson=${strict}/${calls}, fallbacks=${fallbacks}, safetyOverrides=${overrides}), keep/fold/drop=${kept}/${folded}/${dropped}, saved=${saved} chars, latency=${latMs}ms`;
}
