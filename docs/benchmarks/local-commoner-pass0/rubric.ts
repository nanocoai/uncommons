// SPDX-License-Identifier: MIT
// Pass 0 Local Commoner Diagnostic Suite: Failure-Anatomy Rubric, Review Grader,
// Browser Hardware Receipt Schema, and Summary Reporting.
import {
	formatSelectorTelemetryMarkdown,
	type SelectorRunTelemetry,
} from "../../../sagas/local-agent-stack/selector.ts";

export type Pass0TaskMode = "edit" | "review_triage";
export type Pass0Difficulty = "easy" | "medium" | "hard";

export type FailureAnatomyClass =
	| "pass"
	| "tool_call_schema_error"
	| "edit_or_syntax_malformed"
	| "wrong_file_or_hallucinated_api"
	| "context_truncation_or_loop"
	| "partial_fix_oracle_failed"
	| "empty_final_reply"
	| "endpoint_or_runtime_error";

export const FAILURE_ANATOMY_LABELS: Record<FailureAnatomyClass, string> = {
	pass: "Passed behavioral oracle / grounded review",
	tool_call_schema_error: "Tool-call JSON or schema error",
	edit_or_syntax_malformed: "Malformed patch or TypeScript syntax error",
	wrong_file_or_hallucinated_api: "Wrong file path or hallucinated symbol/API",
	context_truncation_or_loop: "Context budget exhausted or repeated tool loop",
	partial_fix_oracle_failed: "Compiled edit in target area, oracle failed",
	empty_final_reply: "Ended on an empty reply with no edit or review",
	endpoint_or_runtime_error: "Model endpoint timeout, HTTP error, or harness crash",
};

export interface ReviewExpectedSpec {
	/** Expected verdict value (e.g. "request_changes"). */
	verdict: "request_changes" | "approve";
	/** Primary OSS file containing the defect. */
	file: string;
	/** Acceptable symbol names (at least one must appear in `symbol` or `root_cause`). */
	expected_symbols: string[];
	/** Inclusive 1-based line window where the defect lives (tolerant bounds). */
	line_window: [number, number];
	/** Concept groups: at least one keyword from each group must appear in root_cause + concrete_scenario + proposed_fix. */
	required_concept_groups: string[][];
}

export interface Pass0TaskSpec {
	id: string;
	title: string;
	domain:
		| "inference-serve"
		| "inference-runtime"
		| "inference-loader"
		| "live-voice-dsp"
		| "live-voice-parser"
		| "live-voice-runtime"
		| "live-voice-state"
		| "live-voice-cli"
		| "commons-review";
	mode: Pass0TaskMode;
	difficulty: Pass0Difficulty;
	base_sha: string;
	reference_sha: string;
	node_id: string;
	artifact_id: string;
	saga_hint: string;
	target_files: string[];
	oracle_id?: string;
	review_expected?: ReviewExpectedSpec;
	recommended_max_rounds: number;
	recommended_max_tokens: number;
	prompt: string;
}

export interface ReviewTriageVerdict {
	verdict: "request_changes" | "approve";
	file: string;
	symbol: string;
	line_start?: number;
	line_end?: number;
	root_cause: string;
	concrete_scenario: string;
	proposed_fix: string;
	referenced_files?: string[];
}

export interface Pass0TaskExecutionTrace {
	rounds: number;
	maxRounds: number;
	hitRoundLimit: boolean;
	toolCallsTotal: number;
	toolSchemaErrors: number;
	/** Raw edit calls and invalid fields, counted before trace argument clipping. */
	editArgs?: { calls: number; invalidJson: number; invalidPath: number; invalidOldString: number; invalidNewString: number };
	unparsedToolCallRounds?: number;
	/** Rounds whose reply ended with finish_reason=length (output token budget spent). */
	truncatedRounds?: number;
	/** Rounds the server's repetition-loop detector cut short (`usage.loop_break`). */
	loopBreakRounds?: number;
	repeatedToolCalls: number;
	hallucinatedPaths: string[];
	editedFiles: string[];
	syntaxErrors: string[];
	endpointError: string | null;
	/** Endpoint's 400 context-length message when the prompt outgrew the window. A model miss, not a transport fault. */
	contextOverflow?: string;
	/** Rounds whose reply had no tool call and no visible text. */
	emptyReplyRounds?: number;
	/** The run stopped on such an empty reply. */
	endedOnEmptyReply?: boolean;
	promptTokens: number;
	cachedPromptTokens: number;
	completionTokens: number;
	wallMs: number;
	/** Optional Runtime #2 keep/fold/drop selector telemetry (present when --selector-endpoint is set). */
	selector?: SelectorRunTelemetry;
}

export interface Pass0TaskResult {
	/** Sum and coverage for rounds reporting thinking tokens. Missing is not zero. */
	reasoningUsage?: { tokens: number; rounds: number };
	taskId: string;
	title: string;
	domain: Pass0TaskSpec["domain"];
	mode: Pass0TaskMode;
	difficulty: Pass0Difficulty;
	passed: boolean;
	failureClass: FailureAnatomyClass;
	oracleExitCode: number | null;
	oracleMessage: string;
	trace: Pass0TaskExecutionTrace;
}

/**
 * Zero-download browser hardware receipt schema.
 * Emitted by browser WebGPU runners or host probes so accuracy results can be interpreted
 * alongside exact device memory, adapter, throughput, KV prefix reuse, and power state.
 */
export interface BrowserHardwareReceipt {
	schema_version: "pass0-hw-receipt-v1";
	recorded_at: string;
	model_id: string;
	profile_id: string;
	browser_user_agent: string;
	webgpu_adapter: string;
	webgpu_architecture?: string;
	webgpu_subgroups: boolean;
	device_memory_gb: number | null;
	opfs_quota_mb: number | null;
	zero_download_cache_hit: boolean;
	ttft_cold_ms: number | null;
	ttft_warm_ms: number | null;
	prefill_tok_per_sec: number | null;
	decode_tok_per_sec: number | null;
	peak_vram_mib: number | null;
	kv_prefix_reuse_ratio: number | null;
	power_source: "ac" | "battery" | "unknown";
	battery_level_pct: number | null;
	notes?: string;
}

export interface Pass0RunSummary {
	suite: "local-commoner-pass0";
	version: "1.0.0";
	recorded_at: string;
	model: string;
	base_url: string;
	/** Optional for older reports; a null seed means --seed was not supplied. */
	sampling?: { temperature: number; seed: number | null };
	hardware_receipt: BrowserHardwareReceipt | null;
	totals: {
		tasks: number;
		passed: number;
		pass_rate: number;
		edit_tasks: number;
		edit_passed: number;
		review_tasks: number;
		review_passed: number;
		total_prompt_tokens: number;
		total_cached_prompt_tokens: number;
		cache_hit_ratio: number;
		total_completion_tokens: number;
		total_unparsed_tool_call_rounds: number;
		total_truncated_rounds: number;
		truncated_tasks: number;
		/** Absent in reports written before the server reported `usage.loop_break`. */
		total_loop_break_rounds?: number;
		loop_break_tasks?: number;
		median_rounds: number;
		median_wall_ms: number;
	};
	by_difficulty: Record<Pass0Difficulty, { tasks: number; passed: number; pass_rate: number }>;
	by_domain: Record<string, { tasks: number; passed: number; pass_rate: number }>;
	failure_anatomy: Record<FailureAnatomyClass, number>;
	results: Pass0TaskResult[];
}

export function classifyFailureAnatomy(input: {
	mode: Pass0TaskMode;
	passed: boolean;
	targetFiles: readonly string[];
	trace: Pass0TaskExecutionTrace;
	reviewFailureHint?: FailureAnatomyClass;
}): FailureAnatomyClass {
	if (input.passed) return "pass";
	const { trace } = input;

	if (trace.endpointError) return "endpoint_or_runtime_error";
	if (trace.contextOverflow) return "context_truncation_or_loop";

	if (input.mode === "review_triage" && input.reviewFailureHint) {
		if (
			input.reviewFailureHint === "tool_call_schema_error" &&
			trace.endedOnEmptyReply &&
			trace.toolSchemaErrors === 0
		) {
			return "empty_final_reply";
		}
		if (
			input.reviewFailureHint === "tool_call_schema_error" &&
			trace.hitRoundLimit &&
			trace.toolSchemaErrors === 0
		) {
			return "context_truncation_or_loop";
		}
		return input.reviewFailureHint;
	}

	if (trace.syntaxErrors.length > 0) return "edit_or_syntax_malformed";

	if (trace.toolSchemaErrors > 0 && trace.editedFiles.length === 0) {
		return "tool_call_schema_error";
	}

	if (trace.hallucinatedPaths.length > 0 && trace.editedFiles.length === 0) {
		return "wrong_file_or_hallucinated_api";
	}

	if (trace.editedFiles.length > 0) {
		const targetSet = new Set(input.targetFiles);
		const touchedTarget = trace.editedFiles.some((f) => targetSet.has(f));
		if (!touchedTarget) return "wrong_file_or_hallucinated_api";
		if (trace.hitRoundLimit && trace.repeatedToolCalls >= 3) return "context_truncation_or_loop";
		return "partial_fix_oracle_failed";
	}

	if (trace.endedOnEmptyReply) return "empty_final_reply";

	if (trace.hitRoundLimit || trace.repeatedToolCalls >= 3) {
		return "context_truncation_or_loop";
	}

	if (trace.toolSchemaErrors > 0) return "tool_call_schema_error";
	if (trace.hallucinatedPaths.length > 0) return "wrong_file_or_hallucinated_api";
	return "partial_fix_oracle_failed";
}

function extractFirstJsonObject(raw: string): Record<string, unknown> | null {
	const trimmed = raw.trim();
	const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(trimmed);
	const candidate = fenced ? fenced[1]!.trim() : trimmed;
	try {
		const parsed = JSON.parse(candidate);
		if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
			return parsed as Record<string, unknown>;
		}
	} catch {
		// Fall through to balanced brace scan
	}
	const start = candidate.indexOf("{");
	const end = candidate.lastIndexOf("}");
	if (start >= 0 && end > start) {
		try {
			const parsed = JSON.parse(candidate.slice(start, end + 1));
			if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
				return parsed as Record<string, unknown>;
			}
		} catch {
			return null;
		}
	}
	return null;
}

export function gradeReviewTriage(
	rawOutput: string | ReviewTriageVerdict,
	expected: ReviewExpectedSpec,
	existingRepoFiles: ReadonlySet<string>,
): {
	passed: boolean;
	failureClass: FailureAnatomyClass;
	diagnostics: string;
} {
	const obj =
		typeof rawOutput === "string"
			? extractFirstJsonObject(rawOutput)
			: (rawOutput as unknown as Record<string, unknown>);
	if (!obj) {
		return {
			passed: false,
			failureClass: "tool_call_schema_error",
			diagnostics: "Review response did not contain a valid JSON object.",
		};
	}

	const verdict = typeof obj.verdict === "string" ? obj.verdict.trim() : "";
	const file = typeof obj.file === "string" ? obj.file.trim().replace(/^\.\//, "") : "";
	const symbol = typeof obj.symbol === "string" ? obj.symbol.trim() : "";
	const rootCause = typeof obj.root_cause === "string" ? obj.root_cause.trim() : "";
	const concreteScenario = typeof obj.concrete_scenario === "string" ? obj.concrete_scenario.trim() : "";
	const proposedFix = typeof obj.proposed_fix === "string" ? obj.proposed_fix.trim() : "";
	const referencedFiles = Array.isArray(obj.referenced_files)
		? obj.referenced_files.filter((x): x is string => typeof x === "string").map((x) => x.trim().replace(/^\.\//, ""))
		: [];

	if (!verdict || !file || !symbol || !rootCause || !concreteScenario || !proposedFix) {
		return {
			passed: false,
			failureClass: "tool_call_schema_error",
			diagnostics: "Missing required review fields (verdict, file, symbol, root_cause, concrete_scenario, proposed_fix).",
		};
	}

	if (existingRepoFiles.size > 0) {
		if (!existingRepoFiles.has(file)) {
			return {
				passed: false,
				failureClass: "wrong_file_or_hallucinated_api",
				diagnostics: `Reported file "${file}" does not exist in the repository.`,
			};
		}
		for (const rf of referencedFiles) {
			if (rf && !existingRepoFiles.has(rf)) {
				return {
					passed: false,
					failureClass: "wrong_file_or_hallucinated_api",
					diagnostics: `Referenced non-existent file "${rf}" in referenced_files.`,
				};
			}
		}
	}

	if (file !== expected.file) {
		return {
			passed: false,
			failureClass: "wrong_file_or_hallucinated_api",
			diagnostics: `Localized wrong file "${file}" (expected "${expected.file}").`,
		};
	}

	if (verdict !== expected.verdict) {
		return {
			passed: false,
			failureClass: "partial_fix_oracle_failed",
			diagnostics: `Wrong verdict "${verdict}" (expected "${expected.verdict}").`,
		};
	}

	const symbolHaystack = `${symbol} ${rootCause}`.toLowerCase();
	const matchedSymbol = expected.expected_symbols.some((sym) => symbolHaystack.includes(sym.toLowerCase()));
	if (!matchedSymbol) {
		return {
			passed: false,
			failureClass: "wrong_file_or_hallucinated_api",
			diagnostics: `Symbol "${symbol}" did not match expected symbols [${expected.expected_symbols.join(", ")}].`,
		};
	}

	if (typeof obj.line_start === "number" && Number.isFinite(obj.line_start)) {
		const [lo, hi] = expected.line_window;
		const lineEnd = typeof obj.line_end === "number" && Number.isFinite(obj.line_end) ? obj.line_end : obj.line_start;
		if (lineEnd < lo || obj.line_start > hi) {
			return {
				passed: false,
				failureClass: "partial_fix_oracle_failed",
				diagnostics: `Reported line range [${obj.line_start}, ${lineEnd}] outside expected defect window [${lo}, ${hi}].`,
			};
		}
	}

	const combined = `${symbol} ${rootCause} ${concreteScenario} ${proposedFix}`.toLowerCase();
	for (const group of expected.required_concept_groups) {
		const hit = group.some((kw) => combined.includes(kw.toLowerCase()));
		if (!hit) {
			return {
				passed: false,
				failureClass: "partial_fix_oracle_failed",
				diagnostics: `Explanation missed required technical concept (expected one of: ${group.join(" | ")}).`,
			};
		}
	}

	return {
		passed: true,
		failureClass: "pass",
		diagnostics: "Grounded review verdict, file, symbol, and root cause verified.",
	};
}

export function validateHardwareReceipt(raw: unknown): BrowserHardwareReceipt {
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
		throw new Error("Hardware receipt must be a JSON object");
	}
	const r = raw as Record<string, unknown>;
	if (r.schema_version !== "pass0-hw-receipt-v1") {
		throw new Error(`Unsupported hardware receipt schema_version: ${String(r.schema_version)}`);
	}
	for (const key of ["recorded_at", "model_id", "profile_id", "browser_user_agent", "webgpu_adapter"] as const) {
		if (typeof r[key] !== "string" || !r[key].trim()) {
			throw new Error(`Hardware receipt missing non-empty string field "${key}"`);
		}
	}
	if (typeof r.webgpu_subgroups !== "boolean") {
		throw new Error("Hardware receipt requires boolean webgpu_subgroups");
	}
	if (typeof r.zero_download_cache_hit !== "boolean") {
		throw new Error("Hardware receipt requires boolean zero_download_cache_hit");
	}
	const power = r.power_source;
	if (power !== "ac" && power !== "battery" && power !== "unknown") {
		throw new Error(`Invalid hardware receipt power_source: ${String(power)}`);
	}
	return raw as BrowserHardwareReceipt;
}

function median(values: readonly number[]): number {
	if (values.length === 0) return 0;
	const sorted = [...values].sort((a, b) => a - b);
	const mid = sorted.length >> 1;
	return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

export function summarizePass0Run(
	results: readonly Pass0TaskResult[],
	meta: {
		model: string;
		baseUrl: string;
		hardwareReceipt?: BrowserHardwareReceipt | null;
		sampling?: Pass0RunSummary["sampling"];
	},
): Pass0RunSummary {
	const failureAnatomy: Record<FailureAnatomyClass, number> = {
		pass: 0,
		tool_call_schema_error: 0,
		edit_or_syntax_malformed: 0,
		wrong_file_or_hallucinated_api: 0,
		context_truncation_or_loop: 0,
		partial_fix_oracle_failed: 0,
		empty_final_reply: 0,
		endpoint_or_runtime_error: 0,
	};
	const byDifficulty: Record<Pass0Difficulty, { tasks: number; passed: number; pass_rate: number }> = {
		easy: { tasks: 0, passed: 0, pass_rate: 0 },
		medium: { tasks: 0, passed: 0, pass_rate: 0 },
		hard: { tasks: 0, passed: 0, pass_rate: 0 },
	};
	const byDomain: Record<string, { tasks: number; passed: number; pass_rate: number }> = {};

	let passed = 0;
	let editTasks = 0;
	let editPassed = 0;
	let reviewTasks = 0;
	let reviewPassed = 0;
	let totalPromptTokens = 0;
	let totalCachedPromptTokens = 0;
	let totalCompletionTokens = 0;
	let totalUnparsedToolCallRounds = 0;
	let totalTruncatedRounds = 0;
	let truncatedTasks = 0;
	let totalLoopBreakRounds = 0;
	let loopBreakTasks = 0;

	for (const r of results) {
		failureAnatomy[r.failureClass] = (failureAnatomy[r.failureClass] ?? 0) + 1;
		if (r.passed) passed += 1;
		if (r.mode === "edit") {
			editTasks += 1;
			if (r.passed) editPassed += 1;
		} else {
			reviewTasks += 1;
			if (r.passed) reviewPassed += 1;
		}
		byDifficulty[r.difficulty].tasks += 1;
		if (r.passed) byDifficulty[r.difficulty].passed += 1;

		const dom = (byDomain[r.domain] ??= { tasks: 0, passed: 0, pass_rate: 0 });
		dom.tasks += 1;
		if (r.passed) dom.passed += 1;

		totalPromptTokens += r.trace.promptTokens;
		totalCachedPromptTokens += r.trace.cachedPromptTokens;
		totalCompletionTokens += r.trace.completionTokens;
		totalUnparsedToolCallRounds += r.trace.unparsedToolCallRounds ?? 0;
		totalTruncatedRounds += r.trace.truncatedRounds ?? 0;
		if ((r.trace.truncatedRounds ?? 0) > 0) truncatedTasks += 1;
		totalLoopBreakRounds += r.trace.loopBreakRounds ?? 0;
		if ((r.trace.loopBreakRounds ?? 0) > 0) loopBreakTasks += 1;
	}

	for (const d of Object.values(byDifficulty)) {
		d.pass_rate = d.tasks > 0 ? Number((d.passed / d.tasks).toFixed(4)) : 0;
	}
	for (const d of Object.values(byDomain)) {
		d.pass_rate = d.tasks > 0 ? Number((d.passed / d.tasks).toFixed(4)) : 0;
	}

	const tasks = results.length;
	return {
		suite: "local-commoner-pass0",
		version: "1.0.0",
		recorded_at: new Date().toISOString(),
		model: meta.model,
		base_url: meta.baseUrl,
		...(meta.sampling ? { sampling: meta.sampling } : {}),
		hardware_receipt: meta.hardwareReceipt ?? null,
		totals: {
			tasks,
			passed,
			pass_rate: tasks > 0 ? Number((passed / tasks).toFixed(4)) : 0,
			edit_tasks: editTasks,
			edit_passed: editPassed,
			review_tasks: reviewTasks,
			review_passed: reviewPassed,
			total_prompt_tokens: totalPromptTokens,
			total_cached_prompt_tokens: totalCachedPromptTokens,
			cache_hit_ratio: totalPromptTokens > 0 ? Number((totalCachedPromptTokens / totalPromptTokens).toFixed(4)) : 0,
			total_completion_tokens: totalCompletionTokens,
			total_unparsed_tool_call_rounds: totalUnparsedToolCallRounds,
			total_truncated_rounds: totalTruncatedRounds,
			truncated_tasks: truncatedTasks,
			total_loop_break_rounds: totalLoopBreakRounds,
			loop_break_tasks: loopBreakTasks,
			median_rounds: median(results.map((r) => r.trace.rounds)),
			median_wall_ms: Math.round(median(results.map((r) => r.trace.wallMs))),
		},
		by_difficulty: byDifficulty,
		by_domain: byDomain,
		failure_anatomy: failureAnatomy,
		results: [...results],
	};
}

export function formatPass0MarkdownReport(summary: Pass0RunSummary): string {
	const lines: string[] = [];
	const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
	lines.push(`# Local Commoner Pass 0 Diagnostic Report`);
	lines.push("");
	if (summary.totals.total_unparsed_tool_call_rounds > 0) {
		lines.push(
			`> **WARNING (UNPARSED TOOL CALLS):** ${summary.totals.total_unparsed_tool_call_rounds} round(s) leaked unparsed tool-call markup into plain content with empty tool_calls; fix server tool-call parser config before scoring this arm.`,
		);
		lines.push("");
	}
	lines.push(`- **Model:** \`${summary.model}\``);
	lines.push(`- **Endpoint:** \`${summary.base_url}\``);
	if (summary.sampling) lines.push(`- **Sampling:** temperature ${summary.sampling.temperature}, seed ${summary.sampling.seed}`);
	lines.push(`- **Recorded at:** ${summary.recorded_at}`);
	lines.push(
		`- **Overall Pass Rate:** **${summary.totals.passed}/${summary.totals.tasks} (${pct(summary.totals.pass_rate)})** (edit: ${summary.totals.edit_passed}/${summary.totals.edit_tasks}, review/triage: ${summary.totals.review_passed}/${summary.totals.review_tasks})`,
	);
	lines.push(
		`- **Efficiency:** median ${summary.totals.median_rounds} rounds, median ${(summary.totals.median_wall_ms / 1000).toFixed(1)} s/task, KV prompt cache hit ratio ${pct(summary.totals.cache_hit_ratio)} (${summary.totals.total_cached_prompt_tokens}/${summary.totals.total_prompt_tokens} prompt tokens), unparsed_tool_call_rounds=${summary.totals.total_unparsed_tool_call_rounds}, token-limit cutoffs: ${summary.totals.truncated_tasks ?? 0} task(s) / ${summary.totals.total_truncated_rounds ?? 0} round(s), loop-detector cutoffs: ${summary.totals.loop_break_tasks ?? 0} task(s) / ${summary.totals.total_loop_break_rounds ?? 0} round(s)`,
	);
	if (summary.hardware_receipt) {
		const hw = summary.hardware_receipt;
		lines.push(
			`- **Hardware Receipt:** \`${hw.webgpu_adapter}\`, RAM ${hw.device_memory_gb ?? "unknown"} GB, decode ${hw.decode_tok_per_sec ?? "n/a"} tok/s, warm TTFT ${hw.ttft_warm_ms ?? "n/a"} ms, power \`${hw.power_source}\``,
		);
	}
	const selectorLine = formatSelectorTelemetryMarkdown(
		summary.results
			.map((r) => r.trace.selector)
			.filter((s): s is SelectorRunTelemetry => Boolean(s)),
	);
	if (selectorLine) {
		lines.push(selectorLine);
	}
	lines.push("");
	lines.push("## Failure Anatomy");
	lines.push("");
	lines.push("| Failure Class | Count | Meaning |");
	lines.push("|---|---:|---|");
	for (const [cls, count] of Object.entries(summary.failure_anatomy) as [FailureAnatomyClass, number][]) {
		lines.push(`| \`${cls}\` | ${count} | ${FAILURE_ANATOMY_LABELS[cls]} |`);
	}
	lines.push("");
	lines.push("## By Difficulty");
	lines.push("");
	lines.push("| Difficulty | Passed | Total | Pass Rate |");
	lines.push("|---|---:|---:|---:|");
	for (const diff of ["easy", "medium", "hard"] as const) {
		const row = summary.by_difficulty[diff];
		lines.push(`| ${diff} | ${row.passed} | ${row.tasks} | ${pct(row.pass_rate)} |`);
	}
	lines.push("");
	lines.push("## Per-Task Breakdown");
	lines.push("");
	lines.push("| Task | Domain | Mode | Diff | Status | Failure Class | Rounds | Wall (s) |");
	lines.push("|---|---|---|---|---|---|---:|---:|");
	for (const r of summary.results) {
		lines.push(
			`| \`${r.taskId}\` | ${r.domain} | ${r.mode} | ${r.difficulty} | ${r.passed ? "PASS" : "FAIL"} | \`${r.failureClass}\` | ${r.trace.rounds} | ${(r.trace.wallMs / 1000).toFixed(1)} |`,
		);
	}
	lines.push("");
	return lines.join("\n");
}
