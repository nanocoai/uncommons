// SPDX-License-Identifier: MIT
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { isLiveJudgeFamily, OUTCOMES } from "./schema.ts";
import type { PanelResult, PanelRow } from "./judge-runner.ts";

interface ContextHistoryMetrics {
	enabled?: boolean;
	folds?: number;
	exactFolds?: number;
	epochFolds?: number;
	compactionEvents?: number;
	compactionCharsSaved?: number;
	preservedSignals?: number;
	searchHistoryCalls?: number;
	rawToolChars?: number;
	visibleToolChars?: number;
}

interface ContextHistorySummary {
	enabled: boolean;
	folds: number;
	exactFolds: number | null;
	epochFolds: number | null;
	compactionEvents: number | null;
	compactionCharsSaved: number | null;
	preservedSignals: number | null;
	searchHistoryCalls: number | null;
	rawToolChars: number;
	visibleToolChars: number;
}

interface Metrics {
	taskId?: string;
	rounds: number;
	maxRounds: number;
	hitRoundLimit: boolean;
	editedFiles: string[];
	promptTokens: number;
	cachedPromptTokens: number;
	wallMs: number;
	endpointError?: string | null;
	contextOverflow?: string | null;
	syntaxErrors?: string[];
	repeatedToolCalls?: number;
	totalRepeatedCalls?: number;
	unparsedToolCallRounds?: number;
	truncatedRounds?: number;
	loopBreakRounds?: number;
	answerVisibleCurrentTree?: boolean;
	contextHistory?: ContextHistoryMetrics;
}

interface Trace {
	taskId: string;
	trace?: Metrics;
	metrics?: Metrics;
	contextHistory?: ContextHistoryMetrics;
	passed?: boolean;
	failureClass?: string;
	messages?: { tool_calls?: { name: string }[] }[];
}

function normalizeContextHistory(raw?: ContextHistoryMetrics | null): ContextHistorySummary | null {
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
	const optNum = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);
	return {
		enabled: Boolean(raw.enabled),
		folds: optNum(raw.folds) ?? 0,
		exactFolds: optNum(raw.exactFolds),
		epochFolds: optNum(raw.epochFolds),
		compactionEvents: optNum(raw.compactionEvents),
		compactionCharsSaved: optNum(raw.compactionCharsSaved),
		preservedSignals: optNum(raw.preservedSignals),
		searchHistoryCalls: optNum(raw.searchHistoryCalls),
		rawToolChars: optNum(raw.rawToolChars) ?? 0,
		visibleToolChars: optNum(raw.visibleToolChars) ?? 0,
	};
}

function readJson(file: string): unknown {
	return JSON.parse(readFileSync(file, "utf8"));
}

function isPanelResult(value: unknown): value is PanelResult {
	if (!value || typeof value !== "object" || Array.isArray(value)) return false;
	const rec = value as Record<string, unknown>;
	if (!Array.isArray(rec.rows) || !Array.isArray(rec.audit_queue)) return false;
	return rec.rows.every((row) =>
		hasPanelVotes(row) && row.complete === (row.families.length >= 2)
		&& row.agree === (row.complete && row.outcomes.length === 1))
		&& rec.audit_queue.every((item) =>
			hasPanelVotes(item) && (item.reason === "disagreement" || item.reason === "benchmark_defect"));
}

// reconcile() records each voting family and each distinct outcome once.
function hasPanelVotes(value: unknown): value is Record<string, unknown> & Pick<PanelRow, "task_id" | "families" | "outcomes"> {
	if (!value || typeof value !== "object" || Array.isArray(value)) return false;
	const entry = value as Record<string, unknown>;
	return typeof entry.task_id === "string" && entry.task_id.trim().length > 0
		&& Array.isArray(entry.families) && entry.families.every(isLiveJudgeFamily)
		&& new Set(entry.families).size === entry.families.length
		&& Array.isArray(entry.outcomes) && entry.outcomes.every((outcome) => OUTCOMES.includes(outcome))
		&& new Set(entry.outcomes).size === entry.outcomes.length
		&& entry.outcomes.length <= entry.families.length
		&& (entry.families.length === 0) === (entry.outcomes.length === 0);
}

function parsePanel(raw: unknown, label: string): PanelResult {
	const panel = isPanelResult(raw)
		? raw
		: raw && typeof raw === "object" && !Array.isArray(raw) && isPanelResult((raw as Record<string, unknown>).panel)
			? (raw as { panel: PanelResult }).panel
			: null;
	if (!panel) {
		throw new Error(`${label}: expected PanelResult ({ rows, audit_queue }) or scoreboard ({ panel: { rows, audit_queue } })`);
	}
	const seen = new Set<string>();
	for (const row of panel.rows) {
		if (!row.task_id || seen.has(row.task_id)) {
			throw new Error(`${label}: missing or duplicate task_id "${row.task_id}" in verdict panel`);
		}
		seen.add(row.task_id);
	}
	return panel;
}

function loadRun(traceFile?: string | URL, metricsFile?: string, verdictFile?: string) {
	const rows = new Map<string, Trace>();
	if (traceFile) {
		for (const [index, line] of readFileSync(traceFile, "utf8").split("\n").entries()) {
			if (!line.trim()) continue;
			const row = JSON.parse(line) as Trace;
			if (!row.taskId || (!row.trace && !row.metrics) || rows.has(row.taskId)) {
				throw new Error(`${traceFile}:${index + 1}: missing metrics or missing/duplicate task ID`);
			}
			rows.set(row.taskId, row);
		}
	}
	if (metricsFile) {
		const summary = readJson(metricsFile) as { tasks: (Metrics & Partial<Trace>)[] };
		const seen = new Set<string>();
		for (const task of summary.tasks) {
			const { taskId } = task;
			if (!taskId || seen.has(taskId)) throw new Error(`${metricsFile}: missing/duplicate task ID`);
			seen.add(taskId);
			// A trace carries the tool sequence and the measurements from the same run.
			const traced = rows.get(taskId);
			rows.set(taskId, {
				taskId,
				metrics: task.trace ?? task.metrics ?? task,
				passed: task.passed,
				failureClass: task.failureClass,
				...traced,
			});
		}
	}
	const panel = verdictFile ? parsePanel(readJson(verdictFile), verdictFile) : undefined;
	if (rows.size === 0) throw new Error("Provide a nonempty trace or metrics summary");
	const panelIds = panel ? [...panel.rows, ...panel.audit_queue] : [];
	if (panelIds.length && !panelIds.some((row) => rows.has(row.task_id))) {
		throw new Error(`${verdictFile}: no verdict task IDs match the supplied trace or metrics`);
	}
	const judgments = new Map(panel?.rows.map((row) => [row.task_id, row]));
	const defects = new Set(panel?.audit_queue.filter((item) => item.reason === "benchmark_defect").map((item) => item.task_id));
	return [...rows.keys()].sort().map((id) => {
		const row = rows.get(id)!;
		const m = row.trace ?? row.metrics!;
		const judge = judgments.get(id);
		const calls = row.messages?.flatMap((message) => message.tool_calls?.map((call) => call.name) ?? []);
		const judgedOutcome = judge?.agree ? judge.outcomes[0] : null;
		let outcome: "pass" | "fail" | "ungraded" | "audit" = "ungraded";
		let failureClass: string | null = null;
		if (m.answerVisibleCurrentTree || defects.has(id) || judgedOutcome === "benchmark_defect" || (judge?.complete && !judge.agree)) {
			outcome = "audit";
			failureClass = m.answerVisibleCurrentTree ? "answer_visible"
				: (defects.has(id) || judgedOutcome === "benchmark_defect") ? "benchmark_defect" : "judge_disagreement";
		} else if (row.passed === true || judgedOutcome === "pass") {
			outcome = "pass";
		} else if (row.passed === false || judgedOutcome) {
			outcome = "fail";
			failureClass = row.failureClass ?? judgedOutcome ?? "oracle_failure";
		}
		const truncatedRounds = typeof m.truncatedRounds === "number" && Number.isFinite(m.truncatedRounds) ? m.truncatedRounds : null;
		const loopBreakRounds = typeof m.loopBreakRounds === "number" && Number.isSafeInteger(m.loopBreakRounds) && m.loopBreakRounds >= 0
			? m.loopBreakRounds : null;
		const blocker = m.endpointError ? "endpoint_error"
			: m.contextOverflow ? "context_overflow"
			: m.unparsedToolCallRounds ? "unparsed_tool_calls"
			: m.syntaxErrors?.length ? "syntax_error"
			: (truncatedRounds ?? 0) > 0 ? "token_limit_cutoff"
			: m.hitRoundLimit ? "round_limit"
			: (loopBreakRounds ?? 0) > 0 ? "loop_detector_cutoff" : null;
		return {
			id, outcome, failureClass, blocker,
			rounds: m.rounds ?? null,
			maxRounds: m.maxRounds ?? null,
			truncatedRounds,
			loopBreakRounds,
			editedFiles: m.editedFiles ?? null,
			toolSequence: calls ?? null,
			repeatedCalls: m.totalRepeatedCalls ?? m.repeatedToolCalls ?? null,
			wallMs: m.wallMs ?? null,
			promptTokens: m.promptTokens ?? null,
			cachedPromptTokens: m.cachedPromptTokens ?? null,
			kvHitPct: m.promptTokens > 0 && Number.isFinite(m.cachedPromptTokens)
				? Math.round(1000 * m.cachedPromptTokens / m.promptTokens) / 10 : null,
			contextHistory: normalizeContextHistory(m.contextHistory ?? row.contextHistory),
		};
	});
}

type Task = ReturnType<typeof loadRun>[number];

function slice(tasks: Task[], limit: number) {
	const failures = tasks.filter((task) => task.outcome === "fail" || (task.outcome === "ungraded" && task.blocker));
	const selected = failures.slice(0, limit);
	return {
		only: selected.map((task) => task.id).join(","),
		eligible: failures.length,
		tasks: selected,
		audit: tasks.filter((task) => task.outcome === "audit").map(({ id, failureClass }) => ({ id, failureClass })),
	};
}

function delta(before: number | null, after: number | null) {
	return before === null || after === null ? null : after - before;
}

function compare(baseline: Task[], candidate: Task[]) {
	const byId = new Map(baseline.map((task) => [task.id, task]));
	return candidate.map((after) => {
		const before = byId.get(after.id);
		if (!before) throw new Error(`Candidate task ${after.id} is missing from baseline`);
		const hitDelta = delta(before.kvHitPct, after.kvHitPct);
		const previousFiles = before.editedFiles ? new Set(before.editedFiles) : null;
		const endpointError = before.blocker === "endpoint_error" || after.blocker === "endpoint_error";
		return {
			id: after.id,
			before: before.outcome,
			after: after.outcome,
			...(endpointError ? { comparisonBlocker: "endpoint_error", baselineBlocker: before.blocker } : {}),
			flip: endpointError ? null
				: before.outcome === "fail" && after.outcome === "pass" ? "fixed"
				: before.outcome === "pass" && after.outcome === "fail" ? "regressed" : null,
			newEditedFiles: previousFiles && after.editedFiles
				? after.editedFiles.filter((file) => !previousFiles.has(file)) : null,
			roundsSaved: delta(after.rounds, before.rounds),
			wallMsDelta: delta(before.wallMs, after.wallMs),
			kvHitPctPointDelta: hitDelta === null ? null : Number(hitDelta.toFixed(1)),
			cachedPromptTokensDelta: delta(before.cachedPromptTokens, after.cachedPromptTokens),
			failureClass: after.failureClass,
			blocker: after.blocker,
			truncatedRounds: after.truncatedRounds,
			loopBreakRounds: after.loopBreakRounds,
			repeatedCalls: after.repeatedCalls,
			visibleToolCharsDelta: delta(
				before.contextHistory?.visibleToolChars ?? null,
				after.contextHistory?.visibleToolChars ?? null,
			),
			contextHistory: after.contextHistory,
			toolSequence: after.toolSequence,
		};
	});
}

function selfCheck() {
	const baseline = loadRun(new URL("./traces/pass0-step0-clean-full20.jsonl", import.meta.url));
	const manifest = slice(baseline, 5);
	if (baseline.length !== 20 || manifest.eligible !== 11 || manifest.only !== "pass0-02,pass0-03,pass0-04,pass0-05,pass0-06") {
		throw new Error("Unexpected Pass 0 slice");
	}
	const original = manifest.tasks[0]!;
	if (!original.toolSequence?.length || original.kvHitPct === null || original.blocker !== "round_limit") {
		throw new Error("Missing Pass 0 trace details");
	}
	const same = compare(baseline, manifest.tasks);
	const [changed] = compare(baseline, [{
		...original, outcome: "pass", rounds: original.rounds! - 1, editedFiles: ["example.ts"],
	}]);
	if (same.some((row) => row.flip || row.roundsSaved !== 0 || row.wallMsDelta !== 0 || row.kvHitPctPointDelta !== 0)
		|| changed?.flip !== "fixed" || changed.roundsSaved !== 1 || changed.newEditedFiles?.[0] !== "example.ts") {
		throw new Error("Unexpected paired delta");
	}
	const cutoffTask: Task = {
		...original, id: "wave1-env-09", outcome: "ungraded", failureClass: null, blocker: "token_limit_cutoff",
		truncatedRounds: 2,
		contextHistory: normalizeContextHistory({ enabled: false, folds: 0, rawToolChars: 68144, visibleToolChars: 68144 }),
	};
	const cutoffSlice = slice([cutoffTask], 5);
	const [compactedDelta] = compare([cutoffTask], [{
		...cutoffTask,
		blocker: null,
		truncatedRounds: 0,
		contextHistory: normalizeContextHistory({
			enabled: true, folds: 6, exactFolds: 1, epochFolds: 5, compactionEvents: 5,
			compactionCharsSaved: 45294, preservedSignals: 1, searchHistoryCalls: 1, rawToolChars: 79654, visibleToolChars: 23512,
		}),
	}]);
	if (cutoffSlice.only !== "wave1-env-09" || cutoffSlice.tasks[0]?.truncatedRounds !== 2
		|| compactedDelta?.visibleToolCharsDelta !== -44632 || compactedDelta.contextHistory?.compactionEvents !== 5
		|| compactedDelta.contextHistory?.searchHistoryCalls !== 1) {
		throw new Error("Unexpected cutoff/compaction telemetry check");
	}
	const samplePanel: PanelResult = {
		rows: [{ task_id: "t1", families: ["anthropic", "google"], outcomes: ["silent_omission"], agree: true, complete: true }],
		audit_queue: [],
	};
	if (parsePanel(samplePanel, "raw").rows.length !== 1 || parsePanel({ panel: samplePanel }, "wrapped").rows.length !== 1) {
		throw new Error("PanelResult parser failed on valid raw/wrapped formats");
	}
	for (const bad of [
		{},
		{ panel: {} },
		{ rows: [...samplePanel.rows, ...samplePanel.rows], audit_queue: [] },
		{ rows: [{ task_id: "t1", families: [], outcomes: [], agree: true, complete: true }], audit_queue: [] },
		{ rows: [{ task_id: "t1", families: ["openai", "openai"], outcomes: ["pass"], agree: true, complete: true }], audit_queue: [] },
	]) {
		let threw = false;
		try { parsePanel(bad, "bad"); } catch { threw = true; }
		if (!threw) throw new Error("PanelResult parser failed to reject invalid verdicts");
	}
	console.log(`Pass 0 ablation fixture self-check: ${baseline.length} traces, ${manifest.eligible} failures, --only ${manifest.only}; identity, controlled-change, cutoff/compaction telemetry, and raw/wrapped PanelResult checks passed`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
	try {
		const args = process.argv.slice(2);
		if (args.length === 1 && args[0] === "--self-check") {
			selfCheck();
		} else {
			const allowed = new Set(["--trace", "--metrics", "--verdicts", "--candidate-trace", "--candidate-metrics", "--candidate-verdicts", "--limit"]);
			const options = new Map<string, string>();
			for (let i = 0; i < args.length; i += 2) {
				const [key, value] = [args[i]!, args[i + 1]];
				if (!allowed.has(key) || !value || value.startsWith("--") || options.has(key)) {
					throw new Error(`Invalid or repeated option: ${key}`);
				}
				options.set(key, value);
			}
			const limit = Number(options.get("--limit") ?? 5);
			if (!Number.isSafeInteger(limit) || limit < 1) throw new Error("--limit must be a positive integer");
			const baseline = loadRun(options.get("--trace"), options.get("--metrics"), options.get("--verdicts"));
			const paired = ["--candidate-trace", "--candidate-metrics", "--candidate-verdicts"].some((key) => options.has(key));
			const result = paired
				? compare(baseline, loadRun(options.get("--candidate-trace"), options.get("--candidate-metrics"), options.get("--candidate-verdicts")))
				: slice(baseline, limit);
			console.log(JSON.stringify(result, null, 2));
		}
	} catch (error) {
		console.error(error instanceof Error ? error.message : String(error));
		process.exitCode = 1;
	}
}
