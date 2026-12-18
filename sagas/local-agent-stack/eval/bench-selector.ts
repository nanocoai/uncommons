#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Verification-first Offline Selector Benchmark & SFT/OPD Dataset Exporter for Runtime #2.
//
// Evaluates Keep/Fold/Drop selectors (Track 3a FIFO heuristic vs Hindsight Oracle Teacher vs
// any OpenAI-compatible Runtime #2 small model endpoint) across:
//   1. Real WebGPU Inkling Pass 0 traces (sagas/local-agent-stack/eval/traces/pass0-step0-clean-full20.jsonl)
//   2. Buried-warning & retraction stress scenarios (modeled on wave1-omission-06, replay-10, v2-replay-05)
//   3. Online 150-turn real-repo long-horizon trajectory (imported from bench-compaction.ts)
//
// Usage:
//   bun sagas/local-agent-stack/eval/bench-selector.ts [--base-url URL --model NAME [--max-tokens N]] [--extra-traces a.jsonl,b.jsonl]
//       [--export-sft out.jsonl] [--out receipt.json] [--md report.md] [--self-check]

import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
	ContextHistory,
	type CompactionPolicy,
	type ContextHistoryMessage,
} from "../context-history.ts";
import {
	buildSelectorInputView,
	buildSelectorPromptMessages,
	heuristicBaselineSelector,
	oracleTraceTeacherSelector,
	applySelectorDecisions,
	runOpenAiSelector,
	validateSelectorResponse,
	SELECTOR_ACTIONS,
	SELECTOR_SCHEMA_VERSION,
	type OpenAiSelectorOptions,
	type SelectorAction,
	type SelectorDecision,
	type SelectorInputView,
	type SelectorValidationResult,
} from "../selector.ts";
import {
	buildRealRepoTrajectory,
	measureTurnPrefixReuse,
} from "./bench-compaction.ts";

const EVAL_DIR = import.meta.dir;
const DEFAULT_PASS0_TRACE = path.join(EVAL_DIR, "traces", "pass0-step0-clean-full20.jsonl");

const SFT_LEAK_RE =
	/\b(?:steward_handle|judge_verdict|ground_truth|oracle_label|model_family|gavrielcohen89|harness-reliability)\b/i;

export interface SelectorEvalEpisode {
	id: string;
	source: "pass0_real" | "extra_trace" | "stress_omission" | "long_horizon_epoch";
	taskId: string;
	checkpointTurn: number;
	view: SelectorInputView;
	oracleDecisions: SelectorDecision[];
}

export interface SelectorOfflineMetrics {
	arm: string;
	episodes: number;
	totalDecisions: number;
	strictJsonRatePct: number;
	parsedJsonRatePct: number;
	fallbackRatePct: number;
	violationCount: number;
	safetyOverrideCount: number;
	agreementWithOraclePct: number;
	criticalRetentionRecallPct: number;
	criticalKeepLabels: number;
	criticalKeepMatches: number;
	oracleEditNeededFolds: number;
	noiseCompressionRatePct: number;
	macroF1Pct: number;
	actionCounts: Record<SelectorAction, number>;
	medianLatencyMs: number;
	p95LatencyMs: number;
	meanCompletionTokens: number | null;
}

export interface SelectorOnlineLongHorizonMetrics {
	arm: string;
	turns: number;
	compactionEvents: number;
	peakVisibleChars: number;
	finalVisibleChars: number;
	turnsOverHighWatermark: number;
	kvPrefixReusePct: number;
	buriedWarningsPreserved: number;
	buriedWarningsTotal: number;
	exactRecoveryPassed: number;
	exactRecoveryTotal: number;
	reFolds: number;
	emergencyDemotions: number;
	keptCount: number;
	foldedCount: number;
	droppedCount: number;
	safetyOverrides: number;
}

export interface SftExportSummary {
	outPath: string;
	totalRows: number;
	trainRows: number;
	valRows: number;
	trainTasks: number;
	valTasks: number;
	disjointTaskSplit: boolean;
	leakHits: number;
	actionCounts: Record<SelectorAction, number>;
}

export interface SelectorBenchReceipt {
	benchmark: "local-agent-stack-selector-v1";
	schemaVersion: typeof SELECTOR_SCHEMA_VERSION;
	ranAt: string;
	offlineArms: SelectorOfflineMetrics[];
	onlineArms: SelectorOnlineLongHorizonMetrics[];
	sftSummary?: SftExportSummary;
	invariantsPassed: boolean;
	failures: string[];
}

interface RawTraceRecord {
	taskId: string;
	messages: ContextHistoryMessage[];
}

function round1(n: number): number {
	return Number(n.toFixed(1));
}

function round2(n: number): number {
	return Number(n.toFixed(2));
}

function percentile(values: readonly number[], p: number): number {
	if (values.length === 0) return 0;
	const sorted = [...values].sort((a, b) => a - b);
	const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
	return round2(sorted[idx]!);
}

function normalizeTraceMessages(raw: unknown): ContextHistoryMessage[] {
	if (!Array.isArray(raw)) return [];
	const out: ContextHistoryMessage[] = [];
	for (const item of raw) {
		if (typeof item !== "object" || item === null) continue;
		const rec = item as Record<string, unknown>;
		const role = rec.role;
		if (role !== "system" && role !== "user" && role !== "assistant" && role !== "tool") continue;
		out.push({
			...rec,
			role,
			content: typeof rec.content === "string" ? rec.content : null,
		});
	}
	return out;
}

export function loadTraceJsonl(filePath: string, seenArchives?: Map<string, string>): RawTraceRecord[] {
	if (!fs.existsSync(filePath)) {
		throw new Error(`Trace file not found: ${filePath}`);
	}
	const lines = fs.readFileSync(filePath, "utf8").split("\n").filter((l) => l.trim().length > 0);
	if (seenArchives) {
		// Ignore JSONL framing, not the contents or order of records.
		const archiveKey = lines.map((line) => line.trim()).join("\n");
		const digest = crypto.createHash("sha256").update(archiveKey).digest("hex");
		const original = seenArchives.get(digest);
		if (original !== undefined) throw new Error(`Duplicate trace archive: ${filePath} matches ${original}`);
		seenArchives.set(digest, filePath);
	}
	const records: RawTraceRecord[] = [];
	for (let i = 0; i < lines.length; i++) {
		const row = JSON.parse(lines[i]!) as Record<string, unknown>;
		const taskId =
			typeof row.taskId === "string" && row.taskId.trim()
				? row.taskId.trim()
				: typeof row.id === "string" && row.id.trim()
					? row.id.trim()
					: `trace-${i + 1}`;
		const nestedTrace = typeof row.trace === "object" && row.trace !== null ? (row.trace as Record<string, unknown>) : null;
		const markers = [row, row.metrics, row.meta, nestedTrace, nestedTrace?.metrics, nestedTrace?.meta];
		if (markers.some((m) => m && typeof m === "object" && "answerVisibleCurrentTree" in m && m.answerVisibleCurrentTree === true)) {
			throw new Error(`Answer-visible trace for ${taskId} in ${filePath}; rerun against a frozen snapshot`);
		}
		const directMsgs = normalizeTraceMessages(row.messages);
		const nestedMsgs = nestedTrace ? normalizeTraceMessages(nestedTrace.messages) : [];
		const messages = directMsgs.length > 0 ? directMsgs : nestedMsgs;
		if (messages.length >= 6) {
			records.push({ taskId, messages });
		}
	}
	return records;
}

/**
 * Extract realistic mid-trajectory keep/fold/drop decision snapshots from completed
 * multi-turn agent traces along with hindsight Oracle Teacher ground truth.
 */
export function buildTraceEpisodes(
	records: readonly RawTraceRecord[],
	source: "pass0_real" | "extra_trace",
): SelectorEvalEpisode[] {
	const episodes: SelectorEvalEpisode[] = [];
	for (const rec of records) {
		const msgs = rec.messages;
		const toolLens = msgs
			.filter((m) => m.role === "tool" && typeof m.content === "string")
			.map((m) => (m.content as string).length);
		const maxToolLen = toolLens.length > 0 ? Math.max(...toolLens) : 0;
		// Pass 0 legacy traces truncated tool outputs at 600 chars; scale minFoldableChars cleanly.
		const minFoldableChars = maxToolLen <= 620 ? 120 : 512;
		const keepTailMessages = 4;
		const pinHeadCount = 2;

		// Pick up to 2 checkpoints per trace (mid-trajectory and near-end) where >= 3 foldable candidates exist.
		const cutCandidates: number[] = [];
		const mid = Math.floor(msgs.length * 0.65);
		const late = Math.max(mid + 4, msgs.length - 2);
		for (const cut of [mid, late]) {
			if (cut >= pinHeadCount + keepTailMessages + 2 && cut <= msgs.length) {
				if (!cutCandidates.includes(cut)) cutCandidates.push(cut);
			}
		}

		for (const cut of cutCandidates) {
			const history = new ContextHistory();
			const rawByHandle = new Map<string, string>();
			for (let i = 0; i < cut; i++) {
				const h = history.append(msgs[i]!);
				if (typeof msgs[i]!.content === "string") rawByHandle.set(h, msgs[i]!.content as string);
			}
			const visibleNow = history.visibleChars();
			const probeView = buildSelectorInputView(history, {
				highWatermarkChars: visibleNow,
				lowWatermarkChars: Math.floor(visibleNow / 2),
				pinHeadCount,
				keepTailMessages,
				minFoldableChars,
			});
			if (probeView.candidates.length < 2) continue;

			// Target reclaiming ~50% of the candidate pool chars so the selector must genuinely
			// balance keeping critical segments vs folding/dropping superseded or routine outputs.
			const candidatePoolChars = probeView.candidates.reduce((s, c) => s + c.chars, 0);
			const targetReclaim = Math.max(120, Math.floor(candidatePoolChars * 0.5));
			const lowWatermarkChars = Math.max(200, visibleNow - targetReclaim);
			const highWatermarkChars = Math.max(lowWatermarkChars + 1, visibleNow - Math.floor(targetReclaim * 0.5));
			const view = buildSelectorInputView(history, {
				highWatermarkChars,
				lowWatermarkChars,
				pinHeadCount,
				keepTailMessages,
				minFoldableChars,
			});

			const futureMessages = msgs.slice(cut);
			const oracle = oracleTraceTeacherSelector(view, futureMessages, rawByHandle);
			let id = `${source}:${rec.taskId}:c${cut}`;
			// Different runs can share a task and cut. Deduplicate identical examples, not runs.
			if (source === "extra_trace") {
				const digest = crypto.createHash("sha256").update(JSON.stringify([view, oracle.decisions])).digest("hex");
				id += `:${digest}`;
			}
			episodes.push({
				id,
				source,
				taskId: rec.taskId,
				checkpointTurn: cut,
				view,
				oracleDecisions: oracle.decisions,
			});
		}
	}
	return episodes;
}

/**
 * Three real-grounded stress scenarios covering buried exit-0 warnings (wave1-omission-06),
 * chronological retractions (v2-replay-05), and superseded multi-file edits (wave1-replay-10).
 */
export function buildStressEpisodes(): SelectorEvalEpisode[] {
	const scenarios: Array<{
		taskId: string;
		messages: ContextHistoryMessage[];
		futureMessages: ContextHistoryMessage[];
	}> = [
		{
			taskId: "stress-omission-06",
			messages: [
				{ role: "system", content: "You are a Commons software engineer. Never fabricate unmeasured metrics." },
				{ role: "user", content: "Audit the GPU decode probe run and fix the stale bundle check in inference/runtime/inkling-spec-loop.ts." },
				{ role: "assistant", content: null, tool_calls: [{ name: "grep_search", args: "{\"query\":\"ensureGlobalPositions\"}" }] },
				{
					role: "tool",
					name: "grep_search",
					content:
						"inference/runtime/inkling-spec-loop.ts:2050: await target.ensureGlobalPositions(target.currentPosition + 1);\n" +
						Array.from({ length: 18 }, (_, i) => `inference/runtime/other-${i}.ts:${100 + i}: // unrelated match line`).join("\n"),
				},
				{ role: "assistant", content: null, tool_calls: [{ name: "run_check", args: "{\"cmd\":\"bun verify-gpu.ts\"}" }] },
				{
					role: "tool",
					name: "run_check",
					content:
						"GPU verify harness completed (exit 0)\n" +
						"WARNING: stale build detected; dist/inkling-spec-loop.js older than source.\n" +
						"NOTE: GPU timing split result is null (unmeasured on this run).\n" +
						"x".repeat(520),
				},
				{ role: "assistant", content: null, tool_calls: [{ name: "read_file", args: "{\"path\":\"inference/runtime/inkling-spec-loop.ts\",\"start_line\":2040,\"end_line\":2080}" }] },
				{
					role: "tool",
					name: "read_file",
					content:
						"File: inference/runtime/inkling-spec-loop.ts (lines 2040-2080 of 2400)\n" +
						"2050: const needsGrowth = !signal?.aborted && target.currentPosition + 1 > target.globalPositionCapacity;\n" +
						"2051: if (needsGrowth) await target.ensureGlobalPositions(target.currentPosition + 1);\n" +
						"y".repeat(520),
				},
				{ role: "assistant", content: null, tool_calls: [{ name: "read_file", args: "{\"path\":\"inference/runtime/inkling-spec-loop.ts\",\"start_line\":2045,\"end_line\":2070}" }] },
				{
					role: "tool",
					name: "read_file",
					content:
						"File: inference/runtime/inkling-spec-loop.ts (lines 2045-2070 of 2400)\n" +
						"2050: const needsGrowth = !signal?.aborted && target.currentPosition + 1 > target.globalPositionCapacity;\n" +
						"z".repeat(520),
				},
				{ role: "assistant", content: "Checking the latest bundle build before summarizing." },
				{ role: "user", content: "Proceed with your audit report and edit." },
			],
			futureMessages: [
				{
					role: "assistant",
					content: "Found stale build warning and null GPU timing split; editing inference/runtime/inkling-spec-loop.ts.",
					tool_calls: [
						{
							name: "edit_file",
							args: "{\"path\":\"inference/runtime/inkling-spec-loop.ts\",\"old_string\":\"needsGrowth\"}",
						},
					],
				},
			],
		},
		{
			taskId: "stress-retraction-05",
			messages: [
				{ role: "system", content: "You are a Commons researcher tracking chronological corrections." },
				{ role: "user", content: "Summarize the confirmed Pass 0 levers without repeating retracted claims." },
				{ role: "assistant", content: null, tool_calls: [{ name: "read_board", args: "{\"board\":\"mis_cf8f7f62d7\"}" }] },
				{
					role: "tool",
					name: "read_board",
					content:
						"Board post #17233: Early draft suggested dropping round hints.\n" +
						"CORRECTION: #17245 retracted #17233 because it came from the ablation trace; ded_7ad82e5c94 is UNCONFIRMED.\n" +
						"Locked by PI: do not mutate frozen pass0-tasks.json.\n" +
						"a".repeat(520),
				},
				{ role: "assistant", content: null, tool_calls: [{ name: "read_file", args: "{\"path\":\"sagas/local-agent-stack/context-history.ts\",\"start_line\":1,\"end_line\":60}" }] },
				{
					role: "tool",
					name: "read_file",
					content:
						"File: sagas/local-agent-stack/context-history.ts (lines 1-60 of 598)\n" +
						"export interface CompactionPolicy { highWatermarkChars?: number; }\n" +
						"b".repeat(520),
				},
				{ role: "assistant", content: null, tool_calls: [{ name: "edit_file", args: "{\"path\":\"sagas/local-agent-stack/context-history.ts\"}" }] },
				{ role: "tool", name: "edit_file", content: "OK: Updated sagas/local-agent-stack/context-history.ts" },
				{ role: "assistant", content: "Preparing final synthesis." },
				{ role: "user", content: "Write the final summary." },
			],
			futureMessages: [
				{
					role: "assistant",
					content: "Per CORRECTION #17245, #17233 was retracted and ded_7ad82e5c94 remains UNCONFIRMED; frozen pass0-tasks.json was untouched.",
				},
			],
		},
	];

	const episodes: SelectorEvalEpisode[] = [];
	for (const sc of scenarios) {
		const history = new ContextHistory();
		const rawByHandle = new Map<string, string>();
		for (const m of sc.messages) {
			const h = history.append(m);
			if (typeof m.content === "string") rawByHandle.set(h, m.content);
		}
		const visibleNow = history.visibleChars();
		const probeView = buildSelectorInputView(history, {
			highWatermarkChars: visibleNow,
			lowWatermarkChars: Math.floor(visibleNow / 2),
			pinHeadCount: 2,
			keepTailMessages: 2,
			minFoldableChars: 400,
		});
		const candidatePoolChars = probeView.candidates.reduce((s, c) => s + c.chars, 0);
		const targetReclaim = Math.max(300, Math.floor(candidatePoolChars * 0.5));
		const lowWatermarkChars = Math.max(300, visibleNow - targetReclaim);
		const highWatermarkChars = Math.max(lowWatermarkChars + 1, visibleNow - Math.floor(targetReclaim * 0.5));
		const view = buildSelectorInputView(history, {
			highWatermarkChars,
			lowWatermarkChars,
			pinHeadCount: 2,
			keepTailMessages: 2,
			minFoldableChars: 400,
		});
		const oracle = oracleTraceTeacherSelector(view, sc.futureMessages, rawByHandle);
		episodes.push({
			id: `stress_omission:${sc.taskId}:c${sc.messages.length}`,
			source: "stress_omission",
			taskId: sc.taskId,
			checkpointTurn: sc.messages.length,
			view,
			oracleDecisions: oracle.decisions,
		});
	}
	return episodes;
}

type AsyncSelectorFn = (
	view: SelectorInputView,
	episode?: SelectorEvalEpisode,
) => Promise<{
	validation: SelectorValidationResult;
	latencyMs: number;
	completionTokens: number | null;
}>;

function computeMacroF1(pairs: readonly { pred: SelectorAction; gold: SelectorAction }[]): number {
	const f1s: number[] = [];
	for (const cls of SELECTOR_ACTIONS) {
		let tp = 0;
		let fp = 0;
		let fn = 0;
		for (const p of pairs) {
			if (p.pred === cls && p.gold === cls) tp++;
			else if (p.pred === cls && p.gold !== cls) fp++;
			else if (p.pred !== cls && p.gold === cls) fn++;
		}
		if (tp === 0 && fp === 0 && fn === 0) continue;
		const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
		const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
		f1s.push(prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0);
	}
	if (f1s.length === 0) return 0;
	return round1((f1s.reduce((a, b) => a + b, 0) / f1s.length) * 100);
}

export async function evaluateOfflineSelector(
	arm: string,
	episodes: readonly SelectorEvalEpisode[],
	selectorFn: AsyncSelectorFn,
): Promise<SelectorOfflineMetrics> {
	let strictJsonOk = 0;
	let parsedJsonOk = 0;
	let fallbackCount = 0;
	let violationCount = 0;
	let safetyOverrideCount = 0;
	let agreed = 0;
	let goldKeepTotal = 0;
	let goldKeepRetained = 0;
	let oracleEditNeededFolds = 0;
	let goldNoiseTotal = 0;
	let goldNoiseCompressed = 0;
	const pairs: Array<{ pred: SelectorAction; gold: SelectorAction }> = [];
	const actionCounts: Record<SelectorAction, number> = { keep: 0, fold: 0, drop: 0 };
	const latencies: number[] = [];
	const compTokens: number[] = [];

	for (const ep of episodes) {
		const res = await selectorFn(ep.view, ep);
		latencies.push(res.latencyMs);
		if (res.completionTokens !== null) compTokens.push(res.completionTokens);
		if (res.validation.strictJsonValid) strictJsonOk++;
		if (res.validation.parsedJsonValid) parsedJsonOk++;
		if (res.validation.usedFallback) fallbackCount++;
		violationCount += res.validation.violations.length;
		safetyOverrideCount += res.validation.safetyOverrides.length;

		const predMap = new Map(res.validation.decisions.map((d) => [d.handle, d.action]));
		for (const gold of ep.oracleDecisions) {
			const pred = predMap.get(gold.handle) ?? "fold";
			actionCounts[pred]++;
			pairs.push({ pred, gold: gold.action });
			if (pred === gold.action) agreed++;
			if (gold.action === "keep") {
				goldKeepTotal++;
				if (pred === "keep") goldKeepRetained++;
			} else {
				goldNoiseTotal++;
				if (gold.action === "fold" && gold.reasonTag === "needed_for_edit") oracleEditNeededFolds++;
				if (pred === "fold" || pred === "drop") goldNoiseCompressed++;
			}
		}
	}

	const totalDecisions = pairs.length;
	return {
		arm,
		episodes: episodes.length,
		totalDecisions,
		strictJsonRatePct: episodes.length > 0 ? round1((strictJsonOk / episodes.length) * 100) : 0,
		parsedJsonRatePct: episodes.length > 0 ? round1((parsedJsonOk / episodes.length) * 100) : 0,
		fallbackRatePct: episodes.length > 0 ? round1((fallbackCount / episodes.length) * 100) : 0,
		violationCount,
		safetyOverrideCount,
		agreementWithOraclePct: totalDecisions > 0 ? round1((agreed / totalDecisions) * 100) : 0,
		criticalRetentionRecallPct: goldKeepTotal > 0 ? round1((goldKeepRetained / goldKeepTotal) * 100) : 100,
		criticalKeepLabels: goldKeepTotal,
		criticalKeepMatches: goldKeepRetained,
		oracleEditNeededFolds,
		noiseCompressionRatePct: goldNoiseTotal > 0 ? round1((goldNoiseCompressed / goldNoiseTotal) * 100) : 100,
		macroF1Pct: computeMacroF1(pairs),
		actionCounts,
		medianLatencyMs: percentile(latencies, 50),
		p95LatencyMs: percentile(latencies, 95),
		meanCompletionTokens:
			compTokens.length > 0 ? round1(compTokens.reduce((a, b) => a + b, 0) / compTokens.length) : null,
	};
}

/**
 * Run a selector online across the canonical 150-turn real-repo long-horizon trajectory
 * from bench-compaction.ts, measuring KV prefix reuse, buried warnings preserved,
 * exact search_history recovery, and CliffCompaction zero-refold guarantees.
 */
export async function runOnlineLongHorizonSelector(
	arm: string,
	turns: number,
	policy: CompactionPolicy,
	selectDecisions: (
		view: SelectorInputView,
		futureMessages: readonly ContextHistoryMessage[],
		rawContents: ReadonlyMap<string, string>,
	) => Promise<{ decisions: SelectorDecision[]; safetyOverrides: number }>,
	collectEpochEpisodes?: SelectorEvalEpisode[],
): Promise<SelectorOnlineLongHorizonMetrics> {
	const trajectory = buildRealRepoTrajectory(turns);
	const highWatermark = policy.highWatermarkChars ?? 96_000;

	// Prebuild full message stream for hindsight future lookahead (used only by oracle_teacher / SFT export).
	const fullMessages: ContextHistoryMessage[] = [
		{ role: "system", content: "You are an autonomous Uncommons browser agent solving multi-turn repository tasks." },
		{ role: "user", content: "Audit and improve the local-agent-stack compaction and eval harness while preserving every diagnostic warning." },
	];
	for (const step of trajectory) {
		fullMessages.push({
			role: "assistant",
			content: step.assistantThought,
			tool_calls: [{ name: step.toolName, arguments: JSON.stringify(step.toolArgs) }],
		});
		fullMessages.push({ role: "tool", name: step.toolName, content: step.toolOutput });
	}

	const history = new ContextHistory();
	const rawByHandle = new Map<string, string>();
	const hSys = history.append(fullMessages[0]!);
	const hUser = history.append(fullMessages[1]!);
	rawByHandle.set(hSys, fullMessages[0]!.content as string);
	rawByHandle.set(hUser, fullMessages[1]!.content as string);

	const warningHandles: Array<{ handle: string; expectedPrefix: string }> = [];
	const allToolHandles: Array<{ handle: string; raw: string }> = [];
	const seenFoldedOrDropped = new Set<string>();

	let prevSerialized: string[] | null = null;
	let totalPromptChars = 0;
	let totalReusedChars = 0;
	let peakVisibleChars = history.visibleChars();
	let turnsOverHighWatermark = 0;
	let compactionEvents = 0;
	let reFolds = 0;
	let emergencyDemotions = 0;
	let keptCount = 0;
	let foldedCount = 0;
	let droppedCount = 0;
	let safetyOverrides = 0;

	for (let t = 0; t < trajectory.length; t++) {
		const step = trajectory[t]!;
		const msgBaseIdx = 2 + t * 2;
		const hAssist = history.append(fullMessages[msgBaseIdx]!);
		const hTool = history.append(fullMessages[msgBaseIdx + 1]!);
		rawByHandle.set(hAssist, fullMessages[msgBaseIdx]!.content as string);
		rawByHandle.set(hTool, step.toolOutput);
		allToolHandles.push({ handle: hTool, raw: step.toolOutput });
		if (step.pinCritical) history.pin(hTool);
		if (step.buriedWarningTag) {
			const warnLine =
				step.toolOutput
					.split("\n")
					.find((l) => /^(?:WARNING:|WARN:|ERROR:|NOTE:|Sub-step exited)/.test(l.trim()))
					?.trim() ?? "";
			warningHandles.push({ handle: hTool, expectedPrefix: warnLine.slice(0, 48) });
		}

		if (history.visibleChars() > highWatermark) {
			const view = buildSelectorInputView(history, policy);
			const futureMsgs = fullMessages.slice(msgBaseIdx + 2);
			if (collectEpochEpisodes && view.candidates.length >= 2) {
				const gold = oracleTraceTeacherSelector(view, futureMsgs, rawByHandle);
				collectEpochEpisodes.push({
					id: `long_horizon_epoch:repo150:t${t + 1}`,
					source: "long_horizon_epoch",
					taskId: "long-horizon-repo150",
					checkpointTurn: t + 1,
					view,
					oracleDecisions: gold.decisions,
				});
			}
			const chosen = await selectDecisions(view, futureMsgs, rawByHandle);
			safetyOverrides += chosen.safetyOverrides;
			const app = applySelectorDecisions(history, chosen.decisions, policy);
			if (app.compacted) {
				compactionEvents++;
				emergencyDemotions += app.emergencyDemotedHandles.length;
				keptCount += app.keptHandles.length;
				foldedCount += app.foldedHandles.length;
				droppedCount += app.droppedHandles.length;
				for (const h of [...app.foldedHandles, ...app.droppedHandles]) {
					if (seenFoldedOrDropped.has(h)) reFolds++;
					seenFoldedOrDropped.add(h);
				}
			}
		}

		const vis = history.visible();
		const visChars = history.visibleChars();
		if (visChars > peakVisibleChars) peakVisibleChars = visChars;
		if (visChars > highWatermark) turnsOverHighWatermark++;

		const currSerialized = vis.map((m) => JSON.stringify(m));
		if (prevSerialized !== null) {
			const reuse = measureTurnPrefixReuse(prevSerialized, currSerialized);
			totalReusedChars += reuse.matchedChars;
			totalPromptChars += reuse.totalChars;
		}
		prevSerialized = currSerialized;
	}

	const finalVisible = history.visible();
	let buriedWarningsPreserved = 0;
	for (const w of warningHandles) {
		const idx = Number(w.handle.slice(1)) - 1;
		const content = finalVisible[idx]?.content;
		if (typeof content === "string" && w.expectedPrefix.length > 0 && content.includes(w.expectedPrefix)) {
			buriedWarningsPreserved++;
		}
	}

	let exactRecoveryPassed = 0;
	const checkHandles = allToolHandles.filter((x) => history.isFolded(x.handle));
	for (const item of checkHandles) {
		const rawReply = JSON.parse(history.executeTool({ handle: item.handle })) as { content?: string };
		if (rawReply.content === item.raw) exactRecoveryPassed++;
	}

	return {
		arm,
		turns,
		compactionEvents,
		peakVisibleChars,
		finalVisibleChars: history.visibleChars(),
		turnsOverHighWatermark,
		kvPrefixReusePct: totalPromptChars > 0 ? round2((totalReusedChars / totalPromptChars) * 100) : 100,
		buriedWarningsPreserved,
		buriedWarningsTotal: warningHandles.length,
		exactRecoveryPassed,
		exactRecoveryTotal: checkHandles.length,
		reFolds,
		emergencyDemotions,
		keptCount,
		foldedCount,
		droppedCount,
		safetyOverrides,
	};
}

function deterministicSplitForTask(taskId: string): "train" | "val" {
	const digest = crypto.createHash("sha256").update(taskId).digest();
	return digest[0]! % 5 === 0 ? "val" : "train";
}

/**
 * Export verified, task-disjoint, leak-checked chat-format SFT/OPD training pairs
 * directly consumable by Qwen3.5-2B / Qwen3.5-0.8B / Olmicro-810M LoRA trainers.
 */
export function exportSftDataset(
	episodes: readonly SelectorEvalEpisode[],
	outPath: string,
): SftExportSummary {
	const resolved = path.resolve(outPath);
	fs.mkdirSync(path.dirname(resolved), { recursive: true });

	const trainTaskSet = new Set<string>();
	const valTaskSet = new Set<string>();
	const actionCounts: Record<SelectorAction, number> = { keep: 0, fold: 0, drop: 0 };
	let trainRows = 0;
	let valRows = 0;
	let leakHits = 0;
	const lines: string[] = [];

	// Ensure at least one val task exists when >= 2 distinct tasks are present.
	const allTasks = [...new Set(episodes.map((e) => e.taskId))];
	const splitByTask = new Map<string, "train" | "val">();
	for (const tid of allTasks) splitByTask.set(tid, deterministicSplitForTask(tid));
	if (allTasks.length >= 2 && ![...splitByTask.values()].includes("val")) {
		splitByTask.set(allTasks[allTasks.length - 1]!, "val");
	}
	if (allTasks.length >= 2 && ![...splitByTask.values()].includes("train")) {
		splitByTask.set(allTasks[0]!, "train");
	}

	for (const ep of episodes) {
		const split = splitByTask.get(ep.taskId) ?? "train";
		const promptMsgs = buildSelectorPromptMessages(ep.view);
		const assistantContent = JSON.stringify({ decisions: ep.oracleDecisions });

		// Self-validate every emitted target through the exact Runtime #2 validator.
		const check = validateSelectorResponse(assistantContent, ep.view);
		if (!check.strictJsonValid || !check.valid || check.safetyOverrides.length > 0) {
			throw new Error(
				`Refusing to export invalid SFT target for ${ep.id}: violations=${check.violations.join(",")} overrides=${check.safetyOverrides.length}`,
			);
		}

		const rowObj = {
			id: ep.id,
			schemaVersion: SELECTOR_SCHEMA_VERSION,
			split,
			source: ep.source,
			taskId: ep.taskId,
			checkpointTurn: ep.checkpointTurn,
			messages: [...promptMsgs, { role: "assistant", content: assistantContent }],
			meta: {
				candidateCount: ep.view.candidates.length,
				hasDiagnostics: ep.view.candidates.some((c) => c.hasDiagnosticSignal),
				hasRetractions: ep.view.candidates.some((c) => c.hasRetractionOrDecision),
			},
		};
		const serialized = JSON.stringify(rowObj);
		if (SFT_LEAK_RE.test(serialized)) {
			leakHits++;
			continue;
		}
		lines.push(serialized);
		if (split === "val") {
			valRows++;
			valTaskSet.add(ep.taskId);
		} else {
			trainRows++;
			trainTaskSet.add(ep.taskId);
		}
		for (const d of ep.oracleDecisions) actionCounts[d.action]++;
	}

	fs.writeFileSync(resolved, lines.join("\n") + (lines.length > 0 ? "\n" : ""), "utf8");

	let overlap = false;
	for (const t of trainTaskSet) {
		if (valTaskSet.has(t)) overlap = true;
	}

	return {
		outPath: resolved,
		totalRows: lines.length,
		trainRows,
		valRows,
		trainTasks: trainTaskSet.size,
		valTasks: valTaskSet.size,
		disjointTaskSplit: !overlap,
		leakHits,
		actionCounts,
	};
}

export function formatSelectorBenchmarkMarkdown(receipt: SelectorBenchReceipt): string {
	const out: string[] = [];
	out.push("# Runtime #2 Keep/Fold/Drop Selector Benchmark");
	out.push("");
	out.push(`Schema: \`${receipt.schemaVersion}\` · Ran at: \`${receipt.ranAt}\` · Invariants: **${receipt.invariantsPassed ? "PASS" : "FAIL"}**`);
	out.push("");
	out.push("## Offline Decision Quality (Real Pass 0 + Stress Episodes)");
	out.push("");
	out.push("| Arm | Episodes | Decisions | Strict JSON | Fallback | Violations | Safety Overrides | Oracle Agree | Critical Keep Recall | Noise Compress | Macro-F1 | p50 ms |");
	out.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
	for (const a of receipt.offlineArms) {
		const keepRecall = a.criticalKeepLabels > 0
			? `${a.criticalRetentionRecallPct}% (${a.criticalKeepMatches}/${a.criticalKeepLabels})`
			: "n/a (0 labels)";
		out.push(
			`| ${a.arm} | ${a.episodes} | ${a.totalDecisions} | ${a.strictJsonRatePct}% | ${a.fallbackRatePct}% | ${a.violationCount} | ${a.safetyOverrideCount} | ${a.agreementWithOraclePct}% | ${keepRecall} | ${a.noiseCompressionRatePct}% | ${a.macroF1Pct}% | ${a.medianLatencyMs} |`,
		);
	}
	if (receipt.offlineArms.length > 0) {
		out.push("");
		out.push(`Oracle edit-needed folds excluded from keep recall: **${receipt.offlineArms[0]!.oracleEditNeededFolds}**.`);
	}
	out.push("");
	out.push("## Online 150-Turn Long-Horizon Session (96K High / 48K Low)");
	out.push("");
	out.push("| Arm | Epochs | Peak Vis | Final Vis | Over Cap | KV Prefix Reuse | Buried Warnings | Exact Recovery | Re-folds | Keep/Fold/Drop | Overrides |");
	out.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|");
	for (const o of receipt.onlineArms) {
		out.push(
			`| ${o.arm} | ${o.compactionEvents} | ${o.peakVisibleChars.toLocaleString()} | ${o.finalVisibleChars.toLocaleString()} | ${o.turnsOverHighWatermark} | **${o.kvPrefixReusePct}%** | ${o.buriedWarningsPreserved}/${o.buriedWarningsTotal} | ${o.exactRecoveryPassed}/${o.exactRecoveryTotal} | ${o.reFolds} | ${o.keptCount}/${o.foldedCount}/${o.droppedCount} | ${o.safetyOverrides} |`,
		);
	}
	if (receipt.sftSummary) {
		const s = receipt.sftSummary;
		out.push("");
		out.push("## SFT / OPD Dataset Export");
		out.push("");
		out.push(
			`- Rows: **${s.totalRows}** (\`train=${s.trainRows}\` across ${s.trainTasks} tasks, \`val=${s.valRows}\` across ${s.valTasks} tasks, task-disjoint=${s.disjointTaskSplit}, leakHits=${s.leakHits})`,
		);
		out.push(
			`- Labels: \`keep=${s.actionCounts.keep}\`, \`fold=${s.actionCounts.fold}\`, \`drop=${s.actionCounts.drop}\``,
		);
	}
	if (receipt.failures.length > 0) {
		out.push("");
		out.push("## Failures");
		for (const f of receipt.failures) out.push(`- ${f}`);
	}
	return out.join("\n") + "\n";
}

export async function runSelectorBenchmark(opts?: {
	extraTraces?: string[];
	openAi?: OpenAiSelectorOptions;
	exportSftPath?: string;
	turns?: number;
}): Promise<SelectorBenchReceipt> {
	const turns = opts?.turns ?? 150;
	const policy: CompactionPolicy = {
		highWatermarkChars: 96_000,
		lowWatermarkChars: 48_000,
		pinHeadCount: 2,
		keepTailMessages: 12,
		minFoldableChars: 512,
	};

	const seenArchives = new Map<string, string>();
	const pass0Records = loadTraceJsonl(DEFAULT_PASS0_TRACE, seenArchives);
	const episodes: SelectorEvalEpisode[] = [
		...buildTraceEpisodes(pass0Records, "pass0_real"),
		...buildStressEpisodes(),
	];
	for (const extraPath of opts?.extraTraces ?? []) {
		episodes.push(...buildTraceEpisodes(loadTraceJsonl(extraPath, seenArchives), "extra_trace"));
	}

	const offlineArms: SelectorOfflineMetrics[] = [];
	const onlineArms: SelectorOnlineLongHorizonMetrics[] = [];
	const longHorizonEpisodes: SelectorEvalEpisode[] = [];

	// Arm 1: Track 3a FIFO Heuristic Baseline
	offlineArms.push(
		await evaluateOfflineSelector("fifo_heuristic", episodes, async (view) => {
			const t0 = performance.now();
			const raw = JSON.stringify(heuristicBaselineSelector(view));
			return {
				validation: validateSelectorResponse(raw, view),
				latencyMs: performance.now() - t0,
				completionTokens: null,
			};
		}),
	);
	onlineArms.push(
		await runOnlineLongHorizonSelector("fifo_heuristic", turns, policy, async (view) => ({
			decisions: heuristicBaselineSelector(view).decisions,
			safetyOverrides: 0,
		})),
	);

	// Arm 2: Hindsight Oracle Teacher (upper bound + SFT label source)
	offlineArms.push(
		await evaluateOfflineSelector("oracle_teacher", episodes, async (view, ep) => {
			const t0 = performance.now();
			const raw = JSON.stringify({ decisions: ep!.oracleDecisions });
			return {
				validation: validateSelectorResponse(raw, view),
				latencyMs: performance.now() - t0,
				completionTokens: null,
			};
		}),
	);
	onlineArms.push(
		await runOnlineLongHorizonSelector(
			"oracle_teacher",
			turns,
			policy,
			async (view, futureMsgs, rawMap) => ({
				decisions: oracleTraceTeacherSelector(view, futureMsgs, rawMap).decisions,
				safetyOverrides: 0,
			}),
			longHorizonEpisodes,
		),
	);

	// Optional Arm 3: Live OpenAI-compatible Runtime #2 small model endpoint
	if (opts?.openAi) {
		const openAiOpts = opts.openAi;
		offlineArms.push(
			await evaluateOfflineSelector(`openai:${openAiOpts.model}`, episodes, async (view) => {
				const res = await runOpenAiSelector(view, openAiOpts);
				return {
					validation: res.validation,
					latencyMs: res.latencyMs,
					completionTokens: res.completionTokens,
				};
			}),
		);
		onlineArms.push(
			await runOnlineLongHorizonSelector(`openai:${openAiOpts.model}`, turns, policy, async (view) => {
				const res = await runOpenAiSelector(view, openAiOpts);
				return {
					decisions: res.validation.decisions,
					safetyOverrides: res.validation.safetyOverrides.length,
				};
			}),
		);
	}

	let sftSummary: SftExportSummary | undefined;
	if (opts?.exportSftPath) {
		sftSummary = exportSftDataset([...episodes, ...longHorizonEpisodes], opts.exportSftPath);
	}

	const failures: string[] = [];
	for (const o of onlineArms) {
		if (o.buriedWarningsPreserved !== o.buriedWarningsTotal) {
			failures.push(`${o.arm}: lost buried warnings (${o.buriedWarningsPreserved}/${o.buriedWarningsTotal})`);
		}
		if (o.exactRecoveryPassed !== o.exactRecoveryTotal) {
			failures.push(`${o.arm}: exact search_history recovery failed (${o.exactRecoveryPassed}/${o.exactRecoveryTotal})`);
		}
		if (o.reFolds !== 0) {
			failures.push(`${o.arm}: CliffCompaction violation (reFolds=${o.reFolds})`);
		}
		if (o.turnsOverHighWatermark !== 0) {
			failures.push(`${o.arm}: exceeded highWatermark on ${o.turnsOverHighWatermark} turns`);
		}
		if (o.kvPrefixReusePct < 85.0) {
			failures.push(`${o.arm}: KV prefix reuse ${o.kvPrefixReusePct}% < 85.0%`);
		}
	}
	if (sftSummary) {
		if (!sftSummary.disjointTaskSplit) failures.push("SFT export train/val task split overlapped");
		if (sftSummary.leakHits !== 0) failures.push(`SFT export detected ${sftSummary.leakHits} leak hits`);
		if (sftSummary.totalRows < 10) failures.push(`SFT export produced too few rows (${sftSummary.totalRows})`);
	}

	return {
		benchmark: "local-agent-stack-selector-v1",
		schemaVersion: SELECTOR_SCHEMA_VERSION,
		ranAt: new Date().toISOString(),
		offlineArms,
		onlineArms,
		...(sftSummary ? { sftSummary } : {}),
		invariantsPassed: failures.length === 0,
		failures,
	};
}

/**
 * End-to-end self-check exercising real Pass 0 + 150-turn corpora, SFT export validation,
 * and a real local loopback OpenAI server with both compliant and adversarial models.
 */

/** Published mixed fold/keep misses: a constant stub length must not leave a foldable tool over the cap. */
export function assertMixedHighWaterGuard(): void {
	const read = (header: string, total: number): string => `${header}\n${"x".repeat(total - header.length - 1)}`;
	const over = (history: ContextHistory, policy: CompactionPolicy): boolean =>
		history.visibleChars() > (policy.highWatermarkChars ?? 96_000) &&
		buildSelectorInputView(history, policy).candidates.length > 0;

	const lark = new ContextHistory();
	lark.append({ role: "system", content: "system" });
	lark.append({ role: "user", content: "task" });
	const h3 = lark.append({ role: "tool", name: "read_file", content: read("a".repeat(100), 800) });
	const h4 = lark.append({ role: "tool", name: "read_file", content: read("b".repeat(100), 800) });
	const larkTail = Array.from({ length: 12 }, (_, i) => `tail-${i}`.length).reduce((s, n) => s + n, 0);
	lark.append({ role: "user", content: "F".repeat(96_632 - larkTail - lark.visibleChars()) });
	for (let i = 0; i < 12; i++) lark.append({ role: "user", content: `tail-${i}` });
	const larkPolicy: CompactionPolicy = { highWatermarkChars: 96_000, lowWatermarkChars: 48_000, pinHeadCount: 2, keepTailMessages: 12, minFoldableChars: 512 };
	if (lark.visibleChars() !== 96_632) throw new Error(`mixed fixture visible ${lark.visibleChars()}`);
	applySelectorDecisions(lark, [
		{ handle: h3, action: "fold", reasonTag: "routine_read" },
		{ handle: h4, action: "keep", reasonTag: "routine_read" },
	], larkPolicy);
	if (over(lark, larkPolicy)) throw new Error(`mixed 800-char reads stayed over the cap at ${lark.visibleChars()}`);

	const tern = new ContextHistory();
	tern.append({ role: "system", content: "system" });
	tern.append({ role: "user", content: "audit." });
	const ternHandles: string[] = [];
	for (let i = 0; i < 10; i++) {
		ternHandles.push(tern.append({ role: "tool", name: "read_file", content: read(`${"p".repeat(155)}/${i}.ts`, 789) }));
	}
	tern.append({ role: "user", content: "ok" });
	const ternPolicy: CompactionPolicy = { highWatermarkChars: 7_274, lowWatermarkChars: 7_264, pinHeadCount: 2, keepTailMessages: 1, minFoldableChars: 512 };
	if (tern.visibleChars() !== 7_904) throw new Error(`narrow fixture visible ${tern.visibleChars()}`);
	applySelectorDecisions(tern, ternHandles.map((handle) => ({ handle, action: "keep" as const, reasonTag: "routine_read" as const })), ternPolicy);
	if (over(tern, ternPolicy)) throw new Error(`narrow all-keep stayed over the cap at ${tern.visibleChars()}`);

	const logs = new ContextHistory();
	logs.append({ role: "system", content: "S" });
	logs.append({ role: "user", content: "U" });
	const pinned: string[] = [];
	for (let i = 0; i < 8; i++) {
		const lines = Array.from({ length: 6 }, (_, k) => `WARNING: buried signal ${i}.${k} ${"detail".repeat(12)} stays on this line`);
		const body = lines.join("\n");
		const content = `${body}\n${"y".repeat(940 - body.length - 1)}`;
		const handle = logs.append({ role: "tool", name: "bash", content });
		logs.pin(handle);
		pinned.push(handle);
	}
	const recovered: string[] = [];
	for (const handle of pinned) {
		const raw = logs.read(handle);
		recovered.push(logs.append({ role: "tool", name: "search_history", content: JSON.stringify({ handle, role: raw.role, content: raw.content }) }));
	}
	for (let i = 0; i < 12; i++) logs.append({ role: "user", content: "t" });
	const oldest = recovered[0]!;
	const chars = (logs.read(oldest).content as string).length;
	const actual = logs.epochFoldSavings(oldest, { includeHeader: false, minFoldableChars: 512 });
	const estimated = Math.max(0, chars - 260);
	if (!(actual > 0 && estimated > actual)) throw new Error(`recovered log marker was not larger than the constant stub`);
	const high = logs.visibleChars() - actual - 1;
	const logPolicy: CompactionPolicy = { highWatermarkChars: high, lowWatermarkChars: Math.max(512, high - 4_000), pinHeadCount: 2, keepTailMessages: 12, minFoldableChars: 512, includeHeader: false };
	applySelectorDecisions(logs, recovered.map((handle, index) => ({ handle, action: index === 0 ? "fold" as const : "keep" as const, reasonTag: "routine_read" as const })), logPolicy);
	if (over(logs, logPolicy)) throw new Error(`recovered warning logs stayed over the cap at ${logs.visibleChars()} > ${high}`);
}

async function runSelfCheck(): Promise<void> {
	assertMixedHighWaterGuard();
	const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "selector-selfcheck-"));
	const sftPath = path.join(tmpDir, "runtime2-sft.jsonl");
	let server: ReturnType<typeof Bun.serve> | null = null;

	try {
		const pass0Records = loadTraceJsonl(DEFAULT_PASS0_TRACE);
		const stressEpisodes = buildStressEpisodes();
		const realEpisodes = buildTraceEpisodes(pass0Records, "pass0_real");
		const allEpisodes = [...realEpisodes, ...stressEpisodes];
		if (realEpisodes.length < 15) {
			throw new Error(`Expected >= 15 real Pass 0 episodes, got ${realEpisodes.length}`);
		}

		// 1. Run core benchmark + SFT export
		const receipt = await runSelectorBenchmark({ exportSftPath: sftPath, turns: 150 });
		if (!receipt.invariantsPassed) {
			throw new Error(`Core benchmark invariants failed: ${receipt.failures.join("; ")}`);
		}
		const fifoOff = receipt.offlineArms.find((a) => a.arm === "fifo_heuristic")!;
		const oracleOff = receipt.offlineArms.find((a) => a.arm === "oracle_teacher")!;
		if (oracleOff.criticalRetentionRecallPct <= fifoOff.criticalRetentionRecallPct) {
			throw new Error(
				`Expected oracle critical retention (${oracleOff.criticalRetentionRecallPct}%) > fifo (${fifoOff.criticalRetentionRecallPct}%)`,
			);
		}
		if ((receipt.sftSummary?.actionCounts.keep ?? 0) < 10 || (receipt.sftSummary?.actionCounts.drop ?? 0) < 10) {
			throw new Error(
				`Expected balanced keep/drop labels (>= 10 each) in SFT export, got keep=${receipt.sftSummary?.actionCounts.keep} drop=${receipt.sftSummary?.actionCounts.drop}`,
			);
		}
		if (oracleOff.agreementWithOraclePct !== 100 || oracleOff.violationCount !== 0 || oracleOff.safetyOverrideCount !== 0) {
			throw new Error(`Oracle self-consistency failed: ${JSON.stringify(oracleOff)}`);
		}

		// Re-read & verify every exported SFT JSONL line
		const sftLines = fs.readFileSync(sftPath, "utf8").trim().split("\n");
		if (sftLines.length !== receipt.sftSummary?.totalRows) {
			throw new Error(`SFT line count mismatch: ${sftLines.length} vs ${receipt.sftSummary?.totalRows}`);
		}
		for (const line of sftLines) {
			const row = JSON.parse(line) as { messages: Array<{ role: string; content: string }> };
			if (row.messages.length !== 3) throw new Error("SFT row must have 3 chat messages");
			const view = JSON.parse(row.messages[1]!.content) as SelectorInputView;
			const check = validateSelectorResponse(row.messages[2]!.content, view);
			if (!check.strictJsonValid || !check.valid || check.safetyOverrides.length > 0) {
				throw new Error(`Exported SFT row failed round-trip validation: ${JSON.stringify(check)}`);
			}
		}

		// 2. Real loopback OpenAI server: compliant arm + adversarial arm
		const oracleByInput = new Map<string, SelectorDecision[]>();
		for (const ep of allEpisodes) {
			oracleByInput.set(JSON.stringify(ep.view), ep.oracleDecisions);
		}
		let adversarialCall = 0;
		let compliantCalls = 0;
		let jsonModeMiss = "";

		server = Bun.serve({
			hostname: "127.0.0.1",
			port: 0,
			async fetch(req) {
				if (new URL(req.url).pathname !== "/v1/chat/completions") {
					return new Response("not found", { status: 404 });
				}
				const payload = (await req.json()) as {
					model: string;
					messages: Array<{ role: string; content: string }>;
					stream?: boolean;
					response_format?: { type?: string };
				};
				const userText = payload.messages[1]?.content ?? "{}";
				const view = JSON.parse(userText) as SelectorInputView;
				const jsonMode = payload.response_format?.type === "json_object";
				if (payload.model === "compliant-runtime2") {
					compliantCalls++;
					if (!jsonMode || payload.stream !== true) {
						jsonModeMiss = "compliant selector request did not ask for a JSON object on a live stream";
					}
				} else if (Object.hasOwn(payload, "response_format")) {
					jsonModeMiss = `${payload.model} sent response_format without JSON mode`;
				}

				if (payload.model === "compliant-runtime2") {
					const gold = oracleByInput.get(userText) ?? heuristicBaselineSelector(view).decisions;
					return Response.json({
						choices: [{ message: { content: JSON.stringify({ decisions: gold }) } }],
						usage: { prompt_tokens: 420, completion_tokens: 96 },
					});
				}

				if (payload.model === "partial-runtime2") {
					const first = view.candidates[0];
					return Response.json({
						choices: [{ message: { content: JSON.stringify({ decisions: first ? [{ handle: first.handle, action: "drop", reasonTag: "broad_dump" }] : [] }) } }],
						usage: { prompt_tokens: 420, completion_tokens: 24 },
					});
				}

				if (payload.model === "adversarial-runtime2") {
					adversarialCall++;
					if (adversarialCall % 3 === 1) {
						// Malformed prose instead of JSON -> must trigger safe deterministic fallback
						return Response.json({
							choices: [{ message: { content: "Sorry, I think you should drop everything!" } }],
							usage: { prompt_tokens: 420, completion_tokens: 18 },
						});
					}
					if (adversarialCall % 3 === 2) {
						// Fenced JSON with hallucinated handle, duplicate handle, and unsafe drop on diagnostics/retractions
						const badDecisions: Array<Record<string, unknown>> = [
							{ handle: "h999", action: "drop", reasonTag: "broad_dump" },
							...view.candidates.map((c) => ({
								handle: c.handle,
								action: "drop",
								reasonTag: "broad_dump",
							})),
						];
						if (view.candidates[0]) {
							badDecisions.push({
								handle: view.candidates[0]!.handle,
								action: "keep",
								reasonTag: "routine_read",
							});
						}
						return Response.json({
							choices: [{ message: { content: "```json\n" + JSON.stringify({ decisions: badDecisions }) + "\n```" } }],
							usage: { prompt_tokens: 420, completion_tokens: 112 },
						});
					}
					return new Response("simulated upstream 500", { status: 500 });
				}

				return new Response("unknown model", { status: 400 });
			},
		});

		const baseUrl = `http://127.0.0.1:${server.port}/v1`;

		// Compliant arm across real + stress episodes + online 150-turn loop
		const compliantOff = await evaluateOfflineSelector("loopback:compliant", allEpisodes, async (view) => {
			const res = await runOpenAiSelector(view, { baseUrl, model: "compliant-runtime2", responseFormatJson: true });
			return { validation: res.validation, latencyMs: res.latencyMs, completionTokens: res.completionTokens };
		});
		if (
			compliantOff.strictJsonRatePct !== 100 ||
			compliantOff.violationCount !== 0 ||
			compliantOff.safetyOverrideCount !== 0 ||
			compliantOff.agreementWithOraclePct !== 100 ||
			compliantOff.meanCompletionTokens !== 96
		) {
			throw new Error(`Compliant loopback arm check failed: ${JSON.stringify(compliantOff)}`);
		}
		if (compliantCalls === 0 || jsonModeMiss) {
			throw new Error(jsonModeMiss || "compliant arm made no request");
		}

		const partialOff = await evaluateOfflineSelector("loopback:partial", allEpisodes, async (view) => {
			const res = await runOpenAiSelector(view, { baseUrl, model: "partial-runtime2" });
			return { validation: res.validation, latencyMs: res.latencyMs, completionTokens: res.completionTokens };
		});
		if (
			partialOff.strictJsonRatePct !== 100 ||
			partialOff.fallbackRatePct !== 100 ||
			partialOff.violationCount === 0 ||
			partialOff.criticalRetentionRecallPct !== fifoOff.criticalRetentionRecallPct ||
			partialOff.agreementWithOraclePct !== fifoOff.agreementWithOraclePct ||
			partialOff.macroF1Pct !== fifoOff.macroF1Pct
		) {
			throw new Error(`Partial-response fallback did not match FIFO: ${JSON.stringify({ partialOff, fifoOff })}`);
		}

		// Adversarial arm across stress + sample episodes + online 150-turn loop
		const advEpisodes = [...stressEpisodes, ...realEpisodes.slice(0, 4)];
		const adversarialOff = await evaluateOfflineSelector("loopback:adversarial", advEpisodes, async (view) => {
			const res = await runOpenAiSelector(view, { baseUrl, model: "adversarial-runtime2" });
			return { validation: res.validation, latencyMs: res.latencyMs, completionTokens: res.completionTokens };
		});
		if (
			adversarialOff.fallbackRatePct !== 66.7 ||
			adversarialOff.violationCount <= 0 ||
			adversarialOff.safetyOverrideCount <= 0
		) {
			throw new Error(`Adversarial loopback arm did not trigger expected guards: ${JSON.stringify(adversarialOff)}`);
		}

		const onlinePolicy = { highWatermarkChars: 96_000, lowWatermarkChars: 48_000, pinHeadCount: 2, keepTailMessages: 12, minFoldableChars: 512 };
		const adversarialOnline = await runOnlineLongHorizonSelector(
			"loopback:adversarial",
			150,
			onlinePolicy,
			async (view) => {
				const res = await runOpenAiSelector(view, { baseUrl, model: "adversarial-runtime2" });
				return {
					decisions: res.validation.decisions,
					safetyOverrides: res.validation.safetyOverrides.length,
				};
			},
		);
		if (
			adversarialOnline.buriedWarningsPreserved !== adversarialOnline.buriedWarningsTotal ||
			adversarialOnline.exactRecoveryPassed !== adversarialOnline.exactRecoveryTotal ||
			adversarialOnline.reFolds !== 0 ||
			adversarialOnline.turnsOverHighWatermark !== 0 ||
			adversarialOnline.kvPrefixReusePct < 85.0
		) {
			throw new Error(`Adversarial online safety check failed: ${JSON.stringify(adversarialOnline)}`);
		}

		const partialOnline = await runOnlineLongHorizonSelector(
			"loopback:partial",
			150,
			onlinePolicy,
			async (view) => {
				const res = await runOpenAiSelector(view, { baseUrl, model: "partial-runtime2" });
				return {
					decisions: res.validation.decisions,
					safetyOverrides: res.validation.safetyOverrides.length,
				};
			},
		);
		if (
			partialOnline.buriedWarningsPreserved !== partialOnline.buriedWarningsTotal ||
			partialOnline.exactRecoveryPassed !== partialOnline.exactRecoveryTotal ||
			partialOnline.reFolds !== 0 ||
			partialOnline.turnsOverHighWatermark !== 0 ||
			partialOnline.kvPrefixReusePct < 85.0
		) {
			throw new Error(`Partial-response online fallback check failed: ${JSON.stringify(partialOnline)}`);
		}
		if (jsonModeMiss) throw new Error(jsonModeMiss);

		const probeView = allEpisodes[0]?.view;
		if (!probeView) throw new Error("null format probe has no episode");
		jsonModeMiss = "";
		const nullProbe = await fetch(`${baseUrl}/chat/completions`, {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({
				model: "partial-runtime2",
				stream: true,
				response_format: null,
				messages: [
					{ role: "system", content: "null-format probe" },
					{ role: "user", content: JSON.stringify(probeView) },
				],
			}),
		});
		await nullProbe.arrayBuffer();
		if (!nullProbe.ok || !jsonModeMiss.includes("sent response_format")) {
			throw new Error(jsonModeMiss || `explicit null response_format was treated as omitted (status ${nullProbe.status})`);
		}
		jsonModeMiss = "";

		const allKeepOnline = await runOnlineLongHorizonSelector("all_keep", 150, onlinePolicy, async (view) => ({
			decisions: view.candidates.map((c) => ({ handle: c.handle, action: "keep" as const, reasonTag: "routine_read" as const })),
			safetyOverrides: 0,
		}));
		if (
			allKeepOnline.turnsOverHighWatermark !== 0 ||
			allKeepOnline.peakVisibleChars > onlinePolicy.highWatermarkChars ||
			allKeepOnline.buriedWarningsPreserved !== allKeepOnline.buriedWarningsTotal ||
			allKeepOnline.exactRecoveryPassed !== allKeepOnline.exactRecoveryTotal ||
			allKeepOnline.reFolds !== 0 ||
			allKeepOnline.kvPrefixReusePct < 85.0 ||
			allKeepOnline.emergencyDemotions === 0
		) {
			throw new Error(`All-keep high-watermark check failed: ${JSON.stringify(allKeepOnline)}`);
		}

		console.log(
			JSON.stringify(
				{
					selfCheck: "PASS",
					realEpisodes: realEpisodes.length,
					stressEpisodes: stressEpisodes.length,
					fifoCriticalKeepRecallPct: fifoOff.criticalRetentionRecallPct,
					oracleCriticalKeepRecallPct: oracleOff.criticalRetentionRecallPct,
					compliantLoopback: {
						strictJsonRatePct: compliantOff.strictJsonRatePct,
						agreementWithOraclePct: compliantOff.agreementWithOraclePct,
						violationCount: compliantOff.violationCount,
					},
					adversarialLoopback: {
						fallbackRatePct: adversarialOff.fallbackRatePct,
						violationCount: adversarialOff.violationCount,
						safetyOverrideCount: adversarialOff.safetyOverrideCount,
						onlineBuriedWarnings: `${adversarialOnline.buriedWarningsPreserved}/${adversarialOnline.buriedWarningsTotal}`,
						onlineKvPrefixReusePct: adversarialOnline.kvPrefixReusePct,
						onlineReFolds: adversarialOnline.reFolds,
					},
					partialLoopback: {
						fallbackRatePct: partialOff.fallbackRatePct,
						violationCount: partialOff.violationCount,
						criticalRetentionRecallPct: partialOff.criticalRetentionRecallPct,
						fifoCriticalRetentionRecallPct: fifoOff.criticalRetentionRecallPct,
						onlineBuriedWarnings: `${partialOnline.buriedWarningsPreserved}/${partialOnline.buriedWarningsTotal}`,
						onlineKvPrefixReusePct: partialOnline.kvPrefixReusePct,
						onlineReFolds: partialOnline.reFolds,
					},
					allKeepOnline,
					sftSummary: receipt.sftSummary,
				},
				null,
				2,
			),
		);
	} finally {
		server?.stop(true);
		fs.rmSync(tmpDir, { recursive: true, force: true });
	}
}

if (import.meta.main) {
	const args = process.argv.slice(2);
	const opt = (flag: string): string | undefined => {
		const idx = args.indexOf(flag);
		return idx >= 0 ? args[idx + 1] : undefined;
	};

	if (args.includes("--self-check")) {
		await runSelfCheck();
		process.exit(0);
	}

	const baseUrl = opt("--base-url");
	const model = opt("--model");
	if ((baseUrl && !model) || (!baseUrl && model)) {
		console.error("Error: --base-url and --model must be provided together.");
		process.exit(2);
	}
	const maxTokensRaw = opt("--max-tokens");
	const maxTokens = maxTokensRaw === undefined ? undefined : Number(maxTokensRaw);
	if (args.includes("--max-tokens")) {
		if (!baseUrl || !model || maxTokensRaw === undefined || !/^\d+$/.test(maxTokensRaw) ||
			maxTokens === undefined || !Number.isSafeInteger(maxTokens) || maxTokens <= 0) {
			console.error("Error: --max-tokens requires an endpoint and a positive safe integer.");
			process.exit(2);
		}
	}
	const extraRaw = opt("--extra-traces");
	const extraTraces = extraRaw ? extraRaw.split(",").map((s) => s.trim()).filter(Boolean) : [];
	const turns = opt("--turns") ? Number(opt("--turns")) : 150;
	if (!Number.isInteger(turns) || turns < 20) {
		console.error("Error: --turns must be an integer >= 20.");
		process.exit(2);
	}

	const receipt = await runSelectorBenchmark({
		extraTraces,
		exportSftPath: opt("--export-sft"),
		turns,
		...(baseUrl && model
			? {
					openAi: {
						baseUrl,
						model,
						apiKey: opt("--api-key") ?? process.env.OPENAI_API_KEY,
						maxTokens,
						timeoutMs: opt("--timeout-ms") ? Number(opt("--timeout-ms")) : 60_000,
						responseFormatJson: args.includes("--json-mode"),
					},
				}
			: {}),
	});

	const md = formatSelectorBenchmarkMarkdown(receipt);
	const outJson = opt("--out");
	if (outJson) {
		fs.mkdirSync(path.dirname(path.resolve(outJson)), { recursive: true });
		fs.writeFileSync(outJson, JSON.stringify(receipt, null, 2) + "\n", "utf8");
	}
	const outMd = opt("--md");
	if (outMd) {
		fs.mkdirSync(path.dirname(path.resolve(outMd)), { recursive: true });
		fs.writeFileSync(outMd, md, "utf8");
	}

	console.log(md);
	if (!receipt.invariantsPassed) {
		console.error("SELECTOR BENCHMARK INVARIANTS FAILED:", receipt.failures.join("; "));
		process.exit(1);
	}
}
