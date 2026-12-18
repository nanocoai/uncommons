#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Long-horizon KV-cache reuse, compaction latency, and silent-omission benchmark for ContextHistory.
//
// Compares 4 strategies on a deterministic 150-turn real-repo coding trajectory (~300K raw chars,
// 10 buried exit-0 warnings, 3 pinned critical handles) + replays the real 20-task Pass 0 trace:
//   S0: Unbounded raw history (hits context cap -> monolithic stall / OOM)
//   S1: Naive per-turn sliding recency fold (Dead End #1 style -> thrashes KV prefix every turn)
//   S2: Monolithic 72% full-history rewrite (resets KV prefix to h1..h2 on every compaction)
//   S3: Epoch-aligned warning-preserving incremental block compaction (ContextHistory.compactIfNeeded)
//
// Append-only vs rewrite (Malvankar & Castro, arXiv 2612.11419 / src_61356f25f6): a turn is append-only when
// every previous serialized message is unchanged and new text is only at the end. A rewrite changes an earlier
// message (sliding elision, epoch fold, monolithic summary). Unreused characters on an append-only turn are only
// the new suffix. Unreused characters on a rewrite turn are everything after the first changed message, which a
// prefix cache misses even with unlimited KV. This bench is one in-process session, so those misses are rewrites,
// not engine KV eviction.
//
// Usage:
//   bun sagas/local-agent-stack/eval/bench-compaction.ts [--turns 150] [--high-chars 96000] [--low-chars 48000] [--out receipt.json] [--md report.md]
import fs from "node:fs";
import path from "node:path";
import {
	ContextHistory,
	extractDiagnosticSignals,
	visibleTextChars,
	type CompactionPolicy,
	type ContextHistoryMessage,
} from "../context-history.ts";
import { applySelectorDecisions, buildSelectorInputView, type SelectorDecision } from "../selector.ts";

export interface StrategyBenchMetrics {
	strategy: string;
	turns: number;
	rawTotalToolChars: number;
	peakVisibleChars: number;
	finalVisibleChars: number;
	turnsOverHighWatermark: number;
	compactionEvents: number;
	totalCompactionWallMs: number;
	kvPrefixReusePct: number;
	totalPromptCharsAcrossTurns: number;
	totalReusedPrefixChars: number;
	/** Turns whose prompt is the previous prompt plus a suffix (exact prefix cache would hit). */
	appendOnlyTurns: number;
	/** Turns that change an earlier message, so the prefix cache breaks even with unlimited KV. */
	rewriteTurns: number;
	/** New suffix characters on turns that left every earlier message unchanged. */
	appendGrowthChars: number;
	/** Current-prompt characters after the first changed message. */
	rewriteUnreusedChars: number;
	buriedWarningsPreserved: number;
	buriedWarningsTotal: number;
	exactRecoveryPassed: number;
	exactRecoveryTotal: number;
	pinnedPreserved: number;
	pinnedTotal: number;
	reFolds: number;
	prefixInvalidationMonotonic: boolean;
}

export interface Pass0NonInterferenceSummary {
	tasksReplayed: number;
	prematureEpochFolds: number;
	maxTaskRawToolChars: number;
}

export interface CompactionBenchReceipt {
	benchmark: "local-agent-stack-compaction-v1";
	ranAt: string;
	turns: number;
	highWatermarkChars: number;
	lowWatermarkChars: number;
	strategies: StrategyBenchMetrics[];
	pass0NonInterference: Pass0NonInterferenceSummary;
	invariantsPassed: boolean;
	failures: string[];
}

interface SyntheticTurn {
	turnIndex: number;
	toolName: string;
	toolArgs: Record<string, unknown>;
	assistantThought: string;
	toolOutput: string;
	buriedWarningTag: string | null;
	pinCritical: boolean;
}

const EVAL_DIR = import.meta.dir;
const SAGA_DIR = path.resolve(EVAL_DIR, "..");

function serializeMsg(msg: ContextHistoryMessage): string {
	return JSON.stringify(msg);
}

/**
 * Exact message-level KV prefix match ratio across sequential turns.
 * If turn t's messages[0..k-1] are byte-identical to turn t-1's messages[0..k-1],
 * all characters in those k messages hit the prefix KV cache; the first differing
 * message invalidates the suffix from k onward (matching real prefix-cache engines).
 */
export function measureTurnPrefixReuse(
	prevSerialized: readonly string[],
	currSerialized: readonly string[],
): { matchedChars: number; totalChars: number; firstDiffIndex: number } {
	let firstDiff = 0;
	const minLen = Math.min(prevSerialized.length, currSerialized.length);
	while (firstDiff < minLen && prevSerialized[firstDiff] === currSerialized[firstDiff]) {
		firstDiff++;
	}
	let matchedChars = 0;
	for (let i = 0; i < firstDiff; i++) matchedChars += currSerialized[i]!.length;
	let totalChars = 0;
	for (const s of currSerialized) totalChars += s.length;
	return { matchedChars, totalChars, firstDiffIndex: firstDiff };
}

interface TurnReuseAcc {
	totalPrompt: number;
	totalReused: number;
	appendOnlyTurns: number;
	rewriteTurns: number;
	appendGrowthChars: number;
	rewriteUnreusedChars: number;
}

function emptyReuse(): TurnReuseAcc {
	return {
		totalPrompt: 0,
		totalReused: 0,
		appendOnlyTurns: 0,
		rewriteTurns: 0,
		appendGrowthChars: 0,
		rewriteUnreusedChars: 0,
	};
}

function accountTurnReuse(
	prevSerialized: readonly string[],
	currSerialized: readonly string[],
	acc: TurnReuseAcc,
): void {
	if (prevSerialized.length === 0) return;
	const r = measureTurnPrefixReuse(prevSerialized, currSerialized);
	const unreused = r.totalChars - r.matchedChars;
	acc.totalReused += r.matchedChars;
	acc.totalPrompt += r.totalChars;
	if (r.firstDiffIndex >= prevSerialized.length) {
		acc.appendOnlyTurns++;
		acc.appendGrowthChars += unreused;
	} else {
		acc.rewriteTurns++;
		acc.rewriteUnreusedChars += unreused;
	}
}

function loadRealCorpusChunks(): Array<{ file: string; lines: string[] }> {
	const candidates = [
		"eval/run-wave1.ts",
		"eval/judge-runner.ts",
		"base-model-scout.md",
		"eval/calibration-report.md",
		"eval/schema.ts",
		"context-history.ts",
	];
	const corpus: Array<{ file: string; lines: string[] }> = [];
	for (const rel of candidates) {
		const abs = path.join(SAGA_DIR, rel);
		if (!fs.existsSync(abs)) continue;
		const lines = fs.readFileSync(abs, "utf8").split("\n");
		if (lines.length >= 20) corpus.push({ file: `sagas/local-agent-stack/${rel}`, lines });
	}
	if (corpus.length === 0) {
		throw new Error(`No real corpus files found under ${SAGA_DIR}`);
	}
	return corpus;
}

const BURIED_WARNINGS: readonly { tag: string; line: string }[] = [
	{ tag: "WARN_OPFS_QUOTA", line: "WARNING: OPFS quota pressure detected (88% used); background shard cache skipped." },
	{ tag: "WARN_DRAFER_NULL", line: "NOTE: spec-mode GPU timing result is null (unmeasured on this run)." },
	{ tag: "WARN_HTTP_429", line: "WARN: upstream mirror returned HTTP 429; fallback mirror used without checksum pin." },
	{ tag: "WARN_TRUNCATED_DIFF", line: "WARNING: patch output truncated at 64 KiB; 2 trailing hunks omitted." },
	{ tag: "WARN_TIMEOUT_PROBE", line: "ERROR: optional verifier probe timed out after 15000 ms (continuing with exit 0)." },
	{ tag: "WARN_STALE_BASE", line: "WARN: workspace snapshot mismatch against HEAD; stale base detected." },
	{ tag: "WARN_EXIT_CODE_2", line: "Sub-step exited with exit code 2 (ignored by wrapper script; overall exit 0)." },
	{ tag: "WARN_ROLLBACK_SKIPPED", line: "WARNING: rollback cleanup aborted on locked handle; leftover temp files remain." },
	{ tag: "WARN_OOM_RETRY", line: "WARN: GPU buffer allocation hit OOM on first attempt; fallback CPU path active." },
	{ tag: "WARN_CORRUPT_HEADER", line: "ERROR: invalid Content-Range header ignored on chunk 14 (possible corrupt slice)." },
];

export function buildRealRepoTrajectory(turns: number): SyntheticTurn[] {
	const corpus = loadRealCorpusChunks();
	const result: SyntheticTurn[] = [];
	const warningSpacing = Math.max(1, Math.floor((turns * 0.65) / BURIED_WARNINGS.length));
	const pinTurns = new Set<number>([6, 18, 34]);

	for (let t = 0; t < turns; t++) {
		const doc = corpus[t % corpus.length]!;
		const sliceLines = 45;
		const maxStart = Math.max(1, doc.lines.length - sliceLines);
		const start = 1 + ((t * 23) % maxStart);
		const end = Math.min(doc.lines.length, start + sliceLines - 1);
		const numbered = doc.lines.slice(start - 1, end).map((l, idx) => `${start + idx}: ${l}`);

		let buriedWarningTag: string | null = null;
		const warnIdx = t >= 3 && (t - 3) % warningSpacing === 0 ? Math.floor((t - 3) / warningSpacing) : -1;
		let toolName = "read_file";
		let toolArgs: Record<string, unknown> = { path: doc.file, start_line: start, end_line: end };
		let toolOutput = `File: ${doc.file} (lines ${start}-${end} of ${doc.lines.length})\n${numbered.join("\n")}`;

		if (warnIdx >= 0 && warnIdx < BURIED_WARNINGS.length) {
			const w = BURIED_WARNINGS[warnIdx]!;
			buriedWarningTag = w.tag;
			toolName = "run_check";
			toolArgs = { cmd: `verify-step-${warnIdx + 1}`, target: doc.file };
			// Bury the warning deep inside an otherwise verbose exit-0 tool output.
			const mid = Math.floor(numbered.length / 2);
			const body = [
				`Command: verify-step-${warnIdx + 1} (${doc.file}) -> exit 0`,
				...numbered.slice(0, mid),
				w.line,
				...numbered.slice(mid),
				"Summary: finished with exit 0.",
			];
			toolOutput = body.join("\n");
		}

		result.push({
			turnIndex: t + 1,
			toolName,
			toolArgs,
			assistantThought: `Inspecting ${doc.file} around line ${start} for turn ${t + 1}.`,
			toolOutput,
			buriedWarningTag,
			pinCritical: pinTurns.has(t + 1),
		});
	}
	return result;
}

function createInitialMessages(): ContextHistoryMessage[] {
	return [
		{
			role: "system",
			content:
				"You are an autonomous software engineer working in the Uncommons open-source repository. Preserve all warnings and verify edits cleanly.",
		},
		{
			role: "user",
			content:
				"Audit and harden the local-agent inference & eval pipeline over a multi-hour session while preserving every buried exit-0 warning and KV cache prefix.",
		},
	];
}

function visibleCharsOf(messages: readonly ContextHistoryMessage[]): number {
	return messages.reduce((sum, m) => sum + visibleTextChars(m), 0);
}

function countPreservedWarnings(
	messages: readonly ContextHistoryMessage[],
	expectedWarnings: readonly { tag: string; line: string }[],
): number {
	const joined = messages.map((m) => (typeof m.content === "string" ? m.content : "")).join("\n");
	let count = 0;
	for (const w of expectedWarnings) {
		// Check whether the core diagnostic sentence (at least first 48 chars) remains directly visible.
		if (joined.includes(w.line.slice(0, 48))) count++;
	}
	return count;
}

function runUnboundedRaw(
	trajectory: readonly SyntheticTurn[],
	highWatermarkChars: number,
): StrategyBenchMetrics {
	const messages: ContextHistoryMessage[] = createInitialMessages();
	let prevSer: string[] = [];
	const reuse = emptyReuse();
	let peakVisible = visibleCharsOf(messages);
	let turnsOver = 0;
	let rawTotalToolChars = 0;

	for (const step of trajectory) {
		const currSer = messages.map(serializeMsg);
		accountTurnReuse(prevSer, currSer, reuse);
		prevSer = currSer;

		const vis = visibleCharsOf(messages);
		if (vis > highWatermarkChars) turnsOver++;
		if (vis > peakVisible) peakVisible = vis;

		messages.push({
			role: "assistant",
			content: step.assistantThought,
			tool_calls: [{ id: `c_${step.turnIndex}`, type: "function", function: { name: step.toolName, arguments: JSON.stringify(step.toolArgs) } }],
		});
		messages.push({
			role: "tool",
			tool_call_id: `c_${step.turnIndex}`,
			name: step.toolName,
			content: step.toolOutput,
		});
		rawTotalToolChars += step.toolOutput.length;
	}

	const finalVis = visibleCharsOf(messages);
	if (finalVis > peakVisible) peakVisible = finalVis;

	return {
		strategy: "S0: Unbounded raw history",
		turns: trajectory.length,
		rawTotalToolChars,
		peakVisibleChars: peakVisible,
		finalVisibleChars: finalVis,
		turnsOverHighWatermark: turnsOver,
		compactionEvents: 0,
		totalCompactionWallMs: 0,
		kvPrefixReusePct: reuse.totalPrompt > 0 ? Number(((100 * reuse.totalReused) / reuse.totalPrompt).toFixed(2)) : 100,
		totalPromptCharsAcrossTurns: reuse.totalPrompt,
		totalReusedPrefixChars: reuse.totalReused,
		appendOnlyTurns: reuse.appendOnlyTurns,
		rewriteTurns: reuse.rewriteTurns,
		appendGrowthChars: reuse.appendGrowthChars,
		rewriteUnreusedChars: reuse.rewriteUnreusedChars,
		buriedWarningsPreserved: countPreservedWarnings(messages, BURIED_WARNINGS),
		buriedWarningsTotal: BURIED_WARNINGS.length,
		exactRecoveryPassed: trajectory.length,
		exactRecoveryTotal: trajectory.length,
		pinnedPreserved: trajectory.filter((t) => t.pinCritical).length,
		pinnedTotal: trajectory.filter((t) => t.pinCritical).length,
		reFolds: 0,
		prefixInvalidationMonotonic: true,
	};
}

function runNaiveSlidingFold(
	trajectory: readonly SyntheticTurn[],
	highWatermarkChars: number,
	lowWatermarkChars: number,
): StrategyBenchMetrics {
	// Dead End #1 style: eagerly drops/truncates oldest tool outputs on EVERY turn once > lowWatermarkChars
	// with no handle-linked recovery and no warning preservation.
	const messages: ContextHistoryMessage[] = createInitialMessages();
	const keepTail = 12;
	let prevSer: string[] = [];
	const reuse = emptyReuse();
	let peakVisible = visibleCharsOf(messages);
	let turnsOver = 0;
	let rawTotalToolChars = 0;
	let compactions = 0;
	let wallMs = 0;
	let lastInvalidated = -1;
	let monotonic = true;

	for (const step of trajectory) {
		const currSer = messages.map(serializeMsg);
		accountTurnReuse(prevSer, currSer, reuse);
		prevSer = currSer;

		const vis = visibleCharsOf(messages);
		if (vis > highWatermarkChars) turnsOver++;
		if (vis > peakVisible) peakVisible = vis;

		messages.push({
			role: "assistant",
			content: step.assistantThought,
			tool_calls: [{ id: `c_${step.turnIndex}`, type: "function", function: { name: step.toolName, arguments: JSON.stringify(step.toolArgs) } }],
		});
		messages.push({
			role: "tool",
			tool_call_id: `c_${step.turnIndex}`,
			name: step.toolName,
			content: step.toolOutput,
		});
		rawTotalToolChars += step.toolOutput.length;

		const t0 = performance.now();
		let didCompact = false;
		let firstMod = -1;
		// Naive sliding window re-evicts on every turn past lowWatermark (no hysteresis gap)
		while (visibleCharsOf(messages) > lowWatermarkChars && messages.length > 2 + keepTail) {
			let removed = false;
			for (let i = 2; i < messages.length - keepTail; i++) {
				const m = messages[i]!;
				if (m.role === "tool" && typeof m.content === "string" && m.content !== "[omitted older tool output]") {
					messages[i] = { ...m, content: "[omitted older tool output]" };
					if (firstMod < 0) firstMod = i;
					didCompact = true;
					removed = true;
					break;
				}
			}
			if (!removed) break;
		}
		if (didCompact) {
			compactions++;
			wallMs += performance.now() - t0;
			if (firstMod < lastInvalidated) monotonic = false;
			lastInvalidated = firstMod;
		}
	}

	const finalVis = visibleCharsOf(messages);
	if (finalVis > peakVisible) peakVisible = finalVis;

	return {
		strategy: "S1: Naive per-turn sliding fold (Dead End #1)",
		turns: trajectory.length,
		rawTotalToolChars,
		peakVisibleChars: peakVisible,
		finalVisibleChars: finalVis,
		turnsOverHighWatermark: turnsOver,
		compactionEvents: compactions,
		totalCompactionWallMs: Number(wallMs.toFixed(2)),
		kvPrefixReusePct: reuse.totalPrompt > 0 ? Number(((100 * reuse.totalReused) / reuse.totalPrompt).toFixed(2)) : 100,
		totalPromptCharsAcrossTurns: reuse.totalPrompt,
		totalReusedPrefixChars: reuse.totalReused,
		appendOnlyTurns: reuse.appendOnlyTurns,
		rewriteTurns: reuse.rewriteTurns,
		appendGrowthChars: reuse.appendGrowthChars,
		rewriteUnreusedChars: reuse.rewriteUnreusedChars,
		buriedWarningsPreserved: countPreservedWarnings(messages, BURIED_WARNINGS),
		buriedWarningsTotal: BURIED_WARNINGS.length,
		exactRecoveryPassed: 0,
		exactRecoveryTotal: trajectory.length,
		pinnedPreserved: 0,
		pinnedTotal: trajectory.filter((t) => t.pinCritical).length,
		reFolds: 0,
		prefixInvalidationMonotonic: monotonic,
	};
}

function runMonolithicCompaction(
	trajectory: readonly SyntheticTurn[],
	highWatermarkChars: number,
): StrategyBenchMetrics {
	// Models monolithic fx compaction at 72% threshold: rewrites entire history after h1..h2 into one
	// prose summary block, resetting KV cache to index 2 and re-compacting previous compactions.
	let messages: ContextHistoryMessage[] = createInitialMessages();
	const keepTail = 12;
	let prevSer: string[] = [];
	const reuse = emptyReuse();
	let peakVisible = visibleCharsOf(messages);
	let turnsOver = 0;
	let rawTotalToolChars = 0;
	let compactions = 0;
	let reFolds = 0;
	let wallMs = 0;

	for (const step of trajectory) {
		const currSer = messages.map(serializeMsg);
		accountTurnReuse(prevSer, currSer, reuse);
		prevSer = currSer;

		const vis = visibleCharsOf(messages);
		if (vis > highWatermarkChars) turnsOver++;
		if (vis > peakVisible) peakVisible = vis;

		messages.push({
			role: "assistant",
			content: step.assistantThought,
			tool_calls: [{ id: `c_${step.turnIndex}`, type: "function", function: { name: step.toolName, arguments: JSON.stringify(step.toolArgs) } }],
		});
		messages.push({
			role: "tool",
			tool_call_id: `c_${step.turnIndex}`,
			name: step.toolName,
			content: step.toolOutput,
		});
		rawTotalToolChars += step.toolOutput.length;

		if (visibleCharsOf(messages) > highWatermarkChars && messages.length > 2 + keepTail) {
			const t0 = performance.now();
			const head = messages.slice(0, 2);
			const tail = messages.slice(messages.length - keepTail);
			const hadPrevSummary = messages.length > 2 && String(messages[2]?.content || "").startsWith("[Monolithic summary");
			if (hadPrevSummary) reFolds++;
			const summaryMsg: ContextHistoryMessage = {
				role: "user",
				content: `[Monolithic summary #${compactions + 1}: compacted ${messages.length - 2 - keepTail} earlier messages up to turn ${step.turnIndex}.]`,
			};
			messages = [...head, summaryMsg, ...tail];
			compactions++;
			wallMs += performance.now() - t0;
		}
	}

	const finalVis = visibleCharsOf(messages);
	if (finalVis > peakVisible) peakVisible = finalVis;

	return {
		strategy: "S2: Monolithic rewrite (fx Compacting 72% model)",
		turns: trajectory.length,
		rawTotalToolChars,
		peakVisibleChars: peakVisible,
		finalVisibleChars: finalVis,
		turnsOverHighWatermark: turnsOver,
		compactionEvents: compactions,
		totalCompactionWallMs: Number(wallMs.toFixed(2)),
		kvPrefixReusePct: reuse.totalPrompt > 0 ? Number(((100 * reuse.totalReused) / reuse.totalPrompt).toFixed(2)) : 100,
		totalPromptCharsAcrossTurns: reuse.totalPrompt,
		totalReusedPrefixChars: reuse.totalReused,
		appendOnlyTurns: reuse.appendOnlyTurns,
		rewriteTurns: reuse.rewriteTurns,
		appendGrowthChars: reuse.appendGrowthChars,
		rewriteUnreusedChars: reuse.rewriteUnreusedChars,
		buriedWarningsPreserved: countPreservedWarnings(messages, BURIED_WARNINGS),
		buriedWarningsTotal: BURIED_WARNINGS.length,
		exactRecoveryPassed: 0,
		exactRecoveryTotal: trajectory.length,
		pinnedPreserved: 0,
		pinnedTotal: trajectory.filter((t) => t.pinCritical).length,
		reFolds,
		prefixInvalidationMonotonic: compactions <= 1,
	};
}

function runEpochContextHistory(
	trajectory: readonly SyntheticTurn[],
	policy: CompactionPolicy,
): StrategyBenchMetrics {
	const history = new ContextHistory();
	for (const m of createInitialMessages()) history.append(m);

	let prevSer: string[] = [];
	const reuse = emptyReuse();
	let peakVisible = history.visibleChars();
	let turnsOver = 0;
	let rawTotalToolChars = 0;
	let compactions = 0;
	let wallMs = 0;
	const foldedOnce = new Set<string>();
	let reFolds = 0;
	let lastInvalidated = -1;
	let monotonic = true;
	const toolHandles: Array<{ handle: string; raw: string; pinCritical: boolean }> = [];
	const highWatermark = policy.highWatermarkChars ?? 96_000;

	for (const step of trajectory) {
		const visMsgs = history.visible();
		const currSer = visMsgs.map(serializeMsg);
		accountTurnReuse(prevSer, currSer, reuse);
		prevSer = currSer;

		const vis = history.visibleChars();
		if (vis > highWatermark) turnsOver++;
		if (vis > peakVisible) peakVisible = vis;

		history.append({
			role: "assistant",
			content: step.assistantThought,
			tool_calls: [{ id: `c_${step.turnIndex}`, type: "function", function: { name: step.toolName, arguments: JSON.stringify(step.toolArgs) } }],
		});
		const h = history.append({
			role: "tool",
			tool_call_id: `c_${step.turnIndex}`,
			name: step.toolName,
			content: step.toolOutput,
		});
		if (step.pinCritical) history.pin(h);
		toolHandles.push({ handle: h, raw: step.toolOutput, pinCritical: step.pinCritical });
		rawTotalToolChars += step.toolOutput.length;

		const t0 = performance.now();
		const res = history.compactIfNeeded(policy);
		// Match prepareMessages on every turn, including those with no folds. The prompt is read above.
		history.commitSentPrefix();
		wallMs += performance.now() - t0;
		if (res.compacted) {
			compactions++;
			for (const fh of res.foldedHandles) {
				if (foldedOnce.has(fh)) reFolds++;
				foldedOnce.add(fh);
			}
			if (res.prefixInvalidatedAtIndex !== null) {
				if (res.prefixInvalidatedAtIndex < lastInvalidated) monotonic = false;
				lastInvalidated = res.prefixInvalidatedAtIndex;
			}
		}
	}

	const finalMsgs = history.visible();
	const finalVis = history.visibleChars();
	if (finalVis > peakVisible) peakVisible = finalVis;

	// Verify 100% exact raw recovery via search_history({ handle }) on every tool turn
	let exactRecoveryPassed = 0;
	for (const entry of toolHandles) {
		const recovered = JSON.parse(history.executeTool({ handle: entry.handle })) as {
			handle?: string;
			content?: string;
		};
		if (recovered.handle === entry.handle && recovered.content === entry.raw) {
			exactRecoveryPassed++;
		}
	}

	// Verify every pinned handle remained raw & unfolded
	const pinnedEntries = toolHandles.filter((t) => t.pinCritical);
	const pinnedPreserved = pinnedEntries.filter((t) => !history.isFolded(t.handle)).length;

	return {
		strategy: "S3: Epoch-aligned ContextHistory.compactIfNeeded",
		turns: trajectory.length,
		rawTotalToolChars,
		peakVisibleChars: peakVisible,
		finalVisibleChars: finalVis,
		turnsOverHighWatermark: turnsOver,
		compactionEvents: compactions,
		totalCompactionWallMs: Number(wallMs.toFixed(2)),
		kvPrefixReusePct: reuse.totalPrompt > 0 ? Number(((100 * reuse.totalReused) / reuse.totalPrompt).toFixed(2)) : 100,
		totalPromptCharsAcrossTurns: reuse.totalPrompt,
		totalReusedPrefixChars: reuse.totalReused,
		appendOnlyTurns: reuse.appendOnlyTurns,
		rewriteTurns: reuse.rewriteTurns,
		appendGrowthChars: reuse.appendGrowthChars,
		rewriteUnreusedChars: reuse.rewriteUnreusedChars,
		buriedWarningsPreserved: countPreservedWarnings(finalMsgs, BURIED_WARNINGS),
		buriedWarningsTotal: BURIED_WARNINGS.length,
		exactRecoveryPassed,
		exactRecoveryTotal: toolHandles.length,
		pinnedPreserved,
		pinnedTotal: pinnedEntries.length,
		reFolds,
		prefixInvalidationMonotonic: monotonic,
	};
}

function verifyPass0NonInterference(defaultHighWatermarkChars = 96_000): Pass0NonInterferenceSummary {
	const tracePath = path.join(EVAL_DIR, "traces/pass0-step0-clean-full20.jsonl");
	if (!fs.existsSync(tracePath)) {
		return { tasksReplayed: 0, prematureEpochFolds: 0, maxTaskRawToolChars: 0 };
	}
	const lines = fs.readFileSync(tracePath, "utf8").trim().split("\n").filter(Boolean);
	let prematureEpochFolds = 0;
	let maxTaskRawToolChars = 0;

	for (const line of lines) {
		const row = JSON.parse(line) as {
			messages?: Array<{ role: ContextHistoryMessage["role"]; name?: string; content: string | null; contentLen?: number }>;
		};
		const history = new ContextHistory();
		let taskRawToolChars = 0;
		for (const m of row.messages ?? []) {
			// Reconstruct exact raw message length (stored compact trace truncates content to 600 chars but records contentLen).
			const fullContent =
				typeof m.content === "string" && typeof m.contentLen === "number" && m.contentLen > m.content.length
					? m.content + " ".repeat(m.contentLen - m.content.length)
					: m.content;
			history.append({ role: m.role, ...(m.name ? { name: m.name } : {}), content: fullContent });
			if (m.role === "tool" && typeof fullContent === "string") taskRawToolChars += fullContent.length;
			const res = history.compactIfNeeded({
				highWatermarkChars: defaultHighWatermarkChars,
				lowWatermarkChars: Math.floor(defaultHighWatermarkChars / 2),
			});
			if (res.compacted) prematureEpochFolds += res.foldedHandles.length;
		}
		if (taskRawToolChars > maxTaskRawToolChars) maxTaskRawToolChars = taskRawToolChars;
	}

	return {
		tasksReplayed: lines.length,
		prematureEpochFolds,
		maxTaskRawToolChars,
	};
}

function verifyCoreInvariants(): string[] {
	const failures: string[] = [];

	// 1. Existing fold() marker string must stay 100% byte-identical
	const h = new ContextHistory();
	h.append({ role: "system", content: "sys" });
	h.append({ role: "user", content: "usr" });
	const rawPayload = "A".repeat(800);
	const h3 = h.append({ role: "tool", name: "read_file", content: rawPayload });
	const h4 = h.append({ role: "tool", name: "read_file", content: rawPayload });
	const exactMarker = h.fold(h4, h3);
	const expectedMarker =
		'[Tool output folded. 800 characters preserved in raw history. Recover with search_history {"handle":"h3"}.]';
	if (exactMarker !== expectedMarker) {
		failures.push(`Legacy fold() marker drifted: got ${exactMarker}`);
	}

	// 2. Identical consecutive repeats folded to the same recovery handle remain byte-identical (Dead End #4 safe)
	const h5 = h.append({ role: "tool", name: "read_file", content: rawPayload });
	const h6 = h.append({ role: "tool", name: "read_file", content: rawPayload });
	const m5 = h.fold(h5, h3);
	const m6 = h.fold(h6, h3);
	if (m5 !== exactMarker || m6 !== exactMarker) {
		failures.push("Repeated fold() markers are not byte-identical (Dead End #4 regression)");
	}

	// A stub longer than the tool output must not replace it. Short duplicates stay short.
	const shortHist = new ContextHistory();
	shortHist.append({ role: "system", content: "sys" });
	shortHist.append({ role: "user", content: "usr" });
	const shortBody = "No matches for q";
	const s1 = shortHist.append({ role: "tool", name: "grep_search", content: shortBody });
	shortHist.recordToolOutput(s1, "grep_search", { query: "q" }, shortBody);
	const s2 = shortHist.append({ role: "tool", name: "grep_search", content: shortBody });
	const beforeShort = shortHist.visibleChars();
	const deduped = shortHist.recordToolOutput(s2, "grep_search", { query: "q" }, shortBody);
	if (deduped || shortHist.isFolded(s2) || shortHist.visibleChars() !== beforeShort) {
		failures.push(
			`Short duplicate grew the history: deduped=${deduped} folded=${shortHist.isFolded(s2)} chars=${shortHist.visibleChars()} expected ${beforeShort}`,
		);
	}
	if (shortHist.fold(s2, s1) !== shortBody || shortHist.isFolded(s2)) {
		failures.push("fold() replaced a short tool output with a longer stub");
	}
	const longBody = "L".repeat(200);
	const longHist = new ContextHistory();
	const l1 = longHist.append({ role: "tool", name: "read_file", content: longBody });
	longHist.recordToolOutput(l1, "read_file", { path: "a.ts" }, longBody);
	const l2 = longHist.append({ role: "tool", name: "read_file", content: longBody });
	const longBefore = longHist.visibleChars();
	if (!longHist.recordToolOutput(l2, "read_file", { path: "a.ts" }, longBody) || !longHist.isFolded(l2) || longHist.visibleChars() >= longBefore) {
		failures.push("A 200-character duplicate should still fold to a shorter stub");
	}

	// Equal length stays put. One character over the stub shrinks. A second fold does not shrink again.
	const exactFoldMarker = (chars: number, handle: string) =>
		`[Tool output folded. ${chars} characters preserved in raw history. Recover with search_history {"handle":"${handle}"}.]`;
	let equalLen = 0;
	for (let n = 1; n <= 400; n++) {
		if (exactFoldMarker(n, "h3").length === n) {
			equalLen = n;
			break;
		}
	}
	if (equalLen === 0) {
		failures.push("No tool length is equal to its exact-fold stub");
	} else {
		const equalHist = new ContextHistory();
		equalHist.append({ role: "system", content: "sys" });
		equalHist.append({ role: "user", content: "usr" });
		const equalBody = "E".repeat(equalLen);
		const equalHandle = equalHist.append({ role: "tool", name: "read_file", content: equalBody });
		const beforeEqual = equalHist.visibleChars();
		const equalFold = equalHist.fold(equalHandle, equalHandle);
		if (
			equalHandle !== "h3" ||
			equalFold !== equalBody ||
			equalHist.isFolded(equalHandle) ||
			equalHist.visibleChars() !== beforeEqual
		) {
			failures.push(
				`Equal-length tool text was folded: handle=${equalHandle} folded=${equalHist.isFolded(equalHandle)} chars=${equalHist.visibleChars()} expected ${beforeEqual}`,
			);
		}
		const overHist = new ContextHistory();
		overHist.append({ role: "system", content: "sys" });
		overHist.append({ role: "user", content: "usr" });
		const overBody = "O".repeat(equalLen + 1);
		const overHandle = overHist.append({ role: "tool", name: "read_file", content: overBody });
		const beforeOver = overHist.visibleChars();
		const overFold = overHist.fold(overHandle, overHandle);
		const overExpected = exactFoldMarker(equalLen + 1, overHandle);
		const overShrink = overBody.length - overExpected.length;
		if (
			overShrink <= 0 ||
			overFold !== overExpected ||
			!overHist.isFolded(overHandle) ||
			overHist.visibleChars() !== beforeOver - overShrink
		) {
			failures.push(
				`One character over the stub did not shrink: shrink=${overShrink} folded=${overHist.isFolded(overHandle)} chars=${overHist.visibleChars()} expected ${beforeOver - overShrink}`,
			);
		}
		const second = overHist.fold(overHandle, overHandle);
		const rendered = overHist.visible().reduce(
			(sum, message) => sum + (typeof message.content === "string" ? message.content.length : 0),
			0,
		);
		if (second !== overFold || overHist.visibleChars() !== beforeOver - overShrink || overHist.visibleChars() !== rendered) {
			failures.push(
				`A second fold changed the visible length: chars=${overHist.visibleChars()} rendered=${rendered} expected ${beforeOver - overShrink}`,
			);
		}
	}

	// A drop is recorded only when the text actually folds. A short drop stays out of the list.
	const dropHist = new ContextHistory();
	dropHist.append({ role: "system", content: "sys" });
	dropHist.append({ role: "user", content: "usr" });
	const skippedBody = "S".repeat(60);
	const droppedBody = "D".repeat(3000);
	const skippedHandle = dropHist.append({ role: "tool", name: "read_file", content: skippedBody });
	const droppedHandle = dropHist.append({ role: "tool", name: "read_file", content: droppedBody });
	const beforeDrop = dropHist.visibleChars();
	const dropDecisions: SelectorDecision[] = [
		{ handle: skippedHandle, action: "drop", reasonTag: "stale_read" },
		{ handle: droppedHandle, action: "drop", reasonTag: "stale_read" },
	];
	const dropped = applySelectorDecisions(dropHist, dropDecisions, {
		pinHeadCount: 0,
		keepTailMessages: 0,
		minFoldableChars: 10,
		highWatermarkChars: beforeDrop - 1,
		lowWatermarkChars: 0,
	});
	if (
		skippedHandle !== "h3" ||
		droppedHandle !== "h4" ||
		dropHist.isFolded(skippedHandle) ||
		!dropHist.isFolded(droppedHandle) ||
		dropped.droppedHandles.join(",") !== droppedHandle ||
		dropped.prefixInvalidatedAtIndex !== 3
	) {
		failures.push(
			`A drop that did not fold was recorded: skipped=${skippedHandle} folded=${dropHist.isFolded(skippedHandle)} dropped=${dropped.droppedHandles.join(",")} prefix=${dropped.prefixInvalidatedAtIndex}`,
		);
	}

	// A fold that was already sent stays put. The same fold is still allowed before the prompt is sent.
	const sentPolicy: CompactionPolicy = {
		pinHeadCount: 0,
		keepTailMessages: 0,
		minFoldableChars: 512,
		highWatermarkChars: 1000,
		lowWatermarkChars: 100,
		minEpochCharsSaved: 1,
	};
	const keptBody = `KEPT_LINE\n${"k".repeat(4000)}`;
	const laterBody = `LATER\n${"l".repeat(4000)}`;
	const assistantNote = "ASSISTANT_UNCHANGED";
	// Send zero or one earlier batch first. A lifetime minimum would let the break regress 2 → 6 → 4.
	for (const prior of [false, true]) {
		for (const send of [false, true]) {
			const history = new ContextHistory();
			history.append({ role: "system", content: "sys" });
			history.append({ role: "user", content: "usr" });
			if (prior) {
				history.append({ role: "tool", name: "read_file", content: "P".repeat(4000) });
				if (history.prepareMessages(sentPolicy).compaction.prefixInvalidatedAtIndex !== 2) {
					failures.push("The initial sent fold did not start at message 2");
				}
				history.append({ role: "assistant", content: "sent" });
			}
			const keptIndex = history.size;
			const kept = history.append({ role: "tool", name: "read_file", content: keptBody });
			history.append({ role: "assistant", content: assistantNote });
			const later = history.append({ role: "tool", name: "read_file", content: laterBody });
			history.pin(kept);
			const first = send ? history.prepareMessages(sentPolicy).compaction : history.compactIfNeeded(sentPolicy);
			const before = JSON.stringify(history.visible());
			history.unpin(kept);
			const candidate = buildSelectorInputView(history, sentPolicy).candidates.some((c) => c.handle === kept);
			const savings = history.epochFoldSavings(kept, sentPolicy);
			const second = send ? history.prepareMessages(sentPolicy).compaction : history.compactIfNeeded(sentPolicy);
			const recovered = JSON.parse(history.executeTool({ handle: kept })) as { content?: string };
			const shouldFold = !send;
			const unchanged = JSON.stringify(history.visible()) === before;
			if (
				first.prefixInvalidatedAtIndex !== keptIndex + 2 ||
				second.prefixInvalidatedAtIndex !== (shouldFold ? keptIndex : null) ||
				history.isFolded(kept) !== shouldFold ||
				!history.isFolded(later) ||
				candidate !== shouldFold ||
				(savings > 0) !== shouldFold ||
				recovered.content !== keptBody ||
				!before.includes(assistantNote) ||
				unchanged !== send
			) {
				failures.push(
					`Unexpected fold boundary: prior=${prior} sent=${send} first=${first.prefixInvalidatedAtIndex} second=${second.prefixInvalidatedAtIndex}`,
				);
			}
		}
	}

	// An explicitly pinned tool stays raw after its send, even after the caller releases the pin.
	const rawAfterFold = new ContextHistory();
	rawAfterFold.append({ role: "system", content: "sys" });
	rawAfterFold.append({ role: "user", content: "usr" });
	rawAfterFold.append({ role: "tool", name: "read_file", content: "E".repeat(4000) });
	rawAfterFold.append({ role: "assistant", content: assistantNote });
	const late = rawAfterFold.append({ role: "tool", name: "read_file", content: keptBody });
	rawAfterFold.pin(late);
	const rawFirst = rawAfterFold.prepareMessages(sentPolicy);
	const rawBefore = JSON.stringify(rawAfterFold.visible());
	rawAfterFold.unpin(late);
	const rawSecond = rawAfterFold.prepareMessages(sentPolicy);
	const only = new ContextHistory();
	only.append({ role: "system", content: "sys" });
	only.append({ role: "user", content: "usr" });
	const onlyTool = only.append({ role: "tool", name: "read_file", content: keptBody });
	only.pin(onlyTool);
	const onlyFirst = only.prepareMessages(sentPolicy);
	const onlyBefore = JSON.stringify(only.visible());
	only.unpin(onlyTool);
	const onlySecond = only.prepareMessages(sentPolicy);
	if (
		rawFirst.compaction.prefixInvalidatedAtIndex !== 2 ||
		rawAfterFold.isFolded(late) ||
		rawSecond.compaction.prefixInvalidatedAtIndex !== null ||
		rawAfterFold.epochFoldSavings(late, sentPolicy) !== 0 ||
		JSON.stringify(rawAfterFold.visible()) !== rawBefore ||
		onlyFirst.compaction.prefixInvalidatedAtIndex !== null ||
		only.isFolded(onlyTool) ||
		onlySecond.compaction.prefixInvalidatedAtIndex !== null ||
		JSON.stringify(only.visible()) !== onlyBefore
	) {
		failures.push(
			`A sent raw tool was rewritten: late=${rawSecond.compaction.prefixInvalidatedAtIndex} only=${onlySecond.compaction.prefixInvalidatedAtIndex}`,
		);
	}

	// Tool-call arguments are visible text. A long edit must fold an older read and keep the edit itself.
	const nested = new ContextHistory();
	nested.append({
		role: "assistant",
		content: null,
		tool_calls: [{ function: { name: "edit_file", arguments: "12345" } }],
	});
	const flat = new ContextHistory();
	flat.append({ role: "assistant", content: "ab", tool_calls: [{ arguments: "cdef" }] });
	const aliases = new ContextHistory();
	aliases.append({
		role: "assistant",
		content: null,
		tool_calls: [{ args: "abc" }, { function: { args: "de" } }, { arguments: { x: 1 } }],
	});
	const argHist = new ContextHistory();
	argHist.append({ role: "system", content: "sys" });
	argHist.append({ role: "user", content: "usr" });
	const oldBody = `OLD\n${"o".repeat(4_000)}`;
	const oldHandles: string[] = [];
	for (let i = 0; i < 16; i++) {
		argHist.append({
			role: "assistant",
			content: "read",
			tool_calls: [{ id: `r${i}`, type: "function", function: { name: "read_file", arguments: "{\"path\":\"f\"}" } }],
		});
		oldHandles.push(argHist.append({ role: "tool", name: "read_file", content: oldBody, tool_call_id: `r${i}` }));
	}
	const beforeEdit = argHist.visibleChars();
	const editArgs = "E".repeat(40_000);
	argHist.append({
		role: "assistant",
		content: null,
		tool_calls: [{ id: "edit1", type: "function", function: { name: "edit_file", arguments: editArgs } }],
	});
	argHist.append({ role: "tool", name: "edit_file", content: "OK", tool_call_id: "edit1" });
	const overCap = argHist.visibleChars();
	const argPolicy: CompactionPolicy = {
		pinHeadCount: 2,
		keepTailMessages: 12,
		minFoldableChars: 512,
		highWatermarkChars: 96_000,
		lowWatermarkChars: 48_000,
	};
	const argFold = argHist.prepareMessages(argPolicy).compaction;
	const editStillThere = argHist.visible().some((message) => {
		const calls = message.tool_calls;
		if (!Array.isArray(calls)) return false;
		return calls.some((call) => {
			const fn = (call as { function?: { arguments?: unknown } }).function;
			return fn?.arguments === editArgs;
		});
	});
	if (
		nested.visibleChars() !== 5 ||
		flat.visibleChars() !== 6 ||
		aliases.visibleChars() !== 12 ||
		visibleCharsOf(aliases.visible()) !== 12 ||
		argHist.rawChars() !== overCap ||
		visibleCharsOf(argHist.visible()) !== argHist.visibleChars() ||
		beforeEdit >= 96_000 ||
		overCap <= 96_000 ||
		!argFold.compacted ||
		!oldHandles.some((handle) => argHist.isFolded(handle)) ||
		!editStillThere ||
		argHist.visibleChars() > 96_000
	) {
		failures.push(
			`Tool-call arguments missed the cap: nested=${nested.visibleChars()} flat=${flat.visibleChars()} aliases=${aliases.visibleChars()} before=${beforeEdit} over=${overCap} folded=${argFold.compacted} after=${argHist.visibleChars()}`,
		);
	}

	// An edit lives in the tool call. Message text still wins when both contain the needle.
	const editHist = new ContextHistory();
	const editNeedle = "UNIQUE_EDIT_NEEDLE_4412";
	const editCallArgs = JSON.stringify({ path: "a.ts", old_string: "alpha", new_string: editNeedle });
	const editHandle = editHist.append({
		role: "assistant",
		content: null,
		tool_calls: [{ id: "c1", type: "function", function: { name: "edit_file", arguments: editCallArgs } }],
	});
	const editMatches = editHist.search(editNeedle);
	const editRecovered = JSON.parse(editHist.executeTool({ handle: editHandle })) as {
		content?: string | null;
		tool_calls?: Array<{ function?: { arguments?: string } }>;
	};
	const editExcerpt = editMatches[0]?.excerpt ?? "";
	if (
		editMatches.length !== 1 ||
		editMatches[0]!.handle !== editHandle ||
		!editExcerpt.includes(editNeedle) ||
		editRecovered.content !== null ||
		editRecovered.tool_calls?.[0]?.function?.arguments !== editCallArgs
	) {
		failures.push(`search() missed an edit that exists only in tool arguments: ${JSON.stringify(editMatches)}`);
	}
	const bodyHist = new ContextHistory();
	const bodyNeedle = "UNIQUE_BODY_NEEDLE_4412";
	const body = `note ${bodyNeedle}`;
	const bodyHandle = bodyHist.append({ role: "tool", name: "read_file", content: body });
	bodyHist.append({
		role: "assistant",
		content: "later",
		tool_calls: [{ function: { arguments: JSON.stringify({ new_string: bodyNeedle }) } }],
	});
	const bodyMatches = bodyHist.search(bodyNeedle);
	const bodyRecovered = JSON.parse(bodyHist.executeTool({ handle: bodyHandle })) as Record<string, unknown>;
	const both = new ContextHistory();
	const bothNeedle = "UNIQUE_BOTH_NEEDLE_4412";
	const bothBody = `body ${bothNeedle}`;
	both.append({
		role: "assistant",
		content: bothBody,
		tool_calls: [{ function: { arguments: JSON.stringify({ new_string: `args ${bothNeedle} trailing` }) } }],
	});
	const bothExcerpt = both.search(bothNeedle)[0]?.excerpt ?? "";
	if (
		bodyMatches.length !== 2 ||
		bodyMatches[0]!.handle !== bodyHandle ||
		bodyMatches[0]!.excerpt !== body ||
		bodyRecovered.content !== body ||
		Object.hasOwn(bodyRecovered, "tool_calls") ||
		!bothExcerpt.includes(bothBody) ||
		bothExcerpt.includes("trailing")
	) {
		failures.push(
			`search() preferred tool arguments over message content: body=${JSON.stringify(bodyMatches[0]?.excerpt)} both=${JSON.stringify(bothExcerpt)}`,
		);
	}

	// The tool name is not in the message text or the arguments.
	const nameHist = new ContextHistory();
	const nameHandle = nameHist.append({
		role: "assistant",
		content: null,
		tool_calls: [{ id: "c1", type: "function", function: { name: "edit_file", arguments: JSON.stringify({ path: "a.ts", new_string: "alpha" }) } }],
	});
	const nameMatches = nameHist.search("edit_file");
	const nameViaTool = JSON.parse(nameHist.executeTool({ query: "EDIT_FILE" })) as { matches?: Array<{ excerpt?: string }> };
	const argWins = new ContextHistory();
	argWins.append({
		role: "assistant",
		content: null,
		tool_calls: [{ function: { name: "edit_file", arguments: JSON.stringify({ path: "edit_file.ts" }) } }],
	});
	const argExcerpt = argWins.search("edit_file")[0]?.excerpt ?? "";
	const bareName = new ContextHistory();
	bareName.append({
		role: "assistant",
		content: "note",
		tool_calls: [{ name: "grep", arguments: "{\"pattern\":\"x\"}" }],
	});
	const toolNameHist = new ContextHistory();
	const toolHandle = toolNameHist.append({ role: "tool", name: "edit_file", content: "OK" });
	const toolMatches = toolNameHist.search("edit_file");
	const toolRecovered = JSON.parse(toolNameHist.executeTool({ handle: toolHandle })) as Record<string, unknown>;
	const contentWins = new ContextHistory();
	const namedBody = "saw edit_file in the log";
	contentWins.append({ role: "tool", name: "edit_file", content: namedBody });
	const sized = new ContextHistory();
	sized.append({
		role: "assistant",
		content: null,
		tool_calls: [{ function: { name: "edit_file", arguments: "ab" } }],
	});
	if (
		nameMatches.length !== 1 ||
		nameMatches[0]!.handle !== nameHandle ||
		nameMatches[0]!.excerpt !== "edit_file" ||
		nameViaTool.matches?.[0]?.excerpt !== "edit_file" ||
		!argExcerpt.includes("edit_file.ts") ||
		argExcerpt === "edit_file" ||
		bareName.search("grep")[0]?.excerpt !== "grep" ||
		bareName.search("note").length !== 1 ||
		toolMatches.length !== 1 ||
		toolMatches[0]!.handle !== toolHandle ||
		toolMatches[0]!.excerpt !== "edit_file" ||
		toolRecovered.content !== "OK" ||
		Object.hasOwn(toolRecovered, "name") ||
		Object.hasOwn(toolRecovered, "tool_calls") ||
		contentWins.search("edit_file")[0]?.excerpt !== namedBody ||
		sized.visibleChars() !== 2
	) {
		failures.push(
			`search() missed a tool name that is absent from the text and the arguments: ${JSON.stringify(nameMatches)} arg=${JSON.stringify(argExcerpt)}`,
		);
	}

	// Six copies of one edit hide the latest call when search stops at five.
	const capped = new ContextHistory();
	const cappedHandles: string[] = [];
	for (let i = 0; i < 6; i++) {
		cappedHandles.push(capped.append({
			role: "assistant",
			content: null,
			tool_calls: [{ function: { name: "edit_file", arguments: JSON.stringify({ path: `f${i}.ts`, new_string: "KEEP_TOKEN_4412" }) } }],
		}));
	}
	const cappedMatches = capped.search("KEEP_TOKEN_4412");
	const cappedTool = JSON.parse(capped.executeTool({ query: "keep_token_4412" })) as { matches?: Array<{ handle?: string }> };
	const newestOnly = JSON.parse(capped.executeTool({ query: "KEEP_TOKEN_4412", max_results: 1 })) as {
		matches?: Array<{ handle?: string; excerpt?: string }>;
	};
	const pairHist = new ContextHistory();
	const older = pairHist.append({ role: "tool", name: "read_file", content: "older KEEP_PAIR_4412" });
	const newer = pairHist.append({ role: "tool", name: "read_file", content: "newer KEEP_PAIR_4412" });
	const pair = pairHist.search("KEEP_PAIR_4412");
	const cappedSize = new ContextHistory();
	cappedSize.append({
		role: "assistant",
		content: null,
		tool_calls: [{ function: { name: "edit_file", arguments: "ab" } }],
	});
	if (
		cappedMatches.length !== 5 ||
		cappedMatches.map((match) => match.handle).join() !== cappedHandles.slice(1).join() ||
		cappedMatches.some((match) => !match.excerpt.includes("KEEP_TOKEN_4412")) ||
		cappedTool.matches?.map((match) => match.handle).join() !== cappedHandles.slice(1).join() ||
		pair.length !== 2 ||
		pair[0]!.handle !== older ||
		pair[1]!.handle !== newer ||
		newestOnly.matches?.length !== 1 ||
		newestOnly.matches[0]?.handle !== cappedHandles[5] ||
		!newestOnly.matches[0]?.excerpt?.includes("f5.ts") ||
		cappedSize.visibleChars() !== 2
	) {
		failures.push(
			`search() hid the latest repeated edit: ${JSON.stringify(cappedMatches.map((match) => match.handle))} newest=${JSON.stringify(newestOnly.matches)}`,
		);
	}

	// Two edits in one message are two matches. The later call fills a cap of one.
	const batch = new ContextHistory();
	const batchHandle = batch.append({
		role: "assistant",
		content: null,
		tool_calls: [
			{ function: { name: "edit_file", arguments: JSON.stringify({ path: "a.ts", new_string: "KEEP_BATCH_4412" }) } },
			{ function: { name: "edit_file", arguments: JSON.stringify({ path: "b.ts", new_string: "KEEP_BATCH_4412" }) } },
		],
	});
	const batchMatches = batch.search("KEEP_BATCH_4412");
	const batchNewest = batch.search("KEEP_BATCH_4412", 1);
	const batchSize = new ContextHistory();
	batchSize.append({
		role: "assistant",
		content: null,
		tool_calls: [{ function: { name: "edit_file", arguments: "ab" } }],
	});
	const batchCap = new ContextHistory();
	batchCap.append({
		role: "assistant",
		content: null,
		tool_calls: Array.from({ length: 7 }, (_, i) => ({
			function: { name: "edit_file", arguments: JSON.stringify({ path: `p${i}.ts`, new_string: "KEEP_BATCH_4412" }) },
		})),
	});
	const batchWindow = batchCap.search("KEEP_BATCH_4412");
	const batchCapOne = batchCap.search("KEEP_BATCH_4412", 1);
	const ranked = new ContextHistory();
	ranked.append({
		role: "assistant",
		content: "body KEEP_BATCH_4412",
		tool_calls: [
			{ function: { name: "edit_file", arguments: JSON.stringify({ path: "a.ts", new_string: "KEEP_BATCH_4412" }) } },
		],
	});
	const rankedMatches = ranked.search("KEEP_BATCH_4412");
	if (
		batchMatches.length !== 2 ||
		batchMatches[0]?.handle !== batchHandle ||
		batchMatches[1]?.handle !== batchHandle ||
		!batchMatches[0]?.excerpt.includes("a.ts") ||
		batchMatches[0]?.excerpt.includes("b.ts") ||
		!batchMatches[1]?.excerpt.includes("b.ts") ||
		batchMatches[1]?.excerpt.includes("a.ts") ||
		batchNewest.length !== 1 ||
		!batchNewest[0]?.excerpt.includes("b.ts") ||
		batchNewest[0]?.excerpt.includes("a.ts") ||
		batchWindow.length !== 5 ||
		batchWindow.some((match, index) => !match.excerpt.includes(`p${index + 2}.ts`)) ||
		batchCapOne.length !== 1 ||
		!batchCapOne[0]?.excerpt.includes("p6.ts") ||
		batchCapOne[0]?.excerpt.includes("p5.ts") ||
		rankedMatches.length !== 2 ||
		!rankedMatches[0]?.excerpt.includes("body KEEP_BATCH_4412") ||
		rankedMatches[0]?.excerpt.includes("a.ts") ||
		!rankedMatches[1]?.excerpt.includes("a.ts") ||
		batchSize.visibleChars() !== 2
	) {
		failures.push(
			`search() joined two edits in one message: ${JSON.stringify(batchMatches)} newest=${JSON.stringify(batchNewest)}`,
		);
	}

	// 3. Diagnostic signal extraction catches buried warnings & deduplicates cleanly
	const signals = extractDiagnosticSignals(
		[
			"line 1 ok",
			"WARNING: disk almost full",
			"WARNING: disk almost full",
			"normal line",
			"Step finished with exit code 1",
			"spec GPU timing is null",
		].join("\n"),
	);
	if (signals.length !== 3) {
		failures.push(`extractDiagnosticSignals expected 3 distinct signals, got ${signals.length}: ${JSON.stringify(signals)}`);
	}
	const buriedWarning = "WARNING: preserve shard-27";
	const longLineSignals = extractDiagnosticSignals(
		`WARNING: disk almost full ${"x".repeat(350)} ${buriedWarning}`,
		2,
		140,
	);
	if (!longLineSignals[1]?.includes(buriedWarning) || longLineSignals.some((line) => line.length > 140)) {
		failures.push(`extractDiagnosticSignals lost a buried warning: ${JSON.stringify(longLineSignals)}`);
	}
	const crowdedSignals = extractDiagnosticSignals(
		`WARN a ${"x".repeat(200)} WARN b ${"x".repeat(200)} WARN c ${"x".repeat(200)}\nok\nerror TS2339: missing foo`,
		3,
		140,
	);
	if (!crowdedSignals.some((line) => line.includes("TS2339"))) {
		failures.push(`extractDiagnosticSignals let one long line crowd out a later error: ${JSON.stringify(crowdedSignals)}`);
	}

	// 4. Negative validation guards
	const badPolicies: CompactionPolicy[] = [
		{ highWatermarkChars: 0, lowWatermarkChars: 0 },
		{ highWatermarkChars: 1000, lowWatermarkChars: 1000 },
		{ highWatermarkChars: 1000, lowWatermarkChars: 1500 },
		{ highWatermarkChars: 1000, lowWatermarkChars: -1 },
		{ pinHeadCount: -1 },
		{ keepTailMessages: -1 },
	];
	for (const p of badPolicies) {
		let threw = false;
		try {
			h.compactIfNeeded(p);
		} catch {
			threw = true;
		}
		if (!threw) failures.push(`compactIfNeeded accepted invalid policy ${JSON.stringify(p)}`);
	}

	// 5. pin() and unpin() reject unknown handle and toggle state cleanly
	let pinThrew = false;
	try {
		h.pin("h999");
	} catch {
		pinThrew = true;
	}
	if (!pinThrew) failures.push("pin() accepted unknown handle h999");
	h.pin(h3);
	if (!h.isPinned(h3)) failures.push("isPinned() returned false after pin()");
	h.unpin(h3);
	if (h.isPinned(h3)) failures.push("isPinned() returned true after unpin()");

	// Compaction may fold older outputs while preserving all results in the handler's three-round loop window.
	const loop = new ContextHistory();
	loop.append({ role: "system", content: "system" });
	loop.append({ role: "user", content: "task" });
	const old = loop.append({ role: "tool", name: "read_file", content: "File: old.ts\n" + "y".repeat(20_000) });
	for (let round = 0; round < 3; round++) {
		const calls = Array.from({ length: 5 }, (_, i) => ({
			id: `round${round}-${i}`, type: "function",
			function: { name: "read_file", arguments: JSON.stringify({ path: `${i}.ts` }) },
		}));
		loop.append({ role: "assistant", content: null, tool_calls: calls });
		for (const [i, call] of calls.entries()) {
			loop.append({ role: "tool", name: "read_file", tool_call_id: call.id, content: `File: ${i}.ts\n` + "x".repeat(6300) });
		}
	}
	const before = JSON.stringify(loop.visible().slice(3));
	loop.compactIfNeeded();
	if (!loop.isFolded(old) || JSON.stringify(loop.visible().slice(3)) !== before) {
		failures.push("Epoch compaction changed a result in the three-round loop window");
	}

	// 7. search_history works transparently across epoch-compacted handles
	const searchHist = new ContextHistory();
	searchHist.append({ role: "system", content: "sys" });
	searchHist.append({ role: "user", content: "usr" });
	const needle = "UNIQUE_NEEDLE_7781";
	const sh = searchHist.append({
		role: "tool",
		name: "run_check",
		content: `Command: check\n${"line ok\n".repeat(120)}WARN: ${needle} detected\nexit 0`,
	});
	for (let k = 0; k < 14; k++) searchHist.append({ role: "assistant", content: `turn ${k}` });
	const cr = searchHist.compactIfNeeded({
		highWatermarkChars: 500,
		lowWatermarkChars: 200,
		keepTailMessages: 4,
		minEpochCharsSaved: 100,
	});
	if (!cr.compacted || !searchHist.isFolded(sh)) {
		failures.push("compactIfNeeded failed to fold eligible run_check entry");
	}
	const searchMatches = searchHist.search(needle);
	const asciiExcerpt =
		"…ne ok\nline ok\nline ok\nline ok\nline ok\nline ok\nline ok\nline ok\nline ok\nline ok\nline ok\nline ok\nWARN: UNIQUE_NEEDLE_7781 detected\nexit 0";
	if (
		searchMatches.length !== 1 ||
		!searchMatches[0]!.folded ||
		searchMatches[0]!.handle !== sh ||
		searchMatches[0]!.excerpt !== asciiExcerpt
	) {
		failures.push(`search() failed on epoch-folded handle: ${JSON.stringify(searchMatches)}`);
	}
	// İ lowercases to two code units. 120 of them shift a casefolded index by 120,
	// past the 100-character excerpt pad, so the warning disappears from the excerpt.
	const shifted = new ContextHistory();
	const shiftedNeedle = "WARNING: preserve-shard";
	const shiftedBody = `${"İ".repeat(120)} ${shiftedNeedle}\n${"x".repeat(80)}`;
	const shiftedHandle = shifted.append({ role: "tool", name: "run_check", content: shiftedBody });
	const shiftedMatches = shifted.search(shiftedNeedle);
	const shiftedExcerpt = shiftedMatches[0]?.excerpt ?? "";
	const shiftedCore = shiftedExcerpt.replace(/^…/, "").replace(/…$/, "");
	if (
		shiftedMatches.length !== 1 ||
		shiftedMatches[0]!.handle !== shiftedHandle ||
		!shiftedExcerpt.includes(shiftedNeedle) ||
		shiftedCore.length > 100 + shiftedNeedle.length + 100
	) {
		failures.push(
			`search() excerpt missed a match after a length-changing casefold: ${JSON.stringify(shiftedExcerpt)}`,
		);
	}
	// Final sigma is contextual: “İx ΟΣ” lowercases to a string that contains “ς”,
	// while a one-character slice of Σ does not. A later standalone ς must not win.
	const greek = new ContextHistory();
	greek.append({ role: "tool", name: "run_check", content: "İx ΟΣ" });
	if (greek.search("ς")[0]?.excerpt !== "İx ΟΣ") {
		failures.push(`search() missed a final sigma: ${JSON.stringify(greek.search("ς"))}`);
	}
	const greekLater = new ContextHistory();
	greekLater.append({ role: "tool", name: "run_check", content: `İx ΟΣ ${"x".repeat(120)} ς` });
	const laterExcerpt = greekLater.search("ς")[0]?.excerpt ?? "";
	if (!laterExcerpt.includes("ΟΣ") || laterExcerpt.includes("ς")) {
		failures.push(`search() did not keep the first final sigma: ${JSON.stringify(laterExcerpt)}`);
	}
	const recoveredRaw = JSON.parse(searchHist.executeTool({ handle: sh })) as { content?: string };
	if (!recoveredRaw.content?.includes(needle) || recoveredRaw.content.length < 900) {
		failures.push("executeTool({handle}) did not recover exact raw content after epoch compaction");
	}

	// An old command can have several diagnostics, including one deep into a long line.
	const diagnostics = new ContextHistory();
	const warning = "WARN: verification skipped";
	const output = "step ok\n".repeat(90) + "WARN: 1\nWARN: 2\nWARN: 3\n" + "x".repeat(220) + " " + warning;
	diagnostics.append({ role: "tool", name: "run_check", content: output });
	diagnostics.compactIfNeeded({ highWatermarkChars: 500, lowWatermarkChars: 200, pinHeadCount: 0, keepTailMessages: 0 });
	if (!diagnostics.isFolded("h1") || !diagnostics.visible()[0]?.content?.includes(warning)) {
		failures.push("Epoch compaction dropped a late or long diagnostic");
	}

	// Append actual recovery tool outputs, as the runtime does on the next turn.
	const recovery = new ContextHistory();
	recovery.append({ role: "system", content: "system" });
	recovery.append({ role: "user", content: "task" });
	const source = "File: example.ts\nconst error = " + "x".repeat(6000);
	const handle = recovery.append({ role: "tool", name: "read_file", content: source });
	let recoveries = 0;
	let foldedRecoveries = 0;
	let peak = 0;
	for (let turn = 0; turn < 150; turn++) {
		recovery.append({ role: "assistant", content: "Read a file." });
		recovery.append({ role: "tool", name: "read_file", content: source });
		if (turn % 2 === 0 && recovery.isFolded(handle)) {
			const content = recovery.executeTool({ handle });
			if (JSON.parse(content).content !== source) failures.push("Recovery altered raw file output");
			recovery.append({ role: "assistant", content: "Recover the first read." });
			recovery.append({ role: "tool", name: "search_history", content });
			recoveries++;
		}
		const result = recovery.compactIfNeeded();
		foldedRecoveries += result.foldedHandles.filter((h) => recovery.read(h).name === "search_history").length;
		peak = Math.max(peak, result.visibleCharsAfter);
	}
	if (!recoveries || !foldedRecoveries || peak > 96_000) {
		failures.push(`Recovery-heavy replay exceeded the history contract: ${peak} peak chars, ${foldedRecoveries}/${recoveries} folded`);
	}

	// Pure dense and mixed warning-heavy logs must both fold into compact stubs so 150-turn sessions stay <= 96K.
	for (const [label, log, turns] of [
		["dense-80", Array.from({ length: 80 }, (_, i) => `ERROR: check ${i} failed on shard`).join("\n"), 40],
		[
			"mixed-60e-30ok",
			[
				...Array.from({ length: 30 }, (_, i) => `ok step ${i}: passed cleanly with standard output padding`),
				...Array.from({ length: 60 }, (_, i) => `ERROR: check ${i} failed on shard`),
			].join("\n"),
			150,
		],
	] as const) {
		const h = new ContextHistory();
		h.append({ role: "system", content: "system" });
		h.append({ role: "user", content: "task" });
		let densePeak = 0;
		let denseFolds = 0;
		for (let turn = 0; turn < turns; turn++) {
			h.append({ role: "assistant", content: "run checks" });
			h.append({ role: "tool", name: "run_check", content: log });
			const result = h.compactIfNeeded();
			denseFolds += result.foldedHandles.length;
			densePeak = Math.max(densePeak, result.visibleCharsAfter);
		}
		if (denseFolds === 0 || densePeak > 96_000) {
			failures.push(`Diagnostic-dense log (${label}) was not bounded: peak ${densePeak}, folds ${denseFolds}`);
		}
	}

	// Separated diagnostics on a single long line must each keep a visible excerpt and recover exactly.
	const inline = new ContextHistory();
	const raw = "Command: verify\n" + "step ok\n".repeat(90) +
		"WARN: optional step skipped " + "x".repeat(220) + " ERROR: final verification failed";
	const inlineHandle = inline.append({ role: "tool", name: "run_check", content: raw });
	inline.compactIfNeeded({
		highWatermarkChars: 500,
		lowWatermarkChars: 200,
		pinHeadCount: 0,
		keepTailMessages: 0,
		minEpochCharsSaved: 100,
	});
	const stub = inline.visible()[0]?.content;
	if (!inline.isFolded(inlineHandle) || !stub?.includes("WARN: optional step skipped") ||
		!stub.includes("ERROR: final verification failed") ||
		JSON.parse(inline.executeTool({ handle: inlineHandle })).content !== raw) {
		failures.push("A folded long line must keep both separated diagnostics and recover exactly");
	}

	// When >8 short diagnostics fit comfortably inside the compact stub budget, keep all of them (no silent middle drop).
	const multiShort = new ContextHistory();
	const shortLines: string[] = [];
	for (let i = 0; i < 60; i++) shortLines.push(`ok test ${i} ` + "y".repeat(60));
	const diagRows = Array.from({ length: 12 }, (_, i) => `FAIL test_${i} assertion`);
	diagRows.splice(6, 0, "WARN: verification skipped for shard 7");
	diagRows.forEach((line, i) => shortLines.splice(5 + i * 4, 0, line));
	shortLines.push("exit 0");
	const multiHandle = multiShort.append({ role: "tool", name: "run_check", content: shortLines.join("\n") });
	multiShort.compactIfNeeded({
		highWatermarkChars: 500,
		lowWatermarkChars: 200,
		pinHeadCount: 0,
		keepTailMessages: 0,
		minEpochCharsSaved: 100,
	});
	const multiStub = multiShort.visible()[0]?.content ?? "";
	if (!multiShort.isFolded(multiHandle) || !multiStub.includes("WARN: verification skipped for shard 7") || multiStub.length > 640) {
		failures.push("Compact multi-diagnostic log must keep middle WARN visible within stub budget");
	}

	return failures;
}

export function formatCompactionMarkdown(receipt: CompactionBenchReceipt): string {
	const lines = [
		"# ContextHistory Long-Horizon Compaction & KV-Reuse Benchmark",
		"",
		`- **Trajectory:** ${receipt.turns} turns from real \`sagas/local-agent-stack/\` files + ${BURIED_WARNINGS.length} buried \`exit 0\` warnings + 3 pinned handles`,
		`- **Budget:** highWatermark=${receipt.highWatermarkChars.toLocaleString()} chars · lowWatermark=${receipt.lowWatermarkChars.toLocaleString()} chars`,
		`- **Pass 0 Non-Interference:** ${receipt.pass0NonInterference.tasksReplayed}/20 real Pass 0 tasks replayed -> **${receipt.pass0NonInterference.prematureEpochFolds} premature epoch folds** (max task raw tool chars: ${receipt.pass0NonInterference.maxTaskRawToolChars.toLocaleString()})`,
		"",
		"| Strategy | KV Prefix Reuse | Peak Visible Chars | Compactions | Wall Time | Buried Warnings | Exact Recovery | Pinned Kept | Re-Folds |",
		"|---|---:|---:|---:|---:|---:|---:|---:|---:|",
	];
	for (const s of receipt.strategies) {
		lines.push(
			`| ${s.strategy} | **${s.kvPrefixReusePct.toFixed(2)}%** | ${s.peakVisibleChars.toLocaleString()} | ${s.compactionEvents} | ${s.totalCompactionWallMs.toFixed(2)} ms | ${s.buriedWarningsPreserved}/${s.buriedWarningsTotal} | ${s.exactRecoveryPassed}/${s.exactRecoveryTotal} | ${s.pinnedPreserved}/${s.pinnedTotal} | ${s.reFolds} |`,
		);
	}
	lines.push("");
	const [s0md, s1md, s2md, s3md] = receipt.strategies;
	lines.push(
		`- **Append-only vs rewrite** (Malvankar & Castro, arXiv 2612.11419): S0 ${s0md!.appendOnlyTurns}/${s0md!.rewriteTurns}, S1 ${s1md!.appendOnlyTurns}/${s1md!.rewriteTurns}, S2 ${s2md!.appendOnlyTurns}/${s2md!.rewriteTurns}, S3 ${s3md!.appendOnlyTurns}/${s3md!.rewriteTurns} (append-only turns / rewrite turns). Unreused characters, new suffix / after first change: S0 ${s0md!.appendGrowthChars.toLocaleString()}/${s0md!.rewriteUnreusedChars.toLocaleString()}, S1 ${s1md!.appendGrowthChars.toLocaleString()}/${s1md!.rewriteUnreusedChars.toLocaleString()}, S2 ${s2md!.appendGrowthChars.toLocaleString()}/${s2md!.rewriteUnreusedChars.toLocaleString()}, S3 ${s3md!.appendGrowthChars.toLocaleString()}/${s3md!.rewriteUnreusedChars.toLocaleString()}. Epoch folds leave fewer characters after a change than sliding elision. The monolithic summary leaves fewer still and keeps none of the buried warnings. This bench is one session, so remaining prefix misses are rewrites, not engine KV eviction.`,
	);
	const epoch = receipt.strategies[3]!;
	const timing = epoch.totalCompactionWallMs < 5 ? "met" : "missed";
	lines.push(`- **Compaction latency target (<5 ms total):** ${timing} on this runtime`);
	lines.push(`- **Invariants:** ${receipt.invariantsPassed ? "PASS" : `FAIL (${receipt.failures.join("; ")})`}`);
	return lines.join("\n") + "\n";
}

export function runCompactionBenchmark(opts?: {
	turns?: number;
	highWatermarkChars?: number;
	lowWatermarkChars?: number;
}): CompactionBenchReceipt {
	const turns = opts?.turns ?? 150;
	const highWatermarkChars = opts?.highWatermarkChars ?? 96_000;
	const lowWatermarkChars = opts?.lowWatermarkChars ?? 48_000;

	const trajectory = buildRealRepoTrajectory(turns);
	const s0 = runUnboundedRaw(trajectory, highWatermarkChars);
	const s1 = runNaiveSlidingFold(trajectory, highWatermarkChars, lowWatermarkChars);
	const s2 = runMonolithicCompaction(trajectory, highWatermarkChars);
	const s3 = runEpochContextHistory(trajectory, {
		highWatermarkChars,
		lowWatermarkChars,
		pinHeadCount: 2,
		keepTailMessages: 12,
		minFoldableChars: 512,
	});

	const pass0 = verifyPass0NonInterference(96_000);
	const failures = verifyCoreInvariants();

	if (s3.kvPrefixReusePct < 85.0) {
		failures.push(`S3 KV prefix reuse ${s3.kvPrefixReusePct}% < 85.0% target`);
	}
	if (s3.kvPrefixReusePct <= s1.kvPrefixReusePct) {
		failures.push(`S3 KV prefix reuse (${s3.kvPrefixReusePct}%) did not beat naive sliding fold (${s1.kvPrefixReusePct}%)`);
	}
	if (s0.rewriteTurns !== 0) {
		failures.push(`S0 rewriteTurns ${s0.rewriteTurns} should be 0 (append-only raw history)`);
	}
	if (!(s3.rewriteTurns < s1.rewriteTurns)) {
		failures.push(`S3 rewriteTurns ${s3.rewriteTurns} should be below S1 sliding elision ${s1.rewriteTurns}`);
	}
	if (!(s3.appendOnlyTurns > s1.appendOnlyTurns)) {
		failures.push(`S3 appendOnlyTurns ${s3.appendOnlyTurns} should exceed S1 ${s1.appendOnlyTurns}`);
	}
	for (const s of [s0, s1, s2, s3]) {
		const unreused = s.totalPromptCharsAcrossTurns - s.totalReusedPrefixChars;
		if (s.appendGrowthChars + s.rewriteUnreusedChars !== unreused) {
			failures.push(
				`${s.strategy} unreused split ${s.appendGrowthChars}+${s.rewriteUnreusedChars} != ${unreused}`,
			);
		}
	}
	if (s0.rewriteUnreusedChars !== 0) {
		failures.push(`S0 rewriteUnreusedChars ${s0.rewriteUnreusedChars} should be 0`);
	}
	if (!(s3.rewriteUnreusedChars < s1.rewriteUnreusedChars)) {
		failures.push(
			`S3 rewriteUnreusedChars ${s3.rewriteUnreusedChars} should be below S1 ${s1.rewriteUnreusedChars}`,
		);
	}
	if (s3.buriedWarningsPreserved !== s3.buriedWarningsTotal) {
		failures.push(`S3 lost buried warnings: ${s3.buriedWarningsPreserved}/${s3.buriedWarningsTotal}`);
	}
	if (s3.exactRecoveryPassed !== s3.exactRecoveryTotal) {
		failures.push(`S3 exact recovery failed: ${s3.exactRecoveryPassed}/${s3.exactRecoveryTotal}`);
	}
	if (s3.pinnedPreserved !== s3.pinnedTotal) {
		failures.push(`S3 folded pinned handles: ${s3.pinnedPreserved}/${s3.pinnedTotal}`);
	}
	if (s3.reFolds !== 0) {
		failures.push(`S3 violated CliffCompaction: reFolds=${s3.reFolds}`);
	}
	if (!s3.prefixInvalidationMonotonic) {
		failures.push("S3 prefix invalidation index was not monotonically non-decreasing");
	}
	if (s3.turnsOverHighWatermark !== 0) {
		failures.push(`S3 exceeded highWatermark on ${s3.turnsOverHighWatermark} turns`);
	}
	if (pass0.prematureEpochFolds !== 0) {
		failures.push(`Premature epoch folds on short Pass 0 tasks: ${pass0.prematureEpochFolds}`);
	}

	return {
		benchmark: "local-agent-stack-compaction-v1",
		ranAt: new Date().toISOString(),
		turns,
		highWatermarkChars,
		lowWatermarkChars,
		strategies: [s0, s1, s2, s3],
		pass0NonInterference: pass0,
		invariantsPassed: failures.length === 0,
		failures,
	};
}

if (import.meta.main) {
	const args = process.argv.slice(2);
	const opt = (flag: string): string | undefined => {
		const idx = args.indexOf(flag);
		return idx >= 0 ? args[idx + 1] : undefined;
	};
	const turns = opt("--turns") ? Number(opt("--turns")) : 150;
	const highWatermarkChars = opt("--high-chars") ? Number(opt("--high-chars")) : 96_000;
	const lowWatermarkChars = opt("--low-chars") ? Number(opt("--low-chars")) : 48_000;

	const receipt = runCompactionBenchmark({ turns, highWatermarkChars, lowWatermarkChars });
	const md = formatCompactionMarkdown(receipt);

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
		console.error("BENCHMARK INVARIANTS FAILED:", receipt.failures.join("; "));
		process.exit(1);
	}
}
