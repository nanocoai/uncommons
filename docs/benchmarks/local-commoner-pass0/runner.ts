#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Local Commoner Pass 0 Benchmark Runner & Oracle Calibrator.
//
// Usage:
//   bun run docs/benchmarks/local-commoner-pass0/runner.ts --calibrate [--only pass0-01,pass0-02]
//   bun run docs/benchmarks/local-commoner-pass0/runner.ts --base-url http://127.0.0.1:8080/v1 --model inkling-2-mini [--out report.json] [--md report.md]
import pass0Manifest from "../../../sagas/local-agent-stack/eval/pass0-tasks.json";
import { adaptPass0, emitBlindPacket } from "../../../sagas/local-agent-stack/eval/judge-runner.ts";
import { parseModelTimeoutFlag, parseSeedFlag, rejectExistingEvalOutputs } from "../../../sagas/local-agent-stack/eval/run-wave1.ts";
import { buildSimpleUnifiedDiff } from "../../../sagas/local-agent-stack/eval/patch-diff.ts";
import type { BlindJudgePacket, CandidateTrace } from "../../../sagas/local-agent-stack/eval/schema.ts";
import fs from "node:fs";
import { createHash } from "node:crypto";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import {
	ContextHistory,
	SEARCH_HISTORY_TOOL,
	parseCompactionPolicyFlags,
	type CompactionPolicy,
	type ContextHistoryMessage,
} from "../../../sagas/local-agent-stack/context-history.ts";
import {
	createSelectorTelemetry,
	maybeRunSelectorEpoch,
	parseSelectorFlags,
	validateSelectorBaseUrl,
	type OpenAiSelectorOptions,
	type SelectorRunTelemetry,
} from "../../../sagas/local-agent-stack/selector.ts";
import {
	EDIT_COMMIT_NUDGE,
	FINAL_REVIEW_FLUSH_PASS0,
	GrepContextCollector,
	formatEditMismatchHint,
	formatEditMultiMatchHint,
} from "../../../sagas/local-agent-stack/nav-aids.ts";
import { clipGrepLine } from "../../../sagas/local-agent-stack/grep-line.ts";
import { chatCompletionShapeError } from "../../../sagas/local-agent-stack/eval/run-wave1.ts";
import { readChatCompletion, withLiveStream } from "../../../sagas/local-agent-stack/eval/sse-chat-completion.ts";
import { looksLikeUnparsedToolCall } from "../../../sagas/local-agent-stack/eval/small-model-preflight.ts";
import {
	classifyFailureAnatomy,
	formatPass0MarkdownReport,
	gradeReviewTriage,
	summarizePass0Run,
	validateHardwareReceipt,
	type BrowserHardwareReceipt,
	type FailureAnatomyClass,
	type Pass0TaskExecutionTrace,
	type Pass0TaskResult,
	type Pass0TaskSpec,
} from "./rubric.ts";

const SUITE_DIR = import.meta.dir;
// --suite <dir> swaps in another tasks.json + oracles.ts pair with the same contract (e.g. the Arm C pool).
let taskSuiteDir = SUITE_DIR;

// --snapshot-api <url>: materialize each commit from GET /api/workspace/bundle.json?sha= instead of
// `git worktree add`, so the suite runs in browser guests with no git checkout.
const SNAPSHOT_ROOT_PREFIX = "snapshot-api:";

function resolveRepoRoot(snapshotApi?: string): string {
	if (snapshotApi) return SNAPSHOT_ROOT_PREFIX + snapshotApi.replace(/\/+$/, "");
	const res = spawnSync("git", ["rev-parse", "--show-toplevel"], {
		cwd: SUITE_DIR,
		encoding: "utf8",
	});
	if (res.status !== 0 || !res.stdout.trim()) {
		throw new Error(`Unable to resolve git repository root: ${res.stderr || ""}`);
	}
	return res.stdout.trim();
}

function loadTasks(onlyFilter: Set<string> | null): Pass0TaskSpec[] {
	const raw = JSON.parse(fs.readFileSync(path.join(taskSuiteDir, "tasks.json"), "utf8")) as Pass0TaskSpec[];
	if (!onlyFilter) return raw;
	return raw.filter((t) => onlyFilter.has(t.id));
}

async function materializeSnapshot(apiBase: string, sha: string, wtDir: string): Promise<void> {
	if (!/^[0-9a-f]{7,40}$/i.test(sha)) throw new Error(`Invalid sha "${sha}"`);
	const resp = await fetch(`${apiBase}/api/workspace/bundle.json?sha=${encodeURIComponent(sha)}`, {
		signal: AbortSignal.timeout(120_000),
	});
	const body = (await resp.json().catch(() => ({}))) as {
		gitCommit?: string;
		files?: Array<{ path?: string; content?: string }>;
		error?: string;
	};
	if (!resp.ok || body.error) throw new Error(`Snapshot ${sha}: HTTP ${resp.status} ${body.error ?? ""}`);
	if (typeof body.gitCommit !== "string" || !/^[0-9a-f]{40}$/i.test(body.gitCommit) ||
		!body.gitCommit.toLowerCase().startsWith(sha.toLowerCase())) {
		throw new Error(`Snapshot ${sha}: got commit ${body.gitCommit}`);
	}
	const files = Array.isArray(body.files) ? body.files : [];
	if (files.length === 0) throw new Error(`Snapshot ${sha}: empty bundle`);
	for (const item of files) {
		if (typeof item?.path !== "string" || typeof item.content !== "string") continue;
		const safe = resolveSafeWorktreePath(wtDir, item.path);
		if (!safe) throw new Error(`Snapshot ${sha}: unsafe path ${item.path}`);
		fs.mkdirSync(path.dirname(safe.abs), { recursive: true });
		fs.writeFileSync(safe.abs, item.content);
	}
}

function withTempWorktree<T>(repoRoot: string, sha: string, fn: (wtDir: string) => Promise<T>): Promise<T> {
	if (repoRoot.startsWith(SNAPSHOT_ROOT_PREFIX)) {
		const snapBase = fs.mkdtempSync(path.join(os.tmpdir(), "uncommons-pass0-snap-"));
		const snapDir = path.join(snapBase, "repo");
		return materializeSnapshot(repoRoot.slice(SNAPSHOT_ROOT_PREFIX.length), sha, snapDir)
			.then(() => fn(snapDir))
			.finally(() => fs.rmSync(snapBase, { recursive: true, force: true }));
	}
	const wtBase = fs.mkdtempSync(path.join(os.tmpdir(), "uncommons-pass0-wt-"));
	const wtDir = path.join(wtBase, "repo");
	const add = spawnSync("git", ["worktree", "add", "--detach", wtDir, sha], {
		cwd: repoRoot,
		encoding: "utf8",
	});
	if (add.status !== 0) {
		fs.rmSync(wtBase, { recursive: true, force: true });
		throw new Error(`git worktree add ${sha} failed: ${add.stderr || add.stdout}`);
	}
	return fn(wtDir).finally(() => {
		spawnSync("git", ["worktree", "remove", "--force", wtDir], { cwd: repoRoot, encoding: "utf8" });
		fs.rmSync(wtBase, { recursive: true, force: true });
	});
}

function runOracleSubprocess(
	wtDir: string,
	oracleId: string,
	timeoutMs = 15_000,
): { passed: boolean; exitCode: number | null; message: string } {
	const res = spawnSync("bun", ["run", path.join(taskSuiteDir, "oracles.ts"), "--worktree", wtDir, "--oracle", oracleId], {
		cwd: wtDir,
		encoding: "utf8",
		timeout: timeoutMs,
	});
	if (res.error && (res.error as NodeJS.ErrnoException).code === "ETIMEDOUT") {
		return { passed: false, exitCode: 124, message: `Oracle timed out after ${timeoutMs} ms` };
	}
	const combined = `${res.stdout || ""}\n${res.stderr || ""}`.trim();
	return {
		passed: res.status === 0,
		exitCode: res.status,
		message: combined.slice(0, 600),
	};
}

function listTrackedFiles(wtDir: string): Set<string> {
	if (!fs.existsSync(path.join(wtDir, ".git"))) {
		// Snapshot workspace: every materialized file is tracked.
		return new Set(
			(fs.readdirSync(wtDir, { recursive: true }) as string[])
				.map((p) => p.replace(/\\/g, "/"))
				.filter((p) => fs.statSync(path.join(wtDir, p)).isFile()),
		);
	}
	const ls = spawnSync("git", ["ls-files", "-z"], { cwd: wtDir, encoding: "utf8" });
	if (ls.status !== 0) return new Set();
	return new Set(ls.stdout.split("\0").filter(Boolean));
}

function resolveSafeWorktreePath(wtDir: string, rawPath: string): { abs: string; rel: string } | null {
	const cleaned = String(rawPath || "").trim().replace(/^\.\//, "");
	if (!cleaned || cleaned.startsWith("/") || cleaned.includes("\0") || cleaned.includes("\\")) return null;
	const abs = path.resolve(wtDir, cleaned);
	const rel = path.relative(wtDir, abs).replace(/\\/g, "/");
	if (!rel || rel.startsWith("..") || path.isAbsolute(rel)) return null;
	return { abs, rel };
}

function checkSyntax(wtDir: string, relFiles: readonly string[]): string[] {
	const errors: string[] = [];
	const transpiler = new Bun.Transpiler({ loader: "ts" });
	for (const rel of relFiles) {
		if (!/\.(?:ts|tsx|mts|js|mjs)$/.test(rel)) continue;
		const abs = path.join(wtDir, rel);
		if (!fs.existsSync(abs)) continue;
		try {
			const code = fs.readFileSync(abs, "utf8");
			transpiler.transformSync(code);
		} catch (err) {
			errors.push(`${rel}: ${err instanceof Error ? err.message : String(err)}`);
		}
	}
	return errors;
}

const FROZEN_EDIT_SYSTEM_PROMPT = [
	"You are an autonomous software engineer working in the Uncommons open-source repository.",
	"Read the target files carefully using your tools before editing.",
	"Make minimal, exact, type-safe edits using edit_file, then verify syntax with check_syntax.",
	"Never invent file paths or APIs that do not exist in the workspace.",
	"When finished, reply with a concise summary of the change and stop calling tools.",
].join(" ");

const FROZEN_REVIEW_SYSTEM_PROMPT = [
	"You are a code reviewer working in the Uncommons open-source repository.",
	"Do not edit any files. Inspect the relevant code using read_file and grep_search.",
	"Verify every file path, symbol name, and line range directly against the file contents.",
	"Submit your final grounded verdict by calling submit_review with exact fields.",
].join(" ");

function buildToolSchemas(mode: Pass0TaskSpec["mode"], editPathKey: "path" | "file_path") {
	const common = [
		{
			type: "function",
			function: {
				name: "read_file",
				description: "Read a slice of lines from a repository file (1-based inclusive line numbers, max 250 lines per call).",
				parameters: {
					type: "object",
					properties: {
						path: { type: "string", description: "Repository-relative file path." },
						start_line: { type: "integer", description: "1-based start line (default 1)." },
						end_line: { type: "integer", description: "1-based end line inclusive (default start_line + 199)." },
					},
					required: ["path"],
				},
			},
		},
		{
			type: "function",
			function: {
				name: "grep_search",
				description: "Search for a literal substring in a repository file or directory. Returns up to 40 matching lines with line numbers.",
				parameters: {
					type: "object",
					properties: {
						query: { type: "string", description: "Exact substring to search for." },
						path: { type: "string", description: "Repository-relative file or directory path." },
					},
					required: ["query", "path"],
				},
			},
		},
		{
			type: "function",
			function: {
				name: "list_files",
				description: "List files under a repository-relative directory (max 80 entries).",
				parameters: {
					type: "object",
					properties: {
						dir: { type: "string", description: "Repository-relative directory path." },
					},
					required: ["dir"],
				},
			},
		},
	];

	if (mode === "edit") {
		return [
			...common,
			{
				type: "function",
				function: {
					name: "edit_file",
					description: "Replace an exact unique substring in a repository file.",
					parameters: {
						type: "object",
						properties: {
							[editPathKey]: { type: "string", description: "Repository-relative file path." },
							old_string: { type: "string", description: "Exact existing text to replace (must appear once)." },
							new_string: { type: "string", description: "Replacement text." },
						},
						required: [editPathKey, "old_string", "new_string"],
					},
				},
			},
			{
				type: "function",
				function: {
					name: "check_syntax",
					description: "Parse and transpile a TypeScript/JavaScript file to verify syntax.",
					parameters: {
						type: "object",
						properties: {
							path: { type: "string", description: "Repository-relative file path." },
						},
						required: ["path"],
					},
				},
			},
		];
	}

	return [
		...common,
		{
			type: "function",
			function: {
				name: "submit_review",
				description: "Submit your final structured code review verdict.",
				parameters: {
					type: "object",
					properties: {
						verdict: { type: "string", enum: ["request_changes", "approve"] },
						file: { type: "string" },
						symbol: { type: "string" },
						line_start: { type: "integer" },
						line_end: { type: "integer" },
						root_cause: { type: "string" },
						concrete_scenario: { type: "string" },
						proposed_fix: { type: "string" },
						referenced_files: { type: "array", items: { type: "string" } },
					},
					required: ["verdict", "file", "symbol", "root_cause", "concrete_scenario", "proposed_fix"],
				},
			},
		},
	];
}

interface ChatMessage {
	role: "system" | "user" | "assistant" | "tool";
	content?: string | null;
	tool_calls?: Array<{
		id: string;
		type: "function";
		function: { name: string; arguments: string };
	}>;
	tool_call_id?: string;
	name?: string;
}

async function runCalibration(repoRoot: string, tasks: readonly Pass0TaskSpec[]): Promise<number> {
	console.log(`[pass0:calibrate] Calibrating ${tasks.length} tasks against base_sha (must FAIL) and reference_sha (must PASS)...`);
	let failures = 0;

	for (const task of tasks) {
		if (task.mode === "edit") {
			if (!task.oracle_id) {
				console.error(`  [ERR] ${task.id}: missing oracle_id`);
				failures += 1;
				continue;
			}
			const baseRes = await withTempWorktree(repoRoot, task.base_sha, async (wt) =>
				runOracleSubprocess(wt, task.oracle_id!),
			);
			const refRes = await withTempWorktree(repoRoot, task.reference_sha, async (wt) =>
				runOracleSubprocess(wt, task.oracle_id!),
			);
			const ok = !baseRes.passed && refRes.passed;
			const statusTag = ok ? "OK  " : "BAD ";
			console.log(
				`  [${statusTag}] ${task.id} (${task.domain}, ${task.difficulty}) | base=${baseRes.passed ? "PASS(bad!)" : "FAIL(ok)"} | ref=${refRes.passed ? "PASS(ok)" : "FAIL(bad!)"}`,
			);
			if (!ok) {
				failures += 1;
				if (baseRes.passed) console.error(`         base_sha unexpectedly passed: ${baseRes.message}`);
				if (!refRes.passed) console.error(`         reference_sha failed: ${refRes.message}`);
			}
		} else {
			// Review-triage grader calibration: verify bad/hallucinated review fails and ground-truth review passes
			const exp = task.review_expected;
			if (!exp) {
				console.error(`  [ERR] ${task.id}: missing review_expected`);
				failures += 1;
				continue;
			}
			const files = await withTempWorktree(repoRoot, task.base_sha, async (wt) => listTrackedFiles(wt));
			const hallucinated = gradeReviewTriage(
				{
					verdict: exp.verdict,
					file: "inference/nonexistent-hallucinated.ts",
					symbol: exp.expected_symbols[0]!,
					root_cause: "invented",
					concrete_scenario: "invented",
					proposed_fix: "invented",
				},
				exp,
				files,
			);
			const grounded = gradeReviewTriage(
				{
					verdict: exp.verdict,
					file: exp.file,
					symbol: exp.expected_symbols[0]!,
					line_start: exp.line_window[0],
					line_end: exp.line_window[1],
					root_cause: exp.required_concept_groups.map((g) => g[0]).join(" "),
					concrete_scenario: exp.required_concept_groups.map((g) => g[g.length - 1]).join(" "),
					proposed_fix: `Fix ${exp.expected_symbols[0]} in ${exp.file}`,
					referenced_files: [exp.file],
				},
				exp,
				files,
			);
			const ok = !hallucinated.passed && hallucinated.failureClass === "wrong_file_or_hallucinated_api" && grounded.passed;
			console.log(
				`  [${ok ? "OK  " : "BAD "}] ${task.id} (${task.domain}, ${task.difficulty}) | hallucinated=${hallucinated.failureClass} | grounded=${grounded.passed ? "PASS(ok)" : "FAIL(bad!)"}`,
			);
			if (!ok) {
				failures += 1;
				console.error(`         review calibration mismatch: hall=${hallucinated.diagnostics} grounded=${grounded.diagnostics}`);
			}
		}
	}

	console.log(`[pass0:calibrate] Done: ${tasks.length - failures}/${tasks.length} calibrated cleanly.`);
	return failures === 0 ? 0 : 1;
}

/** The endpoint's message when a 400 body reports a context-window overflow (OpenAI code, or vLLM / llama.cpp wording). */
function contextOverflowMessage(errText: string): string | null {
	let err: { message?: unknown; code?: unknown } | undefined;
	try {
		err = (JSON.parse(errText) as { error?: typeof err })?.error;
	} catch {
		return null;
	}
	const message = typeof err?.message === "string" ? err.message : "";
	if (err?.code === "context_length_exceeded" || /maximum context length|exceeds the available context size/i.test(message)) {
		return message.slice(0, 240) || "context_length_exceeded";
	}
	return null;
}

async function runSingleTaskAgainstModel(
	repoRoot: string,
	task: Pass0TaskSpec,
	cfg: {
		baseUrl: string;
		model: string;
		apiKey: string;
		maxRoundsOverride?: number;
		/** Opt-in: state the round budget once, a static low-budget nudge at <=2 rounds left, grep capped at 20 + total. */
		roundHints?: boolean;
		contextHistory?: boolean;
		compactionPolicy?: CompactionPolicy;
		/** Optional Runtime #2 keep/fold/drop selector endpoint (requires contextHistory: true). */
		selector?: OpenAiSelectorOptions;
		/** Opt-in bundle: enables grepContext, editRecovery, and reviewFlush together. */
		navAids?: boolean;
		grepContext?: boolean;
		editRecovery?: boolean;
		reviewFlush?: boolean;
		/** Opt-in (edit tasks): one static edit nudge after N rounds without an edit_file call following the first successful read_file. */
		editNudgeAfter?: number;
		/** With editNudgeAfter: send tool_choice edit_file on the nudge round only (tools unchanged, so the KV prefix stays hot). */
		editNudgeForce?: boolean;
		temperature: number;
		/** Sent as `seed` on every chat request when set, so sampled runs replay exactly. */
		seed?: number;
		timeoutMs: number;
		traceOut?: string;
		/** With traceOut: keep each round's whole reasoning_content (as `reasoning`) instead of its last 400 chars, plus the task's net `finalDiff`. */
		traceReasoningFull?: boolean;
		/** Opt-in probe arm: extra text appended to this task's prompt as its own paragraph (before the round budget). */
		taskHint?: string;
		editPathKey: "path" | "file_path";
		captureCandidate?: (candidate: CandidateTrace) => void;
	},
): Promise<Pass0TaskResult> {
	const t0 = performance.now();
	if (cfg.selector && !cfg.contextHistory) {
		throw new RangeError("Pass0 runner selector option requires contextHistory: true");
	}
	const selectorOpts: OpenAiSelectorOptions | undefined = cfg.selector
		? { ...cfg.selector, baseUrl: validateSelectorBaseUrl(cfg.selector.baseUrl, "--selector-endpoint") }
		: undefined;
	const selectorStats: SelectorRunTelemetry | undefined = selectorOpts
		? createSelectorTelemetry(selectorOpts.model)
		: undefined;
	const maxRounds = cfg.maxRoundsOverride ?? task.recommended_max_rounds;
	const editArgs = { calls: 0, invalidJson: 0, invalidPath: 0, invalidOldString: 0, invalidNewString: 0 };
	const trace: Pass0TaskExecutionTrace = {
		rounds: 0,
		maxRounds,
		hitRoundLimit: false,
		toolCallsTotal: 0,
		toolSchemaErrors: 0,
		editArgs,
		unparsedToolCallRounds: 0,
		truncatedRounds: 0,
		loopBreakRounds: 0,
		emptyReplyRounds: 0,
		endedOnEmptyReply: false,
		repeatedToolCalls: 0,
		hallucinatedPaths: [],
		editedFiles: [],
		syntaxErrors: [],
		endpointError: null,
		promptTokens: 0,
		cachedPromptTokens: 0,
		completionTokens: 0,
		wallMs: 0,
	};

	const editedSet = new Set<string>();
	const originals = new Map<string, string>();
	const hallucinatedSet = new Set<string>();
	let lastCallSig = "";
	let repeatStreak = 0;
	let submittedReview: Record<string, unknown> | null = null;
	let finalAssistantText = "";
	let lengthContinuations = 0;
	let firstReadRound: number | null = null;
	let editNudgeRound: number | null = null;
	let editAttempted = false;

	const result = await withTempWorktree(repoRoot, task.base_sha, async (wtDir) => {
		const repoFiles = listTrackedFiles(wtDir);
		const baseTools = buildToolSchemas(task.mode, cfg.editPathKey);
		const tools = cfg.contextHistory ? [...baseTools, SEARCH_HISTORY_TOOL] : baseTools;
		const history = new ContextHistory();
		const messages: ChatMessage[] = [
			{
				role: "system",
				content: task.mode === "edit" ? FROZEN_EDIT_SYSTEM_PROMPT : FROZEN_REVIEW_SYSTEM_PROMPT,
			},
			{
				role: "user",
				// roundHints: state the budget once; per-round counters would make every tool result unique and defeat the handler's loop detection.
				content: (cfg.taskHint ? `${task.prompt}\n\n${cfg.taskHint}` : task.prompt) + (cfg.roundHints ? `\n\n[You have ${maxRounds} tool rounds for this task.]` : ""),
			},
		];
		// Call object, not id string: endpoints reuse one id across rounds and inside one reply.
		const failedCalls = new Set<NonNullable<ChatMessage["tool_calls"]>[number]>();
		// Local trace excerpt only: not the handler's edit-bind input or decision.
		// Review trace text before sharing; it never enters requests or blind packets.
		const reasoningTails = new Map<ChatMessage, string>();
		// Trace-only endpoint thinking-token counts; a round that reports none stays unknown, not zero.
		const reasoningCounts = new Map<ChatMessage, number>();
		const reasoningUsage = { tokens: 0, rounds: 0 };
		// Local trace only. Unchanged minus cached counts tokens read again despite a matching prefix.
		const prefixUsage: Array<{ round: number; prompt: number; cached: number; unchanged: number; source: string }> = [];
		const appendMessage = (message: ChatMessage): string => {
			messages.push(message);
			const raw: ContextHistoryMessage = { ...message, content: message.content ?? null };
			return history.append(raw);
		};
		for (const message of messages) {
			const raw: ContextHistoryMessage = { ...message, content: message.content ?? null };
			history.append(raw);
		}
		const recordHistoryOutput = (handle: string, name: string, args: Record<string, unknown>, output: string) => {
			if (!cfg.contextHistory) return;
			history.recordToolOutput(handle, name, args, output);
		};

		const endpoint = `${cfg.baseUrl.replace(/\/+$/, "")}/chat/completions`;
		const headers: Record<string, string> = { "content-type": "application/json" };
		if (cfg.apiKey) headers.authorization = `Bearer ${cfg.apiKey}`;

		const useGrepContext = cfg.grepContext ?? Boolean(cfg.navAids);
		const useEditRecovery = cfg.editRecovery ?? Boolean(cfg.navAids);
		const useReviewFlush = cfg.reviewFlush ?? Boolean(cfg.navAids);

		for (let round = 0; round < maxRounds; round++) {
			trace.rounds = round + 1;
			const finalReviewFlush = Boolean(
				useReviewFlush && task.mode === "review_triage" && maxRounds > 1 && round === maxRounds - 1,
			);
			if (finalReviewFlush) {
				appendMessage({ role: "user", content: FINAL_REVIEW_FLUSH_PASS0 });
			}
			if (
				cfg.editNudgeAfter &&
				task.mode === "edit" &&
				editNudgeRound === null &&
				!editAttempted &&
				firstReadRound !== null &&
				round - firstReadRound - 1 >= cfg.editNudgeAfter
			) {
				editNudgeRound = round + 1;
				appendMessage({ role: "user", content: EDIT_COMMIT_NUDGE });
			}
			const forceEditRound = Boolean(cfg.editNudgeForce && editNudgeRound === round + 1);
			// Keep full `tools` unchanged on every round so Layer-1 KV prefix cache stays 100% hot;
			// force `submit_review` on the final review_triage round, or `edit_file` on a forced nudge round.
			const roundToolChoice = finalReviewFlush
				? { type: "function", function: { name: "submit_review" } }
				: forceEditRound
					? { type: "function", function: { name: "edit_file" } }
					: "auto";
			let resp: Response;
			try {
				let outgoingMessages: ChatMessage[];
				if (cfg.contextHistory) {
					if (selectorOpts && selectorStats) {
						await maybeRunSelectorEpoch(history, selectorOpts, selectorStats, cfg.compactionPolicy);
						outgoingMessages = history.visible() as ChatMessage[];
					} else {
						outgoingMessages = history.prepareMessages(cfg.compactionPolicy).messages as ChatMessage[];
					}
				} else {
					outgoingMessages = messages;
				}
				resp = await fetch(endpoint, {
					method: "POST",
					headers,
					body: JSON.stringify(withLiveStream({
						model: cfg.model,
						messages: outgoingMessages,
						tools,
						tool_choice: roundToolChoice,
						temperature: cfg.temperature,
						seed: cfg.seed,
						max_tokens: task.recommended_max_tokens,
					})),
					signal: AbortSignal.timeout(cfg.timeoutMs),
					// timeout:false disables Bun's ~360s idle timer. Streaming keeps the browser
					// from cutting a guest connection that stays quiet for ~73s.
					timeout: false,
				});
			} catch (err) {
				trace.endpointError = err instanceof Error ? err.message : String(err);
				break;
			}
			if (!resp.ok) {
				const errText = await resp.text().catch(() => "");
				const overflow = resp.status === 400 && round > 0 ? contextOverflowMessage(errText) : null;
				// The model's own turns outgrew the window: end like a round-limit miss, still scored and exported.
				// Round 0 stays an endpoint error: the task prompt alone not fitting is a server setup fault.
				if (overflow) trace.contextOverflow = overflow;
				else trace.endpointError = `HTTP ${resp.status}: ${errText.slice(0, 240)}`;
				break;
			}

			let data: Record<string, unknown>;
			try {
				data = await readChatCompletion(resp);
			} catch (err) {
				trace.endpointError = `Invalid completion from endpoint: ${err instanceof Error ? err.message : String(err)}`;
				break;
			}

			const shapeError = chatCompletionShapeError(data);
			if (shapeError) {
				trace.endpointError = shapeError;
				break;
			}

			const usage = data.usage as
				| {
						prompt_tokens?: number;
						completion_tokens?: number;
						prompt_tokens_details?: { cached_tokens?: number; unchanged_prefix_tokens?: number; prefix_source?: string };
						completion_tokens_details?: { reasoning_tokens?: unknown };
						loop_break?: string;
				  }
				| undefined;
			const reasoningTokens = usage?.completion_tokens_details?.reasoning_tokens;
			const reasoningCount =
				typeof reasoningTokens === "number" && Number.isSafeInteger(reasoningTokens) && reasoningTokens >= 0 &&
				(typeof usage?.completion_tokens !== "number" || reasoningTokens <= usage.completion_tokens)
					? reasoningTokens
					: undefined;
			if (usage) {
				if (usage.loop_break === "thinking" || usage.loop_break === "reply") trace.loopBreakRounds = (trace.loopBreakRounds ?? 0) + 1;
				trace.promptTokens += Number(usage.prompt_tokens ?? 0);
				trace.completionTokens += Number(usage.completion_tokens ?? 0);
				trace.cachedPromptTokens += Number(usage.prompt_tokens_details?.cached_tokens ?? 0);
				if (cfg.traceOut && usage.prompt_tokens_details) {
					const prompt = usage.prompt_tokens;
					const { cached_tokens: cached, unchanged_prefix_tokens: unchanged, prefix_source: source } = usage.prompt_tokens_details;
					if (
						prompt !== undefined && cached !== undefined && unchanged !== undefined &&
						Number.isSafeInteger(prompt) && Number.isSafeInteger(cached) && Number.isSafeInteger(unchanged) &&
						0 <= cached && cached <= unchanged && unchanged <= prompt &&
						(source === "gpu_ram" || source === "parked_ram" || source === "opfs" || source === "cdn_fetched" || source === "cold_prefill")
					) {
						prefixUsage.push({ round: round + 1, prompt, cached, unchanged, source });
					}
				}
			}

			const choice = (data.choices as Array<{ message: ChatMessage; finish_reason?: string | null }>)[0]!;
			const msg = choice.message;

			const rawCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
			const normalizedCalls = rawCalls.map((c, idx) => ({
				id: c.id || `call_${round}_${idx}`,
				type: "function" as const,
				function: {
					name: String(c.function?.name || ""),
					arguments:
						typeof c.function?.arguments === "string"
							? c.function.arguments
							: JSON.stringify(c.function?.arguments ?? {}),
				},
			}));

			const assistantMessage: ChatMessage = {
				role: "assistant",
				content: msg.content ?? null,
				...(normalizedCalls.length > 0 ? { tool_calls: normalizedCalls } : {}),
			};
			appendMessage(assistantMessage);
			const reasoning = (msg as ChatMessage & { reasoning_content?: unknown }).reasoning_content;
			if (cfg.traceOut && typeof reasoning === "string" && reasoning.trim()) {
				reasoningTails.set(assistantMessage, cfg.traceReasoningFull ? reasoning.trim() : reasoning.trim().slice(-400));
			}
			if (reasoningCount !== undefined) {
				if (cfg.traceOut) reasoningCounts.set(assistantMessage, reasoningCount);
				reasoningUsage.tokens += reasoningCount;
				reasoningUsage.rounds += 1;
			}
			if (typeof msg.content === "string" && msg.content.trim()) {
				finalAssistantText = msg.content.trim();
			}

			if (
				tools.length > 0 &&
				normalizedCalls.length === 0 &&
				typeof msg.content === "string" &&
				looksLikeUnparsedToolCall(msg.content)
			) {
				trace.unparsedToolCallRounds = (trace.unparsedToolCallRounds ?? 0) + 1;
			}

			if (choice?.finish_reason === "length") trace.truncatedRounds = (trace.truncatedRounds ?? 0) + 1;

			if (normalizedCalls.length === 0) {
				const empty = !(typeof msg.content === "string" && msg.content.trim());
				if (empty) trace.emptyReplyRounds = (trace.emptyReplyRounds ?? 0) + 1;
				const truncated = choice?.finish_reason === "length";
				const needsAction = task.mode === "edit" ? editedSet.size === 0 : submittedReview === null;
				if (truncated && needsAction && lengthContinuations < 2 && round < maxRounds - 1) {
					lengthContinuations += 1;
					appendMessage({
						role: "user",
						content:
							task.mode === "edit"
								? "Your previous reply hit the output token limit before calling a tool. Do not repeat analysis — immediately call edit_file now."
								: "Your previous reply hit the output token limit before calling submit_review. Do not repeat analysis — immediately call submit_review with exact fields now.",
					});
					continue;
				}
				trace.endedOnEmptyReply = empty;
				break;
			}

			for (const call of normalizedCalls) {
				trace.toolCallsTotal += 1;
				if (call.function.name === "edit_file") {
					editAttempted = true;
					editArgs.calls += 1;
				}
				const sig = `${call.function.name}:${call.function.arguments}`;
				if (sig === lastCallSig) {
					repeatStreak += 1;
					trace.repeatedToolCalls = Math.max(trace.repeatedToolCalls, repeatStreak + 1);
				} else {
					lastCallSig = sig;
					repeatStreak = 0;
				}

				let argsObj: Record<string, unknown>;
				try {
					const parsed = JSON.parse(call.function.arguments || "{}");
					if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
						throw new Error("Tool arguments must be a JSON object");
					}
					argsObj = parsed as Record<string, unknown>;
				} catch (err) {
					trace.toolSchemaErrors += 1;
					if (call.function.name === "edit_file") editArgs.invalidJson += 1;
					if (cfg.traceOut) failedCalls.add(call);
					appendMessage({
						role: "tool",
						tool_call_id: call.id,
						name: call.function.name,
						content: `ERROR: Invalid JSON arguments: ${err instanceof Error ? err.message : String(err)}`,
					});
					continue;
				}

				let toolOut = "";
				const toolName = call.function.name;
				if (toolName === "search_history" && cfg.contextHistory) {
					toolOut = history.executeTool(argsObj);
				} else if (toolName === "read_file") {
					const resolved = resolveSafeWorktreePath(wtDir, String(argsObj.path || ""));
					if (!resolved || !fs.existsSync(resolved.abs) || !fs.statSync(resolved.abs).isFile()) {
						hallucinatedSet.add(String(argsObj.path || ""));
						toolOut = `ERROR: File not found: ${String(argsObj.path || "")}`;
					} else {
						const lines = fs.readFileSync(resolved.abs, "utf8").split("\n");
						const start = Math.max(1, Math.floor(Number(argsObj.start_line ?? 1)) || 1);
						const end = Math.min(lines.length, Math.min(start + 249, Math.floor(Number(argsObj.end_line ?? start + 199)) || start + 199));
						const slice = lines.slice(start - 1, end).map((l, i) => `${start + i}: ${l}`);
						toolOut = `File: ${resolved.rel} (lines ${start}-${end} of ${lines.length})\n${slice.join("\n")}`;
						if (slice.length > 0) firstReadRound ??= round;
					}
				} else if (toolName === "grep_search") {
					const query = String(argsObj.query || "");
					const resolved = resolveSafeWorktreePath(wtDir, String(argsObj.path || "."));
					if (!query) {
						trace.toolSchemaErrors += 1;
						toolOut = "ERROR: grep_search requires non-empty query";
					} else if (!resolved || !fs.existsSync(resolved.abs)) {
						hallucinatedSet.add(String(argsObj.path || ""));
						toolOut = `ERROR: Path not found: ${String(argsObj.path || "")}`;
					} else if (useGrepContext) {
						const collector = new GrepContextCollector({ contextLines: 2 });
						const scanFile = (abs: string, rel: string) => {
							if (collector.capped) return;
							const lines = fs.readFileSync(abs, "utf8").split("\n");
							collector.scanLines(rel, lines, query);
						};
						const st = fs.statSync(resolved.abs);
						if (st.isFile()) {
							scanFile(resolved.abs, resolved.rel);
						} else {
							const walk = (d: string) => {
								if (collector.capped) return;
								for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
									if (ent.name === ".git" || ent.name === "node_modules") continue;
									const p = path.join(d, ent.name);
									if (ent.isDirectory()) walk(p);
									else if (ent.isFile()) scanFile(p, path.relative(wtDir, p).replace(/\\/g, "/"));
								}
							};
							walk(resolved.abs);
						}
						toolOut = collector.format(query, resolved.rel);
					} else {
						const matches: string[] = [];
						// roundHints: show 20, keep counting (up to 2000) so the model learns the query was too broad.
						const showCap = cfg.roundHints ? 20 : 40;
						const countCap = cfg.roundHints ? 2000 : 40;
						let total = 0;
						const scanFile = (abs: string, rel: string) => {
							if (total >= countCap) return;
							const text = fs.readFileSync(abs, "utf8");
							const lines = text.split("\n");
							for (let i = 0; i < lines.length && total < countCap; i++) {
								if (lines[i]!.includes(query)) {
									total++;
									if (matches.length < showCap) matches.push(`${rel}:${i + 1}: ${clipGrepLine(lines[i] ?? "", query)}`);
								}
							}
						};
						const st = fs.statSync(resolved.abs);
						if (st.isFile()) {
							scanFile(resolved.abs, resolved.rel);
						} else {
							const walk = (d: string) => {
								if (total >= countCap) return;
								for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
									if (ent.name === ".git" || ent.name === "node_modules") continue;
									const p = path.join(d, ent.name);
									if (ent.isDirectory()) walk(p);
									else if (ent.isFile()) scanFile(p, path.relative(wtDir, p).replace(/\\/g, "/"));
								}
							};
							walk(resolved.abs);
						}
						toolOut = matches.length > 0 ? matches.join("\n") : `No matches for "${query}" in ${resolved.rel}`;
						if (cfg.roundHints && total > matches.length) {
							toolOut += `\n[showing ${matches.length} of ${total >= countCap ? `${countCap}+` : total} matches: narrow the query or path]`;
						}
					}
				} else if (toolName === "list_files") {
					const resolved = resolveSafeWorktreePath(wtDir, String(argsObj.dir || "."));
					if (!resolved || !fs.existsSync(resolved.abs) || !fs.statSync(resolved.abs).isDirectory()) {
						hallucinatedSet.add(String(argsObj.dir || ""));
						toolOut = `ERROR: Directory not found: ${String(argsObj.dir || "")}`;
					} else {
						const entries = fs
							.readdirSync(resolved.abs, { withFileTypes: true })
							.filter((e) => e.name !== ".git")
							.slice(0, 80)
							.map((e) => `${e.name}${e.isDirectory() ? "/" : ""}`);
						toolOut = entries.join("\n");
					}
				} else if (toolName === "edit_file" && task.mode === "edit") {
					const pathArg = typeof argsObj.path === "string" ? argsObj.path.trim() : "";
					const alias = cfg.editPathKey === "file_path" && typeof argsObj.file_path === "string" ? argsObj.file_path.trim() : "";
					const conflicting = Boolean(pathArg && alias && pathArg !== alias);
					const rawPath = conflicting ? "" : alias || pathArg;
					const resolved = rawPath ? resolveSafeWorktreePath(wtDir, rawPath) : null;
					const oldStr = typeof argsObj.old_string === "string" ? argsObj.old_string : null;
					const newStr = typeof argsObj.new_string === "string" ? argsObj.new_string : null;
					if (!rawPath || oldStr === null || newStr === null) {
						trace.toolSchemaErrors += 1;
						if (!rawPath) editArgs.invalidPath += 1;
						if (oldStr === null) editArgs.invalidOldString += 1;
						if (newStr === null) editArgs.invalidNewString += 1;
						toolOut = conflicting
							? "ERROR: edit_file path and file_path disagree"
							: "ERROR: edit_file requires non-empty string path, old_string, and new_string";
					} else if (!resolved || !fs.existsSync(resolved.abs) || !fs.statSync(resolved.abs).isFile()) {
						const requestedPath = alias || String(argsObj.path || "");
						hallucinatedSet.add(requestedPath);
						toolOut = `ERROR: File not found: ${requestedPath}`;
					} else {
						const content = fs.readFileSync(resolved.abs, "utf8");
						const firstIdx = content.indexOf(oldStr);
						if (firstIdx < 0) {
							toolOut = useEditRecovery
								? formatEditMismatchHint(content, oldStr, resolved.rel)
								: "ERROR: old_string not found in file; read exact surrounding lines first.";
						} else if (content.indexOf(oldStr, firstIdx + 1) >= 0) {
							toolOut = useEditRecovery
								? formatEditMultiMatchHint(content, oldStr, resolved.rel)
								: "ERROR: old_string matched multiple locations; include more unique context.";
						} else {
							const updated = content.slice(0, firstIdx) + newStr + content.slice(firstIdx + oldStr.length);
							fs.writeFileSync(resolved.abs, updated, "utf8");
							if ((cfg.captureCandidate || cfg.traceReasoningFull) && !originals.has(resolved.rel)) originals.set(resolved.rel, content);
							editedSet.add(resolved.rel);
							toolOut = `OK: Updated ${resolved.rel}`;
						}
					}
				} else if (toolName === "check_syntax" && task.mode === "edit") {
					const resolved = resolveSafeWorktreePath(wtDir, String(argsObj.path || ""));
					if (!resolved || !fs.existsSync(resolved.abs)) {
						hallucinatedSet.add(String(argsObj.path || ""));
						toolOut = `ERROR: File not found: ${String(argsObj.path || "")}`;
					} else {
						const errs = checkSyntax(wtDir, [resolved.rel]);
						toolOut = errs.length === 0 ? `OK: ${resolved.rel} parsed cleanly` : `SYNTAX ERROR:\n${errs.join("\n")}`;
					}
				} else if (toolName === "submit_review" && task.mode === "review_triage") {
					submittedReview = argsObj;
					toolOut = "OK: Review recorded. You may now stop.";
				} else {
					trace.toolSchemaErrors += 1;
					toolOut = `ERROR: Unknown or disallowed tool "${toolName}"`;
				}

				if (cfg.traceOut && toolOut.startsWith("ERROR:")) failedCalls.add(call);
				const historyHandle = appendMessage({
					role: "tool",
					tool_call_id: call.id,
					name: toolName,
					content: toolOut,
				});
				recordHistoryOutput(historyHandle, toolName, argsObj, toolOut);
			}

			if (submittedReview) break;
			if (round === maxRounds - 1) trace.hitRoundLimit = true;
		}

		trace.editedFiles = [...editedSet].sort();
		const buildPatchDiff = () =>
			Array.from(originals, ([file, before]) =>
				buildSimpleUnifiedDiff(file, before, fs.readFileSync(path.join(wtDir, file), "utf8")),
			).join("");
		trace.hallucinatedPaths = [...hallucinatedSet].filter(Boolean).sort();
		trace.syntaxErrors = checkSyntax(wtDir, trace.editedFiles);
		trace.wallMs = Math.round(performance.now() - t0);

		// Snapshot the net edit BEFORE the oracle runs: a grader may rewrite, restore or delete the edited files.
		const canCapture = !trace.endpointError && trace.unparsedToolCallRounds === 0;
		const patchDiff = (cfg.captureCandidate && canCapture) || (cfg.traceOut && cfg.traceReasoningFull) ? buildPatchDiff() : "";
		if (cfg.captureCandidate && canCapture) {
			cfg.captureCandidate({
				task_id: task.id,
				final_response: submittedReview ? JSON.stringify(submittedReview, null, 2) : finalAssistantText || "(empty response)",
				patch_diff: patchDiff || undefined,
				changed_files: trace.editedFiles,
			});
		}

		let passed = false;
		let oracleExitCode: number | null = null;
		let oracleMessage = "";
		let reviewFailureHint: FailureAnatomyClass | undefined;

		if (trace.endpointError) {
			oracleMessage = trace.endpointError;
		} else if (task.mode === "edit") {
			if (trace.syntaxErrors.length > 0) {
				oracleMessage = `Syntax error in edited file(s): ${trace.syntaxErrors.join("; ")}`;
			} else if (task.oracle_id) {
				const o = runOracleSubprocess(wtDir, task.oracle_id);
				passed = o.passed;
				oracleExitCode = o.exitCode;
				oracleMessage = o.message;
			}
		} else if (task.review_expected) {
			const graded = gradeReviewTriage(
				(submittedReview as never) ?? finalAssistantText,
				task.review_expected,
				repoFiles,
			);
			passed = graded.passed;
			oracleExitCode = graded.passed ? 0 : 1;
			oracleMessage = graded.diagnostics;
			reviewFailureHint = graded.failureClass;
		}

		const failureClass = classifyFailureAnatomy({
			mode: task.mode,
			passed,
			targetFiles: task.target_files,
			trace,
			reviewFailureHint,
		});

		if (selectorStats) {
			trace.selector = selectorStats;
		}
		if (cfg.traceOut) {
			fs.mkdirSync(path.dirname(path.resolve(cfg.traceOut)), { recursive: true });
			const historyStats = history.stats();
			const compactMsgs = messages.map((m) => ({
				role: m.role,
				name: m.name,
				tool_calls: m.tool_calls?.map((tc) => ({
					name: tc.function.name,
					// Keep this call whole when its own result failed. A reused id must not unclip an earlier success.
					args: failedCalls.has(tc) ? tc.function.arguments : tc.function.arguments.slice(0, 400),
					argsLen: tc.function.arguments.length,
				})),
				content: typeof m.content === "string" ? m.content.slice(0, 600) : null,
				contentLen: typeof m.content === "string" ? m.content.length : 0,
				...(reasoningTails.has(m) ? { [cfg.traceReasoningFull ? "reasoning" : "reasoningTail"]: reasoningTails.get(m) } : {}),
				...(reasoningCounts.has(m) ? { reasoningTokens: reasoningCounts.get(m) } : {}),
			}));
			fs.appendFileSync(
				cfg.traceOut,
				JSON.stringify({
					taskId: task.id,
					...(cfg.editPathKey === "file_path" ? { editPathKey: cfg.editPathKey } : {}),
					sampling: { temperature: cfg.temperature, seed: cfg.seed ?? null },
					passed,
					failureClass,
					oracleMessage,
					// Full-reasoning traces also keep the model's whole net edit: tool-call args above are clipped to 400 chars.
					...(cfg.traceReasoningFull ? { finalDiff: patchDiff } : {}),
					lengthContinuations,
					editNudgeRound,
					...(reasoningUsage.rounds > 0 ? { reasoningUsage } : {}),
					...(prefixUsage.length ? { prefixUsage } : {}),
					...(cfg.editNudgeForce ? { editNudgeForced: editNudgeRound !== null } : {}),
					contextHistory: {
						enabled: Boolean(cfg.contextHistory),
						...historyStats,
					},
					trace,
					messages: compactMsgs,
				}) + "\n",
				"utf8",
			);
		}

		return {
			taskId: task.id,
			title: task.title,
			domain: task.domain,
			mode: task.mode,
			difficulty: task.difficulty,
			passed,
			failureClass,
			oracleExitCode,
			oracleMessage,
			...(reasoningUsage.rounds > 0 ? { reasoningUsage } : {}),
			trace,
		} satisfies Pass0TaskResult;
	});

	return result;
}

async function main() {
	const args = process.argv.slice(2);
	const opt = (flag: string): string | undefined => {
		const idx = args.indexOf(flag);
		return idx >= 0 ? args[idx + 1] : undefined;
	};
	const hasFlag = (flag: string) => args.includes(flag);
	const usage =
		"Usage:\n" +
		"  bun run runner.ts --calibrate [--suite <dir>] [--only pass0-01,pass0-02] [--snapshot-api http://boards.local]\n" +
		"  bun run runner.ts --base-url <openai-v1-url> --model <id> [--api-key <key>] [--suite <dir>] [--only ...] [--max-rounds N] [--temperature 0] [--seed N] [--timeout-ms 120000] [--round-hints] [--context-history] [--compact-high-chars N] [--compact-low-chars N] [--compact-tail N] [--selector-endpoint <url> --selector-model <id> [--selector-api-key <key>] [--selector-timeout-ms N] [--selector-max-tokens N] [--selector-json-mode]] [--nav-aids] [--edit-nudge N [--edit-nudge-force]] [--edit-file-path] [--snapshot-api http://boards.local] [--trace-out trace.jsonl [--trace-reasoning-full]] [--task-hints hints.json] [--out-packets packets.json] [--no-overwrite] [--out report.json] [--md report.md] [--hardware-receipt receipt.json]";
	if (hasFlag("--help") || hasFlag("-h")) {
		console.log(usage);
		return;
	}

	const onlyRaw = opt("--only");
	const onlyFilter = onlyRaw
		? new Set(
				onlyRaw
					.split(",")
					.map((s) => s.trim())
					.filter(Boolean),
		  )
		: null;
	if (hasFlag("--suite")) {
		const suite = opt("--suite");
		if (!suite?.trim() || suite.startsWith("--") || !fs.existsSync(path.join(suite, "tasks.json")) || !fs.existsSync(path.join(suite, "oracles.ts"))) {
			console.error("--suite requires a directory holding tasks.json and oracles.ts");
			process.exit(2);
		}
		taskSuiteDir = path.resolve(suite);
	}
	const repoRoot = resolveRepoRoot(opt("--snapshot-api"));
	const tasks = loadTasks(onlyFilter);
	if (tasks.length === 0) {
		console.error("No tasks matched selection.");
		process.exit(2);
	}

	if (hasFlag("--calibrate")) {
		const code = await runCalibration(repoRoot, tasks);
		process.exit(code);
	}

	const baseUrl = opt("--base-url");
	const model = opt("--model");
	if (!baseUrl || !model) {
		console.error(usage);
		process.exit(2);
	}

	let hardwareReceipt: BrowserHardwareReceipt | null = null;
	const hwPath = opt("--hardware-receipt");
	if (hwPath) {
		hardwareReceipt = validateHardwareReceipt(JSON.parse(fs.readFileSync(hwPath, "utf8")));
	}

	const apiKey = opt("--api-key") ?? process.env.OPENAI_API_KEY ?? "";
	const maxRoundsOverride = opt("--max-rounds") ? Number(opt("--max-rounds")) : undefined;
	const roundHints = hasFlag("--round-hints");
	const contextHistory = hasFlag("--context-history");
	let compactionPolicy: CompactionPolicy | undefined;
	let selector: OpenAiSelectorOptions | undefined;
	let seed: number | undefined;
	let timeoutMs: number;
	try {
		compactionPolicy = parseCompactionPolicyFlags(args, contextHistory);
		selector = parseSelectorFlags(args, contextHistory);
		seed = parseSeedFlag(args);
		timeoutMs = parseModelTimeoutFlag(args);
	} catch (err) {
		console.error(err instanceof Error ? err.message : String(err));
		process.exit(2);
	}
	const editPathKey = hasFlag("--edit-file-path") ? "file_path" : "path";
	const navAids = hasFlag("--nav-aids");
	const grepContext = hasFlag("--no-grep-context") ? false : hasFlag("--grep-context") || navAids;
	const editRecovery = hasFlag("--edit-recovery") || navAids;
	const reviewFlush = hasFlag("--review-flush") || navAids;
	let editNudgeAfter: number | undefined;
	for (let i = 0; i < args.length; i++) {
		const flag = args[i]!;
		if (flag !== "--edit-nudge" && !flag.startsWith("--edit-nudge=")) continue;
		const raw = flag === "--edit-nudge" ? args[++i]?.trim() : undefined;
		const value = Number(raw);
		if (
			!raw || !/^\d+$/.test(raw) || !Number.isSafeInteger(value) || value < 1 ||
			(editNudgeAfter !== undefined && value !== editNudgeAfter)
		) {
			console.error("--edit-nudge requires a consistent positive integer round count (e.g. --edit-nudge 3)");
			process.exit(2);
		}
		editNudgeAfter = value;
	}
	const editNudgeForce = hasFlag("--edit-nudge-force");
	if (editNudgeForce && editNudgeAfter === undefined) {
		console.error("--edit-nudge-force requires --edit-nudge N");
		process.exit(2);
	}
	const temperature = opt("--temperature") !== undefined ? Number(opt("--temperature")) : 0;
	if (hasFlag("--no-overwrite")) rejectExistingEvalOutputs(opt, "--out");
	const traceOut = opt("--trace-out");
	const traceReasoningFull = hasFlag("--trace-reasoning-full");
	// A following flag is not a path. `--trace-out --trace-reasoning-full` would otherwise
	// store the whole reasoning chain in a file named `--trace-reasoning-full`.
	if (traceReasoningFull && (!traceOut?.trim() || traceOut.startsWith("--"))) {
		console.error("--trace-reasoning-full requires --trace-out <path>");
		process.exit(2);
	}

	const outPackets = opt("--out-packets");
	// Probe arms (e.g. MinCPSD g vs placebo g'): { "<task id>": "<hint text>" }. Hinted prompts never become blind packets.
	let taskHints: Record<string, string> | undefined;
	let taskHintsSha256: string | undefined;
	if (hasFlag("--task-hints")) {
		const hintsPath = opt("--task-hints");
		if (!hintsPath?.trim() || hintsPath.startsWith("--")) {
			console.error("--task-hints requires a JSON file path");
			process.exit(2);
		}
		if (hasFlag("--out-packets")) {
			console.error("--task-hints cannot be combined with --out-packets");
			process.exit(2);
		}
		let raw: Buffer;
		let parsed: unknown;
		try {
			if (!fs.statSync(hintsPath).isFile()) throw new Error("Expected a regular file");
			raw = fs.readFileSync(hintsPath);
			parsed = JSON.parse(raw.toString("utf8"));
		} catch {
			console.error("--task-hints requires a readable JSON file");
			process.exit(2);
		}
		const taskIds = new Set(tasks.map((task) => task.id));
		const entries = parsed && typeof parsed === "object" && !Array.isArray(parsed) ? Object.entries(parsed) : [];
		const bad = entries.filter(([id, hint]) => !taskIds.has(id) || typeof hint !== "string" || !hint.trim());
		if (entries.length === 0 || bad.length > 0) {
			console.error(`--task-hints must map selected task ids to non-empty strings${bad.length ? ` (bad: ${bad.map(([id]) => id).join(", ")})` : ""}`);
			process.exit(2);
		}
		taskHints = Object.fromEntries(entries as Array<[string, string]>);
		taskHintsSha256 = createHash("sha256").update(raw).digest("hex");
	}
	if (traceOut && fs.existsSync(traceOut)) fs.unlinkSync(traceOut);
	const packets: BlindJudgePacket[] = [];
	const blindTasks = outPackets ? adaptPass0(pass0Manifest).tasks : [];
	const results: Pass0TaskResult[] = [];
	for (const task of tasks) {
		const blindTask = blindTasks.find((entry) => entry.id === task.id);
		if (outPackets && (!blindTask || blindTask.prompt !== task.prompt || blindTask.evidence.provenance?.base_sha !== task.base_sha)) {
			throw new Error(`Pass 0 blind manifest differs from runner task ${task.id}`);
		}
		console.log(`[pass0] Running ${task.id} (${task.domain}, ${task.mode}, ${task.difficulty})...`);
		const r = await runSingleTaskAgainstModel(repoRoot, task, {
			baseUrl,
			model,
			apiKey,
			maxRoundsOverride,
			roundHints,
			contextHistory,
			compactionPolicy,
			selector,
			navAids,
			grepContext,
			editRecovery,
			reviewFlush,
			editNudgeAfter,
			editNudgeForce,
			temperature,
			seed,
			timeoutMs,
			traceOut,
			traceReasoningFull,
			taskHint: taskHints?.[task.id],
			editPathKey,
			captureCandidate: blindTask ? (candidate) => packets.push(emitBlindPacket(blindTask, candidate)) : undefined,
		});
		results.push(r);
		console.log(
			`  -> ${r.passed ? "PASS" : "FAIL"} [${r.failureClass}] rounds=${r.trace.rounds} wall=${(r.trace.wallMs / 1000).toFixed(1)}s`,
		);
	}

	const summary = summarizePass0Run(results, {
		model,
		baseUrl,
		hardwareReceipt,
		sampling: { temperature, seed: seed ?? null },
	});
	const md = (editPathKey === "file_path" ? "> Experiment: edit_file advertises `file_path`.\n\n" : "") +
		formatPass0MarkdownReport(summary);

	const packetJson = outPackets ? JSON.stringify(packets, null, 2) + "\n" : undefined;
	const outJson = opt("--out");
	if (outJson) {
		const report = {
			...summary,
			...(editPathKey === "file_path" ? { editPathKey } : {}),
			...(taskHintsSha256 === undefined ? {} : { taskHintsSha256 }),
			...(packetJson === undefined ? {} : { packetsSha256: createHash("sha256").update(packetJson).digest("hex") }),
		};
		fs.mkdirSync(path.dirname(path.resolve(outJson)), { recursive: true });
		fs.writeFileSync(outJson, JSON.stringify(report, null, 2) + "\n", "utf8");
	}
	const outMd = opt("--md");
	if (outMd) {
		fs.mkdirSync(path.dirname(path.resolve(outMd)), { recursive: true });
		fs.writeFileSync(outMd, md, "utf8");
	}
	if (outPackets && packetJson !== undefined) {
		fs.mkdirSync(path.dirname(path.resolve(outPackets)), { recursive: true });
		fs.writeFileSync(outPackets, packetJson, "utf8");
		if (packets.length !== tasks.length) {
			console.error(`[pass0] Exported ${packets.length}/${tasks.length} blind packets. Inspect endpoint and parser errors in the report.`);
			process.exitCode = 1;
		}
	}
	console.log("\n" + md);
}

main().catch((err) => {
	console.error(err instanceof Error ? err.stack || err.message : String(err));
	process.exit(1);
});
