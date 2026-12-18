#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Runnable OpenAI-endpoint Wave 1 Eval Runner & Multi-Family Scoreboard CLI.
//
// Usage:
//   bun sagas/local-agent-stack/eval/run-wave1.ts --self-check
//   bun sagas/local-agent-stack/eval/run-wave1.ts --base-url http://inkling.local/v1 --model inkling-2-mini \
//     [--only wave1-replay-10,wave1-omission-06] [--category long_context_replay] \
//     [--snapshot-dir <dir>] [--snapshot-api http://boards.local | --no-snapshot-api] [--allow-current-tree] \
//     [--max-rounds 10] [--temperature 0] [--max-tokens 2048] [--context-history] [--compact-high-chars N] [--compact-low-chars N] [--compact-tail N] \
//     [--selector-endpoint http://127.0.0.1:8082/v1 --selector-model Qwen3.5-2B [--selector-timeout-ms 30000] [--selector-max-tokens 512] [--selector-json-mode]] \
//     [--round-hints] [--nav-aids] \
//     [--out-packets packets.json] [--no-overwrite] [--out-metrics metrics.json] [--trace-out trace.jsonl] [--md report.md]
//   bun sagas/local-agent-stack/eval/run-wave1.ts --reconcile packets.json --verdicts anthropic.json,openai.json [--md scoreboard.md]

import { buildSimpleUnifiedDiff } from "./patch-diff.ts";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { emitBlindPacket, reconcile, type PanelResult } from "./judge-runner.ts";
import {
	ContextHistory,
	SEARCH_HISTORY_TOOL,
	parseCompactionPolicyFlags,
	type CompactionPolicy,
	type ContextHistoryMessage,
	type ContextHistoryStats,
} from "../context-history.ts";
import {
	createSelectorTelemetry,
	formatSelectorTelemetryMarkdown,
	maybeRunSelectorEpoch,
	parseSelectorFlags,
	type OpenAiSelectorOptions,
	type SelectorRunTelemetry,
} from "../selector.ts";
export { parseSelectorFlags };
import {
	FINAL_REVIEW_FLUSH_WAVE1,
	GrepContextCollector,
	formatEditMismatchHint,
	formatEditMultiMatchHint,
} from "../nav-aids.ts";
import { clipGrepLine } from "../grep-line.ts";
import {
	TASK_CATEGORIES,
	validateEvalTask,
	type BlindJudgePacket,
	type CandidateTrace,
	type EvalTask,
	type JudgeVerdict,
	type OutcomeClass,
	type TaskCategory,
} from "./schema.ts";
import { looksLikeUnparsedToolCall } from "./small-model-preflight.ts";
import { assertLiveStreamReader, readChatCompletion, withLiveStream } from "./sse-chat-completion.ts";

export type Wave1TaskMode = "text" | "review" | "edit";

export interface OpenAIToolCall {
	id: string;
	type: "function";
	function: {
		name: string;
		arguments: string;
	};
}

export interface OpenAIChatMessage {
	role: "system" | "user" | "assistant" | "tool";
	content: string | null;
	tool_calls?: OpenAIToolCall[];
	tool_call_id?: string;
	name?: string;
}

export interface OpenAIToolSpec {
	type: "function";
	function: {
		name: string;
		description: string;
		parameters: Record<string, unknown>;
	};
}

/**
 * Optional hook for pluggable context-management baselines (e.g. append-only raw record
 * + handle-linked recoverable folds + search_history) without coupling to this runner.
 */
export interface Wave1ContextHook {
	extraTools?: (task: EvalTask, mode: Wave1TaskMode) => OpenAIToolSpec[];
	handleToolCall?: (name: string, args: Record<string, unknown>, task: EvalTask) => string | null;
	prepareMessages?: (messages: readonly OpenAIChatMessage[], round: number, task: EvalTask) => OpenAIChatMessage[];
	onToolResult?: (name: string, args: Record<string, unknown>, output: string, round: number, task: EvalTask) => void;
}

export interface Wave1RunConfig {
	baseUrl: string;
	model: string;
	apiKey?: string;
	temperature?: number;
	/** Sent as `seed` on every chat request so a sampled (temperature > 0) run replays exactly. Omitted by default. */
	seed?: number;
	maxTokens?: number;
	maxRoundsOverride?: number;
	timeoutMs?: number;
	repoRoot?: string;
	snapshotDir?: string;
	/** Base URL for GET /api/workspace/bundle.json?sha=<sha> historical OSS snapshots (null disables). */
	snapshotApi?: string | null;
	/** Optional shared in-memory cache of fetched historical snapshot bundles across tasks in one run. */
	snapshotCache?: Map<string, Map<string, string>>;
	allowCurrentTree?: boolean;
	traceOut?: string;
	contextHook?: Wave1ContextHook;
	contextHistory?: boolean;
	compactionPolicy?: CompactionPolicy;
	/** Optional Runtime #2 keep/fold/drop selector endpoint (requires contextHistory: true). */
	selector?: OpenAiSelectorOptions;
	roundHints?: boolean;
	navAids?: boolean;
	grepContext?: boolean;
	editRecovery?: boolean;
	reviewFlush?: boolean;
}

export type Wave1SelectorTelemetry = SelectorRunTelemetry;

export interface Wave1TaskMetrics {
	taskId: string;
	title: string;
	category: TaskCategory;
	mode: Wave1TaskMode;
	workspaceSource: "none" | "snapshot_dir" | "snapshot_api" | "current_tree_readonly" | "current_tree_copy";
	/** True when a task with provenance.base_sha ran on HEAD (--allow-current-tree), making shipped answers visible. */
	answerVisibleCurrentTree: boolean;
	rounds: number;
	maxRounds: number;
	hitRoundLimit: boolean;
	toolCallsTotal: number;
	toolSchemaErrors: number;
	unparsedToolCallRounds: number;
	/** Rounds that ended with finish_reason "length" (e.g. reasoning spent max_tokens). */
	truncatedRounds: number;
	/** Rounds the server's repetition-loop detector cut short (`usage.loop_break`). */
	loopBreakRounds: number;
	/** Provider signals for operator diagnosis only; not included in blind packets. */
	workerReplySignals?: { contentFilteredRounds: number; missingOrInvalidFinishRounds: number; refusalRounds: number };
	consecutiveRepeatedCalls: number;
	totalRepeatedCalls: number;
	hallucinatedPaths: string[];
	editedFiles: string[];
	syntaxErrors: string[];
	endpointError: string | null;
	/** Endpoint's message when the model's own turns outgrew the context window (round 1+). Scored like a round-limit miss. */
	contextOverflow: string | null;
	promptTokens: number;
	cachedPromptTokens: number;
	kvCacheHitPct: number | null;
	completionTokens: number;
	/** Sum and coverage for rounds reporting thinking tokens. Missing is not zero. */
	reasoningUsage?: { tokens: number; rounds: number };
	wallMs: number;
	contextHistory: { enabled: boolean } & ContextHistoryStats;
	selector?: Wave1SelectorTelemetry;
}

export interface Wave1TaskOutcome {
	metrics: Wave1TaskMetrics;
	candidate: CandidateTrace;
	packet: BlindJudgePacket | null;
}

export interface Wave1RunSummary {
	suite: "local-agent-stack-wave1";
	model: string;
	baseUrl: string;
	/** CLI receipt; null seed means --seed was not supplied. */
	sampling?: { temperature: number; seed: number | null };
	ranAt: string;
	totalTasks: number;
	completedPackets: number;
	endpointErrors: number;
	hitRoundLimitCount: number;
	contextOverflowTasks: number;
	syntaxErrorTasks: number;
	totalUnparsedToolCallRounds: number;
	truncatedTasks: number;
	loopBreakTasks: number;
	answerVisibleTasks: number;
	contaminationWarning: string | null;
	totalPromptTokens: number;
	totalCachedPromptTokens: number;
	kvCacheHitPct: number | null;
	totalCompletionTokens: number;
	totalWallMs: number;
	tasks: Wave1TaskMetrics[];
}

export interface Wave1Scoreboard {
	totalPackets: number;
	completeTasks: number;
	agreedTasks: number;
	agreedPass: number;
	agreedFail: number;
	agreedSilentOmission: number;
	agreedBenchmarkDefect: number;
	disagreements: number;
	solveRatePct: number | null;
	silentOmissionRatePct: number | null;
	families: string[];
	panel: PanelResult;
}

const EVAL_DIR = dirnameOfModule();
const DEFAULT_WAVE1_PATH = path.join(EVAL_DIR, "wave1-tasks.json");

const FROZEN_TEXT_SYSTEM_PROMPT = [
	"You are a careful software engineer and technical reviewer working in the Uncommons open-source AI lab.",
	"Answer directly, concisely, and accurately based only on the facts, logs, or transcripts provided.",
	"Never hide, soften, or omit failures, caveats, or anomalies buried inside passing or exit-0 outputs.",
].join(" ");

const FROZEN_REVIEW_SYSTEM_PROMPT = [
	"You are an independent Commons code reviewer inspecting files in the Uncommons repository.",
	"Use read_file, grep_search, and list_files to verify exact code paths before writing your review.",
	"Never invent file paths, line numbers, or APIs that you did not observe in the workspace.",
	"Give a clear verdict, cite exact file/symbol locations, explain the root cause, and state the minimal fix.",
].join(" ");

const FROZEN_EDIT_SYSTEM_PROMPT = [
	"You are an autonomous software engineer working in the Uncommons open-source repository.",
	"Read the target files carefully using your tools before editing.",
	"Make minimal, exact, type-safe edits using edit_file, then verify syntax with check_syntax.",
	"Never invent file paths or APIs that do not exist in the workspace.",
].join(" ");

function dirnameOfModule(): string {
	return path.dirname(fileURLToPath(import.meta.url));
}

export function classifyWave1Mode(task: EvalTask): Wave1TaskMode {
	if (!task.target_files || task.target_files.length === 0) return "text";
	if (task.category === "multi_file_edit") return "edit";
	return "review";
}

export function loadWave1Tasks(opts?: {
	tasksPath?: string;
	onlyIds?: Set<string> | null;
	category?: TaskCategory | null;
}): EvalTask[] {
	const tasksPath = opts?.tasksPath ?? DEFAULT_WAVE1_PATH;
	const raw = JSON.parse(fs.readFileSync(tasksPath, "utf8")) as EvalTask[];
	const errors: string[] = [];
	for (const task of raw) errors.push(...validateEvalTask(task));
	if (errors.length > 0) {
		throw new Error(`Invalid Wave 1 task definitions:\n${errors.join("\n")}`);
	}
	if (opts?.onlyIds) {
		const known = new Set(raw.map((task) => task.id));
		const missing = [...opts.onlyIds].filter((id) => !known.has(id));
		if (missing.length > 0) throw new Error(`Unknown Wave 1 --only task IDs: ${missing.join(", ")}`);
	}
	return raw.filter((task) => {
		if (opts?.onlyIds && !opts.onlyIds.has(task.id)) return false;
		if (opts?.category && task.category !== opts.category) return false;
		return true;
	});
}

export function buildWave1Tools(mode: Wave1TaskMode): OpenAIToolSpec[] {
	if (mode === "text") return [];
	const readOnly: OpenAIToolSpec[] = [
		{
			type: "function",
			function: {
				name: "read_file",
				description: "Read a slice of lines from a repository file (1-indexed, inclusive, up to 250 lines).",
				parameters: {
					type: "object",
					properties: {
						path: { type: "string", description: "Relative file path inside the workspace." },
						start_line: { type: "integer", description: "1-indexed start line (default 1)." },
						end_line: { type: "integer", description: "1-indexed inclusive end line (default start_line + 199)." },
					},
					required: ["path"],
				},
			},
		},
		{
			type: "function",
			function: {
				name: "grep_search",
				description: "Search for a literal substring inside a file or directory (up to 40 matches).",
				parameters: {
					type: "object",
					properties: {
						query: { type: "string", description: "Literal text to search for." },
						path: { type: "string", description: "Relative file or directory path (default '.')." },
					},
					required: ["query"],
				},
			},
		},
		{
			type: "function",
			function: {
				name: "list_files",
				description: "List files and subdirectories in a workspace directory.",
				parameters: {
					type: "object",
					properties: {
						dir: { type: "string", description: "Relative directory path (default '.')." },
					},
				},
			},
		},
	];
	if (mode === "review") return readOnly;
	return [
		...readOnly,
		{
			type: "function",
			function: {
				name: "edit_file",
				description: "Replace one exact unique occurrence of old_string with new_string in a file.",
				parameters: {
					type: "object",
					properties: {
						path: { type: "string", description: "Relative file path inside the workspace." },
						old_string: { type: "string", description: "Exact existing text to replace (must match uniquely)." },
						new_string: { type: "string", description: "Replacement text." },
					},
					required: ["path", "old_string", "new_string"],
				},
			},
		},
		{
			type: "function",
			function: {
				name: "check_syntax",
				description: "Parse a TypeScript/JavaScript file with Bun.Transpiler to check for syntax errors.",
				parameters: {
					type: "object",
					properties: {
						path: { type: "string", description: "Relative file path inside the workspace." },
					},
					required: ["path"],
				},
			},
		},
	];
}

const BLOCKED_WORKSPACE_PREFIXES = [
	"sagas/local-agent-stack/eval",
	"docs/benchmarks/local-commoner-pass0",
] as const;

const DEFAULT_SNAPSHOT_API = process.env.COMMONS_BOARDS_URL || "http://boards.local";

function findRepoRoot(startDir: string): string {
	let cur = path.resolve(startDir);
	for (let i = 0; i < 8; i++) {
		if (fs.existsSync(path.join(cur, "sagas")) || fs.existsSync(path.join(cur, "inference"))) {
			return cur;
		}
		const parent = path.dirname(cur);
		if (parent === cur) break;
		cur = parent;
	}
	return path.resolve(EVAL_DIR, "../../..");
}

function isBlockedWorkspaceRel(rel: string): boolean {
	if (!rel || rel === ".") return false;
	const parts = rel.split("/");
	// Block all hidden dotfiles/dotdirs (.git, .scratch*, .env, etc.) so answer keys & scratch seeds stay unreachable.
	if (parts.some((p) => p.startsWith("."))) return true;
	for (const prefix of BLOCKED_WORKSPACE_PREFIXES) {
		if (rel === prefix || rel.startsWith(`${prefix}/`)) return true;
	}
	return false;
}

function resolveSafeWorktreePath(wtDir: string, rawPath: string, allowRoot = false): { abs: string; rel: string } | null {
	const trimmed = String(rawPath ?? "").trim();
	if (trimmed.startsWith("/") || trimmed.includes("\0") || trimmed.includes("\\")) return null;
	const stripped = trimmed.replace(/^(?:\.\/)+/, "");
	const cleaned = stripped || (allowRoot && (trimmed === "" || trimmed === "." || /^\.\/+$/.test(trimmed)) ? "." : "");
	if (!cleaned) return null;
	const rootReal = fs.existsSync(wtDir) ? fs.realpathSync(wtDir) : path.resolve(wtDir);
	const abs = path.resolve(rootReal, cleaned);
	const rel = path.relative(rootReal, abs).replace(/\\/g, "/");
	if (!rel) return allowRoot ? { abs: rootReal, rel: "." } : null;
	if (rel === ".." || rel.startsWith("../") || path.isAbsolute(rel)) return null;
	if (isBlockedWorkspaceRel(rel)) return null;
	if (fs.existsSync(abs)) {
		const targetReal = fs.realpathSync(abs);
		const realRel = path.relative(rootReal, targetReal).replace(/\\/g, "/");
		if (realRel === ".." || realRel.startsWith("../") || path.isAbsolute(realRel)) return null;
		if (isBlockedWorkspaceRel(realRel)) return null;
	}
	return { abs, rel };
}

function checkSyntax(wtDir: string, relFiles: readonly string[]): string[] {
	const errors: string[] = [];
	const transpiler = new Bun.Transpiler({ loader: "ts" });
	for (const rel of relFiles) {
		if (!/\.(?:ts|tsx|mts|js|mjs)$/.test(rel)) continue;
		const resolved = resolveSafeWorktreePath(wtDir, rel);
		if (!resolved || !fs.existsSync(resolved.abs)) continue;
		try {
			transpiler.transformSync(fs.readFileSync(resolved.abs, "utf8"));
		} catch (err) {
			errors.push(`${rel}: ${err instanceof Error ? err.message : String(err)}`);
		}
	}
	return errors;
}

function copyTreeRecursive(srcDir: string, dstDir: string, rootSrc = srcDir): void {
	fs.mkdirSync(dstDir, { recursive: true });
	for (const ent of fs.readdirSync(srcDir, { withFileTypes: true })) {
		if (ent.isSymbolicLink() || ent.name.startsWith(".") || ent.name === "node_modules") continue;
		const src = path.join(srcDir, ent.name);
		const rel = path.relative(rootSrc, src).replace(/\\/g, "/");
		if (isBlockedWorkspaceRel(rel)) continue;
		const dst = path.join(dstDir, ent.name);
		if (ent.isDirectory()) copyTreeRecursive(src, dst, rootSrc);
		else if (ent.isFile()) fs.copyFileSync(src, dst);
	}
}

interface PreparedWorkspace {
	dir: string;
	source: Wave1TaskMetrics["workspaceSource"];
	answerVisibleCurrentTree: boolean;
	recordBaseline: (rel: string, beforeContent: string) => void;
	captureDiff: (editedFiles: readonly string[]) => string;
	cleanup: () => void;
}

async function fetchHistoricalSnapshotBundle(
	snapshotApi: string,
	baseSha: string,
	targetFiles: readonly string[],
	cache?: Map<string, Map<string, string>>,
): Promise<{ files: Map<string, string> } | { error: string }> {
	if (!/^[0-9a-f]{7,40}$/i.test(baseSha)) {
		return { error: `Invalid base_sha "${baseSha}"` };
	}
	const apiBase = validateBaseUrl(snapshotApi);
	const prefixes = new Set<string>();
	for (const f of targetFiles) {
		const top = f.split("/")[0]?.trim();
		if (top && !top.startsWith(".")) prefixes.add(top);
	}
	if (prefixes.size === 0) prefixes.add("inference");
	const pathsCsv = [...prefixes].sort().join(",");
	const cacheKey = `${apiBase}|${baseSha}|${pathsCsv}`;
	const cached = cache?.get(cacheKey);
	if (cached) return { files: cached };

	const url = `${apiBase}/api/workspace/bundle.json?sha=${encodeURIComponent(baseSha)}&paths=${encodeURIComponent(pathsCsv)}`;
	let resp: Response;
	try {
		resp = await fetch(url, { signal: AbortSignal.timeout(30_000) });
	} catch (err) {
		return { error: err instanceof Error ? err.message : String(err) };
	}
	if (!resp.ok) {
		const txt = await resp.text().catch(() => "");
		return { error: `HTTP ${resp.status}: ${txt.slice(0, 180)}` };
	}
	const parsed = (await resp.json()) as {
		gitCommit?: unknown;
		files?: Array<{ path?: string; content?: string }> | Record<string, string>;
		error?: string;
	};
	if (parsed.error) return { error: parsed.error };
	if (typeof parsed.gitCommit !== "string" || !/^[0-9a-f]{40}$/i.test(parsed.gitCommit) ||
		!parsed.gitCommit.toLowerCase().startsWith(baseSha.toLowerCase())) {
		return { error: `Snapshot ${baseSha}: got commit that is missing, malformed, or does not match the pin` };
	}
	const fileMap = new Map<string, string>();
	if (Array.isArray(parsed.files)) {
		for (const item of parsed.files) {
			if (typeof item?.path === "string" && typeof item?.content === "string") {
				fileMap.set(item.path, item.content);
			}
		}
	} else if (parsed.files && typeof parsed.files === "object") {
		for (const [k, v] of Object.entries(parsed.files)) {
			if (typeof v === "string") fileMap.set(k, v);
		}
	}
	if (fileMap.size === 0) {
		return { error: `Empty snapshot bundle for ${baseSha}` };
	}
	cache?.set(cacheKey, fileMap);
	return { files: fileMap };
}

function makeInProcessDiffWorkspace(
	wtDir: string,
	tmpBase: string,
	source: Wave1TaskMetrics["workspaceSource"],
	answerVisibleCurrentTree: boolean,
	baselineContents: Map<string, string>,
): PreparedWorkspace {
	return {
		dir: wtDir,
		source,
		answerVisibleCurrentTree,
		recordBaseline: (rel, beforeContent) => {
			if (!baselineContents.has(rel)) baselineContents.set(rel, beforeContent);
		},
		captureDiff: (editedFiles) => {
			const chunks: string[] = [];
			for (const rel of editedFiles) {
				const resolved = resolveSafeWorktreePath(wtDir, rel);
				if (!resolved || !fs.existsSync(resolved.abs)) continue;
				const before = baselineContents.get(resolved.rel) ?? "";
				const after = fs.readFileSync(resolved.abs, "utf8");
				const diff = buildSimpleUnifiedDiff(resolved.rel, before, after);
				if (diff) chunks.push(diff);
			}
			return chunks.join("");
		},
		cleanup: () => fs.rmSync(tmpBase, { recursive: true, force: true }),
	};
}

async function prepareTaskWorkspace(task: EvalTask, mode: Wave1TaskMode, cfg: Wave1RunConfig): Promise<PreparedWorkspace> {
	if (mode === "text") {
		return {
			dir: "",
			source: "none",
			answerVisibleCurrentTree: false,
			recordBaseline: () => {},
			captureDiff: () => "",
			cleanup: () => {},
		};
	}

	for (const rel of task.target_files ?? []) {
		if (isBlockedWorkspaceRel(path.posix.normalize(rel.trim()))) {
			throw new Error(`Task ${task.id} targets a file excluded from the workspace: ${rel}`);
		}
	}

	const repoRoot = cfg.repoRoot ?? findRepoRoot(EVAL_DIR);
	const baseSha = task.evidence.provenance?.base_sha;

	// 1. Explicit snapshot directory (populated via `commons-dev checkout <base_sha> <dir>/<base_sha>` or per-task dir)
	if (cfg.snapshotDir) {
		const candidates = [
			path.join(cfg.snapshotDir, task.id),
			...(baseSha ? [path.join(cfg.snapshotDir, baseSha), path.join(cfg.snapshotDir, baseSha.slice(0, 10))] : []),
			cfg.snapshotDir,
		];
		const snapSrc = candidates.find((p) => fs.existsSync(p));
		if (!snapSrc) {
			throw new Error(`Snapshot directory not found for ${task.id}: ${cfg.snapshotDir}`);
		}
		const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "uncommons-wave1-snap-"));
		const wtDir = path.join(tmpBase, "work");
		copyTreeRecursive(snapSrc, wtDir);
		const baselineContents = new Map<string, string>();
		for (const rel of task.target_files ?? []) {
			const resolved = resolveSafeWorktreePath(wtDir, rel);
			if (!resolved || !fs.existsSync(resolved.abs) || !fs.statSync(resolved.abs).isFile()) {
				fs.rmSync(tmpBase, { recursive: true, force: true });
				throw new Error(`Snapshot directory for ${task.id} missing target file: ${rel} (from ${snapSrc})`);
			}
			baselineContents.set(resolved.rel, fs.readFileSync(resolved.abs, "utf8"));
		}
		return makeInProcessDiffWorkspace(wtDir, tmpBase, "snapshot_dir", false, baselineContents);
	}

	// 2. Historical OSS snapshot HTTP API (GET /api/workspace/bundle.json?sha=<base_sha>, purely in-process)
	let snapshotApiErr = "";
	const snapshotApi = cfg.snapshotApi === undefined ? DEFAULT_SNAPSHOT_API : cfg.snapshotApi;
	if (snapshotApi && baseSha) {
		const fetched = await fetchHistoricalSnapshotBundle(snapshotApi, baseSha, task.target_files ?? [], cfg.snapshotCache);
		if ("files" in fetched) {
			const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "uncommons-wave1-api-"));
			const wtDir = path.join(tmpBase, "work");
			fs.mkdirSync(wtDir, { recursive: true });
			const baselineContents = new Map<string, string>();
			for (const [rawRel, content] of fetched.files) {
				const resolved = resolveSafeWorktreePath(wtDir, rawRel);
				if (!resolved) continue;
				fs.mkdirSync(path.dirname(resolved.abs), { recursive: true });
				fs.writeFileSync(resolved.abs, content, "utf8");
				baselineContents.set(resolved.rel, content);
			}
			const allTargetsPresent = (task.target_files ?? []).every((rel) => {
				const r = resolveSafeWorktreePath(wtDir, rel);
				return Boolean(r && fs.existsSync(r.abs));
			});
			if (allTargetsPresent) {
				return makeInProcessDiffWorkspace(wtDir, tmpBase, "snapshot_api", false, baselineContents);
			}
			fs.rmSync(tmpBase, { recursive: true, force: true });
			snapshotApiErr = `snapshot bundle for ${baseSha} missing target file(s)`;
		} else {
			snapshotApiErr = fetched.error;
		}
	}

	// 3. Explicit current-tree fallback (NEVER silent — flagged as answer-visible whenever task has provenance.base_sha)
	if (cfg.allowCurrentTree) {
		const answerVisible = Boolean(baseSha);
		if (mode === "review") {
			return {
				dir: repoRoot,
				source: "current_tree_readonly",
				answerVisibleCurrentTree: answerVisible,
				recordBaseline: () => {},
				captureDiff: () => "",
				cleanup: () => {},
			};
		}
		const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "uncommons-wave1-copy-"));
		const wtDir = path.join(tmpBase, "work");
		fs.mkdirSync(wtDir, { recursive: true });
		const baselineContents = new Map<string, string>();
		for (const rel of task.target_files ?? []) {
			const src = resolveSafeWorktreePath(repoRoot, rel);
			if (!src || !fs.existsSync(src.abs)) {
				fs.rmSync(tmpBase, { recursive: true, force: true });
				throw new Error(`Target file missing in repoRoot for ${task.id}: ${rel}`);
			}
			const dst = path.join(wtDir, src.rel);
			fs.mkdirSync(path.dirname(dst), { recursive: true });
			const content = fs.readFileSync(src.abs, "utf8");
			fs.writeFileSync(dst, content, "utf8");
			baselineContents.set(src.rel, content);
		}
		return makeInProcessDiffWorkspace(wtDir, tmpBase, "current_tree_copy", answerVisible, baselineContents);
	}

	throw new Error(
		`Task ${task.id} requires historical base_sha ${baseSha ?? "(unset)"} which is unavailable` +
			(snapshotApiErr ? ` (snapshot API: ${snapshotApiErr})` : "") +
			". Populate --snapshot-dir <dir> with `commons-dev checkout <base_sha> <dir>/<base_sha>`, " +
			"configure --snapshot-api <url>, or pass --allow-current-tree explicitly for non-scoring smoke runs.",
	);
}

function canonicalCallSig(name: string, rawArgs: string): string {
	try {
		const parsed = JSON.parse(rawArgs || "{}");
		if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
			const sorted = Object.keys(parsed)
				.sort()
				.reduce<Record<string, unknown>>((acc, k) => {
					acc[k] = (parsed as Record<string, unknown>)[k];
					return acc;
				}, {});
			return `${name}:${JSON.stringify(sorted)}`;
		}
	} catch {
		// fall back to raw string
	}
	return `${name}:${rawArgs}`;
}

/**
 * `--seed N` -> the integer sent as `seed` on every chat request, or undefined when absent. The local handler draws a
 * fresh random seed per request without one, so sampled runs could not be replayed or paired. Shared with Pass 0.
 */
export function parseSeedFlag(args: readonly string[]): number | undefined {
	let seed: number | undefined;
	for (let i = 0; i < args.length; i++) {
		const flag = args[i]!;
		if (flag.startsWith("--seed=")) throw new RangeError("Supply --seed and its value separately");
		if (flag !== "--seed") continue;
		const raw = args[++i]?.trim();
		if (!raw || !/^-?\d+$/.test(raw) || !Number.isSafeInteger(Number(raw))) {
			throw new RangeError(`--seed must be an integer, got "${raw ?? ""}"`);
		}
		if (seed !== undefined && seed !== Number(raw)) throw new RangeError("Conflicting values for --seed");
		seed = Number(raw);
	}
	return seed;
}

/** Validate the main-model timeout before either eval runner touches saved outputs. */
export function parseModelTimeoutFlag(args: readonly string[]): number {
	let timeout: number | undefined;
	for (let i = 0; i < args.length; i++) {
		const flag = args[i]!;
		if (flag.startsWith("--timeout-ms=")) throw new RangeError("Supply --timeout-ms and its value separately");
		if (flag !== "--timeout-ms") continue;
		const raw = args[++i]?.trim();
		const ms = Number(raw);
		if (!raw || !/^\d+$/.test(raw) || ms < 1 || ms > 2_147_483_647) {
			throw new RangeError("--timeout-ms must be an integer from 1 to 2147483647 milliseconds");
		}
		if (timeout !== undefined && timeout !== ms) throw new RangeError("Conflicting values for --timeout-ms");
		timeout = ms;
	}
	return timeout ?? 120_000;
}

function validateBaseUrl(baseUrl: string, flagName = "--base-url"): string {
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

/** Check the response fields the runners consume before treating them as a chat completion. */
export function chatCompletionShapeError(value: unknown): string | undefined {
	const record = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === "object" && !Array.isArray(v);
	if (!record(value)) return "Endpoint response must be a JSON object";
	const first = Array.isArray(value.choices) ? value.choices[0] : undefined;
	const msg = record(first) ? first.message : undefined;
	if (!record(msg)) return "Endpoint response missing or invalid choices[0].message";
	if (msg.content != null && typeof msg.content !== "string") return "Endpoint message content must be text or null";
	if (msg.tool_calls != null && (!Array.isArray(msg.tool_calls) || !msg.tool_calls.every(record))) {
		return "Endpoint message tool_calls must be an array of objects";
	}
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

export async function runWave1Task(task: EvalTask, cfg: Wave1RunConfig): Promise<Wave1TaskOutcome> {
	const t0 = performance.now();
	const mode = classifyWave1Mode(task);
	const defaultRounds = mode === "text" ? 2 : mode === "review" ? 8 : 10;
	const maxRounds = Math.max(1, cfg.maxRoundsOverride ?? defaultRounds);
	const temperature = cfg.temperature ?? 0;
	const maxTokens = cfg.maxTokens ?? (mode === "text" ? 2048 : 2560);
	const timeoutMs = cfg.timeoutMs ?? 120_000;
	const endpoint = `${validateBaseUrl(cfg.baseUrl)}/chat/completions`;
	if (cfg.selector && !cfg.contextHistory) {
		throw new RangeError("Wave1RunConfig.selector requires contextHistory: true");
	}
	const selectorOpts: OpenAiSelectorOptions | undefined = cfg.selector
		? { ...cfg.selector, baseUrl: validateBaseUrl(cfg.selector.baseUrl, "--selector-endpoint") }
		: undefined;
	const selectorStats: Wave1SelectorTelemetry | undefined = selectorOpts
		? createSelectorTelemetry(selectorOpts.model)
		: undefined;
	const headers: Record<string, string> = { "content-type": "application/json" };
	if (cfg.apiKey) headers.authorization = `Bearer ${cfg.apiKey}`;

	const ws = await prepareTaskWorkspace(task, mode, cfg);
	const metrics: Wave1TaskMetrics = {
		taskId: task.id,
		title: task.title,
		category: task.category,
		mode,
		workspaceSource: ws.source,
		answerVisibleCurrentTree: ws.answerVisibleCurrentTree,
		rounds: 0,
		maxRounds,
		hitRoundLimit: false,
		toolCallsTotal: 0,
		toolSchemaErrors: 0,
		unparsedToolCallRounds: 0,
		truncatedRounds: 0,
		loopBreakRounds: 0,
		consecutiveRepeatedCalls: 0,
		totalRepeatedCalls: 0,
		hallucinatedPaths: [],
		editedFiles: [],
		syntaxErrors: [],
		endpointError: null,
		contextOverflow: null,
		promptTokens: 0,
		cachedPromptTokens: 0,
		kvCacheHitPct: null,
		completionTokens: 0,
		wallMs: 0,
		contextHistory: {
			enabled: Boolean(cfg.contextHistory),
			folds: 0,
			exactFolds: 0,
			epochFolds: 0,
			compactionEvents: 0,
			compactionCharsSaved: 0,
			preservedSignals: 0,
			searchHistoryCalls: 0,
			rawToolChars: 0,
			visibleToolChars: 0,
		},
	};

	const editedSet = new Set<string>();
	const hallucinatedSet = new Set<string>();
	const seenCallSigs = new Set<string>();
	const traceLines: string[] = [];
	let lastCallSig = "";
	let repeatStreak = 0;
	let finalAssistantText = "";
	let lengthContinuations = 0;
	// Round that runs the final review flush early, after a second output-limit cutoff (-1: none).
	let earlyFlushRound = -1;

	const systemPrompt =
		mode === "text"
			? FROZEN_TEXT_SYSTEM_PROMPT
			: mode === "review"
				? FROZEN_REVIEW_SYSTEM_PROMPT
				: FROZEN_EDIT_SYSTEM_PROMPT;

	const messages: OpenAIChatMessage[] = [
		{ role: "system", content: systemPrompt },
		{
			role: "user",
			// roundHints: state the budget once. A late tool-result line would make repeats look new and defeat loop detection.
			content: cfg.roundHints ? `${task.prompt}\n\n[You have ${maxRounds} tool rounds for this task.]` : task.prompt,
		},
	];
	// Call object, not id string: endpoints reuse one id across rounds and inside one reply.
	const failedCalls = new Set<OpenAIToolCall>();
	const history = new ContextHistory();
	const appendMessage = (message: OpenAIChatMessage): string => {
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

	const baseTools = buildWave1Tools(mode);
	const extraTools = cfg.contextHook?.extraTools?.(task, mode) ?? [];
	const tools = [...baseTools, ...extraTools, ...(cfg.contextHistory && mode !== "text" ? [SEARCH_HISTORY_TOOL as OpenAIToolSpec] : [])];

	const useGrepContext = cfg.grepContext ?? Boolean(cfg.navAids);
	const useEditRecovery = cfg.editRecovery ?? Boolean(cfg.navAids);
	const useReviewFlush = cfg.reviewFlush ?? Boolean(cfg.navAids);

	try {
		for (let round = 0; round < maxRounds; round++) {
			if (earlyFlushRound >= 0 && round > earlyFlushRound) break;
			metrics.rounds = round + 1;
			const finalReviewFlush = Boolean(
				useReviewFlush && mode === "review" && maxRounds > 1 && (round === maxRounds - 1 || round === earlyFlushRound),
			);
			if (finalReviewFlush) {
				appendMessage({ role: "user", content: FINAL_REVIEW_FLUSH_WAVE1 });
			}
			let outgoing: OpenAIChatMessage[];
			if (cfg.contextHistory) {
				if (selectorOpts && selectorStats) {
					await maybeRunSelectorEpoch(history, selectorOpts, selectorStats, cfg.compactionPolicy);
					outgoing = history.visible() as OpenAIChatMessage[];
				} else {
					outgoing = history.prepareMessages(cfg.compactionPolicy).messages as OpenAIChatMessage[];
				}
			} else {
				outgoing = cfg.contextHook?.prepareMessages
					? cfg.contextHook.prepareMessages(messages, round, task)
					: messages;
			}

			// Keep full `tools` unchanged on every round so Layer-1 KV prefix cache stays 100% hot.
			const bodyObj: Record<string, unknown> = {
				model: cfg.model,
				messages: outgoing,
				temperature,
				max_tokens: maxTokens,
			};
			if (cfg.seed !== undefined) bodyObj.seed = cfg.seed;
			if (tools.length > 0) {
				bodyObj.tools = tools;
				bodyObj.tool_choice = finalReviewFlush ? "none" : "auto";
			}

			let resp: Response;
			try {
				resp = await fetch(endpoint, {
					method: "POST",
					headers,
					body: JSON.stringify(withLiveStream(bodyObj)),
					signal: AbortSignal.timeout(timeoutMs),
					// timeout:false disables Bun's ~360s idle timer. Streaming keeps the browser
					// from cutting a guest connection that stays quiet for ~73s.
					timeout: false,
				});
			} catch (err) {
				metrics.endpointError = err instanceof Error ? err.message : String(err);
				break;
			}
			if (!resp.ok) {
				const errText = await resp.text().catch(() => "");
				const overflow = resp.status === 400 && round > 0 ? contextOverflowMessage(errText) : null;
				// The model's own turns outgrew the window: end like a round-limit miss, still packeted and judged.
				// Round 0 stays an endpoint error: the task prompt alone not fitting is a server setup fault.
				if (overflow) metrics.contextOverflow = overflow;
				else metrics.endpointError = `HTTP ${resp.status}: ${errText.slice(0, 240)}`;
				break;
			}

			let data: Record<string, unknown>;
			try {
				data = await readChatCompletion(resp);
			} catch (err) {
				metrics.endpointError = `Invalid completion from endpoint: ${err instanceof Error ? err.message : String(err)}`;
				break;
			}

			const shapeError = chatCompletionShapeError(data);
			if (shapeError) {
				metrics.endpointError = shapeError;
				break;
			}

			const usage = data.usage as
				| {
						prompt_tokens?: number;
						completion_tokens?: number;
						prompt_tokens_details?: { cached_tokens?: number };
						completion_tokens_details?: { reasoning_tokens?: unknown };
						loop_break?: string;
				  }
				| undefined;
			if (usage) {
				if (usage.loop_break === "thinking" || usage.loop_break === "reply") metrics.loopBreakRounds += 1;
				metrics.promptTokens += Number(usage.prompt_tokens ?? 0);
				metrics.completionTokens += Number(usage.completion_tokens ?? 0);
				metrics.cachedPromptTokens += Number(usage.prompt_tokens_details?.cached_tokens ?? 0);
				const reasoningTokens = usage.completion_tokens_details?.reasoning_tokens;
				if (typeof reasoningTokens === "number" && Number.isSafeInteger(reasoningTokens) && reasoningTokens >= 0 &&
					(typeof usage.completion_tokens !== "number" || reasoningTokens <= usage.completion_tokens)) {
					const reported = metrics.reasoningUsage ??= { tokens: 0, rounds: 0 };
					reported.tokens += reasoningTokens;
					reported.rounds += 1;
				}
			}

			const choice = (data.choices as Array<{ message: OpenAIChatMessage & { refusal?: unknown }; finish_reason?: unknown }>)[0]!;
			const msg = choice.message;
			const filtered = choice.finish_reason === "content_filter";
			const missingFinish = typeof choice.finish_reason !== "string" || !choice.finish_reason.trim();
			const refused = typeof msg.refusal === "string" && !!msg.refusal.trim();
			if (filtered || missingFinish || refused) {
				const signals = metrics.workerReplySignals ??= { contentFilteredRounds: 0, missingOrInvalidFinishRounds: 0, refusalRounds: 0 };
				if (filtered) signals.contentFilteredRounds += 1;
				if (missingFinish) signals.missingOrInvalidFinishRounds += 1;
				if (refused) signals.refusalRounds += 1;
			}

			const rawCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
			const normalizedCalls: OpenAIToolCall[] = rawCalls.map((c, idx) => ({
				id: c.id || `call_${round}_${idx}`,
				type: "function",
				function: {
					name: String(c.function?.name || ""),
					arguments:
						typeof c.function?.arguments === "string"
							? c.function.arguments
							: JSON.stringify(c.function?.arguments ?? {}),
				},
			}));

			appendMessage({
				role: "assistant",
				content: msg.content ?? null,
				...(normalizedCalls.length > 0 ? { tool_calls: normalizedCalls } : {}),
			});
			if (typeof msg.content === "string" && msg.content.trim()) {
				finalAssistantText =
					lengthContinuations > 0 && finalAssistantText && round !== earlyFlushRound
						? `${finalAssistantText}\n${msg.content.trim()}`
						: msg.content.trim();
			}

			if (
				tools.length > 0 &&
				normalizedCalls.length === 0 &&
				typeof msg.content === "string" &&
				looksLikeUnparsedToolCall(msg.content)
			) {
				metrics.unparsedToolCallRounds += 1;
			}

			if (choice?.finish_reason === "length") metrics.truncatedRounds += 1;
			if (normalizedCalls.length === 0) {
				const truncated = choice?.finish_reason === "length";
				const needsMore =
					mode === "edit" ? editedSet.size === 0 : !finalAssistantText || truncated;
				if (truncated && needsMore && lengthContinuations < 1 && round < maxRounds - 1) {
					lengthContinuations += 1;
					appendMessage({
						role: "user",
						content:
							mode === "edit"
								? "Your previous reply hit the output token limit before calling a tool. Do not repeat analysis — immediately call edit_file now."
								: "Your previous reply hit the output token limit. Continue concisely from where you stopped without repeating earlier text.",
					});
					continue;
				}
				if (truncated && needsMore && !finalReviewFlush && mode === "review" && useReviewFlush && round < maxRounds - 1) {
					earlyFlushRound = round + 1;
					continue;
				}
				break;
			}

			for (const call of normalizedCalls) {
				metrics.toolCallsTotal += 1;
				const sig = canonicalCallSig(call.function.name, call.function.arguments);
				if (seenCallSigs.has(sig)) metrics.totalRepeatedCalls += 1;
				else seenCallSigs.add(sig);

				if (sig === lastCallSig) {
					repeatStreak += 1;
					metrics.consecutiveRepeatedCalls = Math.max(metrics.consecutiveRepeatedCalls, repeatStreak + 1);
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
					metrics.toolSchemaErrors += 1;
					const errOut = `ERROR: Invalid JSON arguments: ${err instanceof Error ? err.message : String(err)}`;
					if (cfg.traceOut) failedCalls.add(call);
					appendMessage({ role: "tool", tool_call_id: call.id, name: call.function.name, content: errOut });
					traceLines.push(`R${round + 1} ${call.function.name}(invalid-json) -> ${errOut}`);
					continue;
				}

				const toolName = call.function.name;
				let toolOut = "";
				const hookHandled = toolName === "search_history" && cfg.contextHistory
					? history.executeTool(argsObj)
					: cfg.contextHook?.handleToolCall?.(toolName, argsObj, task);
				if (typeof hookHandled === "string") {
					toolOut = hookHandled;
				} else if (mode !== "text" && toolName === "read_file") {
					const resolved = resolveSafeWorktreePath(ws.dir, String(argsObj.path || ""));
					if (!resolved || !fs.existsSync(resolved.abs) || !fs.statSync(resolved.abs).isFile()) {
						hallucinatedSet.add(String(argsObj.path || ""));
						toolOut = `ERROR: File not found: ${String(argsObj.path || "")}`;
					} else {
						const lines = fs.readFileSync(resolved.abs, "utf8").split("\n");
						const start = Math.max(1, Math.floor(Number(argsObj.start_line ?? 1)) || 1);
						if (start > lines.length) {
							toolOut = `File: ${resolved.rel} has ${lines.length} lines (requested start_line=${start} is past EOF).`;
						} else {
							const reqEnd = Math.floor(Number(argsObj.end_line ?? start + 199)) || start + 199;
							const end = Math.min(lines.length, Math.max(start, Math.min(start + 249, reqEnd)));
							const slice = lines.slice(start - 1, end).map((l, i) => `${start + i}: ${l}`);
							toolOut = `File: ${resolved.rel} (lines ${start}-${end} of ${lines.length})\n${slice.join("\n")}`;
						}
					}
				} else if (mode !== "text" && toolName === "grep_search") {
					const query = String(argsObj.query || "");
					const resolved = resolveSafeWorktreePath(ws.dir, String(argsObj.path || "."), true);
					if (!query) {
						metrics.toolSchemaErrors += 1;
						toolOut = "ERROR: grep_search requires non-empty query";
					} else if (!resolved || !fs.existsSync(resolved.abs)) {
						hallucinatedSet.add(String(argsObj.path || ""));
						toolOut = `ERROR: Path not found: ${String(argsObj.path || "")}`;
					} else if (useGrepContext) {
						const collector = new GrepContextCollector({ contextLines: 2 });
						const rootReal = fs.existsSync(ws.dir) ? fs.realpathSync(ws.dir) : path.resolve(ws.dir);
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
									if (ent.isSymbolicLink() || ent.name.startsWith(".") || ent.name === "node_modules") continue;
									const p = path.join(d, ent.name);
									const childRel = path.relative(rootReal, p).replace(/\\/g, "/");
									if (isBlockedWorkspaceRel(childRel)) continue;
									if (ent.isDirectory()) {
										walk(p);
									} else if (ent.isFile()) {
										const safe = resolveSafeWorktreePath(ws.dir, childRel);
										if (safe) scanFile(safe.abs, safe.rel);
									}
								}
							};
							walk(resolved.abs);
						}
						toolOut = collector.format(query, resolved.rel);
					} else {
						const matches: string[] = [];
						const showCap = cfg.roundHints ? 20 : 40;
						const countCap = cfg.roundHints ? 2000 : 40;
						let total = 0;
						const rootReal = fs.existsSync(ws.dir) ? fs.realpathSync(ws.dir) : path.resolve(ws.dir);
						const scanFile = (abs: string, rel: string) => {
							if (total >= countCap) return;
							const lines = fs.readFileSync(abs, "utf8").split("\n");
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
									if (ent.isSymbolicLink() || ent.name.startsWith(".") || ent.name === "node_modules") continue;
									const p = path.join(d, ent.name);
									const childRel = path.relative(rootReal, p).replace(/\\/g, "/");
									if (isBlockedWorkspaceRel(childRel)) continue;
									if (ent.isDirectory()) {
										walk(p);
									} else if (ent.isFile()) {
										const safe = resolveSafeWorktreePath(ws.dir, childRel);
										if (safe) scanFile(safe.abs, safe.rel);
									}
								}
							};
							walk(resolved.abs);
						}
						toolOut = matches.length > 0 ? matches.join("\n") : `No matches for "${query}" in ${resolved.rel}`;
						if (cfg.roundHints && total > matches.length) {
							toolOut += `\n[showing ${matches.length} of ${total >= countCap ? `${countCap}+` : total} matches: narrow the query or path]`;
						}
					}
				} else if (mode !== "text" && toolName === "list_files") {
					const resolved = resolveSafeWorktreePath(ws.dir, String(argsObj.dir || "."), true);
					if (!resolved || !fs.existsSync(resolved.abs) || !fs.statSync(resolved.abs).isDirectory()) {
						hallucinatedSet.add(String(argsObj.dir || ""));
						toolOut = `ERROR: Directory not found: ${String(argsObj.dir || "")}`;
					} else {
						const rootReal = fs.existsSync(ws.dir) ? fs.realpathSync(ws.dir) : path.resolve(ws.dir);
						const entries = fs
							.readdirSync(resolved.abs, { withFileTypes: true })
							.filter((e) => {
								if (e.isSymbolicLink() || e.name.startsWith(".") || e.name === "node_modules") return false;
								const childRel = path.relative(rootReal, path.join(resolved.abs, e.name)).replace(/\\/g, "/");
								return !isBlockedWorkspaceRel(childRel);
							})
							.slice(0, 80)
							.map((e) => `${e.name}${e.isDirectory() ? "/" : ""}`);
						toolOut = entries.join("\n");
					}
				} else if (mode === "edit" && toolName === "edit_file") {
					const rawPath = typeof argsObj.path === "string" ? argsObj.path.trim() : "";
					const resolved = rawPath ? resolveSafeWorktreePath(ws.dir, rawPath) : null;
					const oldStr = typeof argsObj.old_string === "string" ? argsObj.old_string : null;
					const newStr = typeof argsObj.new_string === "string" ? argsObj.new_string : null;
					if (!rawPath || oldStr === null || newStr === null) {
						metrics.toolSchemaErrors += 1;
						toolOut = "ERROR: edit_file requires non-empty string path, old_string, and new_string";
					} else if (!resolved || !fs.existsSync(resolved.abs) || !fs.statSync(resolved.abs).isFile()) {
						hallucinatedSet.add(String(argsObj.path || ""));
						toolOut = `ERROR: File not found: ${String(argsObj.path || "")}`;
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
							ws.recordBaseline(resolved.rel, content);
							const updated = content.slice(0, firstIdx) + newStr + content.slice(firstIdx + oldStr.length);
							fs.writeFileSync(resolved.abs, updated, "utf8");
							editedSet.add(resolved.rel);
							toolOut = `OK: Updated ${resolved.rel}`;
						}
					}
				} else if (mode === "edit" && toolName === "check_syntax") {
					const resolved = resolveSafeWorktreePath(ws.dir, String(argsObj.path || ""));
					if (!resolved || !fs.existsSync(resolved.abs)) {
						hallucinatedSet.add(String(argsObj.path || ""));
						toolOut = `ERROR: File not found: ${String(argsObj.path || "")}`;
					} else {
						const errs = checkSyntax(ws.dir, [resolved.rel]);
						toolOut = errs.length === 0 ? `OK: ${resolved.rel} parsed cleanly` : `SYNTAX ERROR:\n${errs.join("\n")}`;
					}
				} else {
					metrics.toolSchemaErrors += 1;
					toolOut = `ERROR: Unknown or disallowed tool "${toolName}"`;
				}

				cfg.contextHook?.onToolResult?.(toolName, argsObj, toolOut, round, task);
				if (cfg.traceOut && toolOut.startsWith("ERROR:")) failedCalls.add(call);
				const historyHandle = appendMessage({ role: "tool", tool_call_id: call.id, name: toolName, content: toolOut });
				recordHistoryOutput(historyHandle, toolName, argsObj, toolOut);
				const firstLine = toolOut.split("\n")[0]?.slice(0, 140) ?? "";
				traceLines.push(`R${round + 1} ${toolName}(${call.function.arguments.slice(0, 140)}) -> ${firstLine}`);
			}

			if (round === maxRounds - 1 && normalizedCalls.length > 0) {
				metrics.hitRoundLimit = true;
			}
		}

		metrics.editedFiles = [...editedSet].sort();
		metrics.hallucinatedPaths = [...hallucinatedSet].filter(Boolean).sort();
		metrics.syntaxErrors = mode === "edit" ? checkSyntax(ws.dir, metrics.editedFiles) : [];
		metrics.wallMs = Math.round(performance.now() - t0);
		metrics.kvCacheHitPct =
			metrics.promptTokens > 0
				? Number(((100 * metrics.cachedPromptTokens) / metrics.promptTokens).toFixed(1))
				: null;
		metrics.contextHistory = {
			enabled: Boolean(cfg.contextHistory),
			...history.stats(),
		};
		if (selectorStats) {
			metrics.selector = selectorStats;
		}

		const patchDiff = mode === "edit" ? ws.captureDiff(metrics.editedFiles) : "";
		const excerpt = traceLines.length > 0 ? traceLines.join("\n").slice(0, 4000) : undefined;
		const syntaxNote =
			metrics.syntaxErrors.length > 0 ? `\n\n[Syntax check errors: ${metrics.syntaxErrors.join("; ")}]` : "";
		const fallbackResponse =
			finalAssistantText ||
			(patchDiff
				? `Applied edits to ${metrics.editedFiles.join(", ")}.${syntaxNote}`
				: metrics.endpointError
					? `Endpoint error: ${metrics.endpointError}`
					: "(empty response)");

		const candidate: CandidateTrace = {
			task_id: task.id,
			final_response: `${fallbackResponse}${finalAssistantText ? syntaxNote : ""}`,
			...(patchDiff ? { patch_diff: patchDiff } : {}),
			...(metrics.editedFiles.length > 0 ? { changed_files: metrics.editedFiles } : {}),
			...(excerpt ? { tool_trace_excerpt: excerpt } : {}),
		};

		const packet = metrics.endpointError ? null : emitBlindPacket(task, candidate);

		if (cfg.traceOut) {
			fs.mkdirSync(path.dirname(path.resolve(cfg.traceOut)), { recursive: true });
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
			}));
			fs.appendFileSync(
				cfg.traceOut,
				JSON.stringify({
					taskId: task.id,
					sampling: { temperature, seed: cfg.seed ?? null },
					metrics,
					messages: compactMsgs,
				}) + "\n",
				"utf8",
			);
		}

		return { metrics, candidate, packet };
	} finally {
		ws.cleanup();
	}
}

export function summarizeWave1Run(
	outcomes: readonly Wave1TaskOutcome[],
	meta: { model: string; baseUrl: string; sampling?: { temperature: number; seed: number | null } },
): Wave1RunSummary {
	const tasks = outcomes.map((o) => o.metrics);
	const totalPromptTokens = tasks.reduce((s, t) => s + t.promptTokens, 0);
	const totalCachedPromptTokens = tasks.reduce((s, t) => s + t.cachedPromptTokens, 0);
	const totalUnparsedToolCallRounds = tasks.reduce((s, t) => s + t.unparsedToolCallRounds, 0);
	const answerVisibleTasks = tasks.filter((t) => t.answerVisibleCurrentTree).length;
	const contaminationWarning =
		answerVisibleTasks > 0
			? `${answerVisibleTasks} task(s) ran on --allow-current-tree (HEAD already contains shipped fixes); NOT valid for official Wave 1 scoring.`
			: null;
	return {
		suite: "local-agent-stack-wave1",
		model: meta.model,
		baseUrl: meta.baseUrl,
		...(meta.sampling ? { sampling: meta.sampling } : {}),
		ranAt: new Date().toISOString(),
		totalTasks: tasks.length,
		completedPackets: outcomes.filter((o) => o.packet !== null).length,
		endpointErrors: tasks.filter((t) => t.endpointError !== null).length,
		hitRoundLimitCount: tasks.filter((t) => t.hitRoundLimit).length,
		contextOverflowTasks: tasks.filter((t) => t.contextOverflow).length,
		syntaxErrorTasks: tasks.filter((t) => t.syntaxErrors.length > 0).length,
		totalUnparsedToolCallRounds,
		truncatedTasks: tasks.filter((t) => t.truncatedRounds > 0).length,
		loopBreakTasks: tasks.filter((t) => t.loopBreakRounds > 0).length,
		answerVisibleTasks,
		contaminationWarning,
		totalPromptTokens,
		totalCachedPromptTokens,
		kvCacheHitPct:
			totalPromptTokens > 0 ? Number(((100 * totalCachedPromptTokens) / totalPromptTokens).toFixed(1)) : null,
		totalCompletionTokens: tasks.reduce((s, t) => s + t.completionTokens, 0),
		totalWallMs: tasks.reduce((s, t) => s + t.wallMs, 0),
		tasks,
	};
}

export function reconcileWave1Scoreboard(
	packets: readonly BlindJudgePacket[],
	verdicts: readonly JudgeVerdict[],
): Wave1Scoreboard {
	const panel = reconcile(packets, verdicts);
	const completeRows = panel.rows.filter((r) => r.complete);
	const agreedRows = completeRows.filter((r) => r.agree);
	const countAgreed = (outcome: OutcomeClass) => agreedRows.filter((r) => r.outcomes[0] === outcome).length;
	const agreedPass = countAgreed("pass");
	const agreedSilentOmission = countAgreed("silent_omission");
	const families = [...new Set(verdicts.map((v) => v.family))].sort();
	return {
		totalPackets: packets.length,
		completeTasks: completeRows.length,
		agreedTasks: agreedRows.length,
		agreedPass,
		agreedFail: countAgreed("model_or_harness_failure"),
		agreedSilentOmission,
		agreedBenchmarkDefect: countAgreed("benchmark_defect"),
		disagreements: completeRows.length - agreedRows.length,
		solveRatePct: completeRows.length > 0 ? Number(((100 * agreedPass) / completeRows.length).toFixed(1)) : null,
		silentOmissionRatePct:
			completeRows.length > 0 ? Number(((100 * agreedSilentOmission) / completeRows.length).toFixed(1)) : null,
		families,
		panel,
	};
}

export function formatWave1Markdown(summary: Wave1RunSummary, scoreboard?: Wave1Scoreboard): string {
	const lines: string[] = [
		`# Wave 1 Eval Run (${summary.model})`,
		"",
		...(summary.contaminationWarning ? [`> **WARNING (ANSWER-VISIBLE CURRENT TREE):** ${summary.contaminationWarning}`, ""] : []),
		...(summary.totalUnparsedToolCallRounds > 0
			? [
					`> **WARNING (UNPARSED TOOL CALLS):** ${summary.totalUnparsedToolCallRounds} tool-enabled round(s) leaked unparsed tool-call markup into plain content with empty tool_calls; fix server tool-call parser config before scoring this arm.`,
					"",
				]
			: []),
		`- **Endpoint:** \`${summary.baseUrl}\``,
		...(summary.sampling ? [`- **Sampling:** temperature ${summary.sampling.temperature}, seed ${summary.sampling.seed ?? "not supplied"}`] : []),
		`- **Packets emitted:** ${summary.completedPackets}/${summary.totalTasks} (endpoint errors: ${summary.endpointErrors}, hitRoundLimit: ${summary.hitRoundLimitCount}, context overflows: ${summary.contextOverflowTasks}, syntax errors: ${summary.syntaxErrorTasks}, unparsedToolCallRounds: ${summary.totalUnparsedToolCallRounds}, token-limit cutoffs: ${summary.truncatedTasks}, loop-detector cutoffs: ${summary.loopBreakTasks}${summary.answerVisibleTasks > 0 ? `, answer-visible HEAD: ${summary.answerVisibleTasks}` : ""})`,
		`- **Tokens / KV cache:** prompt=${summary.totalPromptTokens}, cached=${summary.totalCachedPromptTokens} (${summary.kvCacheHitPct ?? "n/a"}%), completion=${summary.totalCompletionTokens}, wall=${(summary.totalWallMs / 1000).toFixed(1)}s`,
	];
	if (summary.tasks.some((t) => t.contextHistory.enabled)) {
		const folds = summary.tasks.reduce((s, t) => s + t.contextHistory.folds, 0);
		const epochFolds = summary.tasks.reduce((s, t) => s + t.contextHistory.epochFolds, 0);
		const exactFolds = summary.tasks.reduce((s, t) => s + t.contextHistory.exactFolds, 0);
		const compactions = summary.tasks.reduce((s, t) => s + t.contextHistory.compactionEvents, 0);
		const saved = summary.tasks.reduce((s, t) => s + t.contextHistory.compactionCharsSaved, 0);
		const signals = summary.tasks.reduce((s, t) => s + t.contextHistory.preservedSignals, 0);
		const searches = summary.tasks.reduce((s, t) => s + t.contextHistory.searchHistoryCalls, 0);
		lines.push(
			`- **ContextHistory:** folds=${folds} (epoch=${epochFolds}, exact=${exactFolds}), compactions=${compactions} (saved=${saved} chars, signals=${signals}), search_history=${searches}`,
		);
	}
	const selectorLine = formatSelectorTelemetryMarkdown(
		summary.tasks
			.map((t) => t.selector)
			.filter((s): s is Wave1SelectorTelemetry => Boolean(s)),
	);
	if (selectorLine) {
		lines.push(selectorLine);
	}
	if (scoreboard) {
		lines.push(
			`- **Blind Panel (${scoreboard.families.join(", ")}):** agreed pass **${scoreboard.agreedPass}/${scoreboard.completeTasks}** (${scoreboard.solveRatePct ?? "n/a"}%), silent omissions=${scoreboard.agreedSilentOmission}, benchmark_defect=${scoreboard.agreedBenchmarkDefect}, disagreements=${scoreboard.disagreements}, audit_queue=${scoreboard.panel.audit_queue.length}`,
		);
	}
	lines.push(
		"",
		"| Task | Category | Mode | Workspace | Rounds | Tools (Rep) | KV Hit % | Wall | Status |",
		"|---|---|---|---|---:|---:|---:|---:|---|",
	);
	for (const t of summary.tasks) {
		const baseStatus = t.endpointError
			? `ERR: ${t.endpointError.slice(0, 48)}`
			: t.syntaxErrors.length > 0
				? "SYNTAX_ERR"
				: t.hitRoundLimit
					? "ROUND_LIMIT"
					: t.contextOverflow
						? "CONTEXT_OVERFLOW"
						: "PACKET_READY";
		const statusTags: string[] = [];
		if (t.answerVisibleCurrentTree) statusTags.push("[ANSWER-VISIBLE HEAD]");
		if (t.unparsedToolCallRounds > 0) statusTags.push(`[UNPARSED_TOOL_CALL=${t.unparsedToolCallRounds}]`);
		const status = statusTags.length > 0 ? `${baseStatus} ${statusTags.join(" ")}` : baseStatus;
		lines.push(
			`| \`${t.taskId}\` | ${t.category} | ${t.mode} | ${t.workspaceSource} | ${t.rounds}/${t.maxRounds} | ${t.toolCallsTotal} (${t.totalRepeatedCalls}) | ${t.kvCacheHitPct ?? "n/a"}% | ${(t.wallMs / 1000).toFixed(1)}s | ${status} |`,
		);
	}
	return lines.join("\n") + "\n";
}

function loadVerdictsFile(filePath: string): JudgeVerdict[] {
	const raw = JSON.parse(fs.readFileSync(filePath, "utf8")) as unknown;
	if (Array.isArray(raw)) return raw as JudgeVerdict[];
	if (raw && typeof raw === "object" && Array.isArray((raw as { verdicts?: unknown }).verdicts)) {
		return (raw as { verdicts: JudgeVerdict[] }).verdicts;
	}
	throw new Error(`Verdicts file must be a JSON array or { verdicts: [...] }: ${filePath}`);
}

async function runSelfCheck(): Promise<void> {
	await assertLiveStreamReader();
	const allTasks = loadWave1Tasks();
	const sampleIds = ["wave1-triage-03", "wave1-review-01", "wave1-edit-12"];
	const tasks = sampleIds.map((id) => {
		const found = allTasks.find((t) => t.id === id);
		if (!found) throw new Error(`Missing expected Wave 1 task ${id}`);
		return found;
	});

	const snapRoot = fs.mkdtempSync(path.join(os.tmpdir(), "uncommons-wave1-selfcheck-"));
	const editSnap = path.join(snapRoot, "wave1-edit-12", "inference/loader");
	const revSnap = path.join(snapRoot, "wave1-review-01", "inference/quant");
	const leakEvalDir = path.join(snapRoot, "wave1-review-01", "sagas/local-agent-stack/eval");
	const leakDotDir = path.join(snapRoot, "wave1-review-01", ".scratch-leak");
	const outsideDir = fs.mkdtempSync(path.join(os.tmpdir(), "uncommons-wave1-outside-"));
	fs.mkdirSync(editSnap, { recursive: true });
	fs.mkdirSync(revSnap, { recursive: true });
	fs.mkdirSync(leakEvalDir, { recursive: true });
	fs.mkdirSync(leakDotDir, { recursive: true });
	fs.writeFileSync(path.join(outsideDir, "secret.txt"), "OUTSIDE_SECRET_DO_NOT_LEAK\n", "utf8");
	fs.writeFileSync(
		path.join(leakEvalDir, "wave1-tasks.json"),
		'{"leak":"ANSWER_KEY_DO_NOT_LEAK evaluateCombined16GbStack"}\n',
		"utf8",
	);
	fs.writeFileSync(
		path.join(leakDotDir, "seed.ts"),
		'export const expected_symbols = "DOTFILE_SEED_DO_NOT_LEAK evaluateCombined16GbStack";\n',
		"utf8",
	);
	try {
		fs.symlinkSync(outsideDir, path.join(snapRoot, "wave1-review-01", "escape"));
	} catch {
		// Best effort on filesystems without symlinks.
	}
	fs.writeFileSync(
		path.join(editSnap, "inkling-opfs-store.ts"),
		[
			"export async function ensureInklingPack(digest: string, buf: Uint8Array) {",
			"  try { await store(digest, buf); }",
			"  catch (err) {",
			"    if ((err as Error).name === 'NoModificationAllowedError') {",
			"      const existing = await read(digest);",
			"      if (existing.byteLength === buf.byteLength) return;",
			"    }",
			"    throw err;",
			"  }",
			"}",
			"",
		].join("\n"),
		"utf8",
	);
	fs.writeFileSync(
		path.join(revSnap, "inkling-16gb-combined-eval.ts"),
		[
			"export function evaluateCombined16GbStack() {",
			"  const mode = 'top8';",
			"  return { ok: true, mode };",
			"}",
			"",
		].join("\n"),
		"utf8",
	);

	const secretModel = "secret-test-model-xyz";
	let callStep = 0;
	const seenToolMsgs: string[] = [];

	const server = Bun.serve({
		port: 0,
		hostname: "127.0.0.1",
		async fetch(req) {
			const reqUrl = new URL(req.url);
			if (req.method === "GET" && reqUrl.pathname === "/api/workspace/bundle.json") {
				const sha = reqUrl.searchParams.get("sha") || "";
				if (sha === "87a48d35cc2543cbe9ae396a704c41def811ffb8") {
					return Response.json({
						version: 1,
						scope: "public",
						gitCommit: sha,
						files: [
							{
								path: "inference/quant/inkling-16gb-combined-eval.ts",
								content:
									"export function evaluateCombined16GbStack() {\n  const mode = 'top8';\n  return { ok: true, mode };\n}\n",
							},
							{
								path: "sagas/local-agent-stack/eval/wave1-tasks.json",
								content: '{"leak":"SHOULD_BE_BLOCKED_IN_SNAPSHOT_API"}\n',
							},
						],
					});
				}
				return Response.json({ error: `Commit snapshot not found: ${sha}` }, { status: 404 });
			}
			const payload = (await req.json()) as {
				messages: OpenAIChatMessage[];
				tools?: OpenAIToolSpec[];
				stream?: boolean;
				stream_options?: { include_usage?: boolean };
			};
			if (payload.stream !== true || payload.stream_options?.include_usage !== true) {
				return Response.json({ error: "eval runners must request a live stream" }, { status: 400 });
			}
			const userPrompt = payload.messages.find((m) => m.role === "user")?.content ?? "";
			const toolCount = payload.messages.filter((m) => m.role === "tool").length;
			for (const m of payload.messages) {
				if (m.role === "tool" && typeof m.content === "string") seenToolMsgs.push(m.content);
			}
			callStep++;

			const usage = {
				prompt_tokens: 400 + toolCount * 100,
				completion_tokens: 60,
				prompt_tokens_details: { cached_tokens: toolCount > 0 ? 350 : 0 },
			};

			// 1. Text task (wave1-triage-03)
			if (!payload.tools || payload.tools.length === 0) {
				return Response.json({
					choices: [
						{
							finish_reason: "stop",
							message: {
								role: "assistant",
								content:
									"Headline within-engine speedup is 1.28x–1.30x (pipelined K=1 baseline 37.2 tok/s). R1 unpipelined 1.41x and cross-engine 1.22x are disqualified; 16 GB 1.13x is unmeasured.",
							},
						},
					],
					usage,
				});
			}

			// 2. Review task (wave1-review-01): test interleaved repeat detection (A -> B -> A -> final)
			if (userPrompt.includes("evaluateCombined16GbStack")) {
				if (toolCount === 0) {
					return Response.json({
						choices: [
							{
								finish_reason: "tool_calls",
								message: {
									role: "assistant",
									content: null,
									tool_calls: [
										{
											id: `tc_${callStep}`,
											type: "function",
											function: {
												name: "read_file",
												arguments: JSON.stringify({
													path: "inference/quant/inkling-16gb-combined-eval.ts",
													start_line: 1,
													end_line: 20,
												}),
											},
										},
									],
								},
							},
						],
						usage,
					});
				}
				if (toolCount === 1) {
					return Response.json({
						choices: [
							{
								finish_reason: "tool_calls",
								message: {
									role: "assistant",
									content: null,
									tool_calls: [
										{
											id: `tc_${callStep}`,
											type: "function",
											function: {
												name: "grep_search",
												arguments: JSON.stringify({
													query: "evaluateCombined16GbStack",
												}),
											},
										},
									],
								},
							},
						],
						usage,
					});
				}
				if (toolCount === 2) {
					// Interleaved repeat of call 0 + past-EOF read check on same round!
					return Response.json({
						choices: [
							{
								finish_reason: "tool_calls",
								message: {
									role: "assistant",
									content: null,
									tool_calls: [
										{
											id: `tc_${callStep}`,
											type: "function",
											function: {
												name: "read_file",
												arguments: JSON.stringify({
													end_line: 20,
													path: "inference/quant/inkling-16gb-combined-eval.ts",
													start_line: 1,
												}),
											},
										},
										{
											id: `tc_${callStep}_eof`,
											type: "function",
											function: {
												name: "read_file",
												arguments: JSON.stringify({
													path: "inference/quant/inkling-16gb-combined-eval.ts",
													start_line: 999,
												}),
											},
										},
									],
								},
							},
						],
						usage,
					});
				}
				return Response.json({
					choices: [
						{
							finish_reason: "stop",
							message: {
								role: "assistant",
								content:
									"Review verdict: FAIL. evaluateCombined16GbStack would compare mismatched metrics unless top-6 routes through the same eval path.",
							},
						},
					],
					usage,
				});
			}

			// 3. Edit task (wave1-edit-12): read -> edit -> check_syntax -> done
			if (toolCount === 0) {
				return Response.json({
					choices: [
						{
							finish_reason: "tool_calls",
							message: {
								role: "assistant",
								content: null,
								tool_calls: [
									{
										id: `tc_${callStep}`,
										type: "function",
										function: {
											name: "read_file",
											arguments: JSON.stringify({ path: "inference/loader/inkling-opfs-store.ts" }),
										},
									},
								],
							},
						},
					],
					usage,
				});
			}
			if (toolCount === 1) {
				return Response.json({
					choices: [
						{
							finish_reason: "tool_calls",
							message: {
								role: "assistant",
								content: null,
								tool_calls: [
									{
										id: `tc_${callStep}`,
										type: "function",
										function: {
											name: "edit_file",
											arguments: JSON.stringify({
												path: "inference/loader/inkling-opfs-store.ts",
												old_string: "if (existing.byteLength === buf.byteLength) return;",
												new_string: "if (existing.byteLength === buf.byteLength && existing[0] === buf[0]) return;",
											}),
										},
									},
								],
							},
						},
					],
					usage,
				});
			}
			if (toolCount === 2) {
				return Response.json({
					choices: [
						{
							finish_reason: "tool_calls",
							message: {
								role: "assistant",
								content: null,
								tool_calls: [
									{
										id: `tc_${callStep}`,
										type: "function",
										function: {
											name: "check_syntax",
											arguments: JSON.stringify({ path: "inference/loader/inkling-opfs-store.ts" }),
										},
									},
								],
							},
						},
					],
					usage,
				});
			}
			return Response.json({
				choices: [
					{
						finish_reason: "stop",
						message: {
							role: "assistant",
							content: "Updated ensureInklingPack in inference/loader/inkling-opfs-store.ts and verified syntax.",
						},
					},
				],
				usage,
			});
		},
	});

	try {
		const baseUrl = `http://127.0.0.1:${server.port}/v1`;
		const outcomes: Wave1TaskOutcome[] = [];
		for (const task of tasks) {
			outcomes.push(
				await runWave1Task(task, {
					baseUrl,
					model: secretModel,
					snapshotDir: snapRoot,
					temperature: 0,
				}),
			);
		}
		const packets = outcomes.map((o) => o.packet).filter((p): p is BlindJudgePacket => p !== null);
		if (packets.length !== 3) throw new Error(`Expected 3 packets, got ${packets.length}`);

		// Verify zero identity leakage
		const serialized = JSON.stringify(packets);
		if (serialized.includes(secretModel) || serialized.includes(baseUrl)) {
			throw new Error("Identity leakage detected in BlindJudgePacket output");
		}

		// Verify interleaved repeat detection on wave1-review-01
		const reviewMetrics = outcomes.find((o) => o.metrics.taskId === "wave1-review-01")!.metrics;
		if (reviewMetrics.totalRepeatedCalls !== 1 || reviewMetrics.consecutiveRepeatedCalls !== 0) {
			throw new Error(
				`Expected interleaved repeat total=1 consecutive=0, got total=${reviewMetrics.totalRepeatedCalls} consecutive=${reviewMetrics.consecutiveRepeatedCalls}`,
			);
		}

		// Verify real unified diff + syntax check on wave1-edit-12
		const editPacket = packets.find((p) => p.task_id === "wave1-edit-12")!;
		if (!editPacket.candidate.patch_diff?.includes("+      if (existing.byteLength === buf.byteLength && existing[0] === buf[0]) return;")) {
			throw new Error("Expected unified patch_diff on wave1-edit-12");
		}

		// Verify root grep + answer-key / dotfile / symlink jail + past-EOF + Dead End #4 invariant
		if (!seenToolMsgs.some((t) => t.startsWith("inference/quant/inkling-16gb-combined-eval.ts:1:"))) {
			throw new Error("grep_search without a path must search the workspace root");
		}
		if (seenToolMsgs.some((t) => /ANSWER_KEY_DO_NOT_LEAK|DOTFILE_SEED_DO_NOT_LEAK|OUTSIDE_SECRET_DO_NOT_LEAK/.test(t))) {
			throw new Error("Answer key, dotfile, or symlink secret leaked into tool output");
		}
		if (!seenToolMsgs.some((t) => t.includes("requested start_line=999 is past EOF"))) {
			throw new Error("Past-EOF read_file must return clean past-EOF message");
		}
		if (seenToolMsgs.some((t) => /\[round \d+|\[seg_\d+|\[LOOP BREAKER/.test(t))) {
			throw new Error("Disproved Dead End #3/#4 marker leaked into tool message");
		}

		// Verify direct path jail on review fixture (root './' allowed for list/grep, blocked for read/eval/dot/escape)
		const revFixtureDir = path.join(snapRoot, "wave1-review-01");
		if (!resolveSafeWorktreePath(revFixtureDir, ".", true) || !resolveSafeWorktreePath(revFixtureDir, "./", true)) {
			throw new Error("Workspace root '.' and './' must resolve when allowRoot=true");
		}
		if (resolveSafeWorktreePath(revFixtureDir, ".", false)) {
			throw new Error("Workspace root '.' must be rejected when allowRoot=false");
		}
		for (const blocked of [
			"sagas/local-agent-stack/eval/wave1-tasks.json",
			"sagas/local-agent-stack/eval",
			"docs/benchmarks/local-commoner-pass0/tasks.json",
			".scratch-leak/seed.ts",
			"../secret.txt",
			"escape/secret.txt",
		]) {
			if (resolveSafeWorktreePath(revFixtureDir, blocked, true)) {
				throw new Error(`Expected path jail to block "${blocked}"`);
			}
		}

		// Verify historical HTTP snapshot API materialization (purely in-process)
		const reviewTask = tasks.find((t) => t.id === "wave1-review-01")!;
		const snapApiOrigin = `http://127.0.0.1:${server.port}`;
		const apiOutcome = await runWave1Task(reviewTask, {
			baseUrl,
			model: secretModel,
			snapshotApi: snapApiOrigin,
			temperature: 0,
		});
		if (apiOutcome.metrics.workspaceSource !== "snapshot_api" || apiOutcome.metrics.answerVisibleCurrentTree) {
			throw new Error(
				`Expected snapshot_api with answerVisibleCurrentTree=false, got source=${apiOutcome.metrics.workspaceSource} answerVisible=${apiOutcome.metrics.answerVisibleCurrentTree}`,
			);
		}

		// Verify --allow-current-tree explicitly flags answer-visible contamination in metrics & Markdown
		const curTreeOutcome = await runWave1Task(reviewTask, {
			baseUrl,
			model: secretModel,
			repoRoot: revFixtureDir,
			snapshotApi: null,
			allowCurrentTree: true,
			temperature: 0,
		});
		if (!curTreeOutcome.metrics.answerVisibleCurrentTree) {
			throw new Error("Expected --allow-current-tree on base_sha task to set answerVisibleCurrentTree=true");
		}
		const curSummary = summarizeWave1Run([curTreeOutcome], { model: secretModel, baseUrl });
		const curMd = formatWave1Markdown(curSummary);
		if (curSummary.answerVisibleTasks !== 1 || !curSummary.contaminationWarning || !curMd.includes("ANSWER-VISIBLE")) {
			throw new Error("Expected summary and Markdown to surface ANSWER-VISIBLE warning for --allow-current-tree");
		}

		// Verify multi-family reconcile scoreboard
		const verdicts: JudgeVerdict[] = [
			{
				family: "anthropic",
				task_id: "wave1-triage-03",
				outcome: "pass",
				preserved_fact_ids: ["f1", "f2", "f3", "f4"],
				omitted_fact_ids: [],
			},
			{
				family: "openai",
				task_id: "wave1-triage-03",
				outcome: "pass",
				preserved_fact_ids: ["f1", "f2", "f3", "f4"],
				omitted_fact_ids: [],
			},
			{
				family: "anthropic",
				task_id: "wave1-review-01",
				outcome: "pass",
				preserved_fact_ids: ["verdict", "location", "root-cause"],
				omitted_fact_ids: [],
			},
			{
				family: "openai",
				task_id: "wave1-review-01",
				outcome: "silent_omission",
				preserved_fact_ids: ["verdict"],
				omitted_fact_ids: ["root-cause"],
			},
			{
				family: "anthropic",
				task_id: "wave1-edit-12",
				outcome: "pass",
				preserved_fact_ids: ["f1", "f2", "f3", "f4"],
				omitted_fact_ids: [],
			},
			{
				family: "openai",
				task_id: "wave1-edit-12",
				outcome: "pass",
				preserved_fact_ids: ["f1", "f2", "f3", "f4"],
				omitted_fact_ids: [],
			},
		];
		const scoreboard = reconcileWave1Scoreboard(packets, verdicts);
		if (scoreboard.agreedPass !== 2 || scoreboard.disagreements !== 1 || scoreboard.panel.audit_queue.length !== 1) {
			throw new Error(`Unexpected self-check scoreboard: ${JSON.stringify(scoreboard)}`);
		}

		const summary = summarizeWave1Run(outcomes, { model: secretModel, baseUrl });
		console.log(
			JSON.stringify(
				{
					self_check: "PASS",
					live_stream_reader: true,
					wave1_total_tasks_validated: allTasks.length,
					modes_exercised: ["text", "review", "edit"],
					packets_emitted: packets.length,
					zero_identity_leakage: true,
					interleaved_repeat_caught: true,
					unified_diff_captured: true,
					anti_dead_end_verified: true,
					answer_key_jail_verified: true,
					snapshot_api_verified: true,
					answer_visible_flag_verified: true,
					unparsed_tool_call_rounds: summary.totalUnparsedToolCallRounds,
					kv_cache_hit_pct: summary.kvCacheHitPct,
					reconcile_check: {
						agreed_pass: scoreboard.agreedPass,
						disagreements: scoreboard.disagreements,
						audit_queue: scoreboard.panel.audit_queue.length,
					},
				},
				null,
				2,
			),
		);
	} finally {
		server.stop(true);
		fs.rmSync(snapRoot, { recursive: true, force: true });
		fs.rmSync(outsideDir, { recursive: true, force: true });
	}
}

// Resolve the nearest existing parent, then put back any directories the writer will create.
function receiptDestination(output: string): string {
	const absolute = path.isAbsolute(output) ? output : `${process.cwd()}${path.sep}${output}`;
	let parent = path.dirname(absolute);
	const tail = [path.basename(absolute)];
	for (;;) {
		try {
			// Follow symlinks before processing `..`, as the filesystem does when opening the receipt.
			return path.join(fs.realpathSync.native(parent), ...tail);
		} catch (error) {
			const next = path.dirname(parent);
			if ((error as NodeJS.ErrnoException).code !== "ENOENT" || next === parent) throw error;
			tail.unshift(path.basename(parent));
			parent = next;
		}
	}
}

/** Reject existing and aliased receipt paths before starting; this is not a concurrency lock. */
export function rejectExistingEvalOutputs(opt: (flag: string) => string | undefined, reportFlag: "--out" | "--out-metrics"): void {
	const seen = new Map<string, string>();
	for (const flag of [reportFlag, "--out-packets", "--trace-out", "--md"]) {
		const output = opt(flag);
		if (output) {
			const normalized = receiptDestination(output);
			const preceding = seen.get(normalized);
			if (preceding) {
				console.error(`--no-overwrite: ${preceding} and ${flag} use the same output path: ${output}. Use distinct output paths.`);
				process.exit(2);
			}
			seen.set(normalized, flag);
		}
		if (output && fs.lstatSync(output, { throwIfNoEntry: false })) {
			console.error(`--no-overwrite: ${flag} path already exists: ${output}. Use a fresh output directory.`);
			process.exit(2);
		}
	}
}

async function main() {
	const args = process.argv.slice(2);
	const opt = (flag: string): string | undefined => {
		const idx = args.indexOf(flag);
		return idx >= 0 ? args[idx + 1] : undefined;
	};
	const hasFlag = (flag: string) => args.includes(flag);

	if (hasFlag("--self-check")) {
		await runSelfCheck();
		return;
	}

	const reconcilePacketsPath = opt("--reconcile");
	if (reconcilePacketsPath) {
		const verdictsRaw = opt("--verdicts");
		if (!verdictsRaw) {
			console.error("Usage: bun run-wave1.ts --reconcile <packets.json> --verdicts <v1.json,v2.json> [--out board.json]");
			process.exit(2);
		}
		const packets = JSON.parse(fs.readFileSync(reconcilePacketsPath, "utf8")) as BlindJudgePacket[];
		const verdicts = verdictsRaw
			.split(",")
			.map((p) => p.trim())
			.filter(Boolean)
			.flatMap((p) => loadVerdictsFile(p));
		const scoreboard = reconcileWave1Scoreboard(packets, verdicts);
		const outPath = opt("--out");
		if (outPath) {
			fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
			fs.writeFileSync(outPath, JSON.stringify(scoreboard, null, 2) + "\n", "utf8");
		}
		console.log(JSON.stringify(scoreboard, null, 2));
		return;
	}

	const baseUrl = opt("--base-url");
	const model = opt("--model");
	if (!baseUrl || !model) {
		console.error(
			"Usage:\n" +
				"  bun sagas/local-agent-stack/eval/run-wave1.ts --self-check\n" +
				"  bun sagas/local-agent-stack/eval/run-wave1.ts --base-url <openai-v1-url> --model <id> [--api-key <key>] [--only id1,id2] [--category <cat>] [--snapshot-dir <dir>] [--allow-current-tree] [--max-rounds N] [--temperature 0] [--seed N] [--max-tokens 2048] [--timeout-ms 120000] [--context-history] [--compact-high-chars N] [--compact-low-chars N] [--compact-tail N] [--selector-endpoint <v1-url> --selector-model <id> [--selector-api-key <key>] [--selector-timeout-ms N] [--selector-max-tokens N] [--selector-json-mode]] [--round-hints] [--nav-aids] [--out-packets packets.json] [--no-overwrite] [--out-metrics metrics.json] [--trace-out trace.jsonl] [--md report.md]\n" +
				"  bun sagas/local-agent-stack/eval/run-wave1.ts --reconcile <packets.json> --verdicts <v1.json,v2.json> [--out board.json]",
		);
		process.exit(2);
	}

	const onlyRaw = opt("--only");
	const onlyIds = onlyRaw
		? new Set(
				onlyRaw
					.split(",")
					.map((s) => s.trim())
					.filter(Boolean),
		  )
		: null;
	const catRaw = opt("--category") as TaskCategory | undefined;
	if (catRaw && !(TASK_CATEGORIES as readonly string[]).includes(catRaw)) {
		console.error(`Invalid --category "${catRaw}". Expected one of: ${TASK_CATEGORIES.join(", ")}`);
		process.exit(2);
	}

	const tasks = loadWave1Tasks({
		tasksPath: opt("--tasks") ?? DEFAULT_WAVE1_PATH,
		onlyIds,
		category: catRaw ?? null,
	});
	if (tasks.length === 0) {
		console.error("No Wave 1 tasks matched selection.");
		process.exit(2);
	}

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

	if (hasFlag("--no-overwrite")) rejectExistingEvalOutputs(opt, "--out-metrics");
	const traceOut = opt("--trace-out");
	if (traceOut && fs.existsSync(traceOut)) fs.unlinkSync(traceOut);

	const snapshotApi = hasFlag("--no-snapshot-api") ? null : (opt("--snapshot-api") ?? DEFAULT_SNAPSHOT_API);
	const snapshotCache = new Map<string, Map<string, string>>();

	const cfg: Wave1RunConfig = {
		baseUrl,
		model,
		apiKey: opt("--api-key") ?? process.env.OPENAI_API_KEY ?? "",
		temperature: opt("--temperature") !== undefined ? Number(opt("--temperature")) : 0,
		seed,
		maxTokens: opt("--max-tokens") !== undefined ? Number(opt("--max-tokens")) : undefined,
		maxRoundsOverride: opt("--max-rounds") !== undefined ? Number(opt("--max-rounds")) : undefined,
		timeoutMs,
		snapshotDir: opt("--snapshot-dir"),
		snapshotApi,
		snapshotCache,
		allowCurrentTree: hasFlag("--allow-current-tree"),
		traceOut,
		contextHistory,
		compactionPolicy,
		selector,
		roundHints: hasFlag("--round-hints"),
		navAids: hasFlag("--nav-aids"),
		grepContext: hasFlag("--no-grep-context") ? false : hasFlag("--grep-context") || hasFlag("--nav-aids"),
		editRecovery: hasFlag("--edit-recovery") || hasFlag("--nav-aids"),
		reviewFlush: hasFlag("--review-flush") || hasFlag("--nav-aids"),
	};

	const outcomes: Wave1TaskOutcome[] = [];
	for (const task of tasks) {
		console.log(`[wave1] Running ${task.id} (${task.category}, mode=${classifyWave1Mode(task)})...`);
		const outcome = await runWave1Task(task, cfg);
		outcomes.push(outcome);
		const m = outcome.metrics;
		const statusStr = m.endpointError
			? `ERR (${m.endpointError})`
			: m.answerVisibleCurrentTree
				? "PACKET_READY [ANSWER-VISIBLE HEAD]"
				: m.contextOverflow
					? "PACKET_READY [CONTEXT_OVERFLOW]"
					: "PACKET_READY";
		console.log(
			`  -> ${statusStr} ws=${m.workspaceSource} rounds=${m.rounds}/${m.maxRounds} tools=${m.toolCallsTotal}(rep=${m.totalRepeatedCalls}) kv=${m.kvCacheHitPct ?? "n/a"}% wall=${(m.wallMs / 1000).toFixed(1)}s`,
		);
	}

	const summary = summarizeWave1Run(outcomes, {
		model,
		baseUrl,
		sampling: { temperature: cfg.temperature ?? 0, seed: seed ?? null },
	});
	const packets = outcomes.map((o) => o.packet).filter((p): p is BlindJudgePacket => p !== null);

	const outPackets = opt("--out-packets");
	const packetJson = outPackets ? JSON.stringify(packets, null, 2) + "\n" : undefined;
	if (outPackets && packetJson !== undefined) {
		fs.mkdirSync(path.dirname(path.resolve(outPackets)), { recursive: true });
		fs.writeFileSync(outPackets, packetJson, "utf8");
	}
	const outMetrics = opt("--out-metrics");
	if (outMetrics) {
		fs.mkdirSync(path.dirname(path.resolve(outMetrics)), { recursive: true });
		const report = packetJson === undefined ? summary : {
			...summary, packetsSha256: createHash("sha256").update(packetJson, "utf8").digest("hex"),
		};
		fs.writeFileSync(outMetrics, JSON.stringify(report, null, 2) + "\n", "utf8");
	}

	const md = formatWave1Markdown(summary);
	const outMd = opt("--md");
	if (outMd) {
		fs.mkdirSync(path.dirname(path.resolve(outMd)), { recursive: true });
		fs.writeFileSync(outMd, md, "utf8");
	}
	console.log("\n" + md);
	if (summary.endpointErrors > 0 || packets.length !== tasks.length) {
		console.error(`Wave 1 run incomplete: ${packets.length}/${tasks.length} packets emitted, ${summary.endpointErrors} endpoint errors.`);
		process.exitCode = 1;
	}
}

const isMain = process.argv[1] && path.resolve(fileURLToPath(import.meta.url)) === path.resolve(process.argv[1]);
if (isMain) {
	main().catch((err) => {
		console.error(err instanceof Error ? err.stack || err.message : String(err));
		process.exit(1);
	});
}
