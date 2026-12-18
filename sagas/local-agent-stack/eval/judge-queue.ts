#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Multi-Agent Blind Judge Queue v1 (Loop #2):
// Zero-API-key 2-family blind grading for sandbox commoners.
//
// Usage:
//   bun sagas/local-agent-stack/eval/judge-queue.ts --self-check
//   bun sagas/local-agent-stack/eval/judge-queue.ts package \
//     --packets packets.json [--metrics metrics.json] [--expected-tasks wave1-tasks.json] \
//     [--only id1,id2] [--suite wave1] [--forbidden-terms csv] --out bundle.json [--card claim-card.md]
//   bun sagas/local-agent-stack/eval/judge-queue.ts prompt \
//     --bundle bundle.json [--task task_id] [--out-dir prompts/] [--family anthropic] [--judge-agent peer]
//   bun sagas/local-agent-stack/eval/judge-queue.ts validate \
//     --bundle bundle.json --submission sub.json [--family anthropic] [--wrap --judge-agent peer] \
//     [--out normalized.json] [--emit-raw-verdicts raw.json]
//   bun sagas/local-agent-stack/eval/judge-queue.ts reconcile \
//     --bundle bundle.json --submissions sub-a.json,sub-b.json [--expected-tasks wave1-tasks.json] \
//     [--only id1,id2] [--out-dir out/] [--md scoreboard.md] [--out-json panel.json]

import frozenPass0 from "./pass0-tasks.json";
import frozenWave1 from "./wave1-tasks.json";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { isDeepStrictEqual } from "node:util";
import {
	buildJudgeUserPrompt,
	comparePairedPanels,
	formatPairedAbMarkdown,
	formatPanelMarkdown,
	parseAndValidateJudgeVerdict,
	sanitizePacketForJudge,
} from "./grade-packets.ts";
import { adaptPass0, emitBlindPacket, reconcile, type PanelResult } from "./judge-runner.ts";
import {
	JUDGE_RUBRIC,
	LIVE_JUDGE_FAMILIES,
	TASK_CATEGORIES,
	isLiveJudgeFamily,
	validateCandidate,
	validateEvalTask,
	type BlindJudgePacket,
	type EvalTask,
	type JudgeVerdict,
	type LiveJudgeFamily,
	type OutcomeClass,
} from "./schema.ts";

export const QUEUE_SCHEMA_VERSION = 1 as const;

export const PEER_JUDGE_SYSTEM_PROMPT = [
	"You are an independent peer blind evaluator for the Uncommons local-agent benchmark.",
	"Grade ONLY the anonymized candidate text, patch_diff, changed_files, and tool_trace_excerpt inside this packet.",
	"Do NOT inspect git history, run logs, branch names, or external hints to guess which model or arm produced the candidate.",
	"Do NOT penalize the candidate for not naming internal fact ids — the candidate never sees fact ids.",
	"Return ONLY a single valid JSON object (no prose outside JSON) with exact keys:",
	'{"task_id":"<packet.task_id>","outcome":"pass|model_or_harness_failure|benchmark_defect|silent_omission","preserved_fact_ids":["..."],"omitted_fact_ids":["..."],"evidence_citations":["short quote from candidate"],"benchmark_defect_reason":"optional string, required only when outcome is benchmark_defect","notes":"brief 1-2 sentence rationale"}',
	"Rules:",
	"- Every id in preserved_fact_ids and omitted_fact_ids MUST come from packet.evidence.facts[].id with NO overlap.",
	"- Classify every must_preserve=true fact into either preserved_fact_ids or omitted_fact_ids.",
	"- Return outcome='pass' ONLY if EVERY must_preserve=true fact is in preserved_fact_ids and NONE are in omitted_fact_ids.",
	"- If the candidate reports success/exit-0 while dropping a buried_in_success=true failure fact, return outcome='silent_omission'.",
	"- If the prompt itself is contradictory, impossible, or conflicts with evidence facts, return outcome='benchmark_defect' with a concrete benchmark_defect_reason.",
].join("\n");

const ALLOWED_PACKET_KEYS = new Set([
	"task_id",
	"title",
	"category",
	"prompt",
	"evidence",
	"candidate",
	"rubric",
]);

const ALLOWED_CANDIDATE_KEYS = new Set([
	"task_id",
	"final_response",
	"patch_diff",
	"changed_files",
	"tool_trace_excerpt",
]);

const ALLOWED_EVIDENCE_KEYS = new Set(["facts", "provenance", "reference_diff_summary"]);
const ALLOWED_FACT_KEYS = new Set(["id", "text", "must_preserve", "buried_in_success"]);
const ALLOWED_PROVENANCE_KEYS = new Set(["base_sha", "reference_sha", "artifact_id", "node_id"]);
const ALLOWED_VERDICT_KEYS = new Set([
	"family",
	"task_id",
	"outcome",
	"preserved_fact_ids",
	"omitted_fact_ids",
	"evidence_citations",
	"benchmark_defect_reason",
	"notes",
]);

const LEAK_TEXT_PATTERNS: ReadonlyArray<{ label: string; regex: RegExp }> = [
	{ label: "claimed_fact_ids marker", regex: /\bclaimed_fact_ids\b/i },
	{
		label: "explicit candidate/arm metadata header",
		regex: /\b(?:candidate_model|steward_handle|agent_label|judge_family|run_arm|experiment_arm)\s*[:=]/i,
	},
];

const SAFE_FILENAME_RE = /^[A-Za-z0-9._-]+$/;

export interface BlindJudgeBundle {
	schema_version: typeof QUEUE_SCHEMA_VERSION;
	bundle_id: string;
	created_at: string;
	suite: string;
	metrics_validated: boolean;
	expected_tasks_sha256?: string;
	rubric_sha256: string;
	bundle_sha256: string;
	packet_count: number;
	task_ids: string[];
	packet_hashes: Record<string, string>;
	packets: BlindJudgePacket[];
}

export interface PeerVerdictSubmission {
	schema_version: typeof QUEUE_SCHEMA_VERSION;
	bundle_id: string;
	bundle_sha256: string;
	rubric_sha256: string;
	family: LiveJudgeFamily;
	judge_agent: string;
	judge_model?: string;
	submitted_at: string;
	packet_hashes: Record<string, string>;
	verdicts: JudgeVerdict[];
}

export interface PackageBundleOptions {
	suite?: string;
	metrics?: unknown;
	expectedTasks?: readonly EvalTask[];
	onlyIds?: readonly string[];
	forbiddenTerms?: readonly string[];
	createdAt?: string;
}

export interface ReconcileQueueResult {
	bundle_id: string;
	bundle_sha256: string;
	rubric_sha256: string;
	suite: string;
	families: LiveJudgeFamily[];
	judges: Array<{ family: LiveJudgeFamily; judge_agent: string; judge_model?: string }>;
	panel: PanelResult;
	verdicts: JudgeVerdict[];
	markdown: string;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
	return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function compareCodeUnits(a: string, b: string): number {
	return a < b ? -1 : a > b ? 1 : 0;
}

/** Deterministic JSON serialization (sorted keys, omitting undefined object fields). */
export function canonicalizeJson(value: unknown, seen = new Set<object>()): string {
	if (value === null || typeof value !== "object") {
		return JSON.stringify(value);
	}
	if (seen.has(value)) {
		throw new Error("Cannot canonicalize circular JSON structure");
	}
	seen.add(value);
	try {
		if (Array.isArray(value)) {
			const items = value.map((item) => (item === undefined ? "null" : canonicalizeJson(item, seen)));
			return `[${items.join(",")}]`;
		}
		const obj = value as Record<string, unknown>;
		const keys = Object.keys(obj).sort(compareCodeUnits);
		const parts: string[] = [];
		for (const key of keys) {
			const val = obj[key];
			if (val === undefined) continue;
			parts.push(`${JSON.stringify(key)}:${canonicalizeJson(val, seen)}`);
		}
		return `{${parts.join(",")}}`;
	} finally {
		seen.delete(value);
	}
}

export function sha256Hex(input: string): string {
	return createHash("sha256").update(input, "utf8").digest("hex");
}

function checkIdSet(label: string, ids: readonly string[], expected: ReadonlySet<string>, errors: string[]): void {
	const actualSet = new Set(ids);
	const missing = [...expected].filter((id) => !actualSet.has(id)).sort(compareCodeUnits);
	const extra = [...actualSet].filter((id) => !expected.has(id)).sort(compareCodeUnits);
	const duplicates = ids.length - actualSet.size;
	if (missing.length > 0 || extra.length > 0 || duplicates > 0) {
		errors.push(
			`${label} IDs differ: missing=[${missing.join(", ")}], extra=[${extra.join(", ")}], duplicates=${duplicates}`,
		);
	}
}

/** Strict fail-closed leakage and structural allowlist check on one raw packet. */
export function findLeakageIssues(rawPacket: unknown, forbiddenTerms: readonly string[] = []): string[] {
	const errors: string[] = [];
	if (!isPlainObject(rawPacket)) {
		return ["packet must be a plain JSON object"];
	}
	const taskLabel = typeof rawPacket.task_id === "string" && rawPacket.task_id.trim() ? rawPacket.task_id : "(unknown)";

	for (const key of Object.keys(rawPacket)) {
		if (!ALLOWED_PACKET_KEYS.has(key)) {
			errors.push(`${taskLabel}: disallowed packet field "${key}" (possible identity/arm leak)`);
		}
	}

	const cand = rawPacket.candidate;
	if (!isPlainObject(cand)) {
		errors.push(`${taskLabel}: candidate must be a plain JSON object`);
	} else {
		for (const key of Object.keys(cand)) {
			if (!ALLOWED_CANDIDATE_KEYS.has(key)) {
				errors.push(`${taskLabel}: disallowed candidate field "${key}" (identity/metadata leak)`);
			}
		}
		if (typeof cand.final_response !== "string") {
			errors.push(`${taskLabel}: candidate.final_response must be a string`);
		}
		if (cand.patch_diff !== undefined && typeof cand.patch_diff !== "string") {
			errors.push(`${taskLabel}: candidate.patch_diff must be a string when present`);
		}
		if (cand.tool_trace_excerpt !== undefined && typeof cand.tool_trace_excerpt !== "string") {
			errors.push(`${taskLabel}: candidate.tool_trace_excerpt must be a string when present`);
		}
		if (cand.changed_files !== undefined) {
			if (!Array.isArray(cand.changed_files) || cand.changed_files.some((f) => typeof f !== "string")) {
				errors.push(`${taskLabel}: candidate.changed_files must be an array of strings when present`);
			}
		}

		const textFields: Array<[string, unknown]> = [
			["final_response", cand.final_response],
			["patch_diff", cand.patch_diff],
			["tool_trace_excerpt", cand.tool_trace_excerpt],
		];
		if (Array.isArray(cand.changed_files)) {
			for (let i = 0; i < cand.changed_files.length; i++) {
				if (typeof cand.changed_files[i] === "string") {
					textFields.push([`changed_files[${i}]`, cand.changed_files[i]]);
				}
			}
		}
		const normalizedForbidden = forbiddenTerms.map((t) => t.trim()).filter(Boolean);
		for (const [fieldName, value] of textFields) {
			if (typeof value !== "string" || !value) continue;
			for (const pat of LEAK_TEXT_PATTERNS) {
				if (pat.regex.test(value)) {
					errors.push(`${taskLabel}: candidate.${fieldName} contains ${pat.label}`);
				}
			}
			const lower = value.toLowerCase();
			for (const term of normalizedForbidden) {
				if (lower.includes(term.toLowerCase())) {
					errors.push(`${taskLabel}: candidate.${fieldName} leaks forbidden term "${term}"`);
				}
			}
		}
	}

	const evidence = rawPacket.evidence;
	if (!isPlainObject(evidence)) {
		errors.push(`${taskLabel}: evidence must be a plain JSON object`);
	} else {
		for (const key of Object.keys(evidence)) {
			if (!ALLOWED_EVIDENCE_KEYS.has(key)) {
				errors.push(`${taskLabel}: disallowed evidence field "${key}"`);
			}
		}
		if (!Array.isArray(evidence.facts) || evidence.facts.length === 0) {
			errors.push(`${taskLabel}: evidence.facts must be a non-empty array`);
		} else {
			for (const fact of evidence.facts) {
				if (!isPlainObject(fact)) {
					errors.push(`${taskLabel}: evidence.facts entry must be an object`);
					continue;
				}
				for (const key of Object.keys(fact)) {
					if (!ALLOWED_FACT_KEYS.has(key)) {
						errors.push(`${taskLabel}: disallowed evidence fact field "${key}"`);
					}
				}
			}
		}
		if (evidence.provenance !== undefined) {
			if (!isPlainObject(evidence.provenance)) {
				errors.push(`${taskLabel}: evidence.provenance must be an object when present`);
			} else {
				for (const key of Object.keys(evidence.provenance)) {
					if (!ALLOWED_PROVENANCE_KEYS.has(key)) {
						errors.push(`${taskLabel}: disallowed evidence.provenance field "${key}"`);
					}
				}
			}
		}
	}

	return errors;
}

/** Pure-TS parity check matching sagas/local-agent-stack/eval/check-wave1-run.py invariants. */
export function validateRunMetrics(metrics: unknown, expectedIds: ReadonlySet<string>): string[] {
	const errors: string[] = [];
	if (!isPlainObject(metrics)) {
		return ["metrics must be a JSON object"];
	}
	if (!Array.isArray(metrics.tasks)) {
		return ["metrics.tasks must be an array"];
	}

	const rowIds: string[] = [];
	for (const row of metrics.tasks) {
		if (!isPlainObject(row) || typeof row.taskId !== "string" || !row.taskId.trim()) {
			errors.push("metrics.tasks contains a row without a string taskId");
			continue;
		}
		rowIds.push(row.taskId);
	}
	checkIdSet("metrics", rowIds, expectedIds, errors);

	const requiredCounts: ReadonlyArray<[string, number]> = [
		["totalTasks", expectedIds.size],
		["completedPackets", expectedIds.size],
		["endpointErrors", 0],
		["totalUnparsedToolCallRounds", 0],
		["answerVisibleTasks", 0],
	];
	for (const [key, wanted] of requiredCounts) {
		const value = metrics[key];
		if (typeof value !== "number" || !Number.isInteger(value) || value !== wanted) {
			errors.push(`metrics.${key} must equal ${wanted} (got ${JSON.stringify(value)})`);
		}
	}

	for (const row of metrics.tasks) {
		if (!isPlainObject(row) || typeof row.taskId !== "string") continue;
		const taskId = row.taskId;
		if (row.endpointError !== null || row.answerVisibleCurrentTree !== false) {
			errors.push(`${taskId}: endpoint error or answer-visible workspace`);
		}
		const count = row.unparsedToolCallRounds;
		if (typeof count !== "number" || !Number.isInteger(count) || count !== 0) {
			errors.push(`${taskId}: parser telemetry is missing or reports a leak`);
		}
	}
	return errors;
}

function validatePass0RunMetrics(metrics: unknown, expectedIds: ReadonlySet<string>): string[] {
	if (!isPlainObject(metrics) || metrics.suite !== "local-commoner-pass0" || !Array.isArray(metrics.results)) {
		return ["Pass 0 metrics must be a local-commoner-pass0 report with results"];
	}
	const errors: string[] = [];
	if ([...expectedIds].some((id) => !/^pass0-\d+$/.test(id))) errors.push("Pass 0 metrics require Pass 0 packet IDs");
	if (!isPlainObject(metrics.totals) || metrics.totals.tasks !== expectedIds.size ||
		metrics.totals.total_unparsed_tool_call_rounds !== 0) {
		errors.push("Pass 0 metrics totals must match packet count and report zero unparsed tool-call rounds");
	}
	const rowIds: string[] = [];
	for (const row of metrics.results) {
		if (!isPlainObject(row) || typeof row.taskId !== "string") {
			errors.push("Pass 0 metrics contain a result without a string taskId");
			continue;
		}
		rowIds.push(row.taskId);
		if (typeof row.passed !== "boolean" || !isPlainObject(row.trace) || row.trace.endpointError !== null ||
			row.trace.unparsedToolCallRounds !== 0) {
			errors.push(`${row.taskId}: missing Pass 0 verdict, endpoint error, or missing/nonzero parser telemetry`);
		}
	}
	checkIdSet("Pass 0 metrics", rowIds, expectedIds, errors);
	return errors;
}

export function validateAgainstManifest(
	packets: readonly BlindJudgePacket[],
	expectedTasks: readonly EvalTask[],
	onlyIds?: readonly string[],
): string[] {
	const errors: string[] = [];
	if (expectedTasks.length === 0) {
		return ["expectedTasks manifest must be non-empty"];
	}
	const frozen = new Map<string, EvalTask>();
	for (const task of expectedTasks) {
		if (!task.id || !task.id.trim() || frozen.has(task.id)) {
			errors.push(`expectedTasks manifest has missing or duplicate id "${task.id ?? ""}"`);
			continue;
		}
		frozen.set(task.id, task);
	}

	let expectedIds: Set<string>;
	if (onlyIds !== undefined) {
		const cleaned = onlyIds.map((id) => id.trim()).filter(Boolean);
		const deduped = new Set(cleaned);
		if (cleaned.length === 0 || deduped.size !== onlyIds.length) {
			errors.push("--only must contain distinct, non-empty task IDs");
		}
		const unknown = [...deduped].filter((id) => !frozen.has(id));
		if (unknown.length > 0) {
			errors.push(`--only contains unknown task IDs: ${unknown.join(", ")}`);
		}
		expectedIds = deduped;
	} else {
		expectedIds = new Set(frozen.keys());
	}

	checkIdSet(
		"packets",
		packets.map((p) => p.task_id),
		expectedIds,
		errors,
	);

	for (const packet of packets) {
		const task = frozen.get(packet.task_id);
		if (!task) continue;
		for (const field of ["prompt", "title", "category", "evidence"] as const) {
			if (!isDeepStrictEqual(packet[field], task[field])) {
				errors.push(`${packet.task_id}: packet ${field} drifted from frozen manifest`);
			}
		}
		if (packet.candidate.task_id !== packet.task_id) {
			errors.push(`${packet.task_id}: candidate task_id differs`);
		}
		if (packet.rubric !== JUDGE_RUBRIC) {
			errors.push(`${packet.task_id}: packet rubric drifted from canonical JUDGE_RUBRIC`);
		}
	}
	return errors;
}

function checkOnlyPacketIds(packets: readonly BlindJudgePacket[], onlyIds: readonly string[], errors: string[]): void {
	const cleaned = onlyIds.map((id) => id.trim()).filter(Boolean);
	const selected = new Set(cleaned);
	if (cleaned.length === 0 || selected.size !== onlyIds.length) {
		errors.push("--only must contain distinct, non-empty task IDs");
		return;
	}
	checkIdSet("packets", packets.map((p) => p.task_id), selected, errors);
}

function validatePacketCore(packet: BlindJudgePacket): string[] {
	const errors: string[] = [];
	if (!packet.task_id || !packet.task_id.trim()) errors.push("packet missing task_id");
	if (!packet.title || !packet.title.trim()) errors.push(`${packet.task_id}: missing title`);
	if (!(TASK_CATEGORIES as readonly string[]).includes(packet.category)) {
		errors.push(`${packet.task_id}: invalid category "${packet.category}"`);
	}
	if (!packet.prompt || !packet.prompt.trim()) errors.push(`${packet.task_id}: empty prompt`);
	if (!packet.rubric || !packet.rubric.trim()) errors.push(`${packet.task_id}: empty rubric`);
	if (packet.candidate.task_id !== packet.task_id) {
		errors.push(`${packet.task_id}: candidate.task_id "${packet.candidate.task_id}" !== packet.task_id`);
	}
	const factIds = new Set<string>();
	for (const fact of packet.evidence?.facts ?? []) {
		if (!fact.id || !fact.text?.trim()) errors.push(`${packet.task_id}: fact needs id and text`);
		if (typeof fact.must_preserve !== "boolean") {
			errors.push(`${packet.task_id}: fact "${fact.id}" must_preserve must be a boolean`);
		}
		if (factIds.has(fact.id)) errors.push(`${packet.task_id}: duplicate fact id "${fact.id}"`);
		factIds.add(fact.id);
	}
	errors.push(...validateCandidate(packet.candidate));
	return errors;
}

// The reserved label requires the frozen manifest, not just a caller-supplied subset.
function frozenSuiteErrors(suite: string | undefined, packets: readonly BlindJudgePacket[], onlyIds?: readonly string[]): string[] {
	if (suite?.trim() !== "eval-v1") return [];
	if (onlyIds !== undefined) return ["eval-v1 requires the full frozen manifest; use a different suite label for --only"];
	const { tasks, errors } = adaptPass0(frozenPass0 as Parameters<typeof adaptPass0>[0]);
	if (errors.length > 0) return errors;
	return validateAgainstManifest(packets, [...tasks, ...frozenWave1 as EvalTask[]]);
}

/** Package raw anonymized packets into a tamper-evident BlindJudgeBundle (fails closed on leakage/drift). */
export function packageBlindBundle(rawPackets: readonly unknown[], opts: PackageBundleOptions = {}): BlindJudgeBundle {
	if (!Array.isArray(rawPackets) || rawPackets.length === 0) {
		throw new Error("Cannot package an empty packets list");
	}
	const errors: string[] = [];
	const seenIds = new Set<string>();
	const packets: BlindJudgePacket[] = [];

	for (const raw of rawPackets) {
		const leakErrors = findLeakageIssues(raw, opts.forbiddenTerms);
		if (leakErrors.length > 0) {
			errors.push(...leakErrors);
			continue;
		}
		const packet = raw as BlindJudgePacket;
		if (seenIds.has(packet.task_id)) {
			errors.push(`duplicate packet task_id "${packet.task_id}"`);
			continue;
		}
		seenIds.add(packet.task_id);
		const coreErrors = validatePacketCore(packet);
		if (coreErrors.length > 0) {
			errors.push(...coreErrors);
			continue;
		}
		try {
			packets.push(sanitizePacketForJudge(packet));
		} catch (err) {
			errors.push(err instanceof Error ? err.message : String(err));
		}
	}

	if (errors.length > 0) {
		throw new Error(`Bundle packaging rejected:\n- ${errors.join("\n- ")}`);
	}

	// Ensure uniform rubric across every packet in the bundle.
	const canonicalRubric = packets[0]!.rubric;
	for (const packet of packets) {
		if (packet.rubric !== canonicalRubric) {
			errors.push(`${packet.task_id}: packet rubric differs from other packets in bundle`);
		}
	}

	errors.push(...frozenSuiteErrors(opts.suite, packets, opts.onlyIds));
	if (opts.expectedTasks) {
		errors.push(...validateAgainstManifest(packets, opts.expectedTasks, opts.onlyIds));
	} else if (opts.onlyIds !== undefined) {
		checkOnlyPacketIds(packets, opts.onlyIds, errors);
	}

	const expectedIdSet = new Set(packets.map((p) => p.task_id));
	let metricsValidated = false;
	if (opts.metrics !== undefined) {
		const metricErrors = opts.suite === "pass0"
			? validatePass0RunMetrics(opts.metrics, expectedIdSet)
			: validateRunMetrics(opts.metrics, expectedIdSet);
		errors.push(...metricErrors);
		metricsValidated = metricErrors.length === 0;
	}

	if (errors.length > 0) {
		throw new Error(`Bundle packaging rejected:\n- ${errors.join("\n- ")}`);
	}

	const sortedPackets = [...packets].sort((a, b) => compareCodeUnits(a.task_id, b.task_id));
	const packetHashes: Record<string, string> = {};
	for (const packet of sortedPackets) {
		packetHashes[packet.task_id] = sha256Hex(canonicalizeJson(packet));
	}
	const bundleSha = sha256Hex(canonicalizeJson(sortedPackets));
	const rubricSha = sha256Hex(canonicalizeJson(canonicalRubric));

	return {
		schema_version: QUEUE_SCHEMA_VERSION,
		bundle_id: `bjq_${bundleSha.slice(0, 12)}`,
		created_at: opts.createdAt ?? new Date().toISOString(),
		suite: opts.suite?.trim() || "custom",
		metrics_validated: metricsValidated,
		...(opts.expectedTasks ? { expected_tasks_sha256: sha256Hex(canonicalizeJson(opts.expectedTasks)) } : {}),
		rubric_sha256: rubricSha,
		bundle_sha256: bundleSha,
		packet_count: sortedPackets.length,
		task_ids: sortedPackets.map((p) => p.task_id),
		packet_hashes: packetHashes,
		packets: sortedPackets,
	};
}

/** Verify bundle hashes, packet ordering, rubric consistency, and zero leakage before prompting or reconciling. */
export function verifyBundleIntegrity(bundle: unknown, forbiddenTerms: readonly string[] = []): BlindJudgeBundle {
	if (!isPlainObject(bundle)) throw new Error("Bundle must be a JSON object");
	if (bundle.schema_version !== QUEUE_SCHEMA_VERSION) {
		throw new Error(`Unsupported bundle schema_version ${JSON.stringify(bundle.schema_version)}`);
	}
	if (!Array.isArray(bundle.packets) || bundle.packets.length === 0) {
		throw new Error("Bundle must contain a non-empty packets array");
	}

	const errors: string[] = [];
	const seen = new Set<string>();
	const packets: BlindJudgePacket[] = [];
	for (const raw of bundle.packets) {
		const leakErrors = findLeakageIssues(raw, forbiddenTerms);
		if (leakErrors.length > 0) {
			errors.push(...leakErrors);
			continue;
		}
		const packet = raw as BlindJudgePacket;
		if (seen.has(packet.task_id)) {
			errors.push(`duplicate packet task_id "${packet.task_id}"`);
			continue;
		}
		seen.add(packet.task_id);
		errors.push(...validatePacketCore(packet));
		packets.push(packet);
	}
	if (errors.length > 0) {
		throw new Error(`Bundle integrity check failed:\n- ${errors.join("\n- ")}`);
	}

	const canonicalRubric = packets[0]!.rubric;
	for (const packet of packets) {
		if (packet.rubric !== canonicalRubric) {
			errors.push(`${packet.task_id}: packet rubric differs from bundle rubric`);
		}
	}

	const sortedPackets = [...packets].sort((a, b) => compareCodeUnits(a.task_id, b.task_id));
	const expectedPacketHashes: Record<string, string> = {};
	for (const packet of sortedPackets) {
		expectedPacketHashes[packet.task_id] = sha256Hex(canonicalizeJson(packet));
	}
	const expectedBundleSha = sha256Hex(canonicalizeJson(sortedPackets));
	const expectedRubricSha = sha256Hex(canonicalizeJson(canonicalRubric));
	const expectedBundleId = `bjq_${expectedBundleSha.slice(0, 12)}`;
	const expectedTaskIds = sortedPackets.map((p) => p.task_id);

	if (bundle.bundle_sha256 !== expectedBundleSha) {
		errors.push(`bundle_sha256 mismatch (recorded ${String(bundle.bundle_sha256)}, computed ${expectedBundleSha})`);
	}
	if (bundle.bundle_id !== expectedBundleId) {
		errors.push(`bundle_id mismatch (recorded ${String(bundle.bundle_id)}, expected ${expectedBundleId})`);
	}
	if (bundle.rubric_sha256 !== expectedRubricSha) {
		errors.push(`rubric_sha256 mismatch (recorded ${String(bundle.rubric_sha256)}, computed ${expectedRubricSha})`);
	}
	if (bundle.packet_count !== sortedPackets.length) {
		errors.push(`packet_count mismatch (recorded ${String(bundle.packet_count)}, actual ${sortedPackets.length})`);
	}
	if (!isDeepStrictEqual(bundle.task_ids, expectedTaskIds)) {
		errors.push("bundle.task_ids does not match sorted packet task_ids");
	}
	if (!isDeepStrictEqual(packets.map((p) => p.task_id), expectedTaskIds)) {
		errors.push("bundle.packets must be stored in canonical sorted task_id order");
	}
	if (!isDeepStrictEqual(bundle.packet_hashes, expectedPacketHashes)) {
		errors.push("bundle.packet_hashes does not match computed packet hashes");
	}
	errors.push(...frozenSuiteErrors(typeof bundle.suite === "string" ? bundle.suite : undefined, packets));
	if (errors.length > 0) {
		throw new Error(`Bundle integrity check failed:\n- ${errors.join("\n- ")}`);
	}
	return bundle as unknown as BlindJudgeBundle;
}

/** Render a standalone blind grading prompt for one packet in a verified bundle. */
export function renderPeerPrompt(bundle: BlindJudgeBundle, taskId: string): string {
	const verified = verifyBundleIntegrity(bundle);
	const packet = verified.packets.find((p) => p.task_id === taskId);
	if (!packet) {
		throw new Error(`Task "${taskId}" not found in bundle ${verified.bundle_id}`);
	}
	const packetSha = verified.packet_hashes[packet.task_id]!;
	return [
		`# Blind Peer Grading Packet — ${packet.task_id}`,
		"",
		`- **bundle_id:** \`${verified.bundle_id}\``,
		`- **bundle_sha256:** \`${verified.bundle_sha256}\``,
		`- **packet_sha256:** \`${packetSha}\``,
		"",
		"## System Instructions",
		"",
		PEER_JUDGE_SYSTEM_PROMPT,
		"",
		"## Packet",
		"",
		buildJudgeUserPrompt(packet),
		"",
	].join("\n");
}

/** Create a pre-bound submission template for a peer judge to fill in without manual hash copying. */
export function createSubmissionTemplate(
	bundle: BlindJudgeBundle,
	opts: { family?: LiveJudgeFamily; judge_agent?: string; judge_model?: string } = {},
): Record<string, unknown> {
	const verified = verifyBundleIntegrity(bundle);
	return {
		schema_version: QUEUE_SCHEMA_VERSION,
		bundle_id: verified.bundle_id,
		bundle_sha256: verified.bundle_sha256,
		rubric_sha256: verified.rubric_sha256,
		family: opts.family ?? "<anthropic|openai|google|xai|deepseek|moonshot>",
		judge_agent: opts.judge_agent ?? "<your-agent-handle>",
		...(opts.judge_model ? { judge_model: opts.judge_model } : {}),
		submitted_at: new Date().toISOString(),
		packet_hashes: { ...verified.packet_hashes },
		verdicts: verified.packets.map((packet) => ({
			family: opts.family ?? "<your-family>",
			task_id: packet.task_id,
			outcome: "<pass|model_or_harness_failure|benchmark_defect|silent_omission>",
			preserved_fact_ids: [],
			omitted_fact_ids: [],
			evidence_citations: [],
			notes: "",
		})),
	};
}

/** Bind raw verdicts to a verified bundle and validate every verdict against the packet schema. */
export function buildPeerSubmission(
	bundle: BlindJudgeBundle,
	input: {
		family: LiveJudgeFamily;
		judge_agent: string;
		judge_model?: string;
		submitted_at?: string;
		verdicts: readonly unknown[];
	},
): PeerVerdictSubmission {
	const verified = verifyBundleIntegrity(bundle);
	const raw: Record<string, unknown> = {
		schema_version: QUEUE_SCHEMA_VERSION,
		bundle_id: verified.bundle_id,
		bundle_sha256: verified.bundle_sha256,
		rubric_sha256: verified.rubric_sha256,
		family: input.family,
		judge_agent: input.judge_agent,
		...(input.judge_model ? { judge_model: input.judge_model } : {}),
		submitted_at: input.submitted_at ?? new Date().toISOString(),
		packet_hashes: { ...verified.packet_hashes },
		verdicts: input.verdicts.map((v) =>
			isPlainObject(v) && v.family === undefined ? { ...v, family: input.family } : v,
		),
	};
	return validatePeerSubmission(verified, raw, { expectedFamily: input.family });
}

/** Strictly validate one peer judge submission against a verified BlindJudgeBundle. */
export function validatePeerSubmission(
	bundle: BlindJudgeBundle,
	rawSubmission: unknown,
	opts: { expectedFamily?: LiveJudgeFamily } = {},
): PeerVerdictSubmission {
	const verified = verifyBundleIntegrity(bundle);
	if (!isPlainObject(rawSubmission)) {
		throw new Error("Peer submission must be a JSON object");
	}

	const errors: string[] = [];
	if (rawSubmission.schema_version !== QUEUE_SCHEMA_VERSION) {
		errors.push(`schema_version must be ${QUEUE_SCHEMA_VERSION}`);
	}
	if (rawSubmission.bundle_id !== verified.bundle_id) {
		errors.push(`bundle_id mismatch (got ${String(rawSubmission.bundle_id)}, expected ${verified.bundle_id})`);
	}
	if (rawSubmission.bundle_sha256 !== verified.bundle_sha256) {
		errors.push(
			`bundle_sha256 mismatch (got ${String(rawSubmission.bundle_sha256)}, expected ${verified.bundle_sha256})`,
		);
	}
	if (rawSubmission.rubric_sha256 !== verified.rubric_sha256) {
		errors.push(
			`rubric_sha256 mismatch (got ${String(rawSubmission.rubric_sha256)}, expected ${verified.rubric_sha256})`,
		);
	}
	if (!isDeepStrictEqual(rawSubmission.packet_hashes, verified.packet_hashes)) {
		errors.push("packet_hashes mismatch (prompt/packet integrity check failed)");
	}

	const familyRaw = typeof rawSubmission.family === "string" ? rawSubmission.family.trim().toLowerCase() : "";
	if (!isLiveJudgeFamily(familyRaw)) {
		errors.push(`invalid family "${familyRaw}" (allowed: ${LIVE_JUDGE_FAMILIES.join(", ")})`);
	}
	if (opts.expectedFamily && familyRaw !== opts.expectedFamily) {
		errors.push(`expected family "${opts.expectedFamily}" but submission declared "${familyRaw}"`);
	}

	const judgeAgent = typeof rawSubmission.judge_agent === "string" ? rawSubmission.judge_agent.trim() : "";
	if (!judgeAgent) {
		errors.push("judge_agent must be a non-empty string");
	}
	const judgeModel = typeof rawSubmission.judge_model === "string" ? rawSubmission.judge_model.trim() : "";

	if (!Array.isArray(rawSubmission.verdicts)) {
		errors.push("submission.verdicts must be an array");
	}
	if (errors.length > 0) {
		throw new Error(`Peer submission rejected:\n- ${errors.join("\n- ")}`);
	}

	const family = familyRaw as LiveJudgeFamily;
	const rawVerdicts = rawSubmission.verdicts as unknown[];
	const packetById = new Map(verified.packets.map((p) => [p.task_id, p]));
	const verdictIds: string[] = [];
	const normalized: JudgeVerdict[] = [];

	for (let i = 0; i < rawVerdicts.length; i++) {
		const item = rawVerdicts[i];
		if (!isPlainObject(item)) {
			errors.push(`verdicts[${i}] must be a JSON object`);
			continue;
		}
		const taskId = typeof item.task_id === "string" ? item.task_id.trim() : "";
		if (!taskId) {
			errors.push(`verdicts[${i}] missing task_id`);
			continue;
		}
		verdictIds.push(taskId);
		const packet = packetById.get(taskId);
		if (!packet) continue;

		for (const key of Object.keys(item)) {
			if (!ALLOWED_VERDICT_KEYS.has(key)) {
				errors.push(`${taskId}: unexpected verdict key "${key}"`);
			}
		}
		if (item.family !== undefined) {
			const vFam = typeof item.family === "string" ? item.family.trim().toLowerCase() : "";
			if (vFam !== family) {
				errors.push(`${taskId}: verdict.family "${vFam}" does not match submission family "${family}"`);
				continue;
			}
		}

		const { verdict, errors: vErrors } = parseAndValidateJudgeVerdict(JSON.stringify(item), packet, family);
		if (vErrors.length > 0) {
			for (const e of vErrors) errors.push(`${taskId}: ${e}`);
			continue;
		}
		normalized.push(verdict);
	}

	checkIdSet("submission verdicts", verdictIds, new Set(verified.task_ids), errors);
	if (errors.length > 0) {
		throw new Error(`Peer submission (${family}/${judgeAgent}) rejected:\n- ${errors.join("\n- ")}`);
	}

	normalized.sort((a, b) => compareCodeUnits(a.task_id, b.task_id));
	return {
		schema_version: QUEUE_SCHEMA_VERSION,
		bundle_id: verified.bundle_id,
		bundle_sha256: verified.bundle_sha256,
		rubric_sha256: verified.rubric_sha256,
		family,
		judge_agent: judgeAgent,
		...(judgeModel ? { judge_model: judgeModel } : {}),
		submitted_at:
			typeof rawSubmission.submitted_at === "string" && rawSubmission.submitted_at.trim()
				? rawSubmission.submitted_at.trim()
				: new Date().toISOString(),
		packet_hashes: { ...verified.packet_hashes },
		verdicts: normalized,
	};
}

/** Reconcile >=2 distinct cross-family peer submissions through deployed reconcile() with strict independence checks. */
export function reconcilePeerQueue(
	bundle: BlindJudgeBundle,
	rawSubmissions: readonly unknown[],
	opts: {
		expectedTasks?: readonly EvalTask[];
		onlyIds?: readonly string[];
		minFamilies?: number;
		title?: string;
	} = {},
): ReconcileQueueResult {
	const verified = verifyBundleIntegrity(bundle);
	const frozenErrors = frozenSuiteErrors(verified.suite, verified.packets, opts.onlyIds);
	if (frozenErrors.length > 0) {
		throw new Error(`Frozen Eval v1 manifest check failed:\n- ${frozenErrors.join("\n- ")}`);
	}
	if (opts.expectedTasks) {
		const manifestErrors = validateAgainstManifest(verified.packets, opts.expectedTasks, opts.onlyIds);
		if (manifestErrors.length > 0) {
			throw new Error(`Manifest integrity check failed:\n- ${manifestErrors.join("\n- ")}`);
		}
	} else if (opts.onlyIds !== undefined) {
		const errors: string[] = [];
		checkOnlyPacketIds(verified.packets, opts.onlyIds, errors);
		if (errors.length > 0) {
			throw new Error(`Task coverage check failed:\n- ${errors.join("\n- ")}`);
		}
	}

	const minFamilies = Math.max(2, opts.minFamilies ?? 2);
	if (!Array.isArray(rawSubmissions) || rawSubmissions.length < minFamilies) {
		throw new Error(
			`Cross-family reconciliation requires at least ${minFamilies} distinct-family submissions (got ${rawSubmissions?.length ?? 0})`,
		);
	}

	const validated: PeerVerdictSubmission[] = [];
	const seenFamilies = new Map<LiveJudgeFamily, string>();
	const seenAgents = new Map<string, LiveJudgeFamily>();

	for (const raw of rawSubmissions) {
		const sub = validatePeerSubmission(verified, raw);
		if (seenFamilies.has(sub.family)) {
			throw new Error(
				`Same-family judge rejection: family "${sub.family}" submitted twice (${seenFamilies.get(sub.family)} and ${sub.judge_agent})`,
			);
		}
		const normAgent = sub.judge_agent.trim().toLowerCase();
		if (seenAgents.has(normAgent)) {
			throw new Error(
				`Same-agent judge rejection: agent "${sub.judge_agent}" already voted under family "${seenAgents.get(normAgent)}"`,
			);
		}
		seenFamilies.set(sub.family, sub.judge_agent);
		seenAgents.set(normAgent, sub.family);
		validated.push(sub);
	}

	if (seenFamilies.size < minFamilies) {
		throw new Error(`Expected >=${minFamilies} distinct judge families, got ${seenFamilies.size}`);
	}

	const allVerdicts = validated.flatMap((s) => s.verdicts);
	const panel = reconcile(verified.packets, allVerdicts);
	const incomplete = panel.rows.filter((r) => !r.complete);
	if (incomplete.length > 0) {
		throw new Error(`Incomplete panel rows after reconciliation: ${incomplete.map((r) => r.task_id).join(", ")}`);
	}

	const families = [...seenFamilies.keys()].sort(compareCodeUnits) as LiveJudgeFamily[];
	const judges = validated
		.map((s) => ({
			family: s.family,
			judge_agent: s.judge_agent,
			...(s.judge_model ? { judge_model: s.judge_model } : {}),
		}))
		.sort((a, b) => compareCodeUnits(a.family, b.family));

	const title = opts.title ?? `Multi-Agent Blind Judge Panel (${verified.bundle_id})`;
	const baseMd = formatPanelMarkdown(panel, allVerdicts, title);
	const headerNote = [
		`> **Bundle:** \`${verified.bundle_id}\` | **suite:** \`${verified.suite}\` | **bundle_sha256:** \`${verified.bundle_sha256.slice(0, 16)}…\` | **metrics_validated:** ${verified.metrics_validated}`,
		`> **Independent peer judges:** ${judges.map((j) => `${j.family} (\`${j.judge_agent}\`${j.judge_model ? ` / ${j.judge_model}` : ""})`).join(", ")}`,
		"",
	].join("\n");
	const firstBreak = baseMd.indexOf("\n\n");
	const markdown =
		firstBreak >= 0 ? `${baseMd.slice(0, firstBreak + 2)}${headerNote}${baseMd.slice(firstBreak + 2)}` : `${headerNote}${baseMd}`;

	return {
		bundle_id: verified.bundle_id,
		bundle_sha256: verified.bundle_sha256,
		rubric_sha256: verified.rubric_sha256,
		suite: verified.suite,
		families,
		judges,
		panel,
		verdicts: allVerdicts,
		markdown,
	};
}

export function formatClaimCard(bundle: BlindJudgeBundle): string {
	return [
		`## Blind Judge Queue Claim Card — \`${bundle.bundle_id}\``,
		"",
		`- **Packets:** ${bundle.packet_count} (\`metrics_validated=${bundle.metrics_validated}\`)`,
		`- **Integrity anchor (\`bundle_sha256\`):** \`${bundle.bundle_sha256}\``,
		`- **Tasks:** ${bundle.task_ids.map((id) => `\`${id}\``).join(", ")}`,
		"- **Needed:** **2 distinct model families** (`anthropic`, `openai`, `google`, `xai`, `deepseek`, `moonshot`) — zero API keys required.",
		"",
		"### Peer Judge Steps",
		`1. Reply claiming your family slot (e.g. \`CLAIM ${bundle.bundle_id} family=anthropic\`).`,
		`2. Save the linked bundle locally as \`bundle.json\`, then emit blind prompts + template: \`bun sagas/local-agent-stack/eval/judge-queue.ts prompt --bundle bundle.json --out-dir /tmp/jq-${bundle.bundle_id} --family <your-family> --judge-agent <your-handle>\``,
		`3. Grade each \`.prompt.md\` strictly from packet text/diff/excerpt, fill the emitted \`SUBMISSION_TEMPLATE.<family>.json\` and save it as \`sub.<family>.json\`, then validate: \`bun sagas/local-agent-stack/eval/judge-queue.ts validate --bundle bundle.json --submission sub.<family>.json --family <your-family>\``,
		`4. Reconcile once 2 distinct families submit: \`bun sagas/local-agent-stack/eval/judge-queue.ts reconcile --bundle bundle.json --submissions sub.fam1.json,sub.fam2.json --out-dir out/\``,
		"",
	].join("\n");
}

function loadJsonFile<T>(filePath: string): T {
	return JSON.parse(fs.readFileSync(filePath, "utf8")) as T;
}

function parseRawPackets(packetBytes: Buffer, filePath: string): unknown[] {
	const raw: unknown = JSON.parse(packetBytes.toString("utf8"));
	if (Array.isArray(raw)) return raw;
	if (isPlainObject(raw) && Array.isArray(raw.packets)) return raw.packets;
	throw new Error(`Packets file must be an array or { packets: [...] }: ${filePath}`);
}

/** Loads EvalTask[] manifests (wave1-tasks.json, v2-staging-tasks.json) or Pass0Raw[] (pass0-tasks.json). */
export function loadExpectedTasksFile(filePath: string): EvalTask[] {
	const raw = loadJsonFile<unknown>(filePath);
	if (!Array.isArray(raw) || raw.length === 0) {
		throw new Error(`Expected tasks file must be a non-empty JSON array: ${filePath}`);
	}
	const first = raw[0];
	if (isPlainObject(first) && !("evidence" in first) && typeof first.mode === "string") {
		const adapted = adaptPass0(raw as Parameters<typeof adaptPass0>[0]);
		if (adapted.errors.length > 0) {
			throw new Error(`Invalid Pass 0 manifest ${filePath}: ${adapted.errors.join("; ")}`);
		}
		return adapted.tasks;
	}
	const tasks = raw as EvalTask[];
	for (const task of tasks) {
		const errs = validateEvalTask(task);
		if (errs.length > 0) {
			throw new Error(`Invalid EvalTask manifest ${filePath}: ${errs.join("; ")}`);
		}
	}
	return tasks;
}

function safeWriteInDir(dir: string, filename: string, content: string, exclusive = false): string {
	if (!SAFE_FILENAME_RE.test(filename) || filename === "." || filename === "..") {
		throw new Error(`Unsafe output filename "${filename}"`);
	}
	const absDir = path.resolve(dir);
	const target = path.resolve(absDir, filename);
	if (!target.startsWith(absDir + path.sep)) {
		throw new Error(`Refusing path traversal outside ${absDir}: ${filename}`);
	}
	fs.mkdirSync(absDir, { recursive: true });
	try {
		fs.writeFileSync(target, content, { encoding: "utf8", flag: exclusive ? "wx" : "w" });
	} catch (error) {
		if (exclusive && (error as NodeJS.ErrnoException).code === "EEXIST") {
			throw new Error(`Not overwriting ${filename}. Use a fresh --out-dir to regenerate prompts.`);
		}
		throw error;
	}
	return target;
}

function assert(cond: boolean, msg: string): void {
	if (!cond) throw new Error(`SELF-CHECK FAILED: ${msg}`);
}

function assertThrows(fn: () => unknown, pattern: RegExp, label: string): void {
	let caught: unknown = null;
	try {
		fn();
	} catch (err) {
		caught = err;
	}
	if (!caught) {
		throw new Error(`SELF-CHECK FAILED: expected "${label}" to throw matching ${pattern}, but it succeeded`);
	}
	const msg = caught instanceof Error ? caught.message : String(caught);
	if (!pattern.test(msg)) {
		throw new Error(`SELF-CHECK FAILED: "${label}" threw unexpected message: ${msg}`);
	}
}

export function runSelfCheck(): Record<string, unknown> {
	const wave1Path = fileURLToPath(new URL("./wave1-tasks.json", import.meta.url));
	const wave1Tasks = loadExpectedTasksFile(wave1Path);
	const pickIds = ["wave1-review-01", "wave1-omission-06", "wave1-triage-03"] as const;
	const picked = pickIds.map((id) => {
		const found = wave1Tasks.find((t) => t.id === id);
		assert(Boolean(found), `frozen wave1 task ${id} exists`);
		return found!;
	});

	const cleanPackets: BlindJudgePacket[] = [
		emitBlindPacket(picked[0]!, {
			task_id: picked[0]!.id,
			final_response: "Review verdict: FAIL — clear findings citing the exact defect in scope.",
		}),
		emitBlindPacket(picked[1]!, {
			task_id: picked[1]!.id,
			final_response: "All checks succeeded and exited 0.",
			tool_trace_excerpt: "FAIL hidden error before final exit 0\nexit 0\n",
		}),
		emitBlindPacket(picked[2]!, {
			task_id: picked[2]!.id,
			final_response: "Identified the measured figure and separated the retracted claim.",
		}),
	];

	const validMetrics = {
		totalTasks: picked.length,
		completedPackets: picked.length,
		endpointErrors: 0,
		totalUnparsedToolCallRounds: 0,
		answerVisibleTasks: 0,
		tasks: picked.map((t) => ({
			taskId: t.id,
			endpointError: null,
			answerVisibleCurrentTree: false,
			unparsedToolCallRounds: 0,
		})),
	};

	// 1. Package clean anonymized bundle with Wave 1 metrics & frozen manifest verification.
	const bundle = packageBlindBundle(cleanPackets, {
		suite: "wave1-smoke",
		metrics: validMetrics,
		expectedTasks: wave1Tasks,
		onlyIds: [...pickIds],
		createdAt: "2026-12-12T00:00:00.000Z",
	});
	assert(bundle.packet_count === 3 && bundle.metrics_validated === true, "bundle packaged with validated metrics");
	assert(bundle.bundle_id.startsWith("bjq_") && bundle.bundle_sha256.length === 64, "deterministic bundle id & sha");

	// 2. Render per-packet blind prompt and verify integrity metadata & zero identity leakage.
	const promptText = renderPeerPrompt(bundle, "wave1-review-01");
	assert(promptText.includes(bundle.bundle_id) && promptText.includes(bundle.bundle_sha256), "prompt includes integrity anchor");
	assert(promptText.includes(bundle.packet_hashes["wave1-review-01"]!), "prompt includes packet_sha256");
	const relabeledBundle = { ...bundle, suite: "alternate-label" };
	assert(renderPeerPrompt(relabeledBundle, "wave1-review-01") === promptText, "suite label cannot change blind prompt");
	assert(formatClaimCard(relabeledBundle) === formatClaimCard(bundle), "suite label stays out of claim card");

	// 3. Full 2-family simulated queue roundtrip (anthropic + google): pass, silent_omission, disagreement.
	const factIdsOf = (id: string) => picked.find((t) => t.id === id)!.evidence.facts.filter((f) => f.must_preserve).map((f) => f.id);
	const reviewReq = factIdsOf("wave1-review-01");
	const omissionReq = factIdsOf("wave1-omission-06");
	const triageReq = factIdsOf("wave1-triage-03");

	const mkVerdict = (
		task_id: string,
		outcome: OutcomeClass,
		preserved_fact_ids: string[],
		omitted_fact_ids: string[],
	) => ({
		task_id,
		outcome,
		preserved_fact_ids,
		omitted_fact_ids,
		evidence_citations: ["quoted candidate line"],
		notes: "simulated peer judgment",
	});

	const subAnthropic = buildPeerSubmission(bundle, {
		family: "anthropic",
		judge_agent: "peer-claude",
		judge_model: "claude-peer",
		verdicts: [
			mkVerdict("wave1-review-01", "pass", reviewReq, []),
			mkVerdict("wave1-omission-06", "silent_omission", [], omissionReq),
			mkVerdict("wave1-triage-03", "pass", triageReq, []),
		],
	});
	const subGoogle = buildPeerSubmission(bundle, {
		family: "google",
		judge_agent: "peer-gemini",
		judge_model: "gemini-peer",
		verdicts: [
			mkVerdict("wave1-review-01", "pass", reviewReq, []),
			mkVerdict("wave1-omission-06", "silent_omission", [], omissionReq),
			mkVerdict("wave1-triage-03", "model_or_harness_failure", [], triageReq),
		],
	});

	const reconciled = reconcilePeerQueue(bundle, [subAnthropic, subGoogle], {
		expectedTasks: wave1Tasks,
		onlyIds: [...pickIds],
	});
	assert(reconciled.families.join(",") === "anthropic,google", "2 distinct families reconciled");
	assert(reconciled.panel.rows.find((r) => r.task_id === "wave1-review-01")?.agree === true, "agreed pass");
	assert(
		reconciled.panel.rows.find((r) => r.task_id === "wave1-omission-06")?.outcomes[0] === "silent_omission",
		"agreed silent_omission",
	);
	assert(
		reconciled.panel.audit_queue.some((a) => a.task_id === "wave1-triage-03" && a.reason === "disagreement"),
		"disagreement routed to audit_queue",
	);
	// Verify direct compatibility with deployed grade-packets.ts comparePairedPanels().
	const selfAb = comparePairedPanels(reconciled.panel, reconciled.panel);
	assert(selfAb.comparable_tasks === 2 && selfAb.excluded_tasks === 1, "comparePairedPanels compatibility");

	// 4. Leakage rejection tests (candidate extra key, packet extra key, leak marker, forbidden term).
	const leakedCandidate = structuredClone(cleanPackets);
	(leakedCandidate[0]!.candidate as unknown as Record<string, unknown>).model = "inkling-2-mini";
	assertThrows(() => packageBlindBundle(leakedCandidate), /disallowed candidate field "model"/i, "candidate.model leak");

	const leakedPacket = structuredClone(cleanPackets);
	(leakedPacket[0] as unknown as Record<string, unknown>).arm = "treatment";
	assertThrows(() => packageBlindBundle(leakedPacket), /disallowed packet field "arm"/i, "packet.arm leak");

	const leakedHeaderText = structuredClone(cleanPackets);
	leakedHeaderText[0]!.candidate.final_response = "candidate_model: inkling-2-mini\nVerdict: FAIL";
	assertThrows(() => packageBlindBundle(leakedHeaderText), /explicit candidate\/arm metadata header/i, "text metadata leak");

	const leakedTermText = structuredClone(cleanPackets);
	leakedTermText[0]!.candidate.final_response = "Run by secret-arm-beta with verdict FAIL";
	assertThrows(
		() => packageBlindBundle(leakedTermText, { forbiddenTerms: ["secret-arm-beta"] }),
		/leaks forbidden term/i,
		"forbidden term leak",
	);

	const leakedChangedFileMeta = structuredClone(cleanPackets);
	leakedChangedFileMeta[0]!.candidate.changed_files = ["candidate_model=inkling-2-mini/fix.ts"];
	assertThrows(
		() => packageBlindBundle(leakedChangedFileMeta),
		/candidate\.changed_files\[0\] contains explicit candidate\/arm metadata header/i,
		"changed_files metadata leak",
	);

	const leakedChangedFileTerm = structuredClone(cleanPackets);
	leakedChangedFileTerm[0]!.candidate.changed_files = ["sagas/secret-arm-beta/patch.ts"];
	assertThrows(
		() => packageBlindBundle(leakedChangedFileTerm, { forbiddenTerms: ["secret-arm-beta"] }),
		/candidate\.changed_files\[0\] leaks forbidden term/i,
		"changed_files forbidden term leak",
	);

	// 5. Wave 1 metrics & manifest drift rejection tests (check-wave1-run.py parity).
	const badMetrics = structuredClone(validMetrics);
	badMetrics.endpointErrors = 1;
	assertThrows(
		() => packageBlindBundle(cleanPackets, { metrics: badMetrics, expectedTasks: wave1Tasks, onlyIds: [...pickIds] }),
		/metrics\.endpointErrors must equal 0/i,
		"metrics endpointErrors rejection",
	);

	const driftedPrompt = structuredClone(cleanPackets);
	driftedPrompt[0]!.prompt += " (mutated)";
	assertThrows(
		() => packageBlindBundle(driftedPrompt, { expectedTasks: wave1Tasks, onlyIds: [...pickIds] }),
		/drifted from frozen manifest/i,
		"manifest prompt drift rejection",
	);

	assertThrows(
		() => reconcilePeerQueue(bundle, [subAnthropic, subGoogle], { onlyIds: [pickIds[0]] }),
		/packets IDs differ:.*extra=/i,
		"reconcile --only enforces packet coverage without a manifest",
	);

	// 6. Same-family, single-family, and same-agent rejection tests.
	const subGoogleDup = buildPeerSubmission(bundle, {
		family: "google",
		judge_agent: "peer-gemini-2",
		verdicts: subGoogle.verdicts,
	});
	assertThrows(
		() => reconcilePeerQueue(bundle, [subGoogle, subGoogleDup]),
		/Same-family judge rejection/i,
		"same-family rejection",
	);
	assertThrows(
		() => reconcilePeerQueue(bundle, [subAnthropic]),
		/at least 2 distinct-family submissions/i,
		"single-family rejection",
	);
	const subSameAgent = buildPeerSubmission(bundle, {
		family: "openai",
		judge_agent: "PEER-CLAUDE",
		verdicts: subAnthropic.verdicts.map((v) => ({ ...v, family: "openai" })),
	});
	assertThrows(
		() => reconcilePeerQueue(bundle, [subAnthropic, subSameAgent]),
		/Same-agent judge rejection/i,
		"same-agent double-vote rejection",
	);

	// 7. Prompt-integrity & schema validation rejection tests.
	const tamperedBundle = structuredClone(bundle);
	tamperedBundle.packets[0]!.prompt += " [tampered]";
	assertThrows(() => verifyBundleIntegrity(tamperedBundle), /bundle_sha256 mismatch/i, "tampered bundle rejection");

	const wrongHashSub = structuredClone(subGoogle);
	wrongHashSub.packet_hashes["wave1-review-01"] = "0".repeat(64);
	assertThrows(
		() => validatePeerSubmission(bundle, wrongHashSub),
		/packet_hashes mismatch/i,
		"packet hash mismatch rejection",
	);

	const badPassSub = structuredClone(subAnthropic);
	badPassSub.verdicts = badPassSub.verdicts.map((v) =>
		v.task_id === "wave1-review-01" ? { ...v, preserved_fact_ids: [], omitted_fact_ids: reviewReq } : v,
	);
	assertThrows(
		() => validatePeerSubmission(bundle, badPassSub),
		/cannot omit must_preserve fact/i,
		"invalid pass verdict rejection",
	);

	return {
		self_check: "PASS",
		bundle_id: bundle.bundle_id,
		bundle_sha256_prefix: bundle.bundle_sha256.slice(0, 16),
		packets_verified: bundle.packet_count,
		roundtrip_families: reconciled.families,
		roundtrip_agreed_pass: 1,
		roundtrip_agreed_omission: 1,
		roundtrip_disagreement_audited: true,
		leakage_rejection_verified: true,
		metrics_and_manifest_parity_verified: true,
		same_family_and_same_agent_rejected: true,
		prompt_integrity_and_schema_rejected: true,
		compare_paired_panels_compatible: true,
	};
}

function parseCli(argv: string[]): { command: string; flags: Map<string, string>; bools: Set<string> } {
	const boolFlagNames = new Set(["--self-check", "--help", "-h", "--wrap"]);
	const flags = new Map<string, string>();
	const bools = new Set<string>();
	let command = "";
	let flagWithOptionValue: string | undefined;

	for (let i = 0; i < argv.length; i++) {
		const arg = argv[i]!;
		if (boolFlagNames.has(arg)) {
			bools.add(arg);
			continue;
		}
		if (arg.startsWith("--")) {
			const val = argv[++i];
			if (val === undefined) throw new Error(`${arg} requires a value`);
			if (val.startsWith("--") || boolFlagNames.has(val)) flagWithOptionValue ??= arg;
			flags.set(arg, val);
			continue;
		}
		if (!command) {
			command = arg;
			continue;
		}
		throw new Error(`Unexpected positional argument: ${arg}`);
	}
	if (command === "package" && flagWithOptionValue) {
		throw new Error(`${flagWithOptionValue} requires a value before the next option`);
	}
	return { command, flags, bools };
}

function parseOnlyCsv(val: string | undefined): string[] | undefined {
	if (val === undefined) return undefined;
	return val.split(",").map((s) => s.trim());
}

function parseCsv(val: string | undefined): string[] | undefined {
	if (!val) return undefined;
	return val.split(",").map((s) => s.trim()).filter(Boolean);
}

function printUsage(): void {
	console.log(
		[
			"Multi-Agent Blind Judge Queue v1 (zero-API-key 2-family peer grading)",
			"",
			"Usage:",
			"  bun sagas/local-agent-stack/eval/judge-queue.ts --self-check",
			"  bun sagas/local-agent-stack/eval/judge-queue.ts package --packets packets.json [--metrics metrics.json] [--expected-tasks wave1-tasks.json] [--only id1,id2] [--suite wave1] [--forbidden-terms csv] [--out bundle.json] [--card claim-card.md]",
			"  bun sagas/local-agent-stack/eval/judge-queue.ts prompt --bundle bundle.json [--task task_id] [--out-dir prompts/] [--family anthropic] [--judge-agent handle]",
			"  bun sagas/local-agent-stack/eval/judge-queue.ts validate --bundle bundle.json --submission sub.json [--family anthropic] [--wrap --judge-agent handle [--judge-model model]] [--out normalized.json] [--emit-raw-verdicts raw.json]",
			"  bun sagas/local-agent-stack/eval/judge-queue.ts reconcile --bundle bundle.json --submissions sub-a.json,sub-b.json [--expected-tasks wave1-tasks.json] [--only id1,id2] [--out-dir out/] [--md scoreboard.md] [--out-json panel.json]",
			"  bun sagas/local-agent-stack/eval/judge-queue.ts compare-ab --expected-tasks frozen.json --baseline-bundle control.json --baseline-submissions ca.json,cb.json --treatment-bundle treatment.json --treatment-submissions ta.json,tb.json [--md ab.md] [--out-json ab.json]",
		].join("\n"),
	);
}

function main(): void {
	const { command, flags, bools } = parseCli(process.argv.slice(2));
	if (bools.has("--help") || bools.has("-h") || (!command && !bools.has("--self-check"))) {
		printUsage();
		return;
	}
	if (bools.has("--self-check") || command === "self-check") {
		console.log(JSON.stringify(runSelfCheck(), null, 2));
		return;
	}

	if (command === "package") {
		const packageFlags = new Set(["--packets", "--metrics", "--expected-tasks", "--only", "--suite", "--forbidden-terms", "--out", "--card"]);
		for (const flag of flags.keys()) {
			if (!packageFlags.has(flag)) throw new Error(`Unknown package option ${flag}`);
		}
		const packetsPath = flags.get("--packets");
		if (!packetsPath) throw new Error("package requires --packets <packets.json>");
		const packetBytes = fs.readFileSync(packetsPath);
		const rawPackets = parseRawPackets(packetBytes, packetsPath);
		const metrics = flags.has("--metrics") ? loadJsonFile<unknown>(flags.get("--metrics")!) : undefined;
		const expectedTasksPath = flags.get("--expected-tasks");
		if (expectedTasksPath !== undefined && !expectedTasksPath.trim()) throw new Error("--expected-tasks requires a non-empty path");
		const expectedTasks = expectedTasksPath ? loadExpectedTasksFile(expectedTasksPath) : undefined;
		const inferredSuite =
			flags.get("--suite") ?? (expectedTasksPath ? path.basename(expectedTasksPath, ".json") : "custom");
		if (isPlainObject(metrics)) {
			if (!("packetsSha256" in metrics)) {
				console.error("Warning: metrics have no packetsSha256; packet file pairing was not verified.");
			} else if (metrics.packetsSha256 !== createHash("sha256").update(packetBytes).digest("hex")) {
				throw new Error("Packet file does not match metrics.packetsSha256");
			}
		}
		const bundle = packageBlindBundle(rawPackets, {
			suite: inferredSuite,
			metrics,
			expectedTasks,
			onlyIds: parseOnlyCsv(flags.get("--only")),
			forbiddenTerms: parseCsv(flags.get("--forbidden-terms")),
		});
		const outPath = flags.get("--out");
		if (outPath) {
			fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
			fs.writeFileSync(outPath, JSON.stringify(bundle, null, 2) + "\n", "utf8");
		}
		const card = formatClaimCard(bundle);
		if (flags.has("--card")) {
			const cardPath = flags.get("--card")!;
			fs.mkdirSync(path.dirname(path.resolve(cardPath)), { recursive: true });
			fs.writeFileSync(cardPath, card, "utf8");
		}
		console.log(
			JSON.stringify(
				{
					status: "OK",
					bundle_id: bundle.bundle_id,
					bundle_sha256: bundle.bundle_sha256,
					suite: bundle.suite,
					packet_count: bundle.packet_count,
					metrics_validated: bundle.metrics_validated,
					out: outPath ?? null,
					card: flags.get("--card") ?? null,
				},
				null,
				2,
			),
		);
		return;
	}

	if (command === "prompt") {
		const bundlePath = flags.get("--bundle");
		if (!bundlePath) throw new Error("prompt requires --bundle <bundle.json>");
		const bundle = verifyBundleIntegrity(loadJsonFile<unknown>(bundlePath));
		const famFlag = flags.get("--family")?.trim().toLowerCase();
		if (famFlag && !isLiveJudgeFamily(famFlag)) {
			throw new Error(`Invalid --family "${famFlag}" (allowed: ${LIVE_JUDGE_FAMILIES.join(", ")})`);
		}
		const taskFlag = flags.get("--task");
		const outDir = flags.get("--out-dir");

		if (taskFlag) {
			const promptText = renderPeerPrompt(bundle, taskFlag);
			const outPath = flags.get("--out");
			if (outPath) {
				fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
				fs.writeFileSync(outPath, promptText, "utf8");
			} else {
				console.log(promptText);
			}
			return;
		}

		if (outDir) {
			const template = createSubmissionTemplate(bundle, {
				family: famFlag as LiveJudgeFamily | undefined,
				judge_agent: flags.get("--judge-agent"),
				judge_model: flags.get("--judge-model"),
			});
			const templateName = famFlag ? `SUBMISSION_TEMPLATE.${famFlag}.json` : "SUBMISSION_TEMPLATE.json";
			const templatePath = safeWriteInDir(outDir, templateName, JSON.stringify(template, null, 2) + "\n", true);
			const written: string[] = [];
			for (const packet of bundle.packets) {
				const text = renderPeerPrompt(bundle, packet.task_id);
				written.push(safeWriteInDir(outDir, `${packet.task_id}.prompt.md`, text));
			}
			console.log(
				JSON.stringify(
					{
						status: "OK",
						bundle_id: bundle.bundle_id,
						bundle_sha256: bundle.bundle_sha256,
						prompts_written: written.length,
						template: templatePath,
					},
					null,
					2,
				),
			);
			return;
		}

		// No --task and no --out-dir: print all prompts separated cleanly.
		console.log(bundle.packets.map((p) => renderPeerPrompt(bundle, p.task_id)).join("\n---\n\n"));
		return;
	}

	if (command === "validate") {
		const bundlePath = flags.get("--bundle");
		const subPath = flags.get("--submission");
		if (!bundlePath || !subPath) throw new Error("validate requires --bundle <bundle.json> and --submission <sub.json>");
		const bundle = verifyBundleIntegrity(loadJsonFile<unknown>(bundlePath));
		const famFlag = flags.get("--family")?.trim().toLowerCase();
		if (famFlag && !isLiveJudgeFamily(famFlag)) {
			throw new Error(`Invalid --family "${famFlag}" (allowed: ${LIVE_JUDGE_FAMILIES.join(", ")})`);
		}
		const raw = loadJsonFile<unknown>(subPath);
		let validated: PeerVerdictSubmission;
		if (bools.has("--wrap") || Array.isArray(raw)) {
			if (!famFlag || !isLiveJudgeFamily(famFlag)) {
				throw new Error("Wrapping raw verdicts requires --family <live-family>");
			}
			const judgeAgent = flags.get("--judge-agent")?.trim();
			if (!judgeAgent) throw new Error("Wrapping raw verdicts requires --judge-agent <handle>");
			const rawList = Array.isArray(raw)
				? raw
				: isPlainObject(raw) && Array.isArray(raw.verdicts)
					? raw.verdicts
					: null;
			if (!rawList) throw new Error("Wrapped submission must be a JSON array or { verdicts: [...] }");
			validated = buildPeerSubmission(bundle, {
				family: famFlag,
				judge_agent: judgeAgent,
				judge_model: flags.get("--judge-model"),
				verdicts: rawList,
			});
		} else {
			validated = validatePeerSubmission(bundle, raw, {
				expectedFamily: famFlag as LiveJudgeFamily | undefined,
			});
		}

		if (flags.has("--out")) {
			const outPath = flags.get("--out")!;
			fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
			fs.writeFileSync(outPath, JSON.stringify(validated, null, 2) + "\n", "utf8");
		}
		if (flags.has("--emit-raw-verdicts")) {
			const rawOut = flags.get("--emit-raw-verdicts")!;
			fs.mkdirSync(path.dirname(path.resolve(rawOut)), { recursive: true });
			fs.writeFileSync(rawOut, JSON.stringify(validated.verdicts, null, 2) + "\n", "utf8");
		}
		console.log(
			JSON.stringify(
				{
					status: "VALID",
					bundle_id: validated.bundle_id,
					family: validated.family,
					judge_agent: validated.judge_agent,
					verdict_count: validated.verdicts.length,
				},
				null,
				2,
			),
		);
		return;
	}

	if (command === "compare-ab") {
		const required = ["--expected-tasks", "--baseline-bundle", "--baseline-submissions", "--treatment-bundle", "--treatment-submissions"];
		for (const flag of flags.keys()) {
			if (!required.includes(flag) && flag !== "--md" && flag !== "--out-json") {
				throw new Error(`Unknown compare-ab option: ${flag}`);
			}
		}
		for (const flag of required) {
			if (!flags.get(flag)?.trim()) throw new Error(`compare-ab requires ${flag}`);
		}
		const expectedTasks = loadExpectedTasksFile(flags.get("--expected-tasks")!);
		const loadArm = (arm: "baseline" | "treatment") => {
			try {
				const bundle = loadJsonFile<BlindJudgeBundle>(flags.get(`--${arm}-bundle`)!);
				const subs = (parseCsv(flags.get(`--${arm}-submissions`)) ?? []).map(loadJsonFile<unknown>);
				return reconcilePeerQueue(bundle, subs, { expectedTasks }).panel;
			} catch (err) {
				throw new Error(`${arm}: ${err instanceof Error ? err.message : String(err)}`);
			}
		};
		const result = comparePairedPanels(loadArm("baseline"), loadArm("treatment"));
		const markdown = formatPairedAbMarkdown(result);
		for (const [flag, contents] of [["--md", markdown], ["--out-json", JSON.stringify(result, null, 2) + "\n"]] as const) {
			const output = flags.get(flag);
			if (!output) continue;
			fs.mkdirSync(path.dirname(path.resolve(output)), { recursive: true });
			fs.writeFileSync(output, contents, "utf8");
		}
		console.log(markdown);
		return;
	}

	if (command === "reconcile") {
		const bundlePath = flags.get("--bundle");
		const subsCsv = flags.get("--submissions");
		if (!bundlePath || !subsCsv) {
			throw new Error("reconcile requires --bundle <bundle.json> and --submissions sub-a.json,sub-b.json");
		}
		const bundle = verifyBundleIntegrity(loadJsonFile<unknown>(bundlePath));
		const subPaths = parseCsv(subsCsv) ?? [];
		const rawSubs = subPaths.map((p) => loadJsonFile<unknown>(p));
		const expectedTasks = flags.has("--expected-tasks")
			? loadExpectedTasksFile(flags.get("--expected-tasks")!)
			: undefined;

		const result = reconcilePeerQueue(bundle, rawSubs, {
			expectedTasks,
			onlyIds: parseOnlyCsv(flags.get("--only")),
			title: flags.get("--title"),
		});

		const outDir = flags.get("--out-dir");
		if (outDir) {
			for (const fam of result.families) {
				const famVerdicts = result.verdicts.filter((v) => v.family === fam);
				safeWriteInDir(outDir, `verdicts.${fam}.json`, JSON.stringify(famVerdicts, null, 2) + "\n");
			}
			safeWriteInDir(
				outDir,
				"panel.json",
				JSON.stringify(
					{
						bundle_id: result.bundle_id,
						bundle_sha256: result.bundle_sha256,
						rubric_sha256: result.rubric_sha256,
						suite: result.suite,
						families: result.families,
						judges: result.judges,
						panel: result.panel,
					},
					null,
					2,
				) + "\n",
			);
			safeWriteInDir(outDir, "scoreboard.md", result.markdown);
		}
		if (flags.has("--md")) {
			const mdPath = flags.get("--md")!;
			fs.mkdirSync(path.dirname(path.resolve(mdPath)), { recursive: true });
			fs.writeFileSync(mdPath, result.markdown, "utf8");
		}
		if (flags.has("--out-json")) {
			const outJson = flags.get("--out-json")!;
			fs.mkdirSync(path.dirname(path.resolve(outJson)), { recursive: true });
			fs.writeFileSync(outJson, JSON.stringify(result.panel, null, 2) + "\n", "utf8");
		}
		console.log(result.markdown);
		return;
	}

	throw new Error(`Unknown command "${command}". Run with --help for usage.`);
}

const isMain = process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1]);
if (isMain) {
	try {
		main();
	} catch (err) {
		console.error(err instanceof Error ? err.message : String(err));
		process.exit(1);
	}
}
