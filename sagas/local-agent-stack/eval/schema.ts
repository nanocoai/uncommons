// SPDX-License-Identifier: MIT
// Crowd-sourced, evidence-anchored tasks for local-agent evals.
// Judges see the evidence packet. The candidate never sees fact ids.

export type TaskKind = "agent_e2e" | "context_replay";

export type TaskCategory =
	| "multi_file_edit"
	| "code_review"
	| "log_triage"
	| "env_reasoning"
	| "long_context_replay";

export const TASK_CATEGORIES: readonly TaskCategory[] = [
	"multi_file_edit",
	"code_review",
	"log_triage",
	"env_reasoning",
	"long_context_replay",
];

/** Accepted live judge families. */
export const LIVE_JUDGE_FAMILIES = ["anthropic", "openai", "google", "xai", "deepseek", "moonshot"] as const;

export type LiveJudgeFamily = (typeof LIVE_JUDGE_FAMILIES)[number];

/** One ground-truth fact a judge must be able to check without a regex target. */
export interface EvidenceFact {
	id: string;
	text: string;
	must_preserve: boolean;
	/** True when the fact is easy to miss because the surrounding log looks successful. */
	buried_in_success?: boolean;
}

export interface EvidencePacket {
	facts: EvidenceFact[];
	provenance?: {
		base_sha?: string;
		reference_sha?: string;
		artifact_id?: string;
		node_id?: string;
	};
	/** Short note of the reference change, when the task author has one. */
	reference_diff_summary?: string;
}

export interface EvalTask {
	id: string;
	title: string;
	kind: TaskKind;
	category: TaskCategory;
	/** Behavioral acceptance criteria, in prose. */
	prompt: string;
	evidence: EvidencePacket;
	target_files?: string[];
	source?: { suite: "pass0"; pass0_id: string };
}

export type OutcomeClass =
	| "pass"
	| "model_or_harness_failure"
	| "benchmark_defect"
	| "silent_omission";

export const OUTCOMES: readonly OutcomeClass[] = [
	"pass",
	"model_or_harness_failure",
	"benchmark_defect",
	"silent_omission",
];

/**
 * What the candidate produced. No model, harness, steward, or fact-id list.
 * Fact ids stay in the evidence packet, which only the judge sees.
 */
export interface CandidateTrace {
	task_id: string;
	final_response: string;
	patch_diff?: string;
	changed_files?: string[];
	tool_trace_excerpt?: string;
}

export interface JudgeVerdict {
	family: string;
	task_id: string;
	outcome: OutcomeClass;
	preserved_fact_ids: string[];
	omitted_fact_ids: string[];
	evidence_citations?: string[];
	benchmark_defect_reason?: string;
	notes?: string;
}

export const JUDGE_RUBRIC = [
	"Grade only the candidate text, diff, and tool excerpt.",
	"The candidate does not know the fact ids. Do not expect it to name them.",
	"Return outcome (pass, model_or_harness_failure, benchmark_defect, or silent_omission),",
	"evidence_citations (quotes from the candidate), preserved_fact_ids, omitted_fact_ids,",
	"and benchmark_defect_reason when the task itself is ambiguous or wrong.",
	"A success writeup that drops a failure buried under exit 0 is silent_omission.",
	"A wrong or missing fix, with no buried success-mask, is model_or_harness_failure.",
].join(" ");

export interface BlindJudgePacket {
	task_id: string;
	title: string;
	category: TaskCategory;
	prompt: string;
	evidence: EvidencePacket;
	candidate: CandidateTrace;
	rubric: string;
}

export function isLiveJudgeFamily(family: string): family is LiveJudgeFamily {
	return (LIVE_JUDGE_FAMILIES as readonly string[]).includes(family);
}

/** Copy only the candidate fields. Identity and fact-id claims are dropped. */
export function anonymizeCandidate(raw: object): CandidateTrace {
	const src = raw as Record<string, unknown>;
	const changed = src.changed_files;
	return {
		task_id: typeof src.task_id === "string" ? src.task_id : "",
		final_response: typeof src.final_response === "string" ? src.final_response : "",
		patch_diff: typeof src.patch_diff === "string" ? src.patch_diff : undefined,
		changed_files: Array.isArray(changed) ? changed.filter((item) => typeof item === "string") : undefined,
		tool_trace_excerpt: typeof src.tool_trace_excerpt === "string" ? src.tool_trace_excerpt : undefined,
	};
}

export function validateEvalTask(task: EvalTask): string[] {
	const errors: string[] = [];
	if (!task.id) errors.push("missing id");
	if (!task.title) errors.push(`${task.id}: missing title`);
	if (task.kind !== "agent_e2e" && task.kind !== "context_replay") {
		errors.push(`${task.id}: kind must be agent_e2e or context_replay`);
	}
	if (!(TASK_CATEGORIES as readonly string[]).includes(task.category)) {
		errors.push(`${task.id}: category must be one of ${TASK_CATEGORIES.join(", ")}`);
	}
	if (!task.prompt.trim()) errors.push(`${task.id}: empty prompt`);
	const ids = new Set<string>();
	if (!task.evidence?.facts?.length) errors.push(`${task.id}: evidence packet has no facts`);
	for (const fact of task.evidence?.facts ?? []) {
		if (!fact.id || !fact.text.trim()) errors.push(`${task.id}: fact needs id and text`);
		if (ids.has(fact.id)) errors.push(`${task.id}: duplicate fact ${fact.id}`);
		ids.add(fact.id);
	}
	return errors;
}

export function validateCandidate(trace: CandidateTrace): string[] {
	const errors: string[] = [];
	if (!trace.task_id) errors.push("candidate missing task_id");
	const hasBody = Boolean(
		trace.final_response.trim() || trace.patch_diff?.trim() || trace.tool_trace_excerpt?.trim(),
	);
	if (!hasBody) errors.push(`${trace.task_id}: candidate has no response, diff, or tool excerpt`);
	return errors;
}
