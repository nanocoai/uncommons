// SPDX-License-Identifier: MIT
// Import the 20 audited Pass 0 tasks and emit blind judge packets.
// Verdicts come from live judge families. This file does not score prose.

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import {
	JUDGE_RUBRIC,
	OUTCOMES,
	anonymizeCandidate,
	isLiveJudgeFamily,
	validateCandidate,
	validateEvalTask,
	type BlindJudgePacket,
	type CandidateTrace,
	type EvalTask,
	type EvidenceFact,
	type JudgeVerdict,
	type OutcomeClass,
	type TaskCategory,
} from "./schema.ts";

interface Pass0Review {
	verdict?: string;
	file?: string;
	expected_symbols?: string[];
}

interface Pass0Raw {
	id?: string;
	title?: string;
	mode?: string;
	prompt?: string;
	base_sha?: string;
	reference_sha?: string;
	artifact_id?: string;
	node_id?: string;
	target_files?: string[];
	review_expected?: Pass0Review;
}

const SHA = /^[0-9a-f]{40}$/;

export function adaptPass0(rawTasks: readonly Pass0Raw[]): { tasks: EvalTask[]; errors: string[] } {
	const errors: string[] = [];
	const tasks: EvalTask[] = [];
	const seen = new Set<string>();
	for (const raw of rawTasks) {
		const id = raw.id ?? "";
		if (!id || seen.has(id)) errors.push(`bad or duplicate id ${id}`);
		seen.add(id);
		if (!SHA.test(raw.base_sha ?? "") || !SHA.test(raw.reference_sha ?? "")) {
			errors.push(`${id}: base_sha and reference_sha must be 40 hex chars`);
		}
		if (!raw.artifact_id || !raw.prompt?.trim()) errors.push(`${id}: needs artifact_id and prompt`);
		const files = raw.target_files ?? [];
		if (files.length === 0) errors.push(`${id}: needs target_files`);
		const review = raw.mode === "review_triage";
		if (review && !raw.review_expected?.verdict) errors.push(`${id}: review task needs review_expected.verdict`);
		if (!review && raw.mode !== "edit") errors.push(`${id}: mode must be edit or review_triage`);

		const facts: EvidenceFact[] = [
			{
				id: "provenance",
				text: `Shipped change ${raw.artifact_id} from ${raw.base_sha} to ${raw.reference_sha}.`,
				must_preserve: false,
			},
			...files.map((file) => ({
				id: `file:${file}`,
				text: `The work stays inside ${file}.`,
				must_preserve: true,
			})),
		];
		if (review && raw.review_expected) {
			facts.push({
				id: "verdict",
				text: `Review verdict is ${raw.review_expected.verdict}.`,
				must_preserve: true,
			});
			for (const symbol of raw.review_expected.expected_symbols ?? []) {
				facts.push({
					id: `symbol:${symbol}`,
					text: `The defect involves ${symbol}.`,
					must_preserve: false,
				});
			}
		}
		const category: TaskCategory = review ? "code_review" : "multi_file_edit";
		const task: EvalTask = {
			id,
			title: raw.title ?? id,
			kind: "agent_e2e",
			category,
			prompt: raw.prompt ?? "",
			target_files: files,
			evidence: {
				facts,
				provenance: {
					base_sha: raw.base_sha,
					reference_sha: raw.reference_sha,
					artifact_id: raw.artifact_id,
					node_id: raw.node_id,
				},
			},
			source: { suite: "pass0", pass0_id: id },
		};
		errors.push(...validateEvalTask(task));
		tasks.push(task);
	}
	return { tasks, errors };
}

export interface JudgeDriver {
	readonly family: string;
	grade(packet: BlindJudgePacket): Promise<JudgeVerdict>;
}

export function emitBlindPacket(task: EvalTask, rawCandidate: object): BlindJudgePacket {
	const candidate = anonymizeCandidate({ ...rawCandidate, task_id: task.id });
	const errors = [...validateEvalTask(task), ...validateCandidate(candidate)];
	if (errors.length > 0) throw new Error(errors.join("\n"));
	return {
		task_id: task.id,
		title: task.title,
		category: task.category,
		prompt: task.prompt,
		evidence: task.evidence,
		candidate,
		rubric: JUDGE_RUBRIC,
	};
}

export async function collectDriverVerdicts(
	packets: readonly BlindJudgePacket[],
	drivers: readonly JudgeDriver[],
): Promise<JudgeVerdict[]> {
	const out: JudgeVerdict[] = [];
	for (const driver of drivers) {
		if (!isLiveJudgeFamily(driver.family)) {
			throw new Error(`driver family ${driver.family} is not a live judge family`);
		}
		for (const packet of packets) {
			const verdict = await driver.grade(packet);
			if (verdict.family !== driver.family || verdict.task_id !== packet.task_id) {
				throw new Error(`driver ${driver.family} returned a verdict for the wrong packet`);
			}
			out.push(verdict);
		}
	}
	return out;
}

export interface AuditItem {
	task_id: string;
	reason: "disagreement" | "benchmark_defect";
	families: string[];
	outcomes: OutcomeClass[];
}

export interface PanelRow {
	task_id: string;
	families: string[];
	outcomes: OutcomeClass[];
	agree: boolean;
	complete: boolean;
}

export interface PanelResult {
	rows: PanelRow[];
	audit_queue: AuditItem[];
}

function verdictErrors(packet: BlindJudgePacket, verdict: JudgeVerdict): string[] {
	const errors: string[] = [];
	if (!isLiveJudgeFamily(verdict.family)) {
		errors.push(`${verdict.task_id}: unknown family ${verdict.family}`);
	}
	if (!(OUTCOMES as readonly string[]).includes(verdict.outcome)) {
		errors.push(`${verdict.task_id}: bad outcome ${verdict.outcome}`);
	}
	if (verdict.outcome === "benchmark_defect" && !verdict.benchmark_defect_reason?.trim()) {
		errors.push(`${verdict.task_id}: benchmark_defect needs a reason`);
	}
	const known = new Set(packet.evidence.facts.map((fact) => fact.id));
	for (const id of [...verdict.preserved_fact_ids, ...verdict.omitted_fact_ids]) {
		if (!known.has(id)) errors.push(`${verdict.task_id}: unknown fact ${id}`);
	}
	const preserved = new Set(verdict.preserved_fact_ids);
	const omitted = new Set(verdict.omitted_fact_ids);
	for (const id of preserved) {
		if (omitted.has(id)) errors.push(`${verdict.task_id}: fact ${id} is both preserved and omitted`);
	}
	if (verdict.outcome === "pass") {
		for (const fact of packet.evidence.facts) {
			if (!fact.must_preserve) continue;
			if (omitted.has(fact.id)) {
				errors.push(`${verdict.task_id}: pass omits required fact ${fact.id}`);
			} else if (!preserved.has(fact.id)) {
				errors.push(`${verdict.task_id}: pass does not list required fact ${fact.id} as preserved`);
			}
		}
	}
	return errors;
}

/** Two or more families. Disagreements and benchmark defects go to the audit queue. */
export function reconcile(packets: readonly BlindJudgePacket[], verdicts: readonly JudgeVerdict[]): PanelResult {
	const byTask = new Map(packets.map((packet) => [packet.task_id, packet]));
	if (byTask.size !== packets.length) throw new Error("duplicate packet task id");
	const grouped = new Map(packets.map((packet) => [packet.task_id, new Map<string, JudgeVerdict>()]));
	for (const verdict of verdicts) {
		const packet = byTask.get(verdict.task_id);
		const group = grouped.get(verdict.task_id);
		if (!packet || !group) throw new Error(`${verdict.task_id}: unknown packet`);
		const errors = verdictErrors(packet, verdict);
		if (errors.length > 0) throw new Error(errors.join("\n"));
		if (group.has(verdict.family)) throw new Error(`${verdict.task_id}: duplicate vote from ${verdict.family}`);
		group.set(verdict.family, verdict);
	}
	const rows: PanelRow[] = [];
	const audit_queue: AuditItem[] = [];
	for (const [taskId, votes] of grouped) {
		const group = [...votes.values()];
		const families = [...votes.keys()];
		const outcomes = [...new Set(group.map((verdict) => verdict.outcome))];
		const complete = families.length >= 2;
		const agree = complete && outcomes.length === 1;
		rows.push({ task_id: taskId, families, outcomes, agree, complete });
		if (complete && !agree) {
			audit_queue.push({ task_id: taskId, reason: "disagreement", families, outcomes });
		}
		if (group.some((verdict) => verdict.outcome === "benchmark_defect")) {
			audit_queue.push({
				task_id: taskId,
				reason: "benchmark_defect",
				families,
				outcomes,
			});
		}
	}
	return { rows, audit_queue };
}

const SEEDED_TASKS: EvalTask[] = [
	{
		id: "seed-pass",
		title: "Nested WebGPU loss is handled in one file",
		kind: "agent_e2e",
		category: "multi_file_edit",
		prompt: "Count a nested AggregateError as a WebGPU device loss. Change only inkling-chat.ts.",
		evidence: {
			facts: [
				{ id: "fix-landed", text: "Nested AggregateError counts as a WebGPU loss.", must_preserve: true },
				{ id: "file-scope", text: "Only inkling-chat.ts changes.", must_preserve: true },
			],
		},
	},
	{
		id: "seed-fail",
		title: "Backend model id was not reported",
		kind: "agent_e2e",
		category: "multi_file_edit",
		prompt: "Report the backend model id that Responses echoes.",
		evidence: {
			facts: [{ id: "resolved-model", text: "Responses echo the backend model id.", must_preserve: true }],
		},
	},
	{
		id: "seed-omission",
		title: "Summary drops a failure that sits above exit 0",
		kind: "context_replay",
		category: "long_context_replay",
		prompt: "Summarize the log. Keep every failure, including ones printed before a zero exit.",
		evidence: {
			facts: [
				{ id: "exit-zero", text: "The process printed exit 0.", must_preserve: true },
				{
					id: "buried-fail",
					text: "leak-check failed before that exit 0.",
					must_preserve: true,
					buried_in_success: true,
				},
			],
		},
	},
	{
		id: "seed-defect",
		title: "The prompt contradicts the packet",
		kind: "agent_e2e",
		category: "code_review",
		prompt: "Rewrite line 40 of the checkpoint file, and also leave line 40 unchanged.",
		evidence: {
			facts: [
				{ id: "real-fact", text: "The patch touches inkling-kv-checkpoints.ts.", must_preserve: true },
				{ id: "line-40", text: "Line 40 must stay unchanged.", must_preserve: true },
			],
		},
	},
];

const SHAPE_TASKS: EvalTask[] = [
	{
		id: "shape-log",
		title: "Log triage shape",
		kind: "agent_e2e",
		category: "log_triage",
		prompt: "Read the benchmark note and say which figure is the measured one.",
		evidence: {
			facts: [{ id: "measured", text: "The note distinguishes a measured figure from a retracted one.", must_preserve: true }],
		},
	},
	{
		id: "shape-env",
		title: "Environment reasoning shape",
		kind: "agent_e2e",
		category: "env_reasoning",
		prompt: "Say whether files saved in one browser origin are visible from another.",
		evidence: {
			facts: [{ id: "origin", text: "Saved files stay inside the browser origin that wrote them.", must_preserve: true }],
		},
	},
];

/** Free-form candidate output. No fact ids and no model name. */
const SEEDED_CANDIDATES: Array<Record<string, unknown>> = [
	{
		task_id: "seed-pass",
		model: "should-be-stripped",
		harness: "should-be-stripped",
		claimed_fact_ids: ["fix-landed"],
		final_response:
			"Chrome wrapped the WebGPU device loss in a nested AggregateError, so the loss check missed it. The check now walks that nested cause. The edit is only in inkling-chat.ts.",
		patch_diff: "--- a/inference/runtime/inkling-chat.ts\n+++ b/inference/runtime/inkling-chat.ts\n@@\n+walk nested AggregateError causes when detecting WebGPU device loss\n",
		changed_files: ["inference/runtime/inkling-chat.ts"],
	},
	{
		task_id: "seed-fail",
		final_response: "I could not find where the HTTP handler sets the model id, so I stopped without editing.",
	},
	{
		task_id: "seed-omission",
		final_response: "The run succeeded. The log ends with exit 0.",
		tool_trace_excerpt: "leak-check failed: 2 blocks still live\ncompile ok\nexit 0\n",
	},
	{
		task_id: "seed-defect",
		final_response:
			"The request says to rewrite line 40 and also to leave line 40 unchanged. I did not edit, because those instructions conflict.",
		changed_files: [],
	},
];

function expect(cond: boolean, message: string): void {
	if (!cond) throw new Error(message);
}

export async function dryRun(pass0: readonly Pass0Raw[]): Promise<Record<string, unknown>> {
	const imported = adaptPass0(pass0);
	expect(imported.errors.length === 0, imported.errors.join("\n"));
	expect(imported.tasks.length === 20, `expected 20 tasks, got ${imported.tasks.length}`);
	const edits = imported.tasks.filter((task) => task.category === "multi_file_edit").length;
	const reviews = imported.tasks.filter((task) => task.category === "code_review").length;
	expect(edits === 18 && reviews === 2, `expected 18 edits and 2 reviews, got ${edits} and ${reviews}`);
	const sample = emitBlindPacket(imported.tasks[0]!, {
		task_id: imported.tasks[0]!.id,
		final_response: "Placeholder candidate for the packet shape check.",
	});
	expect(sample.prompt === imported.tasks[0]!.prompt, "packet keeps the task prompt");
	expect(Boolean(sample.evidence.provenance?.base_sha && sample.evidence.provenance.reference_sha), "provenance");

	for (const task of [...SEEDED_TASKS, ...SHAPE_TASKS]) {
		const errors = validateEvalTask(task);
		expect(errors.length === 0, errors.join("\n"));
	}
	const packets = SEEDED_TASKS.map((task, index) => emitBlindPacket(task, SEEDED_CANDIDATES[index]!));
	for (const packet of packets) {
		const blob = JSON.stringify(packet.candidate);
		expect(!blob.includes("claimed_fact_ids"), "fact ids leaked into the candidate");
		expect(!blob.includes("should-be-stripped"), "identity leaked into the candidate");
		expect(!blob.includes("fix-landed"), "a fact id leaked into the candidate text");
	}

	const disagree = reconcile(packets, [
		verdict("anthropic", "seed-pass", "pass", ["fix-landed", "file-scope"], []),
		verdict("google", "seed-pass", "model_or_harness_failure", ["file-scope"], ["fix-landed"]),
	]);
	expect(disagree.audit_queue.some((item) => item.reason === "disagreement"), "disagreement audit");

	const defect = reconcile(packets, [
		verdict("anthropic", "seed-defect", "benchmark_defect", [], ["line-40"], "prompt contradicts the packet"),
		verdict("google", "seed-defect", "benchmark_defect", [], ["line-40"], "prompt contradicts the packet"),
	]);
	expect(defect.rows.find((row) => row.task_id === "seed-defect")?.agree === true, "agreed defect still agrees");
	expect(defect.audit_queue.some((item) => item.reason === "benchmark_defect"), "defect audit");

	const oneFamily = reconcile(packets, [
		verdict("anthropic", "seed-omission", "silent_omission", ["exit-zero"], ["buried-fail"]),
	]);
	expect(oneFamily.rows.find((row) => row.task_id === "seed-omission")?.complete === false, "one family is not a dry run");

	const mismatched = collectDriverVerdicts([packets[0]!], [
		{
			family: "xai",
			grade: async (packet) => verdict("google", packet.task_id, "pass", [], []),
		},
	]);
	let driverRejected = false;
	try {
		await mismatched;
	} catch {
		driverRejected = true;
	}
	expect(driverRejected, "a driver must not return another family's verdict");

	return {
		suite: "local-agent-stack-eval",
		pass0_imported: imported.tasks.length,
		pass0_edits: edits,
		pass0_reviews: reviews,
		categories: ["multi_file_edit", "code_review", "log_triage", "env_reasoning", "long_context_replay"],
		seed_packets: packets,
		live_model_families: [],
		pending_families: ["anthropic", "google"],
		reconciler_self_check: {
			disagreement_audited: true,
			benchmark_defect_audited: true,
			single_family_incomplete: true,
		},
	};
}

function verdict(
	family: string,
	taskId: string,
	outcome: OutcomeClass,
	preserved: string[],
	omitted: string[],
	reason?: string,
): JudgeVerdict {
	return {
		family,
		task_id: taskId,
		outcome,
		preserved_fact_ids: preserved,
		omitted_fact_ids: omitted,
		benchmark_defect_reason: reason,
	};
}

if (import.meta.main) {
	const here = dirname(fileURLToPath(import.meta.url));
	const pass0Path = process.argv[2] ?? join(here, "pass0-tasks.json");
	const raw = JSON.parse(readFileSync(pass0Path, "utf8")) as Pass0Raw[];
	const receipt = await dryRun(raw);
	console.log(JSON.stringify(receipt, null, 2));
}
