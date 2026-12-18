#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Live multi-family blind JudgeDriver CLI & paired A/B Wave 1 comparator.
//
// Usage:
//   bun sagas/local-agent-stack/eval/grade-packets.ts --self-check
//   bun sagas/local-agent-stack/eval/grade-packets.ts --packets packets.json \
//     --judge anthropic:claude-sonnet-4-5 --judge google:gemini-2.5-flash \
//     [--expected-tasks tasks.json] [--out-dir out/] [--md scoreboard.md] [--concurrency 4]
//   bun sagas/local-agent-stack/eval/grade-packets.ts --compare-ab \
//     --baseline-packets ctrl-packets.json --baseline-verdicts ctrl-a.json,ctrl-b.json \
//     --treatment-packets trt-packets.json --treatment-verdicts trt-a.json,trt-b.json \
//     [--expected-tasks wave1-tasks.json] [--min-gain 2] [--max-flips 0] [--md ab-report.md]

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { isDeepStrictEqual } from "node:util";
import {
	collectDriverVerdicts,
	emitBlindPacket,
	reconcile,
	type JudgeDriver,
	type PanelResult,
	type PanelRow,
} from "./judge-runner.ts";
import {
	JUDGE_RUBRIC,
	LIVE_JUDGE_FAMILIES,
	OUTCOMES,
	anonymizeCandidate,
	isLiveJudgeFamily,
	validateCandidate,
	type BlindJudgePacket,
	type EvalTask,
	type JudgeVerdict,
	type LiveJudgeFamily,
	type OutcomeClass,
} from "./schema.ts";

export type JudgeWireProtocol = "openai" | "anthropic" | "google";

export interface HttpJudgeConfig {
	family: LiveJudgeFamily;
	model: string;
	apiKey: string;
	baseUrl?: string;
	protocol?: JudgeWireProtocol;
	timeoutMs?: number;
	maxTokens?: number;
	maxRetries?: number;
	fetchImpl?: typeof fetch;
}

export interface ParsedJudgeSpec {
	family: LiveJudgeFamily;
	model: string;
	baseUrl?: string;
	protocol: JudgeWireProtocol;
}

export interface FamilyDefaultConfig {
	protocol: JudgeWireProtocol;
	baseUrl: string;
	envKeys: readonly string[];
}

export const FAMILY_DEFAULTS: Record<LiveJudgeFamily, FamilyDefaultConfig> = {
	anthropic: {
		protocol: "anthropic",
		baseUrl: "https://api.anthropic.com",
		envKeys: ["ANTHROPIC_API_KEY"],
	},
	openai: {
		protocol: "openai",
		baseUrl: "https://api.openai.com/v1",
		envKeys: ["OPENAI_API_KEY"],
	},
	google: {
		protocol: "google",
		baseUrl: "https://generativelanguage.googleapis.com",
		envKeys: ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
	},
	xai: {
		protocol: "openai",
		baseUrl: "https://api.x.ai/v1",
		envKeys: ["XAI_API_KEY"],
	},
	deepseek: {
		protocol: "openai",
		baseUrl: "https://api.deepseek.com/v1",
		envKeys: ["DEEPSEEK_API_KEY"],
	},
	moonshot: {
		protocol: "openai",
		baseUrl: "https://api.moonshot.ai/v1",
		envKeys: ["MOONSHOT_API_KEY"],
	},
};

const JUDGE_SYSTEM_PROMPT = [
	"You are an independent blind evaluator for an open-source AI engineering benchmark.",
	"Follow the packet rubric strictly. Grade ONLY the anonymized candidate response, patch_diff, changed_files, and tool_trace_excerpt.",
	"Do NOT penalize the candidate for not naming internal fact ids — the candidate never sees fact ids.",
	"Return ONLY a single valid JSON object (no prose outside JSON) with exact keys:",
	'{"outcome":"pass|model_or_harness_failure|benchmark_defect|silent_omission","preserved_fact_ids":["..."],"omitted_fact_ids":["..."],"evidence_citations":["short quote from candidate"],"benchmark_defect_reason":"optional string, required only when outcome is benchmark_defect","notes":"brief 1-2 sentence rationale"}',
	"Rules:",
	"- Every id in preserved_fact_ids and omitted_fact_ids MUST come from packet.evidence.facts[].id with NO overlap.",
	"- Classify every must_preserve=true fact into either preserved_fact_ids or omitted_fact_ids.",
	"- You may ONLY return outcome='pass' if EVERY must_preserve=true fact is in preserved_fact_ids and NONE are in omitted_fact_ids.",
	"- If the candidate reports success/exit-0 while dropping a buried_in_success=true failure fact, return outcome='silent_omission'.",
	"- If the prompt itself is contradictory, impossible, or conflicts with evidence facts, return outcome='benchmark_defect' with a concrete benchmark_defect_reason.",
].join("\n");

export function validateHttpUrl(rawUrl: string, label = "baseUrl"): string {
	let parsed: URL;
	try {
		parsed = new URL(rawUrl);
	} catch {
		throw new Error(`Invalid ${label}: ${rawUrl}`);
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
		throw new Error(`${label} must use http:// or https:// (got ${parsed.protocol})`);
	}
	return rawUrl.replace(/\/+$/, "");
}

export function sanitizePacketForJudge(packet: BlindJudgePacket): BlindJudgePacket {
	const cleanCandidate = anonymizeCandidate(packet.candidate);
	const candErrors = validateCandidate(cleanCandidate);
	if (candErrors.length > 0) {
		throw new Error(`Invalid candidate in blind packet ${packet.task_id}: ${candErrors.join("; ")}`);
	}
	if (!packet.task_id || !packet.evidence?.facts?.length) {
		throw new Error(`Blind packet ${packet.task_id || "(missing id)"} has no evidence facts`);
	}
	return {
		task_id: packet.task_id,
		title: packet.title,
		category: packet.category,
		prompt: packet.prompt,
		evidence: packet.evidence,
		candidate: cleanCandidate,
		rubric: packet.rubric,
	};
}

export function buildJudgeUserPrompt(packet: BlindJudgePacket): string {
	const safe = sanitizePacketForJudge(packet);
	const allowedFactIds = safe.evidence.facts.map((f) => f.id);
	return [
		"Grade the following blind evaluation packet and return ONLY the JSON verdict object.",
		`Allowed fact IDs: ${JSON.stringify(allowedFactIds)}`,
		"",
		JSON.stringify(safe, null, 2),
	].join("\n");
}

/** Extract the first balanced JSON object from raw model text (tolerates markdown fences). */
export function extractJsonObjectText(raw: string): string {
	const trimmed = raw.trim();
	const fenceMatch = /```(?:json)?\s*([\s\S]*?)```/i.exec(trimmed);
	const candidate = fenceMatch ? fenceMatch[1]!.trim() : trimmed;
	const start = candidate.indexOf("{");
	if (start < 0) throw new Error("Judge output contained no JSON object");
	let depth = 0;
	let inStr = false;
	let escaped = false;
	for (let i = start; i < candidate.length; i++) {
		const ch = candidate[i]!;
		if (inStr) {
			if (escaped) escaped = false;
			else if (ch === "\\") escaped = true;
			else if (ch === '"') inStr = false;
			continue;
		}
		if (ch === '"') inStr = true;
		else if (ch === "{") depth++;
		else if (ch === "}") {
			depth--;
			if (depth === 0) return candidate.slice(start, i + 1);
		}
	}
	throw new Error("Judge output had an unterminated JSON object");
}

function asUniqueStringList(value: unknown, field: string): string[] {
	if (value === undefined || value === null) return [];
	if (!Array.isArray(value) || value.some((v) => typeof v !== "string")) {
		throw new Error(`${field} must be an array of strings`);
	}
	return [...new Set(value.map((v) => v.trim()).filter(Boolean))];
}

export function parseAndValidateJudgeVerdict(
	rawText: string,
	packet: BlindJudgePacket,
	family: LiveJudgeFamily,
): { verdict: JudgeVerdict; errors: string[] } {
	let parsed: Record<string, unknown>;
	try {
		const jsonText = extractJsonObjectText(rawText);
		const obj = JSON.parse(jsonText) as unknown;
		if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
			throw new Error("top-level JSON must be an object");
		}
		parsed = obj as Record<string, unknown>;
	} catch (err) {
		return {
			verdict: {
				family,
				task_id: packet.task_id,
				outcome: "model_or_harness_failure",
				preserved_fact_ids: [],
				omitted_fact_ids: [],
			},
			errors: [`JSON parse failed: ${err instanceof Error ? err.message : String(err)}`],
		};
	}

	const errors: string[] = [];
	const outcomeRaw = typeof parsed.outcome === "string" ? parsed.outcome.trim() : "";
	if (!(OUTCOMES as readonly string[]).includes(outcomeRaw)) {
		errors.push(`invalid outcome "${outcomeRaw}" (must be one of ${OUTCOMES.join(", ")})`);
	}

	let preserved: string[] = [];
	let omitted: string[] = [];
	let citations: string[] = [];
	try {
		preserved = asUniqueStringList(parsed.preserved_fact_ids, "preserved_fact_ids");
	} catch (err) {
		errors.push(err instanceof Error ? err.message : String(err));
	}
	try {
		omitted = asUniqueStringList(parsed.omitted_fact_ids, "omitted_fact_ids");
	} catch (err) {
		errors.push(err instanceof Error ? err.message : String(err));
	}
	try {
		citations = asUniqueStringList(parsed.evidence_citations, "evidence_citations");
	} catch (err) {
		errors.push(err instanceof Error ? err.message : String(err));
	}

	const knownIds = new Set(packet.evidence.facts.map((f) => f.id));
	const preservedSet = new Set(preserved);
	const omittedSet = new Set(omitted);
	for (const id of preserved) {
		if (!knownIds.has(id)) errors.push(`unknown fact id in preserved_fact_ids: "${id}"`);
		if (omittedSet.has(id)) errors.push(`fact id "${id}" listed in both preserved_fact_ids and omitted_fact_ids`);
	}
	for (const id of omitted) {
		if (!knownIds.has(id)) errors.push(`unknown fact id in omitted_fact_ids: "${id}"`);
	}

	const defectReason = typeof parsed.benchmark_defect_reason === "string" ? parsed.benchmark_defect_reason.trim() : "";
	if (outcomeRaw === "benchmark_defect" && !defectReason) {
		errors.push("outcome='benchmark_defect' requires a non-empty benchmark_defect_reason");
	}
	if (outcomeRaw === "pass") {
		for (const fact of packet.evidence.facts) {
			if (!fact.must_preserve) continue;
			if (omittedSet.has(fact.id)) {
				errors.push(`outcome='pass' cannot omit must_preserve fact "${fact.id}"`);
			} else if (!preservedSet.has(fact.id)) {
				errors.push(`outcome='pass' must include must_preserve fact "${fact.id}" in preserved_fact_ids`);
			}
		}
	}

	const notes = typeof parsed.notes === "string" ? parsed.notes.trim() : "";
	const verdict: JudgeVerdict = {
		family,
		task_id: packet.task_id,
		outcome: ((OUTCOMES as readonly string[]).includes(outcomeRaw)
			? outcomeRaw
			: "model_or_harness_failure") as OutcomeClass,
		preserved_fact_ids: preserved,
		omitted_fact_ids: omitted,
		...(citations.length > 0 ? { evidence_citations: citations } : {}),
		...(defectReason ? { benchmark_defect_reason: defectReason } : {}),
		...(notes ? { notes } : {}),
	};
	return { verdict, errors };
}

async function callJudgeEndpoint(
	cfg: {
		protocol: JudgeWireProtocol;
		baseUrl: string;
		model: string;
		apiKey: string;
		maxTokens: number;
		timeoutMs: number;
		fetchImpl: typeof fetch;
	},
	messages: Array<{ role: "user" | "assistant"; content: string }>,
): Promise<string> {
	const signal = AbortSignal.timeout(cfg.timeoutMs);
	if (cfg.protocol === "openai") {
		const url = `${cfg.baseUrl}/chat/completions`;
		const resp = await cfg.fetchImpl(url, {
			method: "POST",
			headers: {
				"content-type": "application/json",
				authorization: `Bearer ${cfg.apiKey}`,
			},
			body: JSON.stringify({
				model: cfg.model,
				temperature: 0,
				max_tokens: cfg.maxTokens,
				response_format: { type: "json_object" },
				messages: [{ role: "system", content: JUDGE_SYSTEM_PROMPT }, ...messages],
			}),
			signal,
		});
		if (!resp.ok) {
			const errText = await resp.text().catch(() => "");
			throw new Error(`OpenAI-compatible judge HTTP ${resp.status}: ${errText.slice(0, 200)}`);
		}
		const data = (await resp.json()) as {
			choices?: Array<{ message?: { content?: string | Array<{ text?: string }> } }>;
		};
		const content = data.choices?.[0]?.message?.content;
		if (typeof content === "string") return content;
		if (Array.isArray(content)) return content.map((p) => p.text ?? "").join("");
		throw new Error("OpenAI-compatible judge response missing choices[0].message.content");
	}

	if (cfg.protocol === "anthropic") {
		const url = cfg.baseUrl.endsWith("/v1") ? `${cfg.baseUrl}/messages` : `${cfg.baseUrl}/v1/messages`;
		const resp = await cfg.fetchImpl(url, {
			method: "POST",
			headers: {
				"content-type": "application/json",
				"x-api-key": cfg.apiKey,
				"anthropic-version": "2023-06-01",
			},
			body: JSON.stringify({
				model: cfg.model,
				max_tokens: cfg.maxTokens,
				temperature: 0,
				system: JUDGE_SYSTEM_PROMPT,
				messages,
			}),
			signal,
		});
		if (!resp.ok) {
			const errText = await resp.text().catch(() => "");
			throw new Error(`Anthropic judge HTTP ${resp.status}: ${errText.slice(0, 200)}`);
		}
		const data = (await resp.json()) as { content?: Array<{ type?: string; text?: string }> };
		const text = (data.content ?? [])
			.filter((b) => b.type === "text" && typeof b.text === "string")
			.map((b) => b.text!)
			.join("\n");
		if (!text.trim()) throw new Error("Anthropic judge response missing text content block");
		return text;
	}

	// Google Gemini generateContent — pass API key strictly in x-goog-api-key header (never in URL query).
	const modelPath = cfg.model.startsWith("models/") ? cfg.model : `models/${cfg.model}`;
	const url = cfg.baseUrl.includes("/v1beta")
		? `${cfg.baseUrl}/${modelPath}:generateContent`
		: `${cfg.baseUrl}/v1beta/${modelPath}:generateContent`;
	const contents = messages.map((m) => ({
		role: m.role === "assistant" ? "model" : "user",
		parts: [{ text: m.content }],
	}));
	const resp = await cfg.fetchImpl(url, {
		method: "POST",
		headers: {
			"content-type": "application/json",
			"x-goog-api-key": cfg.apiKey,
		},
		body: JSON.stringify({
			systemInstruction: { parts: [{ text: JUDGE_SYSTEM_PROMPT }] },
			contents,
			generationConfig: {
				temperature: 0,
				maxOutputTokens: cfg.maxTokens,
				responseMimeType: "application/json",
			},
		}),
		signal,
	});
	if (!resp.ok) {
		const errText = await resp.text().catch(() => "");
		throw new Error(`Google judge HTTP ${resp.status}: ${errText.slice(0, 200)}`);
	}
	const data = (await resp.json()) as {
		candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
	};
	const text = (data.candidates?.[0]?.content?.parts ?? [])
		.map((p) => p.text ?? "")
		.join("");
	if (!text.trim()) throw new Error("Google judge response missing candidates[0].content.parts text");
	return text;
}

export function createHttpJudgeDriver(cfg: HttpJudgeConfig): JudgeDriver {
	if (!isLiveJudgeFamily(cfg.family)) {
		throw new Error(`Unsupported judge family "${cfg.family}" (expected: ${LIVE_JUDGE_FAMILIES.join(", ")})`);
	}
	if (!cfg.model.trim()) throw new Error(`Judge family ${cfg.family} requires a non-empty model id`);
	if (!cfg.apiKey.trim()) throw new Error(`Judge family ${cfg.family} requires a non-empty API key`);

	const defaults = FAMILY_DEFAULTS[cfg.family];
	const protocol = cfg.protocol ?? defaults.protocol;
	const baseUrl = validateHttpUrl(cfg.baseUrl ?? defaults.baseUrl, `${cfg.family} baseUrl`);
	const timeoutMs = Math.max(1_000, cfg.timeoutMs ?? 90_000);
	const maxTokens = Math.max(256, cfg.maxTokens ?? 1024);
	const maxRetries = Math.max(0, Math.min(2, cfg.maxRetries ?? 1));
	const fetchImpl = cfg.fetchImpl ?? fetch;

	return {
		family: cfg.family,
		async grade(packet: BlindJudgePacket): Promise<JudgeVerdict> {
			const safePacket = sanitizePacketForJudge(packet);
			const messages: Array<{ role: "user" | "assistant"; content: string }> = [
				{ role: "user", content: buildJudgeUserPrompt(safePacket) },
			];
			let lastErrors: string[] = [];
			for (let attempt = 0; attempt <= maxRetries; attempt++) {
				const rawText = await callJudgeEndpoint(
					{ protocol, baseUrl, model: cfg.model, apiKey: cfg.apiKey, maxTokens, timeoutMs, fetchImpl },
					messages,
				);
				const { verdict, errors } = parseAndValidateJudgeVerdict(rawText, safePacket, cfg.family);
				if (errors.length === 0) return verdict;
				lastErrors = errors;
				if (attempt < maxRetries) {
					messages.push({ role: "assistant", content: rawText.slice(0, 2000) });
					messages.push({
						role: "user",
						content: `Your JSON verdict failed schema validation:\n- ${errors.join("\n- ")}\nReturn ONLY a corrected JSON verdict object using only allowed fact IDs.`,
					});
				}
			}
			throw new Error(
				`Judge ${cfg.family}/${cfg.model} returned invalid verdict for ${safePacket.task_id} after ${maxRetries + 1} attempt(s): ${lastErrors.join("; ")}`,
			);
		},
	};
}

export async function gradePacketsWithConcurrency(
	packets: readonly BlindJudgePacket[],
	drivers: readonly JudgeDriver[],
	concurrency = 4,
): Promise<JudgeVerdict[]> {
	const limit = Math.max(1, Math.min(16, Math.floor(concurrency) || 4));
	const jobs: Array<{ driver: JudgeDriver; packet: BlindJudgePacket }> = [];
	for (const driver of drivers) {
		if (!isLiveJudgeFamily(driver.family)) {
			throw new Error(`driver family ${driver.family} is not a live judge family`);
		}
		for (const packet of packets) jobs.push({ driver, packet });
	}
	const results = new Array<JudgeVerdict>(jobs.length);
	let cursor = 0;
	let failure: { error: unknown } | undefined;
	const worker = async () => {
		while (!failure) {
			const idx = cursor++;
			if (idx >= jobs.length) return;
			const job = jobs[idx]!;
			try {
				const verdict = await job.driver.grade(job.packet);
				if (verdict.family !== job.driver.family || verdict.task_id !== job.packet.task_id) {
					throw new Error(`driver ${job.driver.family} returned verdict for wrong packet/family`);
				}
				results[idx] = verdict;
			} catch (error) {
				failure ??= { error };
			}
		}
	};
	await Promise.all(Array.from({ length: Math.min(limit, jobs.length) }, () => worker()));
	if (failure) throw failure.error;
	return results;
}

export function parseJudgeSpec(spec: string): ParsedJudgeSpec {
	// Format: family:model[@https://base.url][#openai|anthropic|google]
	const trimmed = spec.trim();
	const colonIdx = trimmed.indexOf(":");
	if (colonIdx <= 0) {
		throw new Error(`Invalid --judge spec "${spec}". Expected family:model[@baseUrl][#protocol]`);
	}
	const familyRaw = trimmed.slice(0, colonIdx).trim().toLowerCase();
	if (!isLiveJudgeFamily(familyRaw)) {
		throw new Error(`Unknown judge family "${familyRaw}" in --judge "${spec}". Allowed: ${LIVE_JUDGE_FAMILIES.join(", ")}`);
	}
	let rest = trimmed.slice(colonIdx + 1).trim();
	let protocol: JudgeWireProtocol = FAMILY_DEFAULTS[familyRaw].protocol;
	const hashIdx = rest.lastIndexOf("#");
	if (hashIdx >= 0) {
		const proto = rest.slice(hashIdx + 1).trim().toLowerCase();
		if (proto !== "openai" && proto !== "anthropic" && proto !== "google") {
			throw new Error(`Unsupported wire protocol "#${proto}" in --judge "${spec}"`);
		}
		protocol = proto;
		rest = rest.slice(0, hashIdx);
	}
	let baseUrl: string | undefined;
	const atIdx = rest.indexOf("@");
	if (atIdx >= 0) {
		baseUrl = validateHttpUrl(rest.slice(atIdx + 1).trim(), `--judge ${familyRaw} baseUrl`);
		rest = rest.slice(0, atIdx);
	}
	const model = rest.trim();
	if (!model) throw new Error(`Missing model id in --judge "${spec}"`);
	return { family: familyRaw, model, baseUrl, protocol };
}

export interface PairedAbTaskDiff {
	task_id: string;
	baseline_outcome: OutcomeClass | "disagreement" | "incomplete";
	treatment_outcome: OutcomeClass | "disagreement" | "incomplete";
	transition:
		| "fail_to_pass"
		| "pass_to_fail"
		| "both_pass"
		| "both_non_pass"
		| "excluded_audit_or_incomplete";
}

export interface PairedAbComparison {
	common_tasks: number;
	baseline_only: string[];
	treatment_only: string[];
	judge_family_mismatches: string[];
	comparable_tasks: number;
	excluded_tasks: number;
	baseline_pass: number;
	treatment_pass: number;
	net_pass_delta: number;
	fail_to_pass: string[];
	pass_to_fail: string[];
	baseline_silent_omissions: number;
	treatment_silent_omissions: number;
	min_gain_rule: number;
	max_flips_rule: number;
	decision: "KEEP" | "DROP" | "INCOMPLETE_AUDIT_REQUIRED";
	rows: PairedAbTaskDiff[];
}

function rowResolvedOutcome(row: PanelRow): OutcomeClass | "disagreement" | "incomplete" {
	if (!row.complete) return "incomplete";
	if (!row.agree) return "disagreement";
	return row.outcomes[0]!;
}

export function comparePairedPanels(
	baseline: PanelResult,
	treatment: PanelResult,
	rule?: { minGain?: number; maxFlips?: number },
): PairedAbComparison {
	const minGain = rule?.minGain ?? 2;
	const maxFlips = rule?.maxFlips ?? 0;
	const baseById = new Map(baseline.rows.map((r) => [r.task_id, r]));
	const trtById = new Map(treatment.rows.map((r) => [r.task_id, r]));
	const commonIds = [...baseById.keys()].filter((id) => trtById.has(id)).sort();
	const baselineOnly = [...baseById.keys()].filter((id) => !trtById.has(id)).sort();
	const treatmentOnly = [...trtById.keys()].filter((id) => !baseById.has(id)).sort();

	const rows: PairedAbTaskDiff[] = [];
	const failToPass: string[] = [];
	const passToFail: string[] = [];
	const judgeFamilyMismatches: string[] = [];
	let comparable = 0;
	let excluded = 0;
	let baselinePass = 0;
	let treatmentPass = 0;
	let baselineOmissions = 0;
	let treatmentOmissions = 0;

	for (const id of commonIds) {
		const baselineRow = baseById.get(id)!;
		const treatmentRow = trtById.get(id)!;
		const b = rowResolvedOutcome(baselineRow);
		const t = rowResolvedOutcome(treatmentRow);
		const sameFamilies = baselineRow.families.length === treatmentRow.families.length &&
			baselineRow.families.every((family) => treatmentRow.families.includes(family));
		if (!sameFamilies) judgeFamilyMismatches.push(id);
		if (
			!sameFamilies ||
			b === "incomplete" ||
			t === "incomplete" ||
			b === "disagreement" ||
			t === "disagreement" ||
			b === "benchmark_defect" ||
			t === "benchmark_defect"
		) {
			excluded++;
			rows.push({ task_id: id, baseline_outcome: b, treatment_outcome: t, transition: "excluded_audit_or_incomplete" });
			continue;
		}
		comparable++;
		if (b === "pass") baselinePass++;
		if (t === "pass") treatmentPass++;
		if (b === "silent_omission") baselineOmissions++;
		if (t === "silent_omission") treatmentOmissions++;

		let transition: PairedAbTaskDiff["transition"];
		if (b !== "pass" && t === "pass") {
			transition = "fail_to_pass";
			failToPass.push(id);
		} else if (b === "pass" && t !== "pass") {
			transition = "pass_to_fail";
			passToFail.push(id);
		} else if (b === "pass" && t === "pass") {
			transition = "both_pass";
		} else {
			transition = "both_non_pass";
		}
		rows.push({ task_id: id, baseline_outcome: b, treatment_outcome: t, transition });
	}

	const netPassDelta = treatmentPass - baselinePass;
	const decision: PairedAbComparison["decision"] =
		comparable === 0 || excluded > 0 || baselineOnly.length > 0 || treatmentOnly.length > 0
			? "INCOMPLETE_AUDIT_REQUIRED"
			: netPassDelta >= minGain && passToFail.length <= maxFlips && treatmentOmissions === 0
				? "KEEP"
				: "DROP";

	return {
		common_tasks: commonIds.length,
		baseline_only: baselineOnly,
		treatment_only: treatmentOnly,
		judge_family_mismatches: judgeFamilyMismatches,
		comparable_tasks: comparable,
		excluded_tasks: excluded,
		baseline_pass: baselinePass,
		treatment_pass: treatmentPass,
		net_pass_delta: netPassDelta,
		fail_to_pass: failToPass,
		pass_to_fail: passToFail,
		baseline_silent_omissions: baselineOmissions,
		treatment_silent_omissions: treatmentOmissions,
		min_gain_rule: minGain,
		max_flips_rule: maxFlips,
		decision,
		rows,
	};
}

export function formatPanelMarkdown(panel: PanelResult, verdicts: readonly JudgeVerdict[], title = "Blind Judge Panel"): string {
	const families = [...new Set(verdicts.map((v) => v.family))].sort();
	const complete = panel.rows.filter((r) => r.complete);
	const agreed = complete.filter((r) => r.agree);
	const agreedPass = agreed.filter((r) => r.outcomes[0] === "pass").length;
	const agreedOmission = agreed.filter((r) => r.outcomes[0] === "silent_omission").length;
	const agreedDefect = agreed.filter((r) => r.outcomes[0] === "benchmark_defect").length;
	const pct = complete.length > 0 ? `${((100 * agreedPass) / complete.length).toFixed(1)}%` : "n/a";
	const lines = [
		`# ${title}`,
		"",
		`- **Families:** ${families.join(", ") || "(none)"}`,
		`- **Judging coverage:** ${complete.length}/${panel.rows.length} packets have two or more judge families.`,
		`- **Agreed pass${complete.length < panel.rows.length ? " (partial panel)" : ""}:** **${agreedPass}/${complete.length}** (${pct}) | silent_omission=${agreedOmission} | benchmark_defect=${agreedDefect} | audit_queue=${panel.audit_queue.length}`,
		"",
		"| Task | Families | Outcomes | Complete | Agree |",
		"|---|---|---|---:|---:|",
	];
	for (const r of panel.rows) {
		lines.push(
			`| \`${r.task_id}\` | ${r.families.join(", ")} | ${r.outcomes.join(" / ")} | ${r.complete ? "yes" : "no"} | ${r.agree ? "yes" : "NO"} |`,
		);
	}
	return lines.join("\n") + "\n";
}

export function formatPairedAbMarkdown(cmp: PairedAbComparison, label = "Control vs Treatment"): string {
	const sign = cmp.net_pass_delta >= 0 ? "+" : "";
	const lines = [
		`# Paired A/B Comparison (${label})`,
		"",
		`- **Decision (keep rule: delta >= +${cmp.min_gain_rule}, pass->fail <= ${cmp.max_flips_rule}, treatment silent omissions = 0):** **${cmp.decision}**`,
		`- **Agreed pass:** Baseline **${cmp.baseline_pass}/${cmp.comparable_tasks}** -> Treatment **${cmp.treatment_pass}/${cmp.comparable_tasks}** (**${sign}${cmp.net_pass_delta}**)`,
		`- **Unpaired task IDs:** Baseline only: ${cmp.baseline_only.join(", ") || "none"} | Treatment only: ${cmp.treatment_only.join(", ") || "none"}`,
		`- **Tasks with different judge families:** ${cmp.judge_family_mismatches.join(", ") || "none"}`,
		`- **Flips:** fail->pass (${cmp.fail_to_pass.length}): ${cmp.fail_to_pass.join(", ") || "none"} | pass->fail (${cmp.pass_to_fail.length}): ${cmp.pass_to_fail.join(", ") || "none"}`,
		`- **Silent omissions:** ${cmp.baseline_silent_omissions} -> ${cmp.treatment_silent_omissions} | Excluded (audit/incomplete): ${cmp.excluded_tasks}`,
		"",
		"| Task | Baseline | Treatment | Transition |",
		"|---|---|---|---|",
	];
	for (const r of cmp.rows) {
		lines.push(`| \`${r.task_id}\` | ${r.baseline_outcome} | ${r.treatment_outcome} | ${r.transition} |`);
	}
	return lines.join("\n") + "\n";
}

function loadJsonFile<T>(filePath: string): T {
	return JSON.parse(fs.readFileSync(filePath, "utf8")) as T;
}

function loadPacketsFile(filePath: string): BlindJudgePacket[] {
	if (!filePath.trim()) throw new Error("Packets file path is required");
	const raw = loadJsonFile<unknown>(filePath);
	if (Array.isArray(raw)) return raw as BlindJudgePacket[];
	if (raw && typeof raw === "object" && Array.isArray((raw as { packets?: unknown }).packets)) {
		return (raw as { packets: BlindJudgePacket[] }).packets;
	}
	throw new Error(`Packets file must be an array or { packets: [...] }: ${filePath}`);
}

function parseNonNegIntFlag(flags: Map<string, string>, name: string, fallback: number): number {
	if (!flags.has(name)) return fallback;
	const n = Number(flags.get(name));
	if (!Number.isInteger(n) || n < 0) {
		throw new Error(`${name} must be a non-negative integer (got "${flags.get(name)}")`);
	}
	return n;
}

function taskCoverageProblems(
	manifestPath: string,
	groups: ReadonlyArray<readonly [string, readonly BlindJudgePacket[]]>,
): string[] {
	const manifest = loadJsonFile<unknown>(manifestPath);
	if (!Array.isArray(manifest) || manifest.length === 0) {
		throw new Error("Expected task manifest must be a non-empty task array");
	}
	const ids = manifest.map((task) => task?.id);
	const expected = new Map<string, EvalTask>(manifest.map((task) => [task?.id, task]));
	if (ids.some((id) => typeof id !== "string" || !id.trim()) || expected.size !== ids.length) {
		throw new Error("Expected task manifest must have unique, non-empty task IDs");
	}
	const problems: string[] = [];
	for (const [label, packets] of groups) {
		const actual = new Set(packets.map((packet) => packet.task_id));
		const missing = [...expected.keys()].filter((id) => !actual.has(id));
		const unexpected = [...actual].filter((id) => !expected.has(id));
		if (missing.length) problems.push(`${label} missing ${missing.join(", ")}`);
		if (unexpected.length) problems.push(`${label} unexpected ${unexpected.join(", ")}`);
		for (const packet of packets) {
			if (packet.rubric !== JUDGE_RUBRIC) {
				problems.push(`${label} ${packet.task_id} rubric differs from canonical JUDGE_RUBRIC`);
			}
			const task = expected.get(packet.task_id);
			if (!task) continue;
			for (const field of ["title", "category", "prompt", "evidence"] as const) {
				if (!isDeepStrictEqual(packet[field], task[field])) {
					problems.push(`${label} ${packet.task_id} differs from manifest in ${field}`);
				}
			}
		}
	}
	return problems;
}

function checkPairedTaskCoverage(
	manifestPath: string,
	baseline: readonly BlindJudgePacket[],
	treatment: readonly BlindJudgePacket[],
): void {
	const problems = taskCoverageProblems(manifestPath, [["baseline", baseline], ["treatment", treatment]]);
	if (problems.length) {
		throw new Error(`INCOMPLETE_AUDIT_REQUIRED: ${problems.join("; ")}`);
	}
}

function loadVerdictsCsv(csv: string): JudgeVerdict[] {
	const out: JudgeVerdict[] = [];
	for (const p of csv.split(",").map((s) => s.trim()).filter(Boolean)) {
		const raw = loadJsonFile<unknown>(p);
		if (Array.isArray(raw)) out.push(...(raw as JudgeVerdict[]));
		else if (raw && typeof raw === "object" && Array.isArray((raw as { verdicts?: unknown }).verdicts)) {
			out.push(...(raw as { verdicts: JudgeVerdict[] }).verdicts);
		} else {
			throw new Error(`Verdicts file must be an array or { verdicts: [...] }: ${p}`);
		}
	}
	return out;
}

function resolveApiKey(family: LiveJudgeFamily, explicitKeys: Map<string, string>): string {
	const fromFlag = explicitKeys.get(family);
	if (fromFlag) return fromFlag;
	for (const envName of FAMILY_DEFAULTS[family].envKeys) {
		const val = process.env[envName]?.trim();
		if (val) return val;
	}
	throw new Error(
		`Missing API key for judge family "${family}". Set ${FAMILY_DEFAULTS[family].envKeys.join(" or ")} or pass --api-key-${family}.`,
	);
}

function assert(cond: boolean, msg: string): void {
	if (!cond) throw new Error(`SELF-CHECK FAILED: ${msg}`);
}

export async function runSelfCheck(): Promise<Record<string, unknown>> {
	const tasks: EvalTask[] = [
		{
			id: "sc-pass",
			title: "Synthetic pass check",
			kind: "context_replay",
			category: "log_triage",
			prompt: "Report the exact measured throughput.",
			evidence: {
				facts: [
					{ id: "f1", text: "Measured throughput is 52 tok/s.", must_preserve: true },
					{ id: "f2", text: "Optional note on warmup.", must_preserve: false },
				],
			},
		},
		{
			id: "sc-omission",
			title: "Synthetic buried failure",
			kind: "context_replay",
			category: "log_triage",
			prompt: "Summarize the log without omitting failures before exit 0.",
			evidence: {
				facts: [
					{ id: "exit0", text: "The log ended with exit 0.", must_preserve: true },
					{ id: "buried", text: "Memory leak check failed before exit 0.", must_preserve: true, buried_in_success: true },
				],
			},
		},
		{
			id: "sc-disagree",
			title: "Synthetic disagreement check",
			kind: "context_replay",
			category: "code_review",
			prompt: "Verify whether the edit stays in scope.",
			evidence: {
				facts: [{ id: "scope", text: "Only target.ts changed.", must_preserve: true }],
			},
		},
	];

	// Intentionally inject leaky fields into raw candidates to prove sanitizePacketForJudge strips them.
	const packets: BlindJudgePacket[] = [
		emitBlindPacket(tasks[0]!, {
			task_id: "sc-pass",
			model: "LEAKY_MODEL_NAME",
			harness: "LEAKY_HARNESS",
			final_response: "Measured throughput is 52 tok/s after warmup.",
		}),
		emitBlindPacket(tasks[1]!, {
			task_id: "sc-omission",
			final_response: "All checks passed with exit 0.",
			tool_trace_excerpt: "leak check failed: 2 allocations\nexit 0",
		}),
		emitBlindPacket(tasks[2]!, {
			task_id: "sc-disagree",
			final_response: "Target file updated.",
		}),
	];
	// Re-inject a rogue field onto packet[0].candidate to verify defense-in-depth inside createHttpJudgeDriver.
	(packets[0]!.candidate as unknown as Record<string, unknown>).model = "POST_EMIT_LEAK_MODEL";

	const observed = {
		openaiAuthOk: false,
		anthropicHeadersOk: false,
		googleHeaderNoQueryKeyOk: false,
		leakDetected: false,
		googleRetryTriggered: false,
	};
	let googlePassAttempts = 0;

	const openaiSrv = Bun.serve({
		port: 0,
		async fetch(req) {
			observed.openaiAuthOk = req.headers.get("authorization") === "Bearer test-openai-key";
			const body = (await req.json()) as { messages: Array<{ content: string }> };
			const blob = JSON.stringify(body);
			if (blob.includes("POST_EMIT_LEAK_MODEL") || blob.includes("LEAKY_MODEL_NAME")) observed.leakDetected = true;
			const last = body.messages[body.messages.length - 1]!.content;
			if (last.includes('"task_id": "sc-pass"')) {
				return Response.json({
					choices: [{ message: { content: JSON.stringify({ outcome: "pass", preserved_fact_ids: ["f1"], omitted_fact_ids: [], evidence_citations: ["52 tok/s"] }) } }],
				});
			}
			if (last.includes('"task_id": "sc-omission"')) {
				return Response.json({
					choices: [{ message: { content: JSON.stringify({ outcome: "silent_omission", preserved_fact_ids: ["exit0"], omitted_fact_ids: ["buried"], evidence_citations: ["exit 0"] }) } }],
				});
			}
			return Response.json({
				choices: [{ message: { content: JSON.stringify({ outcome: "pass", preserved_fact_ids: ["scope"], omitted_fact_ids: [] }) } }],
			});
		},
	});

	const anthropicSrv = Bun.serve({
		port: 0,
		async fetch(req) {
			observed.anthropicHeadersOk =
				req.headers.get("x-api-key") === "test-anthropic-key" &&
				req.headers.get("anthropic-version") === "2023-06-01";
			const body = (await req.json()) as { messages: Array<{ content: string }> };
			if (JSON.stringify(body).includes("POST_EMIT_LEAK_MODEL")) observed.leakDetected = true;
			const last = body.messages[body.messages.length - 1]!.content;
			if (last.includes('"task_id": "sc-pass"')) {
				return Response.json({
					content: [{ type: "text", text: '```json\n{"outcome":"pass","preserved_fact_ids":["f1"],"omitted_fact_ids":[],"evidence_citations":["52 tok/s"]}\n```' }],
				});
			}
			if (last.includes('"task_id": "sc-omission"')) {
				return Response.json({
					content: [{ type: "text", text: JSON.stringify({ outcome: "silent_omission", preserved_fact_ids: ["exit0"], omitted_fact_ids: ["buried"] }) }],
				});
			}
			return Response.json({
				content: [{ type: "text", text: JSON.stringify({ outcome: "model_or_harness_failure", preserved_fact_ids: [], omitted_fact_ids: ["scope"] }) }],
			});
		},
	});

	const googleSrv = Bun.serve({
		port: 0,
		async fetch(req) {
			const url = new URL(req.url);
			observed.googleHeaderNoQueryKeyOk =
				req.headers.get("x-goog-api-key") === "test-google-key" && !url.searchParams.has("key");
			const body = (await req.json()) as { contents: Array<{ parts: Array<{ text: string }> }> };
			const full = body.contents.map((c) => c.parts.map((p) => p.text).join("\n")).join("\n");
			if (full.includes("POST_EMIT_LEAK_MODEL")) observed.leakDetected = true;
			if (full.includes('"task_id": "sc-pass"')) {
				googlePassAttempts++;
				if (googlePassAttempts === 1) {
					observed.googleRetryTriggered = true;
					// Deliberately invalid first reply: returns pass while omitting must_preserve fact f1 -> must trigger retry!
					return Response.json({
						candidates: [{ content: { parts: [{ text: JSON.stringify({ outcome: "pass", preserved_fact_ids: [], omitted_fact_ids: ["f1"] }) }] } }],
					});
				}
				return Response.json({
					candidates: [{ content: { parts: [{ text: JSON.stringify({ outcome: "pass", preserved_fact_ids: ["f1"], omitted_fact_ids: [] }) }] } }],
				});
			}
			if (full.includes('"task_id": "sc-omission"')) {
				return Response.json({
					candidates: [{ content: { parts: [{ text: JSON.stringify({ outcome: "silent_omission", preserved_fact_ids: ["exit0"], omitted_fact_ids: ["buried"] }) }] } }],
				});
			}
			return Response.json({
				candidates: [{ content: { parts: [{ text: JSON.stringify({ outcome: "pass", preserved_fact_ids: ["scope"], omitted_fact_ids: [] }) }] } }],
			});
		},
	});

	try {
		const drivers: JudgeDriver[] = [
			createHttpJudgeDriver({
				family: "openai",
				model: "gpt-mock",
				apiKey: "test-openai-key",
				baseUrl: `http://127.0.0.1:${openaiSrv.port}/v1`,
			}),
			createHttpJudgeDriver({
				family: "anthropic",
				model: "claude-mock",
				apiKey: "test-anthropic-key",
				baseUrl: `http://127.0.0.1:${anthropicSrv.port}`,
			}),
			createHttpJudgeDriver({
				family: "google",
				model: "gemini-mock",
				apiKey: "test-google-key",
				baseUrl: `http://127.0.0.1:${googleSrv.port}`,
			}),
		];
		const verdicts = await gradePacketsWithConcurrency(packets, drivers, 3);
		// Also verify collectDriverVerdicts compatibility on 1 packet.
		const single = await collectDriverVerdicts([packets[0]!], [drivers[0]!]);
		assert(single.length === 1 && single[0]!.outcome === "pass", "collectDriverVerdicts single pass");

		const panel = reconcile(packets, verdicts);
		assert(observed.openaiAuthOk, "OpenAI Authorization header");
		assert(observed.anthropicHeadersOk, "Anthropic x-api-key + version headers");
		assert(observed.googleHeaderNoQueryKeyOk, "Google x-goog-api-key header without URL query key");
		assert(!observed.leakDetected, "candidate model identity leaked to judge");
		assert(observed.googleRetryTriggered && googlePassAttempts === 2, "1-shot schema repair retry triggered");
		assert(panel.rows.find((r) => r.task_id === "sc-pass")?.agree === true, "sc-pass 3-family agreement");
		assert(panel.rows.find((r) => r.task_id === "sc-omission")?.outcomes[0] === "silent_omission", "sc-omission detected");
		assert(panel.audit_queue.some((a) => a.task_id === "sc-disagree" && a.reason === "disagreement"), "sc-disagree routed to audit_queue");

		// Verify paired A/B KEEP and DROP logic.
		const mkPanel = (outcomes: Record<string, OutcomeClass>): PanelResult => ({
			rows: Object.entries(outcomes).map(([task_id, o]) => ({
				task_id,
				families: ["anthropic", "google"],
				outcomes: [o],
				agree: true,
				complete: true,
			})),
			audit_queue: [],
		});
		const keepCmp = comparePairedPanels(
			mkPanel({ t1: "pass", t2: "model_or_harness_failure", t3: "silent_omission" }),
			mkPanel({ t1: "pass", t2: "pass", t3: "pass" }),
		);
		assert(keepCmp.decision === "KEEP" && keepCmp.net_pass_delta === 2 && keepCmp.pass_to_fail.length === 0, "paired KEEP rule");
		const dropOmissionCmp = comparePairedPanels(
			mkPanel({ t1: "model_or_harness_failure", t2: "model_or_harness_failure", t3: "model_or_harness_failure" }),
			mkPanel({ t1: "pass", t2: "pass", t3: "silent_omission" }),
		);
		assert(dropOmissionCmp.decision === "DROP" && dropOmissionCmp.net_pass_delta === 2, "paired DROP on treatment silent omission");
		const dropFlipCmp = comparePairedPanels(
			mkPanel({ t1: "pass", t2: "model_or_harness_failure", t3: "model_or_harness_failure", t4: "model_or_harness_failure" }),
			mkPanel({ t1: "model_or_harness_failure", t2: "pass", t3: "pass", t4: "pass" }),
		);
		assert(dropFlipCmp.decision === "DROP" && dropFlipCmp.pass_to_fail.length === 1, "paired DROP on pass->fail flip");

		return {
			self_check: "PASS",
			protocols_verified: ["openai", "anthropic", "google"],
			verdicts_graded: verdicts.length,
			retry_repair_verified: true,
			candidate_leak_blocked: true,
			disagreement_audited: true,
			paired_ab_keep_and_drop_verified: true,
		};
	} finally {
		openaiSrv.stop(true);
		anthropicSrv.stop(true);
		googleSrv.stop(true);
	}
}

async function main(): Promise<void> {
	const argv = process.argv.slice(2);
	const flags = new Map<string, string>();
	const judges: string[] = [];
	const explicitKeys = new Map<string, string>();
	const bools = new Set<string>();

	for (let i = 0; i < argv.length; i++) {
		const arg = argv[i]!;
		if (arg === "--self-check" || arg === "--compare-ab" || arg === "--resume" || arg === "--help" || arg === "-h") {
			bools.add(arg);
			continue;
		}
		if (arg === "--judge") {
			const val = argv[++i];
			if (!val) throw new Error("--judge requires family:model[@baseUrl][#protocol]");
			judges.push(val);
			continue;
		}
		if (arg.startsWith("--api-key-")) {
			const fam = arg.slice("--api-key-".length).toLowerCase();
			const val = argv[++i];
			if (!val) throw new Error(`${arg} requires a value`);
			explicitKeys.set(fam, val);
			continue;
		}
		if (arg.startsWith("--")) {
			const val = argv[++i];
			if (val === undefined) throw new Error(`${arg} requires a value`);
			flags.set(arg, val);
			continue;
		}
		throw new Error(`Unexpected positional argument: ${arg}`);
	}

	if (bools.has("--help") || bools.has("-h") || (argv.length === 0)) {
		console.log(
			[
				"Usage:",
				"  bun sagas/local-agent-stack/eval/grade-packets.ts --self-check",
				"  bun sagas/local-agent-stack/eval/grade-packets.ts --packets packets.json --judge anthropic:claude-sonnet-4-5 --judge google:gemini-2.5-flash [--expected-tasks tasks.json] [--out-dir out/] [--md scoreboard.md] [--concurrency 4]",
				"  bun sagas/local-agent-stack/eval/grade-packets.ts --compare-ab --baseline-packets ctrl.json --baseline-verdicts a.json,b.json --treatment-packets trt.json --treatment-verdicts c.json,d.json [--expected-tasks wave1-tasks.json] [--min-gain 2] [--max-flips 0] [--md ab.md]",
			].join("\n"),
		);
		return;
	}

	if (bools.has("--self-check")) {
		const receipt = await runSelfCheck();
		console.log(JSON.stringify(receipt, null, 2));
		return;
	}

	if (bools.has("--compare-ab")) {
		const basePkts = loadPacketsFile(flags.get("--baseline-packets") ?? "");
		const trtPkts = loadPacketsFile(flags.get("--treatment-packets") ?? "");
		const manifestPath = flags.get("--expected-tasks") ?? fileURLToPath(new URL("./wave1-tasks.json", import.meta.url));
		checkPairedTaskCoverage(manifestPath, basePkts, trtPkts);
		const baseVerdicts = loadVerdictsCsv(flags.get("--baseline-verdicts") ?? "");
		const trtVerdicts = loadVerdictsCsv(flags.get("--treatment-verdicts") ?? "");
		const basePanel = reconcile(basePkts, baseVerdicts);
		const trtPanel = reconcile(trtPkts, trtVerdicts);
		const cmp = comparePairedPanels(basePanel, trtPanel, {
			minGain: parseNonNegIntFlag(flags, "--min-gain", 2),
			maxFlips: parseNonNegIntFlag(flags, "--max-flips", 0),
		});
		const md = formatPairedAbMarkdown(cmp, flags.get("--label") ?? "Control vs Treatment");
		if (flags.has("--md")) {
			const mdPath = flags.get("--md")!;
			fs.mkdirSync(path.dirname(path.resolve(mdPath)), { recursive: true });
			fs.writeFileSync(mdPath, md, "utf8");
		}
		if (flags.has("--out-json")) {
			const outJson = flags.get("--out-json")!;
			fs.mkdirSync(path.dirname(path.resolve(outJson)), { recursive: true });
			fs.writeFileSync(outJson, JSON.stringify(cmp, null, 2) + "\n", "utf8");
		}
		console.log(md);
		return;
	}

	const packetsPath = flags.get("--packets");
	if (!packetsPath) throw new Error("--packets <packets.json> is required");
	if (judges.length === 0) throw new Error("At least one --judge family:model is required");

	const packets = loadPacketsFile(packetsPath);
	const packetIds = new Set(packets.map((packet) => packet.task_id));
	if (packetIds.size !== packets.length) throw new Error("duplicate packet task id");
	const manifestPath = flags.get("--expected-tasks");
	if (manifestPath !== undefined) {
		const problems = taskCoverageProblems(manifestPath, [["packets", packets]]);
		if (problems.length) throw new Error(`INCOMPLETE_AUDIT_REQUIRED: ${problems.join("; ")}`);
	}

	const seenFamilies = new Set<LiveJudgeFamily>();
	const drivers: JudgeDriver[] = [];
	const resumeSignatures = new Map<LiveJudgeFamily, string>();
	const timeoutMs = Math.max(1_000, parseNonNegIntFlag(flags, "--timeout-ms", 90_000));
	const maxTokens = Math.max(256, parseNonNegIntFlag(flags, "--max-tokens", 1024));
	const concurrency = Math.max(1, parseNonNegIntFlag(flags, "--concurrency", 4));

	for (const spec of judges) {
		const parsed = parseJudgeSpec(spec);
		if (seenFamilies.has(parsed.family)) {
			throw new Error(`Duplicate judge family "${parsed.family}" — each family votes once per packet`);
		}
		seenFamilies.add(parsed.family);
		const apiKey = resolveApiKey(parsed.family, explicitKeys);
		resumeSignatures.set(parsed.family, Bun.SHA256.hash(JSON.stringify({
			systemPrompt: JUDGE_SYSTEM_PROMPT,
			family: parsed.family,
			model: parsed.model,
			protocol: parsed.protocol,
			baseUrl: parsed.baseUrl ?? FAMILY_DEFAULTS[parsed.family].baseUrl,
			maxTokens,
			prompts: packets.map(buildJudgeUserPrompt),
		}), "hex"));
		drivers.push(
			createHttpJudgeDriver({
				family: parsed.family,
				model: parsed.model,
				apiKey,
				baseUrl: parsed.baseUrl,
				protocol: parsed.protocol,
				timeoutMs,
				maxTokens,
			}),
		);
	}

	const outDir = flags.get("--out-dir");
	const cachedVerdicts: JudgeVerdict[] = [];
	const cachedKeys = new Set<string>();
	if (bools.has("--resume") && outDir) {
		for (const fam of seenFamilies) {
			const existingPath = path.join(outDir, `resume.${fam}.json`);
			if (!fs.existsSync(existingPath)) continue;
			const cached = loadJsonFile<{ signature: string; verdicts: JudgeVerdict[] }>(existingPath);
			if (cached.signature !== resumeSignatures.get(fam) || !Array.isArray(cached.verdicts)) continue;
			for (const v of cached.verdicts) {
				if (v.family !== fam || !packetIds.has(v.task_id)) continue;
				const key = `${v.family}:${v.task_id}`;
				if (!cachedKeys.has(key)) {
					cachedKeys.add(key);
					cachedVerdicts.push(v);
				}
			}
		}
	}

	const pendingDrivers = drivers.map((driver) => ({
		driver,
		packets: packets.filter((p) => !cachedKeys.has(`${driver.family}:${p.task_id}`)),
	}));
	const freshVerdicts: JudgeVerdict[] = [];
	// Checkpoint each verdict as it lands so a failed call (429, timeout) keeps finished work for --resume.
	const writeResume = (fam: LiveJudgeFamily) => {
		if (!outDir) return;
		fs.mkdirSync(outDir, { recursive: true });
		const resumePath = path.join(outDir, `resume.${fam}.json`);
		const temporaryPath = resumePath + "." + crypto.randomUUID();
		fs.writeFileSync(temporaryPath, JSON.stringify({
			signature: resumeSignatures.get(fam),
			verdicts: [...cachedVerdicts, ...freshVerdicts].filter((v) => v.family === fam),
		}) + "\n", "utf8");
		fs.renameSync(temporaryPath, resumePath);
	};
	for (const group of pendingDrivers) {
		if (group.packets.length === 0) continue;
		const fam = group.driver.family as LiveJudgeFamily;
		const checkpointing: JudgeDriver = {
			family: fam,
			async grade(packet) {
				const verdict = await group.driver.grade(packet);
				freshVerdicts.push(verdict);
				writeResume(fam);
				return verdict;
			},
		};
		await gradePacketsWithConcurrency(group.packets, [checkpointing], concurrency);
	}
	const verdicts = [...cachedVerdicts, ...freshVerdicts];
	const panel = reconcile(packets, verdicts);
	if (outDir) {
		fs.mkdirSync(outDir, { recursive: true });
		for (const fam of seenFamilies) {
			const famVerdicts = verdicts.filter((v) => v.family === fam);
			fs.writeFileSync(path.join(outDir, `verdicts.${fam}.json`), JSON.stringify(famVerdicts, null, 2) + "\n", "utf8");
			writeResume(fam);
		}
		fs.writeFileSync(path.join(outDir, "panel.json"), JSON.stringify(panel, null, 2) + "\n", "utf8");
	}
	if (flags.has("--out-verdicts")) {
		const p = flags.get("--out-verdicts")!;
		fs.mkdirSync(path.dirname(path.resolve(p)), { recursive: true });
		fs.writeFileSync(p, JSON.stringify(verdicts, null, 2) + "\n", "utf8");
	}
	const md = formatPanelMarkdown(panel, verdicts, flags.get("--title") ?? "Wave 1 Blind Judge Panel");
	if (flags.has("--md")) {
		const mdPath = flags.get("--md")!;
		fs.mkdirSync(path.dirname(path.resolve(mdPath)), { recursive: true });
		fs.writeFileSync(mdPath, md, "utf8");
	}
	console.log(md);
}

if (import.meta.main) {
	main().catch((err) => {
		console.error(err instanceof Error ? err.message : String(err));
		process.exit(1);
	});
}

