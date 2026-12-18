#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Replay a bench-selector.ts export against a local selector, then prepare its OPD receipts:
//   bun replay-selector-export.ts --input export.jsonl --out-dir fresh-run --base-url http://127.0.0.1:8082/v1 --model N [--json-mode] [--max-tokens 512]
//   Pass fresh-run/student-failures.jsonl to prepare_selector_sft.py --opd-failures.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import {
	buildSelectorPromptMessages,
	runOpenAiSelector,
	SELECTOR_SCHEMA_VERSION,
	validateSelectorResponse,
	type SelectorInputView,
} from "../selector.ts";

const usage = "usage: bun replay-selector-export.ts --input export.jsonl --out-dir fresh-run --base-url http://127.0.0.1:8082/v1 --model N [--json-mode] [--max-tokens N]";

async function main() {
	const { values } = parseArgs({ options: {
		input: { type: "string" }, "out-dir": { type: "string" }, "base-url": { type: "string" },
		model: { type: "string" }, "max-tokens": { type: "string" }, "json-mode": { type: "boolean" }, help: { type: "boolean" },
	} });
	if (values.help) { console.log(usage); return; }
	const { input, model, "out-dir": outDir, "base-url": baseUrl, "max-tokens": maxTokensRaw } = values;
	if (!input || !model?.trim() || !outDir || !baseUrl) throw new Error(usage);
	const endpoint = new URL(baseUrl);
	if (endpoint.protocol !== "http:" || endpoint.hostname !== "127.0.0.1" || !endpoint.port ||
		endpoint.pathname !== "/v1" || endpoint.username || endpoint.password || endpoint.search || endpoint.hash) {
		throw new Error("--base-url must be http://127.0.0.1:<port>/v1");
	}
	const maxTokens = maxTokensRaw === undefined ? undefined : Number(maxTokensRaw);
	if (maxTokensRaw !== undefined && (!/^\d+$/.test(maxTokensRaw) || !Number.isSafeInteger(maxTokens) || maxTokens! < 1)) {
		throw new Error("--max-tokens must be a positive safe integer");
	}

	const inputPath = resolve(input);
	if (/[\r\n\\]/.test(inputPath)) throw new Error("Input path cannot be written in the checksum file");
	const bytes = readFileSync(inputPath);
	const hash = createHash("sha256").update(bytes).digest("hex");
	const rows: { id: string; view: SelectorInputView }[] = [];
	const ids = new Set<string>();
	for (const [i, line] of new TextDecoder("utf-8", { fatal: true }).decode(bytes).split(/\r?\n/).entries()) {
		if (!line.trim()) continue;
		const label = `export line ${i + 1}`;
		const row = JSON.parse(line);
		if (row?.schemaVersion !== SELECTOR_SCHEMA_VERSION || typeof row.id !== "string" || !row.id ||
			row.id !== row.id.trim() || ids.has(row.id) || !Array.isArray(row.messages) || row.messages.length !== 3) {
			throw new Error(`${label}: invalid or duplicate selector export row`);
		}
		const [system, user, target] = row.messages;
		if (system?.role !== "system" || user?.role !== "user" || target?.role !== "assistant" ||
			[system, user, target].some(m => typeof m.content !== "string")) throw new Error(`${label}: invalid chat messages`);
		const view: SelectorInputView = JSON.parse(user.content);
		if (view?.schemaVersion !== SELECTOR_SCHEMA_VERSION || !Array.isArray(view.candidates) || !view.candidates.length) {
			throw new Error(`${label}: invalid selector input view`);
		}
		const prompt = buildSelectorPromptMessages(view);
		if (prompt[0]?.content !== system.content || prompt[1]?.content !== user.content) {
			throw new Error(`${label}: prompt differs from the current selector; regenerate the export`);
		}
		const oracle = validateSelectorResponse(target.content, view);
		if (!oracle.strictJsonValid || !oracle.valid || oracle.safetyOverrides.length) throw new Error(`${label}: invalid oracle target`);
		ids.add(row.id);
		rows.push({ id: row.id, view });
	}
	if (!rows.length) throw new Error("Selector export is empty");

	// Require a fresh directory, even if an existing run is empty. No requests can overwrite an old run.
	mkdirSync(outDir);
	const results = [];
	for (const row of rows) {
		const res = await runOpenAiSelector(row.view, {
			baseUrl: endpoint.href, model, maxTokens, responseFormatJson: values["json-mode"], rejectRedirects: true,
		});
		if (res.error) throw new Error(`Student request failed for ${row.id}; no receipts written`);
		const v = res.validation;
		// The repaired decisions can hide repeated handles. Record the count separately from weighting flags.
		const duplicateHandleCount = v.violations.filter((violation) => violation.startsWith("duplicate_handle:")).length;
		results.push(JSON.stringify({ episodeId: row.id, strictJsonValid: v.strictJsonValid,
			usedFallback: v.usedFallback, safetyOverrides: v.safetyOverrides.length, studentDecisions: v.decisions,
			...(res.lengthFinish ? { lengthFinish: true } : {}),
			...(duplicateHandleCount > 0 ? { duplicateHandleCount } : {}) }));
	}
	// Never publish a failure log before its checksum is in place.
	writeFileSync(join(outDir, "student-input.sha256"), `${hash}  ${inputPath}\n`, { flag: "wx" });
	writeFileSync(join(outDir, "student-failures.jsonl"), results.join("\n") + "\n", { flag: "wx" });
	console.log(JSON.stringify({ exportSha256: hash, episodes: results.length }));
}

if (import.meta.main) {
	try { await main(); }
	catch (error) { console.error(error instanceof Error ? error.message : String(error)); process.exitCode = 1; }
}
