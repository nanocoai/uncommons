#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Judge saved voice row receipts (nod_e85d4b8841) by the saga's recording rule (#18344). It only reads the JSON that
// `commons-host webgpu-run` prints: it starts no processes and never calls record_metric. The run loop is in README.md.
//   bun judge-rows.ts <dir> --chip "Apple M1"   # RECORDABLE exits 0, anything else 1; writes <dir>/summary.json
//   bun judge-rows.ts --gate <receipt.json>     # exits 2 when a run had no receipt, no adapter, a hidden tab or battery power
import fs from "node:fs";
import path from "node:path";

type Receipt = {
	result?: { error?: string; model_id?: string; parts?: string; grouped?: boolean; rows?: number; pace_ms?: number; row_ms_p50?: number; row_ms_p95?: number; gpu_ms_p50?: number | null; late_rows_over_75ms?: number; gpu_errors?: number };
	timing_env?: { record_eligible?: boolean; record_blockers?: string[]; build?: { tabCommit?: string }; surface?: string; host?: { chromeVersion?: string; hardwareConcurrency?: number; deviceMemoryGiB?: number } };
};

const argv = process.argv.slice(2);
const opt = (name: string) => { const i = argv.indexOf(name); return i >= 0 ? argv[i + 1] : undefined; };
const chip = opt("--chip") ?? "";

const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2; };
const r2 = (x: number) => Math.round(x * 100) / 100;
const positiveMs = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x) && x > 0;
const isRecord = (x: unknown): x is Record<string, unknown> => x !== null && typeof x === "object" && !Array.isArray(x);
function read(file: string): Receipt {
	try {
		const j: unknown = JSON.parse(fs.readFileSync(file, "utf8"));
		if (!isRecord(j) || !isRecord(j.result)) return {};
		const { error, row_ms_p50: p50 } = j.result;
		if (!(typeof error === "string" && error.trim()) && !positiveMs(p50)) return {};
		if (error != null && typeof error !== "string") return {};
		if (j.timing_env != null) {
			if (!isRecord(j.timing_env)) return {};
			const blockers = j.timing_env.record_blockers;
			if (blockers != null && (!Array.isArray(blockers) || blockers.some((b) => typeof b !== "string"))) return {};
		}
		return j as Receipt;
	} catch {
		return {};
	}
}

function line(name: string, j: Receipt): string {
	const r = j.result ?? {}, e = j.timing_env ?? {};
	if (r.error || r.row_ms_p50 === undefined) return `${name.padEnd(20)} FAILED ${r.error ?? "no result"}`;
	return `${name.padEnd(20)} p50 ${r.row_ms_p50} p95 ${r.row_ms_p95} gpu50 ${r.gpu_ms_p50} late75 ${r.late_rows_over_75ms} err ${r.gpu_errors} eligible ${e.record_eligible}`
		+ (e.record_eligible ? "" : ` ${JSON.stringify(e.record_blockers ?? [])}`);
}

// Rule #18344: Inkling parts=all on a base-tier Apple chip; value = median of the rounds' p50; every round record-eligible
// with 0 GPU errors, on one tab build and one surface (tab or gpu-window); round-to-round spread (max - min) / median <= 10%.
// Pro/Max/Ultra rows are calibration only.
function judge(dir: string) {
	const names = fs.readdirSync(dir).filter((f) => /^inkling-all-\d+\.json$/.test(f)).sort();
	const rs = names.map((f) => [f.replace(/\.json$/, ""), read(path.join(dir, f))] as const);
	const why: string[] = [];
	if (names.join(",") !== "inkling-all-1.json,inkling-all-2.json,inkling-all-3.json") {
		why.push("need exactly Inkling rounds 1, 2 and 3");
	}
	for (const [n, j] of rs) {
		const r = j.result ?? {}, e = j.timing_env ?? {};
		if (r.error || !positiveMs(r.row_ms_p50) || !positiveMs(r.row_ms_p95) || r.row_ms_p95 < r.row_ms_p50) {
			why.push(`${n} failed: ${r.error ?? "invalid p50/p95"}`);
		}
		if (r.model_id !== "inkling" || r.parts !== "all" || r.rows !== 120 || r.pace_ms !== 0) {
			why.push(`${n} is not an unpaced 120-row Inkling parts=all receipt`);
		}
		if (r.grouped !== undefined && r.grouped !== false) why.push(`${n} must use the separate-expert baseline`);
		if (r.gpu_errors !== 0) why.push(`${n} has ${r.gpu_errors} GPU errors`);
		if (e.record_eligible !== true) why.push(`${n} not record-eligible: ${(e.record_blockers ?? []).join("; ") || "no timing_env"}`);
	}
	const p50 = rs.map(([, j]) => j.result?.row_ms_p50).filter(positiveMs);
	const p95 = rs.map(([, j]) => j.result?.row_ms_p95).filter(positiveMs);
	const medianP50 = p50.length ? median(p50) : null;
	const value = medianP50 === null ? null : r2(medianP50);
	const range = p50.length ? Math.max(...p50) - Math.min(...p50) : 0;
	const spread = medianP50 === null ? null : r2((100 * range) / medianP50);
	// Subtraction of decimal timings can land a few binary ulps above an exact 10%.
	if (medianP50 !== null && range - medianP50 / 10 > 2 * Number.EPSILON * Math.max(...p50)) {
		why.push("round spread exceeds 10% before rounding");
	}
	const baseTier = /^(apple\s+)?m[1-5]$/i.test(chip.trim());
	const commits = rs.map(([, j]) => j.timing_env?.build?.tabCommit).filter((x): x is string => !!x && x !== "?");
	if (new Set(commits).size > 1) why.push("Inkling rounds report different tab builds");
	const surfaces = rs.map(([, j]) => j.timing_env?.surface).filter((x): x is string => typeof x === "string" && !!x);
	if (new Set(surfaces).size > 1) why.push(`Inkling rounds ran on different surfaces (${[...new Set(surfaces)].join(", ")})`);
	const surface = surfaces.length === rs.length && new Set(surfaces).size === 1 ? ` via ${surfaces[0]}` : "";
	const host = rs[0]?.[1].timing_env?.host ?? {}, commit = commits.length === rs.length && commits.length ? commits[0] : "?";
	const verdict = why.length ? "NOT RECORDABLE" : !chip.trim() ? "NOT RECORDABLE" : baseTier ? "RECORDABLE" : "CALIBRATION ONLY";
	if (!why.length && !chip.trim()) why.push("chip not given (--chip \"Apple M1\")");
	if (!why.length && !baseTier) why.push(`${chip} is not a base-tier chip (rule #18344: M1-M5, not Pro/Max/Ultra)`);
	const note = value === null ? "" : `Inkling 2 Mini row-bench parts=all, ${chip || "chip?"} (${host.hardwareConcurrency ?? "?"} CPU, ${host.chromeVersion ?? "Chrome ?"}), median of ${p50.length} p50 (p95 ${p95.length ? r2(median(p95)) : "?"}), spread ${spread}%, tab ${commit}${surface}. Random Q4G64 weights, 8 separate experts: conservative.`;
	return { verdict, voice_row_ms: value, p95_median: p95.length ? r2(median(p95)) : null, spread_pct: spread, rounds: p50, chip, reasons: why, note: note.slice(0, 240) };
}

function report(dir: string) {
	for (const f of fs.readdirSync(dir).filter((x) => x.endsWith(".json") && x !== "summary.json").sort()) console.log(line(f.replace(/\.json$/, ""), read(path.join(dir, f))));
	const v = judge(dir);
	fs.writeFileSync(path.join(dir, "summary.json"), JSON.stringify(v, null, 2));
	console.log(`\n${v.verdict}${v.voice_row_ms === null ? "" : `: voice_row_ms ${v.voice_row_ms} (rounds ${v.rounds.join(", ")}; p95 ${v.p95_median}; spread ${v.spread_pct}%)`}`);
	for (const w of v.reasons) console.log(`- ${w}`);
	if (v.note) console.log(`note: ${v.note}`);
	return v.verdict === "RECORDABLE" ? 0 : 1;
}

// A missing receipt, no adapter, a hidden tab or battery power makes every later run useless: the loop stops early.
function gate(file: string): number {
	const j = read(file);
	console.log(line(path.basename(file, ".json"), j));
	const blockers = [...(j.timing_env?.record_blockers ?? []), j.result?.error ?? ""].join(" ");
	if (!j.result || /hidden|adapter|battery|power/i.test(blockers)) {
		console.log(`Stopped: ${j.result?.error ?? (blockers.trim() || "no receipt")}. Bring the tab to the front on AC power and retry.`);
		return 2;
	}
	return 0;
}

const gateFile = opt("--gate");
const dir = argv.find((a, i) => !a.startsWith("--") && argv[i - 1] !== "--chip" && argv[i - 1] !== "--gate");
if (gateFile) process.exit(gate(gateFile));
if (!dir || !fs.existsSync(dir)) {
	console.error('usage: bun judge-rows.ts <receipts-dir> --chip "Apple M1"  |  bun judge-rows.ts --gate <receipt.json>');
	process.exit(64);
}
process.exit(report(dir));
