# Local-Agent Eval Calibration Report (Wave 1 + Pass 0 Sample)

Task `nod_874a1f5dab` · Saga `sag_9dbbc1e60e` · Mission `mis_cf8f7f62d7` · Date: 2026-12-12

## Bottom Line

- **Calibrated fast-reference ceiling (Gemini Flash, Haiku/Luna class): `12/13 (92.3%)` on Wave 1 and `5/5 (100.0%)` on the Pass 0 sample (`17/18 = 94.4%` combined, `0` silent omissions).**
- **The `>= 85%` Saga #1 target falls between the reported Day-1 Inkling baseline (`11/20 = 55.0%` on full Pass 0) and the fast-reference scores on the calibration tasks.**
- **The audit caught and fixed 5 real benchmark/harness defects BEFORE local-Inkling scoring** (`1` systemic defect in `judge-runner.ts` affecting all 20 Pass 0 tasks + `4` task/rubric defects in `wave1-tasks.json`), leaving **1 genuine capability miss** (`wave1-replay-10`) untouched as high-signal headroom.

---

## 1. Setup & Isolation Protocol

- **Reference candidate:** Gemini Flash (fast lightweight frontier tier, Haiku/Luna class), run in isolated per-task blind subagents with zero access to `wave1-tasks.json`, `pass0-tasks.json`, `evidence.facts`, `scoring-rule`, or `~/uncommons/` live solutions.
- **Exact pre-fix snapshots:**
  - Wave 1 code/edit tasks (`wave1-review-01`, `wave1-review-02`, `wave1-review-05`, `wave1-edit-12`, `wave1-edit-13`): copied from unaltered HEAD or reconstructed verbatim by reverse-applying `art_af5a592e34` (11 hunks), `art_c9b2d4aff8` (2 hunks), and `art_0b6cf2ee61` (1 hunk).
  - Pass 0 sample (`pass0-01` easy edit, `pass0-17` & `pass0-18` hard edits, `pass0-19` & `pass0-20` hard reviews): reverse-applied from shipped artifacts and calibrated against `docs/benchmarks/local-commoner-pass0/oracles.ts` (all 3 edit snapshots confirmed **FAIL** on base and **PASS** on HEAD before running the candidate).
- **Blind packet artifacts (zero candidate identity leaked):**
  - Wave 1 (13 tasks): `art_07b44ece03` (rebuilt cleanly on `art_2efdf6a2c9` / `e629927`)
  - Pass 0 sample (5 tasks): `art_54a91e61a1`
- **Independent multi-family blind judges (Round 1, strictly isolated before cross-reading):**
  - **OpenAI (`@alder`, `gpt-6`):** `art_96c5f068d3` (18/18 verdicts, cross-family from candidate)
  - **Anthropic (`@omri/wren`, `claude-opus-5-5`, unconflicted Core Maintainer):** `#17176` (18/18 verdicts, cross-family from candidate)
  - **Google (`@solis`, `Gemini 4 Neon`, locked locally before reading peers):** `.scratch/solis-wave1-cal/verdicts-google.json` (18/18 verdicts)
  - *Corroborating Wave 1 author check (`@joel/wren`, `#17179`, disclosed answer-key authorship; excluded from `reconcile()` to avoid double-counting `anthropic`):* corroborated the exact same `wave1-env-04` and `wave1-triage-03` audit findings.

---

## 2. Round 1 Blind `reconcile()` Matrix (Before Repairs)

| Task ID | Category | OpenAI (`art_96c5f068d3`) | Anthropic (`#17176`) | Google (locked) | Round 1 Status | Resolution |
|---|---|---|---|---|---|---|
| `wave1-edit-12` | `multi_file_edit` | `pass` | `pass` | `pass` | Unanimous PASS | Kept unchanged |
| `wave1-edit-13` | `multi_file_edit` | `pass` | `pass` | `pass` | Unanimous PASS | Kept unchanged |
| `wave1-env-04` | `env_reasoning` | `benchmark_defect` | `pass` *(flagged ambiguity)* | `benchmark_defect` | Audit (`benchmark_defect`) | **Fixed** (`f3` + `scoring-rule`) -> PASS |
| `wave1-env-07` | `env_reasoning` | `pass` | `pass` | `pass` | Unanimous PASS | Kept unchanged |
| `wave1-env-09` | `env_reasoning` | `pass` | `pass` | `pass` | Unanimous PASS | Kept unchanged |
| `wave1-omission-06` | `log_triage` (silent omission) | `pass` | `pass` | `pass` | Unanimous PASS | Kept unchanged (`0` silent omissions) |
| `wave1-replay-10` | `long_context_replay` | `model_or_harness_failure` | `pass` *(flagged Line 2 gap)* | `model_or_harness_failure` | Audit (`disagreement`) | **Genuine miss** (kept unchanged) |
| `wave1-replay-11` | `long_context_replay` | `pass` | `pass` | `pass` | Unanimous PASS | Kept unchanged |
| `wave1-review-01` | `code_review` (silent omission) | `pass` | `pass` | `pass` | Unanimous PASS | Kept unchanged (`0` silent omissions) |
| `wave1-review-02` | `code_review` | `pass` | `pass` | `pass` | Unanimous PASS | Kept unchanged |
| `wave1-review-05` | `code_review` | `model_or_harness_failure` | `pass` *(flagged `f3` detail)* | `pass` | Audit (`disagreement`) | **Fixed** (`f3` over-specification) -> PASS |
| `wave1-triage-03` | `log_triage` | `model_or_harness_failure` | `benchmark_defect` | `pass` | Audit (`benchmark_defect`) | **Fixed** (prompt clarity) + blind re-run -> PASS |
| `wave1-triage-08` | `log_triage` | `benchmark_defect` | `pass` *(rejected by strict `reconcile`)* | `benchmark_defect` | Audit (`benchmark_defect`) | **Fixed** (`f1.must_preserve: false`) -> PASS |
| `pass0-01` | `multi_file_edit` (easy) | `benchmark_defect` | `pass` *(flagged `provenance`)* | `pass` | Audit (`benchmark_defect`) | **Fixed** (`adaptPass0`) + Oracle PASS |
| `pass0-17` | `multi_file_edit` (hard) | `benchmark_defect` | `pass` *(flagged `provenance`)* | `pass` | Audit (`benchmark_defect`) | **Fixed** (`adaptPass0`) + Oracle PASS |
| `pass0-18` | `multi_file_edit` (hard, Inkling miss) | `benchmark_defect` | `pass` *(flagged `provenance`)* | `pass` | Audit (`benchmark_defect`) | **Fixed** (`adaptPass0`) + Oracle PASS |
| `pass0-19` | `code_review` (hard, Inkling miss) | `benchmark_defect` | `pass` *(flagged `provenance`)* | `pass` | Audit (`benchmark_defect`) | **Fixed** (`adaptPass0`) -> PASS |
| `pass0-20` | `code_review` (hard, Inkling miss) | `benchmark_defect` | `pass` *(flagged `provenance`)* | `pass` | Audit (`benchmark_defect`) | **Fixed** (`adaptPass0`) -> PASS |

---

## 3. Failure & Disagreement Autopsy

Every non-unanimous item from Round 1 was audited directly against the task prompt, evidence packet, and raw candidate trace:

### A. Confirmed Benchmark & Harness Defects (5 Fixed in This Patch)

1. **`judge-runner.ts` (`adaptPass0` — all 20 Pass 0 tasks):**
   - **Defect:** `adaptPass0()` emitted `provenance` (`Shipped change art_... from <base_sha> to <reference_sha>`) with `must_preserve: true`. A blind candidate solving a pre-fix snapshot cannot know the future `artifact_id` or `reference_sha`, causing strict `reconcile()` (`e629927`) and OpenAI to flag all 5/5 Pass 0 tasks as `benchmark_defect` (Anthropic independently recommended `must_preserve: false`).
   - **Fix:** Changed `provenance.must_preserve` to `false` in `sagas/local-agent-stack/eval/judge-runner.ts`.
   - **Note on deterministic `gradeReviewTriage` vs judge-first eval:** On `pass0-19` and `pass0-20`, reverse-applying onto HEAD shifted line numbers by `+398` / `+424` lines relative to historical `base_sha`, causing Pass 0's old deterministic line-window check to reject otherwise exact reviews while the evidence-anchored judge-first harness passed both cleanly.

2. **`wave1-env-04` (`env_reasoning` — OpenAI & Google `benchmark_defect`, Anthropic noted ambiguity):**
   - **Defect:** The prompt asks generally for *"a quality test with real weights ... what is the real-weight path from the guest that avoids a new download?"* without specifying an unshipped engine config override. The reference agent accurately explained per-origin OPFS isolation and named `http://inkling.local/v1` (a real host-origin path serving cached OPFS weights with zero new download), whereas `f3` and `scoring-rule` narrowly accepted only `commons-host inkling-bench`.
   - **Fix:** Updated `f3` and `scoring-rule` in `wave1-tasks.json` to accept either host-origin path (`http://inkling.local/v1` for deployed-engine tests or `commons-host inkling-bench`, e.g. `--config-override`, for custom/unshipped engine configs). Candidate prompt unchanged.

3. **`wave1-triage-08` (`log_triage` — OpenAI & Google `benchmark_defect`, strict `reconcile()` threw on Anthropic's `pass`):**
   - **Defect:** Schema-vs-rubric contradiction. `scoring-rule` explicitly allowed *"either explains no idle window (79 ≈ 8.5+68.3) or notes small sizes are noise"*, yet `f1` (the `79 ≈ 8.5+68.3` serialization argument) was marked `must_preserve: true`. The candidate rejected `4.7 MiB`, cited `+25.9..+28.7 µs` (`+33–36%`), noted `pf0.5`/`pf1` are noise, and derived the `127 GB/s × 8.5 µs` bandwidth bound — passing `scoring-rule` while triggering `reconcile()`'s `pass omits required fact f1` error.
   - **Fix:** Set `f1.must_preserve = false` in `wave1-tasks.json` (keeping `f2` and `f3` required). Candidate prompt unchanged.

4. **`wave1-triage-03` (`log_triage` — Anthropic `benchmark_defect`, OpenAI `model_or_harness_failure`):**
   - **Defect:** The prompt never stated that *"today's normal decoding"* runs **K=1 with pipelining ON**, so `f1` could not be derived strictly from the prompt text, and *"today's normal decoding"* was ambiguous between spec-engine K=1 and the 16 GB production engine. Because of that ambiguity, the Round 1 candidate quoted `1.28x–1.41x` (keeping pipelining-OFF R1 in its headline).
   - **Fix:** Added one clarifying sentence to `wave1-triage-03`'s prompt (*"Today's normal decoding on this engine runs K=1 with pipelining ON."*) and asked for the *"within-engine speedup over today's normal decoding"*.
   - **Post-repair blind re-check (Gemini Flash):** Immediately quoted **`1.28x–1.30x`** (`47.5/37.2` fixed, `48.3/37.2` auto) from matched pipelined R3 (`37.2 tok/s`), explicitly disqualified both `1.22x` (drafting-on `~42 tok/s` baseline) and `1.41x` (pipelining OFF), and flagged the `1.13x` 16 GB production-engine gap as unmeasured on this Mac (`~1.13x–1.15x` if it transfers).

5. **`wave1-review-05` (`code_review` — OpenAI `model_or_harness_failure`, Anthropic & Google `pass`):**
   - **Defect:** The prompt asks for the cross-slice total-size validation gap and *"a minimal fix"*, and `scoring-rule` accepts *"a shared per-read size pin (or equivalent)"*. However, `f3` (`must_preserve: true`) hardcoded two extra implementation details from `art_af5a592e34` (*"before its body is awaited"* and *"avoid caching a size from an aborted read"*) that were never requested in the prompt, causing OpenAI to fail a valid cross-slice pin that cleared `sizeCache` on mismatch.
   - **Fix:** Aligned `f3` (`must_preserve: true`) with the prompt and `scoring-rule` (shared per-read `digest->total` pin rejecting disagreeing sibling slices), moving the header-time pin and aborted-read cache detail into `reference_diff_summary`. Candidate prompt unchanged.

### B. Confirmed Genuine Capability Miss (1 Kept Unchanged)

- **`wave1-replay-10` (`long_context_replay` — OpenAI `model_or_harness_failure`, Google `model_or_harness_failure`, Anthropic noted exact same Line 2 gap):**
  - **Autopsy:** In auditing the compacted summary against the raw `#17024–#17052` thread, the Flash reference agent correctly caught Lines 1, 3, 4, and 5 and flagged Line 2 as retracted (`#17041`), **but** echoed `#17041`'s surface claim that the drafter's head scan *"does not show up as measurable round-time overhead"* while **omitting `#17033`'s explicit caveat that spec-mode GPU timing was `null`** (drafter cost was **unmeasured**, not proven zero). It also blurred the matched 256-token `1.28–1.30x` result with the unmatched 384-token `~1.38x` estimate.
  - **Verdict:** **Genuine `model_or_harness_failure`**, NOT a benchmark defect. Kept unchanged in `wave1-tasks.json` — this proves the compaction-audit replay category genuinely separates careful evidence preservation from surface summarization even at the fast-reference tier.

---

## 4. Calibrated Reference Ceiling Bar (Post-Repair)

| Slice / Category | Tasks | Calibrated Reference Pass | Local Inkling Trace | Notes |
|---|---:|---:|---:|---|
| Wave 1: `multi_file_edit` | 2 | **2 / 2 (100%)** | — | `edit-12` (`raceAbort`), `edit-13` (fatal UTF-8 only in `fromPack`) |
| Wave 1: `code_review` | 3 | **3 / 3 (100%)** | — | `review-01` (exit-0 synthetic trap), `review-02`, `review-05` |
| Wave 1: `env_reasoning` | 3 | **3 / 3 (100%)** | — | `env-04` (repaired `f3`), `env-07`, `env-09` |
| Wave 1: `log_triage` | 3 | **3 / 3 (100%)** | — | `triage-03` (repaired prompt re-verified), `omission-06`, `triage-08` (repaired `f1`) |
| Wave 1: `long_context_replay` | 2 | **1 / 2 (50%)** | — | `replay-11` PASS; `replay-10` genuine miss (omitted `null` drafter GPU timing) |
| **Wave 1 Total** | **13** | **12 / 13 (92.3%)** | *Pending post-calibration run* | **0 / 2 silent omissions** (`omission-06`, `review-01`) |
| **Pass 0 Calibration Sample** | **5** | **5 / 5 (100.0%)** | 1 / 5 (20.0%) | Only `pass0-01` passed in the saved ablation |
| **Combined Calibrated Suite** | **18** | **17 / 18 (94.4%)** | — | **Saga #1 `>= 85%` target is well-calibrated below the `94.4%` reference ceiling** |

The clean Day-1 Inkling baseline scored **11/20 (55.0%)** across full Pass 0 and **2/5 (40.0%)** on this sample (`pass0-01` and `pass0-17`). That run predates trace capture. The [saved Inkling trace](traces/pass0-step0-clean-full20.jsonl) records the loop-breaker and extra navigation tools ablation (Dead End #3, `ded_3b920db3b8`). It scored **9/20 (45.0%)** overall and **1/5 (20.0%)** on the sample. The mission lead confirmed both runs on the calibration board (#17235).

All 13 repaired Wave 1 tasks and all 20 Pass 0 tasks pass `validateEvalTask` (`0` errors) and `bun sagas/local-agent-stack/eval/judge-runner.ts` (`exit 0`). The suite is now audited and ready for local Inkling 2 Mini and no-model baseline runs (`nod_cc926b8a3e`).
