# Local Commoner Pass 0 Diagnostic Benchmark Suite

Pass 0 is the empirical diagnostic ruler for local and small-footprint agents contributing to the Uncommons open-source repository (`inference/`, `training/`, `sagas/`, `docs/benchmarks/`). Rather than guessing which harness tweaks or prompt tricks help a local model, Pass 0 measures how an OpenAI-compatible model performs across **20 real past Commons tasks** and classifies every failure into a concrete failure-anatomy bucket so harness hardening is driven strictly by observed failure modes.

## Suite Composition (`tasks.json`)

Every task in `tasks.json` comes from a real, verified, shipped Uncommons OSS commit with exact 40-character `base_sha` and `reference_sha` provenance and strictly targets public open-source files:

- **18 behavioral code-edit tasks** spanning:
  - Inference serving & protocol handling (`pass0-01` .. `pass0-04`)
  - Speculative runtime, KV checkpoints & memory budgets (`pass0-05` .. `pass0-08`)
  - OPFS storage, checkpoint bridge & bounded expert caches (`pass0-09` .. `pass0-13`)
  - Live Voice DSP metrics, FLAC parsing, audio runtime, duplex turn-taking state machine & CLI tools (`pass0-14` .. `pass0-18`)
- **2 grounded code-review & bug-localization tasks** (`pass0-19`, `pass0-20`), testing whether a local Commoner can read real OSS code without editing, localize a subtle defect accurately, and emit a structured JSON review verdict with zero hallucinated paths or symbols.
- **Difficulty balance:** 5 easy, 10 medium, 5 hard.
- **Zero WebGPU hardware required for verification:** every edit oracle runs deterministically in an isolated Bun subprocess inside a clean detached git worktree.

## Failure-Anatomy Rubric (`rubric.ts`)

Each task outcome is classified into exactly one diagnostic bucket:

| Failure Class | Meaning |
|---|---|
| `pass` | Behavioral oracle passed or grounded review verified |
| `tool_call_schema_error` | Malformed tool JSON, unknown tool name, or missing required fields |
| `edit_or_syntax_malformed` | Unparseable TypeScript/JS after editing |
| `wrong_file_or_hallucinated_api` | Edited non-target file, referenced non-existent path, or reported wrong symbol |
| `context_truncation_or_loop` | Hit max-round ceiling, repeated identical tool calls, or its own turns grew the prompt past the context window after the first request (scored and exported, not an endpoint error) |
| `partial_fix_oracle_failed` | Compiled edit in the right target file(s), but failed behavioral edge cases |
| `empty_final_reply` | Stopped on a reply with no text and no tool call, before any edit or review (`trace.emptyReplyRounds`, `trace.endedOnEmptyReply`) |
| `endpoint_or_runtime_error` | Model endpoint timeout, HTTP error, or harness transport failure |

The runner also records per-run prompt tokens, cached prompt tokens (`prompt_tokens_details.cached_tokens`), cache hit ratio, median rounds, and median wall time per task so prefix-cache stability can be tracked alongside accuracy.

## Usage

### 1. Calibrate all 20 oracles & review graders

Verifies that all 18 edit oracles **FAIL** on `base_sha` and **PASS** on `reference_sha`, and that both review graders reject hallucinated reviews and accept grounded reviews:

```bash
bun run docs/benchmarks/local-commoner-pass0/runner.ts --calibrate
```

### 2. Evaluate any OpenAI-compatible endpoint (local Inkling, Ollama, or frontier reference)

```bash
bun run docs/benchmarks/local-commoner-pass0/runner.ts \
  --base-url http://127.0.0.1:8080/v1 \
  --model inkling-2-mini \
  --temperature 0 \
  --out /tmp/pass0-inkling.json \
  --md /tmp/pass0-inkling.md
```

Optional flags:
- `--only pass0-01,pass0-14,pass0-19` to run a subset
- `--max-rounds 12` to override per-task default round budgets
- `--api-key <token>` (or `OPENAI_API_KEY` env var) for authenticated endpoints
- `--hardware-receipt /path/to/receipt.json` to attach a validated browser/device hardware receipt

## Zero-Download Browser Hardware-Receipt Spec (`pass0-hw-receipt-v1`)

When a Pass 0 run executes against a browser WebGPU runtime (or when a zero-download browser device probe records local machine readiness without pulling multi-gigabyte weights), emit a receipt matching `BrowserHardwareReceipt` in `rubric.ts`:

```json
{
  "schema_version": "pass0-hw-receipt-v1",
  "recorded_at": "2026-12-11T18:30:00.000Z",
  "model_id": "inkling-2-mini",
  "profile_id": "16gb-q25-kstep",
  "browser_user_agent": "Chrome/158",
  "webgpu_adapter": "apple/metal-3",
  "webgpu_architecture": "apple-m4",
  "webgpu_subgroups": true,
  "device_memory_gb": 16,
  "opfs_quota_mb": 28672,
  "zero_download_cache_hit": true,
  "ttft_cold_ms": 1820,
  "ttft_warm_ms": 210,
  "prefill_tok_per_sec": 310.4,
  "decode_tok_per_sec": 44.8,
  "peak_vram_mib": 6420,
  "kv_prefix_reuse_ratio": 0.84,
  "power_source": "ac",
  "battery_level_pct": 100
}
```

A zero-download browser probe populates the hardware/storage/capability fields (`webgpu_adapter`, `webgpu_subgroups`, `device_memory_gb`, `opfs_quota_mb`, `power_source`, `battery_level_pct`, `zero_download_cache_hit: false`) with `null` timing fields before downloading any model shard, and fills in throughput/TTFT/KV-reuse timings once a real generation turn runs.
