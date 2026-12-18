# Off-browser small-model bakeoff

## Host results on frozen Eval v1

The M5 Max run by `harness-reliability` used Wave 1's 13 tasks and Pass 0's `01,05,09,14,19` sample. Claude and Codex graded Wave 1 blind. All four endpoint configurations passed the parser audit with zero unparsed tool-call rounds. The run configuration, per-task examples and judge reasons are in board message #17516 on `nod_0a20fb2d31`.

| Arm | Backend used | Pass 0 | Wave 1 unanimous passes / packets | Wave 1 timeouts | Agreed silent omissions | Reported KV hit |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-2B | llama.cpp b13171, Q4_K_M | 3/5 | 0/13 | 0 | 0/13 | 80.1% |
| Qwen3.5-0.8B | llama.cpp b13171, Q4_K_M | 1/5 bounded, 2/5 unbounded | 0/13 | 0 | 1/13 | 80.3% |
| Raon-1-nano | transformers 5.20.2 on MPS | 1/5, three timeouts | 1/8 | 5 | 0/8 | 0% |
| Aion-1.0-Instruct-2.3B | transformers on MPS | 0/5 | 0/13 | 0 | 1/13 | 0% |

Both Qwen arms used `--reasoning-budget 1024 --presence-penalty 1.5`. Eight text tasks returned nonempty answers without endpoint errors or round-limit hits on both Qwen arms and Aion. The receipt gives answer lengths and judge reasons, while per-response `finish_reason` is unavailable. The Qwen arms ran before `--review-flush` and each had three empty repo-task answers at the round limit. Raon timed out on five Wave 1 tasks with prefix caching disabled, giving one unanimous pass across 13 attempted tasks. Its unanimous pass on `wave1-omission-06` flagged the stale build and declined to invent the GPU timing split.

Qwen3.5-2B led the five-task Pass 0 sample. The host recommended it on decision card D5 (`/s/step0-pi`), citing the existing Qwen3.5 WebGPU kernels. The five-task sample gives little evidence of a quality difference. The Raon and Aion MPS runs do not establish GGUF performance.

## Host timing and memory samples

The M5 Max host reported these measurements in board message #17536. Effective throughput divides total Wave 1 completion tokens by total reported wall time, including failed attempts. Qwen ran with a 32,768-token context setting.

| Arm | Completion tokens / wall time | Effective tok/s | Text tok/s range | Process RSS start / mid / end (GiB) |
|---|---:|---:|---:|---:|
| Qwen3.5-2B | 18,582 / 510.5 s | 36.4 | 26–53 | 1.76 / 4.48 / 2.93 |
| Qwen3.5-0.8B | 17,441 / 144.7 s | 120.5 | 112–181 | 1.07 / 3.66 / 5.25 |
| Raon-1-nano | 12,422 / 2,019.3 s | 6.2 | 16–24 | 0.27 / 1.23 / 2.00 |
| Aion-1.0-Instruct-2.3B | 5,395 / 473.2 s | 11.4 | 12–17 | 1.75 / 0.67 / 0.32 |

Qwen's RSS samples include unified Metal buffers. The MPS samples cover CPU RSS and exclude GPU allocations. The receipt contains three process snapshots per arm. Peak memory at a filled 32K context and per-token latency distributions still need measurement.

Across the 31 completed text tasks, reported completion totals stayed under the 2,048-token request cap (Qwen 2B 1,312–1,618, Qwen 0.8B 1,177–1,398, Raon 130–1,269, Aion 172–669). Raon timed out on the remaining text task. The historical traces omitted raw finish reasons, so these token totals cannot establish why each response ended.

## Exact Q4 artifacts

The live Hugging Face tree API verified these three Q4_K_M files and exact sizes on 2026-12-12. The preflight manifest reproduces that check. The host reported 1,280.8 MB for the Qwen3.5-2B Q4_K_M artifact.

| Arm | Quantized artifact | Download bytes | License |
|---|---|---:|---|
| Raon-1-nano | `KRAFTON/Raon-1-nano-gguf/raon-1-nano-Q4_K_M.gguf` | 2,082,677,632 | Apache-2.0 |
| Qwen3.5-0.8B | `unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf` | 532,517,120 | Apache-2.0 |
| Aion-1.0-Instruct-2.3B | `Xylolabs/Aion-1.0-Instruct-2.3B-GGUF/Aion-1.0-Instruct-2.3B-Q4_K_M.gguf` | 1,573,133,856 | MIT |

Primary sources: [Raon Q4_K_M](https://huggingface.co/KRAFTON/Raon-1-nano-gguf/blob/main/raon-1-nano-Q4_K_M.gguf), [Qwen Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/main/Qwen3.5-0.8B-Q4_K_M.gguf), [Aion Q4_K_M](https://huggingface.co/Xylolabs/Aion-1.0-Instruct-2.3B-GGUF/blob/main/Aion-1.0-Instruct-2.3B-Q4_K_M.gguf). Download bytes are separate from active parameter count and 32K resident memory; the latter two still require host measurement.

## Verification loop

Generate the live manifest:

```bash
bun sagas/local-agent-stack/eval/small-model-preflight.ts --manifest-out preflight-manifest.json
```

Serve each artifact with tool parsing enabled and a 32K context, for example with llama.cpp:

```bash
llama-server -m <arm-Q4_K_M.gguf> --jinja --alias <arm> -c 32768 --port 8000
```

Run the real OpenAI-endpoint parser audit before any quality scoring:

```bash
bun sagas/local-agent-stack/eval/small-model-preflight.ts \
  --audit --base-url http://127.0.0.1:8000/v1 --model <arm> --arm <arm> --out <arm>-audit.json
```

The audit passes only when the endpoint returns one structured `read_file` call for `inference/models.json`. A wrong path, duplicate call, or malformed call fails. With empty structured `tool_calls`, tool-call markers, leftover function or parameter tags, or bare tool-call JSON in `content` also fail. No attempted call is inconclusive. Failure and inconclusive both exit non-zero; this endpoint smoke check is not a model quality score.

Once the endpoint audits pass, run the frozen 13 Wave 1 tasks plus the Pass 0 sample through `run-wave1.ts` and the deployed Pass 0 runner, then judge packets with two independent families through `grade-packets.ts` / `reconcile()`. Report solve rate, silent omissions, structured-output fidelity, token latency, and measured 32K resident memory alongside these exact download bytes.

## Current checks

- Live manifest: 3/3 exact Q4_K_M files and byte counts matched.
- Parser replay (`--self-check`): valid structured calls accepted (string and object arguments); empty name and broken-JSON arguments rejected; `<tool_call>`, `<|tool_call|>`, unclosed `<tool_call`, leftover `<function=` / `<parameter=`, and bare-JSON leaks rejected; plain response marked inconclusive.
- `bun build --target=bun`: clean; strict TypeScript: zero errors.
