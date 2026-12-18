# Train the Runtime 2 context selector

Prepare chat examples that teach the selector to keep, fold or drop a tool result. The Python 3 preparation step needs only the standard library. The training commands below target Apple Silicon with MLX-LM.

| Preset | Base model | Training setup |
| --- | --- | --- |
| `qwen35-2b` | [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | Primary. Use the supplied chat template and disable thinking at inference. |
| `qwen35-0.8b` | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | Smaller challenger. Use the same template settings. |
| `olmicro-810m` | [Olmicro-810M base](https://huggingface.co/allenai/olmicro-810m-base) | Dataset and configuration only until an MLX model implementation and a matching chat template are available. |

The published [Olmicro tokenizer](https://huggingface.co/allenai/olmicro-810m-base/blob/20b0f7e2f60945e1c301a59587f093e934395854/tokenizer_config.json) lacks a chat template. [MLX-LM at ba37bdb](https://github.com/ml-explore/mlx-lm/tree/ba37bdb78c9990b248a22a3b9994eb30722ace08/mlx_lm/models) has no built-in `olmicro` package. For that preset, supply a compatible checkpoint via `--model` and check its template and sequence lengths before training.

## Prepare the dataset

From the repository root, export examples from the Pass 0 traces and the long-history and stress scenarios. Add `--extra-traces path/to/pinned-wave1.jsonl` for a pinned run. The benchmark refuses traces marked `answerVisibleCurrentTree` because they can contain the answer.

```bash
bun sagas/local-agent-stack/eval/bench-selector.ts \
  --export-sft /tmp/r2-sft/pass0-raw.jsonl

python3 sagas/local-agent-stack/training/prepare_selector_sft.py \
  --preset qwen35-2b \
  --input /tmp/r2-sft/pass0-raw.jsonl \
  --out-dir /tmp/r2-sft/qwen35-2b-run1
```

Check `manifest.json` for the split, label counts, filtered rows and file hashes. Each task belongs to one split. The preparer rejects invalid selector decisions, including dropping a diagnostic, a retraction or a `search_history` result. By default, it repeats training rows with keeps, diagnostics or retractions three times and other rows with drops twice. Validation rows appear once. Use `--strict-leak-fail` to stop on a rubric or judge marker.

Both Qwen presets allow 5,120 tokens per example. Across two 49-row exports, the longest rows reached 4,853 tokens on b1c47bb and 4,831 on 4ccded6 after rendering the [Qwen template](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/chat_template.jinja). At 4,096 tokens, [MLX-LM truncation](https://github.com/ml-explore/mlx-lm/blob/ba37bdb78c9990b248a22a3b9994eb30722ace08/mlx_lm/tuner/trainer.py) would remove two whole answers and part of a third. Recheck lengths after adding traces and set `--max-seq-length` accordingly.

## Train and serve on Apple Silicon

Qwen3.5 training uses `mlx_lora_chunked.py` because MLX-LM 0.32.2 otherwise unrolls the gated-delta recurrence into one autograd graph node per token. The helper uses 64-token chunks and a differentiable triangular solve. Both Qwen presets default to batch size 1, gradient accumulation 4 and `clear_cache_threshold: 2048`; this avoids padding short rows to the longest row in a larger batch. On the M5 Max verification runs with MLX 0.32.4 and MLX-LM 0.32.2, full 0.8B and 2B LoRA runs completed with approximately 16 GB peak memory, compared with 105.2 GB and a stall on the sequential 0.8B path.

```bash
# Train Qwen LoRA with the chunked recurrence (mask_prompt: true, grad_checkpoint: true)
python3 sagas/local-agent-stack/training/mlx_lora_chunked.py \
  --config /tmp/r2-sft/qwen35-2b-run1/lora_config.yaml

# Optional: upweight only action and reasonTag fields (Run 3 used 6x/3x/1x actions)
python3 sagas/local-agent-stack/training/mlx_lora_chunked.py \
  --config /tmp/r2-sft/qwen35-2b-run4/lora_config.yaml \
  --action-weights keep=6,drop=3,fold=1 \
  --reason-weight 3

# Fuse LoRA into a standalone checkpoint
python3 -m mlx_lm.fuse \
  --model Qwen/Qwen3.5-2B \
  --adapter-path /tmp/r2-sft/qwen35-2b-run1/adapters-qwen35-2b \
  --save-path /tmp/r2-sft/qwen35-2b-run1/fused-qwen35-2b

# Serve Runtime #2 on localhost:8082 (with thinking disabled for Qwen3.5)
python3 -m mlx_lm.server --model /tmp/r2-sft/qwen35-2b-run1/fused-qwen35-2b --host 127.0.0.1 --port 8082 \
  --chat-template-args '{"enable_thinking":false}'
```

`--action-weights` scales the compact JSON action fields for `keep`, `drop` and `fold`. With it, `--reason-weight` scales the eight supported `reasonTag` fields. Handles keep their usual weight. Use positive normal float32 weights up to 1,000. These settings affect both training and validation, so compare validation losses only under the same weights. Omit both flags to use the standard MLX-LM loss.

## Train on CUDA (NVIDIA GPUs)

`cuda_lora_selector.py` uses the Qwen3.5 presets from `prepare_selector_sft.py` with `batch_size: 1`. The final update averages the remaining examples if the iteration count does not fill a whole accumulation group. It masks prompt tokens, renders the Qwen3.5 template with `enable_thinking=False`, targets every text-decoder linear layer in the last `num_layers` blocks (with PEFT `lora_alpha = scale * rank`), and uses `logits_to_keep = n_tgt + 1` so `lm_head` and cross-entropy run only on assistant suffix tokens (~2.9 GiB peak VRAM on Qwen3.5-0.8B and ~5.5 GiB on Qwen3.5-2B on an RTX 4090).

```bash
# Train Qwen3.5-0.8B LoRA on CUDA (standard unweighted loss)
python3 sagas/local-agent-stack/training/cuda_lora_selector.py \
  --config /tmp/r2-sft/qwen35-0.8b-run1/lora_config.yaml \
  --out /tmp/r2-sft/qwen35-0.8b-cuda

# Optional value weighting used in the CUDA sweep
python3 sagas/local-agent-stack/training/cuda_lora_selector.py \
  --config /tmp/r2-sft/qwen35-0.8b-run1/lora_config.yaml \
  --action-weights keep=6,drop=3,fold=1 \
  --reason-weight 3 \
  --out /tmp/r2-sft/qwen35-0.8b-cuda-aw
```

CUDA weights tokens that overlap each action or reasonTag value. The MLX implementation also weights the key and separator. Compare losses only within the same implementation and weighting scheme. The receipt includes a best adapter hash only when validation improved in this run.

When serving Qwen3.5 through Hugging Face `transformers`, pass both tokenizer EOS (`248046`, `<|im_end|>`) and model `text_config.eos_token_id` (`248044`, `<|endoftext|>`) via `resolve_eos_ids()` in `model.generate(eos_token_id=...)`. Qwen3.5 ships no `generation_config.json`, so leaving `eos_token_id` unset causes greedy decoding to ignore `<|im_end|>` and run until `max_new_tokens`.

## Check the selector and run Wave 1

```bash
# Offline & 150-turn online selector benchmark (strict JSON, Critical Keep Recall, Macro-F1, p50 ms)
bun sagas/local-agent-stack/eval/bench-selector.ts \
  --base-url http://127.0.0.1:8082/v1 \
  --model /tmp/r2-sft/qwen35-2b-run1/fused-qwen35-2b \
  --json-mode \
  --out /tmp/r2-sft/qwen35-2b-run1/bench-receipt.json

# Run the selector arm with an Inkling endpoint on port 8081.
bun sagas/local-agent-stack/eval/run-wave1.ts \
  --base-url http://127.0.0.1:8081/v1 --model inkling-2-mini \
  --nav-aids --context-history \
  --selector-endpoint http://127.0.0.1:8082/v1 \
  --selector-model /tmp/r2-sft/qwen35-2b-run1/fused-qwen35-2b \
  --selector-json-mode \
  --out-packets /tmp/r2-sft/wave1-r2-packets.json \
  --out-metrics /tmp/r2-sft/wave1-r2-metrics.json
```

[MLX-LM 0.32.2](https://pypi.org/project/mlx-lm/0.32.2/) accepts the JSON-format request from `--json-mode` and `--selector-json-mode` but does not enforce it. Check the benchmark’s strict JSON rate rather than assuming either flag guarantees valid JSON.

## Reweight student mistakes

Replay the exact export against your local student, separately from the benchmark. The replay verifies the prompts before sending them and writes `student-input.sha256` and `student-failures.jsonl` in a fresh directory. It only accepts a `127.0.0.1` endpoint and does not follow redirects.

```bash
bun sagas/local-agent-stack/eval/replay-selector-export.ts \
  --input /tmp/r2-sft/pass0-raw.jsonl \
  --out-dir /tmp/r2-sft/qwen35-2b-replay1 \
  --base-url http://127.0.0.1:8082/v1 \
  --model /tmp/r2-sft/qwen35-2b-run1/fused-qwen35-2b \
  --json-mode
```

`--opd-failures` adds training repeats for missed keeps, low agreement, malformed decisions, fallbacks and safety overrides. It skips validation episodes. The targets remain the original oracle decisions. `manifest.json` counts distinct receipt IDs absent from this export as `unmatchedReceiptIds`, even when a row contains only `studentDecisions`. `unmatchedHardNegativeIds` is the subset classified as hard negatives. Absent IDs add no training repeats.

If `student-input.sha256` is in the same directory as the failure log, preparation checks that digest against the current export and writes nothing when it differs. A missing hash file leaves the counts and dataset bytes unchanged. `manifest.json` records how many failure logs lacked that file as `failureLogsMissingExportHash`. If the checksum fails, rerun the rollout against the new export. Do not refresh the checksum for an old failure log. On macOS, use `shasum -a 256 -c` for the optional checksum check below.

```bash
sha256sum -c /tmp/r2-sft/qwen35-2b-replay1/student-input.sha256 &&
python3 sagas/local-agent-stack/training/prepare_selector_sft.py \
  --preset qwen35-2b \
  --input /tmp/r2-sft/pass0-raw.jsonl \
  --opd-failures /tmp/r2-sft/qwen35-2b-replay1/student-failures.jsonl \
  --out-dir /tmp/r2-sft/qwen35-2b-opd2
```

## Check preparation on CPU

```bash
python3 sagas/local-agent-stack/training/prepare_selector_sft.py --self-check
python3 sagas/local-agent-stack/training/mlx_lora_chunked.py --self-check
python3 sagas/local-agent-stack/training/cuda_lora_selector.py --self-check
```

The chunked helper's self-check compares real MLX forward states and input gradients against MLX-LM's sequential recurrence, with and without a mask, and checks that the triangular-solve stress gradient remains finite.
