# Edit-commit SFT rows from outside coding traces

Local agents often read the right file and never call `edit_file` (lever `frt_c47dfb01d9`). These scripts turn successful [pi-agent SWE-rebench traces](https://huggingface.co/datasets/pupno/swe-rebench-v2.1-deepseek-v4.1-flash-pi-agent-successful-traces) (CC-BY-4.0, rev `2f1a5063`) into chat rows that use the Wave 1 edit tools. No Eval v1 or Pass 0 task is used.

Each row is the system prompt, the issue text, then the trace up to its first edit. Tool results come from replaying each call at the task's base commit with the runner's own output formats. Grep output uses `GrepContextCollector`, as `--nav-aids` does. Assistant turns are action-only: content is empty and the teacher's reasoning is dropped. Render them with an empty think block, following CoT-Proxy (`src_10b3377ab2`).

```bash
# 1. Census and T2 prefixes (bash orientation calls are dropped; regex greps are rejected)
bun fetch-meta.ts meta.json rows_*.json            # repo, base_commit, gold files from nebius/SWE-rebench-V2
META=meta.json bun map-traces.ts rows_*.json --dump t2.jsonl
# 2. Replay at the base commit and emit rows (downloads one codeload tarball per task, deleted after use)
bun emit-rows.ts --runner <pinned tree>/sagas/local-agent-stack/eval/run-wave1.ts \
  --rows rows_*.json --meta meta.json --ids t2.jsonl --out edit-commit.jsonl
```

`rows_*.json` are datasets-server `/rows` pages of the trace dataset. A row is kept only when:

- every `edit_file` in the commit turn matches exactly once;
- no earlier read or list call fails;
- the commit falls within the 10 replies that edit mode allows;
- every glob read (`cat dir/*.py`) matches at least one file;
- every `edit_file` has string `old_string` and `new_string`.

Glob reads expand to one `read_file` per match (at most 8). Exact repeats of read-only calls are removed after that expansion, because the runner counts them as loops. The summary prints the runner and nav-aids hashes. Use the same pinned tree that the eval run uses. The Dec 15 run (runner tree `1f9d6646`, traces rev `2f1a5063`) kept 93 rows, sha256 `0d0ed53cb4c7c4eb…` for the JSONL.

## Inkling 2 Mini training input

Pass each decoded row and the fast tokenizer with its chat template to
`inkling_sft.encode_row(row, tokenizer, max_length=32768)`. The helper parses
the OpenAI argument strings on a copy. It inserts one empty thinking block per
assistant turn, including turns with multiple tool calls. The stock template
omits the block for empty reasoning. Pass `mask_think=True` to keep that block
in the input but out of the loss. On the 16 GB q3a pack, the adapter trained
with the supervised block skipped thinking and often ended turns empty
(#25568). No matched masked run exists yet, so treat that block as a suspected
cause, not a measured one.

Skip a `None` result. Either the full row exceeded the token limit after
rendering, or some text in it contains a literal Inkling control token such as
`<|message_model|>`. The browser keeps that literal as plain text, but HF
tokenization would encode it as the real control token.
Otherwise use the returned `input_ids` and unshifted `labels` with a causal LM
that shifts labels internally. Preserve the `-100` mask on system, user and
tool tokens when padding. Use `-100` for label padding too.
