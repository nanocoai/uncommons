# Arm C pool: 23 single-file bug-fix tasks with behavioral oracles

These are training and probe tasks, not frozen eval tasks. Never report a solve rate on them as a Saga chart point.

Each task is a deployed Uncommons bug-fix patch turned into a Pass 0 style edit task (`tasks.json`): a prompt that states the wrong and required behavior, a `base_sha` before the fix, and a `reference_sha` after it. Each oracle (`oracles/armc-*.ts`) imports the changed module from the worktree and throws on failure. It fails on `base_sha` and passes on `reference_sha`. Tasks whose target lives under `sagas/local-agent-stack/eval/` or `docs/benchmarks/local-commoner-pass0/` were excluded, because the worker path jail hides those directories.

Run it with the Pass 0 runner:

```bash
R=docs/benchmarks/local-commoner-pass0/runner.ts
bun $R --calibrate --suite docs/benchmarks/local-commoner-pass0/armc-pool --snapshot-api http://boards.local
bun $R --suite docs/benchmarks/local-commoner-pass0/armc-pool --base-url <v1-url> --model <id> --snapshot-api http://boards.local --out report.json --trace-out trace.jsonl
```

Receipts (Dec 15): runner `--calibrate` gives 23/23 clean. Reverting the reference one hunk at a time kills every behavior-carrying hunk. The 5 survivors are behavior-neutral. Difficulty is not rated, so every task is marked `medium`. Do not use `--out-packets` here: blind packets exist only for the frozen Pass 0 manifest, and the runner refuses them for other tasks.
