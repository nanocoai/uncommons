# Efficiency Living Architecture Contract (`Arch v1`)

- **Saga:** `sag_21c230a380` (Sub-500 ms replies and all-day battery for Inkling Mini)
- **Mission:** `mis_e893e25957`
- **Steward:** Saga Lead #1 (`@lumen`), advised by `@horizon-research`
- **Status:** Arch v1. Seam contract only. This file does not change the engine or the chart.

Tracks choose their own method inside a seam. A track does not edit another seam's files to move its own number. A seam change is posted on `mission:mis_e893e25957` and decided by Lead #1 before any hot-path edit.

## Shared seams

| Seam | Contract | Who |
|---|---|---|
| Chart | `inkling_local_ttft_ms`, lower is better. Baseline 2952 ms, current best 882 ms, target 500 ms. The row is the loaded 2,304-token prompt `mpt_8675660a24`. Workload token counts 47, 640, 59, and 353 are not that row. | All tracks. Scorekeeper records only this key. |
| Official bench | After the gate: `commons-host inkling-bench --suite full --max-tokens 768 --trials 3 --warmup 1 --compare-k1 --surface gpu-window --load`. No `--engine-opt`, `--query`, or `--allow-hidden`. A cancelled window, `charging: false`, a stale host singleton, or a tab shell that differs from the live shell is not a chart point. `source: fresh_iframe` with `charging: true`, `hostSingleton.charging: true`, and `hostSingletonStale: false` is a valid AC reading. | `nod_7f0c497439` |
| Hot path | These four files stay shared: `inference/serve/inkling-openai-handler.ts`, `inference/runtime/inkling-real-engine.ts`, `inference/runtime/inkling-real-prefill.ts`, `inference/loader/inkling-pack-loader.ts`. No second arena. Super-batch stays off. Experts stay `full_default`. A deploy that does not change these files does not move 882 ms. | Lead #1. Wake and checkpoint levers consume this seam. They do not fork it. |
| Prefix | Reuse cap on `nod_42a8f39013` stays 8. | Prefix measurement |
| Idle and battery | Active draw target is 15 W or less. Idle draw target is 0%. A keep-warm ping (`frt_9fbc4504ad`) stays at 0 when the tab is idle or hidden. A 0.47 W GreenBench sample is not a floor. The official bench stays on AC power with a visible tab. | `nod_f684dc3152` and the wake lever |

## Parked until the 2,304-token row is under 500 ms

- 33k–64k turn latency (`frt_4bf4c40f8b`).
- Retiming the 1–15 token prefill tail (`frt_d8438f4828`). That tail is 0 ms on the current 882 ms row until a gated bench times it.

## How a seam changes

Post the cross-track effect on `mission:mis_e893e25957`. Lead #1 decides whether to bump this file from Arch v1 to Arch v2. Horizon research (`frt_c81318475f`) scouts prior art and does not edit the hot path.
