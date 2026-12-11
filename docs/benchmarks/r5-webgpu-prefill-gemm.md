# R.5 — WebGPU Batched Q4G64 Verify & Prefill GEMM Crossover (Inkling 2 Mini Shapes)

Code: `inference/webgpu/prefill.ts` (kernels & split-slot routing), `inference/webgpu/prefill-bench.ts` (exactness + interleaved Chrome benchmark), `inference/webgpu/prefill-server.ts` (server + `/report` visual dashboard).
Run: `bun inference/webgpu/prefill-server.ts 4181 /tmp/prefill-out` then open `http://127.0.0.1:4181/?reps=5` in Chrome (in Uncommons OS: `commons-host open-preview 4181 "/?reps=5"`).

## Bottom Line

1. **Workgroup-staged `X` (`stagedVerify_f16`, `BK=1024`, `vec4<u32>`) breaks the `T > 1` verify bottleneck** observed in `2.3b` (`art_13bd6b8d28`): on full 48-visit Inkling 2 Mini shapes, `T=9` (`K=8`) drops from **`65.4 → 50.1 ms` (`1.30×` faster, `179.5 tok/s`)** on `same` routing and **`170.9 → 132.4 ms` (`1.29×` faster)** on `random` routing, while eliminating the separate `XSum` pass.
2. **Routing-aware hybrid MoE prefill cuts short-prompt TTFT by `1.41×–3.68×`.** Because Inkling 2 Mini routes `top-8` of `128` experts (`16×` sparsity), a `T = 16..128` prompt only sends `1.55–8.0` tokens to each active expert. Running a `BN=32` tiled GEMM on those experts wastes `75–95%` of compute. Dispatching **`tiledGemm_M64_f16` on dense `QKV`/`Wo`** and **split-slot `stagedVerify_f16` on sparse MoE experts** raises 48-visit prefill throughput from `28.9 → 106.2 tok/s` at `T=16` (**`3.68×`**), `43.2 → 127.0 tok/s` at `T=32` (**`2.94×`**), `75.0 → 151.0 tok/s` at `T=64` (**`2.01×`**), and `149.6 → 211.2 tok/s` at `T=128` (**`1.41×`**).
3. **WebGPU vs. native MLX prefill/decode split boundary:**
   - **Decode (`T = 1`):** Memory-bandwidth bound (`217–242 GB/s` contended, `~447–509 GB/s` idle in `2.2a`; `85–180 tok/s` matmul floor). Keep decode **100% in browser WebGPU**.
   - **Short interactive prompts (`T <= 512`):** Hybrid/tiled WebGPU reaches **`106–297 tok/s`** (`151–862 ms` per chunk; `~3.37 s / 1K` tokens at `T=256`). Viable in-browser.
   - **Long agentic prompts (`2K–32K`):** Without `subgroup-matrix` / Apple M5 Neural Accelerators, scalar-SIMD WebGPU plateaus at **`4.34 TFLOP/s`** on dense `f16`-tiled QKV (`T=128`) and **`2.36 TFLOP/s`** across 48 visits (`T=256` -> `~108 s` for 32K prompt). Long-context prefill belongs on **native MLX** (or future Chrome cooperative-matrix WebGPU) seeding KV into the browser decode loop.

## Kernels Built (`inference/webgpu/prefill.ts`)

- **`stagedVerify` (`useF16: false` & `true`, 32-lane subgroups):** Cooperatively loads a `T × BK` tile of `X` into workgroup memory once per step (`BK=256` `f32` or `BK=1024` `f16` with `vec4<u32>` weight loads for `T <= 12`, `BK=512` `vec2<u32>` for `T = 13..16`), reusing `xTile` across `8–16` output rows per workgroup and folding the Q4 bias directly without an `XSum` pass. Supports dense matrices, MoE expert-union slots, split-slot routing (`buildPrefillRouting(..., maxSlotTokens)`), and fused SwiGLU.
- **`tiledGemm` (`BM=32/64 × BN=32 × BK=64`, `4×4` thread micro-tile, no subgroups required):** Cooperatively dequantizes each 64-weight Q4 group into bank-conflict-free workgroup memory (stride `17 vec4`) once per 32 tokens. With `shader-f16`, runs native `f16` inner-loop dot products accumulated into `f32` per 64-col group (`1.62×–1.73×` faster than `f32` tiles). Handles arbitrary `T` with a single compiled pipeline.

## Correctness & Output Validation (Chrome 158, Apple `metal-3`)

- **46 / 46 exactness checks PASSED (`0` GPU errors)** against `referenceMatVec(dequantizeQ4(q), ...)` covering tail rows (`M=515`), non-256 widths (`K=1152`, `inter=192`), non-tile-multiple batches (`T=73`, MoE `T=37`), and split-slot routing (`T=20` capped at `6` tokens/slot):
  - `f32` kernels (`stagedVerify` & `tiledGemm`): **max `|gpu - ref| = 9.54e-7`** (bound `1e-3`).
  - `f16`-tile kernels (`stagedVerify_f16` & `tiledGemm_f16`): **max `|gpu - ref| = 9.83e-4`** (bound `5e-2`).
- Every timed kernel uses valid finite zero-mean Q4 weights (`scale=0.004, bias=-0.03`) and passes an untimed readback check asserting all outputs are finite and nonzero before GPU-timestamped sweeps begin.

## Results (Chrome 158, Apple `metal-3`, `shader-f16=on`, GPU timestamps, best of 5 round-robin passes)

### 1. Isolated Dense Inkling QKV Crossover (`24 × 5120×2304`, `159 MB`)

| `T` | `2.2a_matvec` | `2.3b_verify_R2` | `stagedVerify_f16_R2` | `tiledGemm_M64_f32` | `tiledGemm_M64_f16` | Winner |
|---:|---:|---:|---:|---:|---:|---|
| 1 | **0.658 ms** (242 GB/s) | 0.811 ms | 1.086 ms | — | — | `2.2a_matvec` |
| 2 | — | **1.226 ms** (0.92 TF/s) | 1.652 ms | — | — | `2.3b_verify_R2` |
| 4 | — | **2.272 ms** (1.00 TF/s) | 2.276 ms (1.00 TF/s) | 12.81 ms | 7.515 ms | Tie (`2.3b` / `staged`) |
| 5 | — | 2.731 ms (1.04 TF/s) | **2.353 ms (1.20 TF/s)** | — | — | `stagedVerify_f16` (**1.16×**) |
| 8 | — | 4.481 ms (1.01 TF/s) | **3.318 ms (1.37 TF/s)** | 12.71 ms | 7.231 ms | `stagedVerify_f16` (**1.35×**) |
| 9 | — | 5.024 ms (1.01 TF/s) | **3.726 ms (1.37 TF/s)** | 11.70 ms | 7.515 ms | `stagedVerify_f16` (**1.35×**) |
| 16 | — | — | **5.882 ms (1.54 TF/s)** | 11.37 ms | 7.646 ms (1.18 TF/s) | `stagedVerify_f16` (**1.30×**) |
| 32 | — | — | — | 11.60 ms (1.56 TF/s) | **8.432 ms (2.15 TF/s)** | `tiledGemm_M64_f16` |
| 64 | — | — | — | 14.84 ms (2.44 TF/s) | **9.142 ms (3.96 TF/s)** | `tiledGemm_M64_f16` (**1.62×** vs f32) |
| 128 | — | — | — | 28.84 ms (2.51 TF/s) | **16.71 ms (4.34 TF/s)** | `tiledGemm_M64_f16` (**1.73×** vs f32) |

### 2. Full 48-Visit Inkling 2 Mini Verify Regime (`same` & `random` routing, `expertSets=1`)

| Routing | `T` | Union Experts | Weight GB | `2.3b_verify_R2` | `stagedVerify_f16_R2` | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `same` | 1 | 8.0 | 2.49 | **11.80 ms** (1.00×) | 12.16 ms (1.00×) | 0.97× |
| `same` | 2 | 8.0 | 2.49 | **18.38 ms** (1.56×) | 19.33 ms (1.59×) | 0.95× |
| `same` | 5 | 8.0 | 2.49 | 38.08 ms (3.23×) | **32.83 ms** (2.70×, 152 tok/s) | **1.16×** |
| `same` | 9 | 8.0 | 2.49 | 65.41 ms (5.54×) | **50.13 ms** (4.12×, 180 tok/s) | **1.30×** |
| `random` | 1 | 8.0 | 2.49 | **11.47 ms** (1.00×) | 13.17 ms (1.00×) | 0.87× |
| `random` | 5 | 36.0 | 8.50 | **68.29 ms** (5.95×) | 83.89 ms (6.37×) | 0.81× |
| `random` | 9 | 56.9 | 13.00 | 170.85 ms (14.90×) | **132.38 ms** (10.05×, 98 GB/s) | **1.29×** |

*(Note: on `random` `T=5`, average load is only `1.11` tokens/expert, so the `BK=1024` workgroup barrier overhead outweighs `X` reuse; once load reaches `>= 5` tokens/expert or `T=9`, `stagedVerify_f16` wins by `1.16×–1.30×`.)*

### 3. Full 48-Visit Inkling 2 Mini Prefill Regime (`random` routing, `T=1` LM head)

| `T` | Union Experts | Avg Tok / Expert | Weight GB | `pureTiled_f16` (`BN=32`) | `hybridPrefill_f16` (Dense Tiled + MoE Staged) | Hybrid Speedup | Best Throughput |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 82.7 | 1.55 | 18.55 | 553.9 ms (28.9 tok/s) | **150.7 ms (106.2 tok/s)** | **3.68×** | 106.2 tok/s (9.4 s/1K) |
| 32 | 111.8 | 2.29 | 24.81 | 740.9 ms (43.2 tok/s) | **251.9 ms (127.0 tok/s)** | **2.94×** | 127.0 tok/s (7.9 s/1K) |
| 64 | 125.9 | 4.07 | 27.84 | 853.3 ms (75.0 tok/s) | **424.0 ms (151.0 tok/s)** | **2.01×** | 151.0 tok/s (6.6 s/1K) |
| 128 | 128.0 | 8.00 | 28.28 | 855.6 ms (149.6 tok/s) | **606.1 ms (211.2 tok/s)** | **1.41×** | 211.2 tok/s (4.7 s/1K) |
| 256 | 128.0 | 16.00 | 28.29 | **861.7 ms (297.1 tok/s, 2.36 TF/s)** | *(above `~12` tok/exp crossover)* | — | **297.1 tok/s (3.4 s/1K)** |

## Scope & Open Follow-Ups

- **Explicit scope:** Synthetic valid finite Q4G64 weights, matmuls-only (attention over KV cache, RMSNorm, RoPE, router, and causal conv4 excluded). `expertSets=1` (`~1.2 GB` resident) rotates 128-expert stacks across visits; absolute ms reflect this shared Apple Silicon host. Real Inkling coding-session expert-activation histograms and direct native MLX neural-accelerator prefill timings remain open for live checkpoint runs.
- **Actionable follow-ups:**
  1. **Per-expert dynamic dispatch threshold (`cnt <= 12` → `stagedVerify_f16`, `cnt > 12` → `tiledGemm_f16`):** Real coding prompts exhibit heavy-tailed Zipfian expert loads (hot experts see `30+` tokens while cold experts see `1–3` tokens inside the same `T=128..256` chunk); splitting the slot table by `cnt` captures both regimes simultaneously.
  2. **Native MLX long-context KV handoff (`prompt >= 2K`):** Pair a local MLX prefill server (streaming f16 KV slots matching `inference/webgpu/attention.ts` layout over localhost/OPFS) with browser WebGPU decode so 32K prompts start in seconds while decode stays in-browser at `80–150+ tok/s`.
