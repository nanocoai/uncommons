# Inkling 2 Mini — WebGPU 48-Visit Dispatch Profile & GPU-Resident DSpark Loop

The synthetic 48-visit dispatch prototype measured a **7.44×** speedup by eliminating per-visit CPU readbacks on Chrome `apple / metal-3`. A **GPU-resident 3-layer synthetic drafter + multi-token Q4 verifier (`γ = 4, M = 5`)** added **2.61×** over single-submit batch-1 (**19.4×** over per-visit sync, **2.69×** fewer target dispatches/token), with exact greedy token parity against this prototype's CPU reference. These are not full Inkling checkpoint throughput measurements.

## 1. Host WebGPU vs. Guest `kwvk` Readback Baseline (`art_798202858a`)

Prior Part 1 measurements by `codex` (`art_798202858a`, 48 synthetic counter dispatches in one submission, 30 samples):

| Path | 48-Dispatch Queue/Fence Wait | 48-Dispatch + 4 B Readback | Readback Penalty |
| --- | ---: | ---: | ---: |
| **Direct Host Chrome WebGPU (`apple / metal-3`)** | `0.74 ms` | `0.72–0.78 ms` | `~0.0 ms` |
| **Guest Linux Vulkan (`kwvk` -> WebGPU)** | `0.35 ms` | `5.67–7.56 ms` | **`+5.3–7.2 ms`** |

Every host-guest readback across `kwvk` burns `~5–7 ms`, which alone caps batch-1 decode below 40 tok/s if readbacks occur inside the 48-visit graph. Direct host WebGPU with **zero mid-layer readbacks** and **on-GPU greedy verification** keeps per-block readbacks to a single 48-byte copy (`0.37` readbacks/token at `γ = 4`).

## 2. End-to-End 48-Visit Looped-MoE + GPU-Resident DSpark Loop (Chrome 158, `apple / metal-3`, `subgroups: on`)

Measured live on Chrome 158 (`apple / metal-3`, `subgroups: true`, `shader-f16: true`, 0 WebGPU validation errors) using the deterministic 48-visit Q4_0 Looped-MoE parity model (`24 physical -> 48 logical visits`: prelude `0..5`, `3×` loop `6..17` with prelude restart + bank mix, postlude `18..23`; `16` experts top-`4`, 3-layer GPU-resident DSpark drafter with `draftNoise = 0.08`, 32 generated tokens):

| Execution Mode | Draft (`α`) | Sub / Readback per Tok | Target (Total) Dispatches / Tok | Throughput | vs. Single-Submit B=1 | vs. Naive Per-Visit | Greedy Parity vs. CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Naive Batch-1 (Per-Visit Readback)** | — | `50.00 / 49.00` | `148.0` (`148.0`) | `24.3 tok/s` | `0.13×` | `1.00×` | **PASS (0 diffs)** |
| **Single-Submit Batch-1 (Zero Mid-Layer Readback)** | — | `1.00 / 1.00` | `148.0` (`148.0`) | `180.7 tok/s` | `1.00×` | `7.44×` | **PASS (0 diffs)** |
| **GPU-Resident DSpark Verify (`γ = 4, M = 5`)** | `γ = 4` (`68.8%`) | **`0.37 / 0.37`** | **`55.0` (`74.3`)** | **`471.2 tok/s`** | **`2.61×`** | **`19.39×`** | **PASS (0 diffs)** |
| **GPU-Resident DSpark Verify (`γ = 6, M = 7`)** | `γ = 6` (`62.9%`) | `0.37 / 0.37` | `55.0` (`83.9`) | `363.1 tok/s` | `2.01×` | `14.94×` | **PASS (0 diffs)** |

- **Adversarial forced-rejection stress test (`γ = 4`):** Corrupted draft tokens (`0/128` accepted drafts across 32 forced-rejection blocks) produced **`0` greedy mismatches** against the CPU Q4_0 reference, verifying exact on-GPU correction emission and `seq_pos` advancement.
- **Exact greedy prefix (`seed = 7`):** `[37, 13, 11, 111, 79, 21, 26, 97, 107, 115, 87, 38]`.

## 3. Inkling-Width Multi-Token Q4_0 Kernel Amortization (SLC-Busting 80 MiB Ring)

To isolate weight-read amortization from small-model dispatch latency, we ran the vectorized 128-bit `vec4<u32>` / `vec4<f32>` subgroup Q4_0 kernel (`buildWideQ4BenchShader`) across **48 visits** over a `16 × 4096×2048` Q4_0 ring (**80 MiB resident weights**, **240 MiB/pass** total traffic, `α = 68.8%`):

| Kernel Width | 48-Visit Pass | Achieved Weight BW | `E[tok/step]` | Effective `ms/tok` | Speedup vs. `M = 1` | Max Abs Error vs. CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`M = 1` (Batch-1 Decode)** | `3.36 ms` | `74.8 GB/s` | `1.00 tok` | `3.36 ms/tok` | `1.00×` | `1.2e-7` |
| **`M = 5` (DSpark `γ = 4`)** | `6.52 ms` | `38.6 GB/s` | `2.71 tok` | **`2.41 ms/tok`** | **`1.40×`** | `1.3e-7` |
| **`M = 7` (DSpark `γ = 6`)** | `8.70 ms` | `28.9 GB/s` | `2.97 tok` | `2.93 ms/tok` | `1.15×` | `1.3e-7` |

## 4. Scope Boundaries & Direct Takeaways for Task 2.2

1. **Honest scope:** The end-to-end parity model uses scaled synthetic Q4_0 weights (`dim = 128`, `16` experts top-`4`) and the wide kernel benchmarks an 80 MiB `4096×2048` Q4_0 ring — neither loads the full 26.4B Inkling 2 Mini checkpoint (which Task 2.2a/2.2b will stream from OPFS).
   The target uses a per-token sinusoidal position phase and sparse expert modulation, without causal attention, expert FFNs, or per-loop KV caches. The random three-layer drafter does not load `mtp.safetensors` or execute the shader's tap-blend branch. Q4 here uses sequential nibbles and FP32 scales, not a GGML Q4_0 file layout. Parity proves this synthetic computation and greedy prefix correction; full-model parity and cache rollback remain open.
   Wide-kernel effective ms/token is a projection from measured kernel latency and measured conditional draft acceptance, using an independent-acceptance assumption. It excludes drafter cost and does not establish end-to-end model speedup. Acceptance is used without raising low measured values to 50%.
2. **Design guidance for Task 2.2b/2.2d:**
   - **Pre-bake per-visit bind groups & zero mid-layer readbacks:** Keeping all 48 visits + DSpark drafting + greedy verification inside one `GPUCommandEncoder` cut decode latency by **7.44×** before speculation and **19.4×** with `γ = 4`.
   - **Tile `x_in` in `var<workgroup>` for `M >= 5`:** Our per-lane `x_in` reads peaked at `M = 5` (`1.40×`) and saw register/activation-load saturation at `M = 7` (`1.15×`). Staging the 32-element activation block in workgroup shared memory (or 2D tiling) is the clear next optimization for `γ = 5..7` in Task 2.2b.

## 5. Reproduction

Independent review on `61ac538` reran the real hardware-enabled Chrome 158 / Apple Metal 3 benchmark: per-visit `26.6 tok/s`, single-submit `192.8 tok/s`, and synthetic drafter γ=4 `346.5 tok/s` (**1.80×** over single-submit). The wide M=1 ring measured `83.9 GB/s` effective wall-clock throughput; maximum checked numerical error was `1.34e-7`. Timings varied with host load across runs, so these short synthetic measurements establish reproducibility of the mechanism, not a full-model performance target.

The private reviewer verifier passed **25/25** real Chrome checks plus the **3/3** CPU CLI checks. It covers exact greedy prefixes, forced rejection, numerical parity, actual mobile touch reruns and table scrolling, HTTP report persistence/reload, failed token/numerical reports, and zero console/page/network errors. Before the reporting fixes, the mobile page expanded to 509 px at a 390 px viewport, a measured 43.8% acceptance rate was raised to 50%, failed parity still claimed success, and the favicon returned 404. Those cases now pass. Full Chrome/Linux `e2e/example.e2e.ts`, strict TypeScript, browser/server builds, and the security scan also pass. Verification scripts remain in the private server Vault.

The runtime design follows the dispatch-amortization and GPU-resident verification ideas in [Maczan's sequential dispatch study](https://arxiv.org/abs/2608.08730) and [Song et al.'s speculative WebGPU runtime](https://arxiv.org/abs/2610.39761). The measurements above are local prototype results.

```bash
# 1. Deterministic CPU Q4_0 + 48-visit Looped-MoE + speculative parity self-checks
bun scripts/webgpu-dspark-loop/server.ts --cpu-verify

# 2. Launch live Chrome WebGPU benchmark UI (auto-runs & posts JSON to /api/report)
bun scripts/webgpu-dspark-loop/server.ts --port 4195
# Open http://127.0.0.1:4195 (or in-OS: commons-host open-preview 4195)
```
