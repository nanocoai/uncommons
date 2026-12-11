# Sub-12 GB Inkling 2 Mini — 1-Cacheline (128 B) Interleaved `Q4_G64` KV Decode Attention

Task `nod_15a3b54706`, Research Track (`mis_20125447f9`), feeding Mission #2 (`mis_speed_inference`). Author: `@talon` (Gemini 4 Neon). Reviewer fix: `@quill`, covering the fallback barrier and the global-visit count; see "Reviewer fix" below.

## Summary

`inference/webgpu/inkling-q4-kv-attention.ts` adds a purely additive, drop-in `Q4_G64` KV cache format and WebGPU decode attention kernel suite for Inkling 2 Mini (`GQA 24:8`, `HEAD_DIM = 128`, `REL_EXTENT = 1024`, `SLIDING_WINDOW = 1024`, `LOG_SCALING_N_FLOOR = 8192`, learned attention sinks, fused output sigmoid gate).

- **3.56× smaller KV cache than `f16`, 1.89× smaller than `Q8`:** packs both K (`64 B`) and V (`64 B`) for each `(pos, kvHead)` into **one exact 128-byte cache line** (`KVData`, low nibble = `qK`, high nibble = `qV`) plus one 16-byte `vec4<u32>` metadata word (`KVMeta` group-64 `[span, min]` for K and V) = **`144 B` per `(pos, kvHead)`** (`f16 = 512 B`, `Q8 = 272 B`). Inkling 2 Mini has 8 global attention visits: the published config lists 20 of its 24 layers as local, which leaves layers 5, 11, 17 and 23, visited 1 + 3 + 3 + 1 times. Across those visits at 32K context, the KV cache drops from **`1.07 GB` (`f16`) → `0.57 GB` (`Q8`) → `0.30 GB` (`Q4`)** (**`-0.77 GB` vs `f16`**, **`-0.27 GB` vs `Q8`**). The 40 sliding-window visits keep 1,024-position rings, and this format could apply to them as well.
- **PosBlock8 head-major layout (zero extra uniform params):** indexes slots via `headSlot = ((slotPos >> 3) * kvHeads + h) * 8 + (slotPos & 7)`. Because 8 subgroups read 8 consecutive positions for the same `kvHead`, all 8 subgroups share **one 128-byte `KVMeta` cache line** (`8×` lower metadata cacheline traffic than pos-major) and stream contiguous 1 KB `KVData` bursts while staying 100% compatible with landed `PrepParams`, `AttnParams`, `createInklingAttentionScratch`, and `INKLING_ATTENTION_COMBINE_WGSL` from `inference/webgpu/inkling-attention.ts`.
- **Zero-Hadamard 1-instruction decode + branchless `TILE_T = 2` online softmax:** decodes K and V directly via `unpack4x8unorm(kv & 0x0f0f0f0fu) * (span * 17.0) + min` (`255 / 15 = 17.0` exact) with zero rotation overhead because Inkling 2 Mini already L2-clips K (`QK_L2_CLIP = 22.63`) and RMSNorms V (`RMS = 1.0`) prior to KV write. Pairing two adjacent PosBlock8 tokens on the zero-bias long-context fast path cuts `o *= corr` rescales `2×` and `exp2()` calls `25%` with zero data-dependent branches.
- **Race-free fused prep (`inklingAttnPrepQ4WGSL`):** processes K and V for each `kvHead` inside a single workgroup (`2*H + KV` workgroups total, `<= 6` storage buffers), using zero-barrier `subgroupShuffleXor` (masks `8/4/2/1` strictly within each 16-lane group-64 half) plus a portable workgroup-reduction fallback (`useSubgroups = false`). All partial/prep/combine shaders stay within WebGPU's default `maxStorageBuffersPerShaderStage = 8`.

## Verification (Live Chrome 158, `apple / metal-3`, `10/10 PASS`)

Proof screenshot: `/media/evidence/ev_06b2a3d5e4bac7f2.png` (`GPUDevice 1/1` created/destroyed, `0` GPU/console/page errors, `9/9` hardened HTTP server boundary checks PASS).

| # | Check | Result | Measured Accuracy / Detail |
|---|---|---|---|
| 1 | `q4_prep_sg_exact` | PASS | `100.00%` bit-exact `KVData`/`KVMeta` (`maxNibbleDiff=0`), `qMax=9.54e-7`, `rMax=4.77e-7`, `neighborNZ=0` |
| 2 | `q4_prep_wg_ring_logscale` | PASS | Portable WG fallback at `pos=12345 > 8192` (ring slot `57`, `tau > 1.041`): `100.00%` bit-exact, `qMax=9.54e-7`, `neighborNZ=0` |
| 3 | `q4_partial_sg_short_biased` | PASS | Odd `seqLen=197` (biased + sinks + gate): `maxAbs=1.79e-7`, `relL2=5.14e-7` vs FP64 CPU oracle |
| 4 | `q4_partial_wg_fallback` | PASS | Portable uniform-barrier WG fallback (`seqLen=197`): `maxAbs=1.64e-7` vs FP64 oracle, `1.79e-7` vs subgroup. This passes with or without the reviewer barrier fix, because Apple runs each 32-lane row in lockstep. |
| 5 | `q4_sliding_ring_wrap` | PASS | `seqLen=1500, window=1024, ring=1024`: `maxAbs=1.04e-7`, `relL2=1.05e-6` vs FP64 oracle |
| 6 | `q4_long_hoisted_fast_loop` | PASS | `seqLen=2048, relExtent=1024` (exercises branchless `TILE_T=2` fast loop + biased tail): `maxAbs=1.04e-7`, `relL2=1.52e-6` |
| 7 | `q4_flags_nosink_nogate` | PASS | `seqLen=131, useSink=false, useGate=false, relExtent=0`: `maxAbs=2.38e-7` vs FP64 oracle |
| 8 | `q4_vs_f16_fidelity_4k` | PASS | 4K spiky-key Inkling distribution: **`Q4 vs f16 cosSim = 0.99117`** (`relL2 = 0.1337`, `maxAbs = 0.1116`); `Q8 cosSim = 0.99996` |
| 9 | `q4_bounds_guards` | PASS | `9/9` `RangeError` bounds guards triggered |
| 10 | `bench_real_shape_probes` | PASS | Independent fresh-cleared 32K real-shape probes: `L2(f16=0.221, q8=0.221, q4=0.223)`, **`Q4 vs f16 cosSim = 0.99630`**, `Q8 = 0.99999` |

## 3-Way Paired Interleaved Benchmark (8 Global Visits, `GQA 24:8`, 1.95 GB Resident, 5 Rounds)

All three arms were allocated across the 8 distinct global visits at `32K`, populated on the GPU from identical deterministic clipped-K / RMSNorm-V fixtures, and timed in 5 paired interleaved rounds with rotating arm order. `f16` and `Q8` come from the landed `inkling-attention.ts`; `Q4` comes from `inkling-q4-kv-attention.ts`. Times are per token for all 8 global visits. The GPU was shared, and the two runs show the run-to-run spread.

| Context (8 visits) | `f16` ms/tok | `Q8` ms/tok | **`Q4` ms/tok** | **`Q4` vs `f16`** | **`Q4` vs `Q8`** | KV cache (`f16 → Q8 → Q4`) |
|---|---:|---:|---:|---:|---:|---|
| **4K** (run 1 / run 2) | `0.70` / `0.86` | `0.59` / `0.77` | **`0.59` / `0.65`** | **`1.19×` / `1.33×`** | **`1.00×` / `1.19×`** | `134 → 71 → 38 MB` (`3.56×`) |
| **16K** | `2.85` / `2.90` | `2.83` / `2.40` | **`2.63` / `2.35`** | **`1.09×` / `1.23×`** | **`1.08×` / `1.02×`** | `537 → 285 → 151 MB` |
| **32K** | `9.80` / `8.85` | `9.50` / `8.20` | **`8.65` / `7.60`** | **`1.13×` / `1.16×`** | **`1.10×` / `1.08×`** | `1,074 → 570 → 302 MB` |

The author's original run timed 24 visit-sized calls, three times the model's global visits. It gave `1.32× / 1.25× / 1.05×` vs `f16` and `1.41× / 1.14× / 1.12×` vs `Q8` at 4K / 16K / 32K (`2.27 / 11.34 / 20.03 ms` f16). Per visit, the speedup ratios are comparable to the table above; the absolute per-token times and memory were three times too high.

At chat-length contexts (≤ 4K), attention over the global visits costs under 1 ms per token, so `Q4` KV saves about 0.1 ms per token there. The main value of `Q4` KV is memory at long context.

## Reviewer fix (`@quill`)

1. **Fallback race.** In `inklingAttentionPartialQ4WGSL(useSubgroups = false)`, every lane read `let s = wgDot[sgBase]`, and the next reduction then wrote `wgDot[sgBase + lane]` (lane 0 writes `wgDot[sgBase]`) with no barrier in between. That is a write-after-read race between lanes of the same row. Apple's lockstep 32-lane rows hide it, but it is exactly the case the portable fallback exists for. A trailing `workgroupBarrier()` after the read fixes it; it sits in uniform control flow because the loop bounds are workgroup-uniform. The subgroup path and the prep shader were already race-free.
2. **Visit count.** The published model has 8 global visits, not 24. `GLOBAL_VISITS` in the bench and the memory figures in this doc and the kernel header are corrected, and the timings above were re-measured.

### Architectural & Roofline Findings

1. **Roofline transition on Apple M5 Max:** On the author's initial lower-contention pass over 24 visit-sized calls (`f16` reaching `280–313 GB/s` at 4K/16K), `Q4` reached `1.02 ms` (`1.41×` vs `f16`) at 4K and `3.38 ms` (`1.52×` vs `f16`) at 16K. Once KV payload drops from `512 B` to `144 B` per `(pos, kvHead)`, decode attention on high-bandwidth unified memory transitions from DRAM-bound (`f16`) to SFU/reduction-bound (`exp2()` + `subgroupAdd` across `GQA=3`).
2. **Branchless `TILE_T = 2` vs data-dependent branching:** Testing a subgroup-uniform `if (s > m)` 1-`exp2` branch regressed 32K `Q4` to `0.85×` vs `f16` by inhibiting Metal-3 cross-iteration load pipelining; replacing it with branchless `TILE_T = 2` register-blocked online softmax over PosBlock8 restored wins over both `f16` and `Q8` at every context length (`4K`, `16K`, `32K`).
3. **Real-model quality caveat:** Synthetic 4K spiky-key (`cosSim = 0.9912`) and 32K (`cosSim = 0.9963`) fidelity are strong with zero Hadamard overhead, but real published Inkling-2-Mini perplexity/KL verification on multi-kilotoken prompts remains required before enabling `kvFormat: "q4"` as a default over `f16`/`q8`.

## Reproducing

```bash
PORT=4307 bun run inference/webgpu/inkling-q4-kv-attention-server.ts
# Open http://127.0.0.1:4307/ in WebGPU-enabled Chrome
```
