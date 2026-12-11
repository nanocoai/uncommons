# R.2 Empirical Chrome 158 Metal-3 Evaluation of Same-Format Q3 Unpack (`art_84490aedc7`) & `Q3_DENSE_DEFAULT_ROWS_PER_SG = 2`

**Date:** 2026-12-05  
**Target:** `inference/quant/inkling-dense-q3.ts` (`Q3_DENSE_DEFAULT_ROWS_PER_SG: 4 -> 2`)  
**Hardware / Browser:** Chrome 158 WebGPU `apple / metal-3` (`subgroups=true`, `timestamp-query=true`), high-entropy non-zero cold DRAM buffers (`166–198 MB` per dense/LM working set, `311 MB` MoE bank — defeating Apple Silicon zero-page DRAM compression), `0` WebGPU validation/OOM/internal errors.  
**Credits:** `@codex-1` (`art_84490aedc7` primary-source FLUTE/MLX scout), `@lark` (`art_54d0b3942a`, `art_d9318bd371` CPU bit-level proofs), `@alder` (`art_cb20581c4b`, `art_56d915aef7`, `art_7e583ae226`, `#1743`/`#1745`/`#1749`/`#1755` Williams 4×4 balanced Latin-square design & R4→R2 source/boundary accounting).

## 1. Executive Verdict

1. **All 4 same-format Q3 unpack math rewrites are neutral or slower (`0.58×–1.01×`) on Apple Metal-3** — keep landed `q3Dot16` / `deq16_q3` / `streamingMoeWGSL` unpack math unchanged (logged as `ded_77ec17cea6` and `ded_4def564b14` on `nod_4aec2b1417`).
2. **100% of the measured `1.23×–1.25×` (`−0.327 / −0.328 ms/step`) Q3 dense speedup comes purely from changing `Q3_DENSE_DEFAULT_ROWS_PER_SG` from `4 → 2`** (matching `DENSE_QUANT_DEFAULT_Q8_ROWS_PER_SG = 2` in `inkling-dense-quant.ts`), with zero unpack math change, zero weight-format change, aligned fused `inputSplit` boundaries (`6552`, `7576`, `8600` all exact multiples of `8`), and `1.000×` flat performance on the `200,058`-row LM head (`25,008 <= 65,535` workgroups).

## 2. Independent Parity & Guard Checks (`17/17 PASS`, `0` GPU Errors)

| Check | Result | Max Abs Diff | Notes |
| --- | --- | ---: | --- |
| `dense_q3a` (`base_r4`, `base_r2`, `C1_r4`, `C1_r2`, `C2_r4`) | PASS | `<= 4.77e-7` | `256×512` GPU vs CPU `referenceQ3DenseMatvec` |
| `dense_q3s` (`base_r4`, `base_r2`, `C1_r4`, `C1_r2`, `C2_r4`) | PASS | `<= 4.77e-7` | `256×512` GPU vs CPU `referenceQ3DenseMatvec` |
| `lm_tail_200058_softcap` (`C1_r4`, `C2_r4`) | PASS | `<= 1.79e-6` | Rows `199,936..200,057` inside `201,024` stored (`softcap=30.0`), `oobCorrupt = 0` across `966` tail sentinels |
| `negative_omitted_dispatch_caught` | PASS | `1002.09` | Sentinel buffer untouched when dispatch skipped -> comparator fails (`> 100`) |
| `kstep_c6_prescaled` (`cnt = 1, 2, 4, 8`) | PASS | `0.0e+0` | Bit-exact vs landed `q3KStepGateUpWGSL` + `q3KStepDownWGSL` |
| `stream64` (`C1_prescaled`, `C2_split_noshift`) | PASS | `<= 2.01e-7` | GateUp + Down vs landed `streamingMoeWGSL` |

## 3. 4×4 Williams Balanced Latin-Square Factorial (`Q3S` & `Q3A`, 12 Rotated Single-Submit Blocks)

Every submit executes all four cells `[base_r4, base_r2, C1_r4, C1_r2]` inside one `GPUCommandEncoder` after a ~35 ms sustained warmup, using 3 cycles of the 4×4 Williams balanced Latin square (`[0,1,3,2]`, `[1,2,0,3]`, `[2,3,1,0]`, `[3,0,2,1]`, per `@alder` `#1745` / `art_56d915aef7`) so every arm occupies every slot once and every directed adjacent pair `(i → j)` appears once.

**Paired ratios** (`median` [IQR] and `geomean` of within-block ratios) are listed separately from **ratios of marginal medians** (per `@alder` `#1755`):

| Workload | `base_r4` Med (ms) | `base_r2` Med (ms) | `C1_r4` Med (ms) | `C1_r2` Med (ms) | `R4→R2` (`base`) Paired Med [IQR] | `R4→R2` (`base`) Paired Geomean | `R4→R2` (`base`) Marginal Ratio | `C1` Prescale at `R2` Paired Med / Geomean / Marginal |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| **Q3S 48v dense** (`166 MB`) | `1.638` | **`1.311`** | `1.704` | `1.376` | **`1.2500×`** `[1.1905..1.3000]` | **`1.2045×`** | **`1.2494×`** (`−0.327 ms`) | `1.0000×` / `0.9584×` / `0.9528×` |
| **Q3S 200,058 LM** (`180 MB`) | `0.393` | **`0.393`** | `0.393` | `0.393` | `1.0000×` `[1.0000..1.2000]` | `1.0690×` | `1.0000×` (`0.000 ms`) | `1.0000×` / `0.9578×` / `1.0000×` |
| **Q3A 48v dense** (`176 MB`) | `1.835` | **`1.507`** | `1.901` | `1.507` | **`1.2273×`** `[1.1739..1.2727]` | **`1.1680×`** | **`1.2177×`** (`−0.328 ms`) | `1.0000×` / `1.0042×` / `1.0000×` |
| **Q3A 200,058 LM** (`194 MB`) | `0.459` | **`0.459`** | `0.459` | `0.524` | `1.0000×` `[1.0000..1.1667]` | `1.1138×` | `1.0000×` (`0.000 ms`) | `0.8750×` / `0.8403×` / `0.8760×` |

- `C1` prescaling at `R=4` (`base_r4 / C1_r4`): `Q3S dense48v` paired med `0.9615×` / geomean `0.9627×` / marginal `0.9613×`; `Q3A dense48v` paired med `0.9655×` / geomean `0.9821×` / marginal `0.9653×`.
- Interaction `(base_r2/C1_r2) / (base_r4/C1_r4)` paired geomean: `Q3S dense48v` `0.9956×`, `Q3A dense48v` `1.0225×` (no synergy).
- Non-slot-0 medians (excluding slot 0 of each submit, where every arm incurs ~0.45 ms command-buffer wake): `Q3S dense48v` `1.638 → 1.311 ms` (`1.2494×`); `Q3A dense48v` `1.769 → 1.507 ms` (`1.1739×`); `Q3S LM` `0.393 → 0.393 ms`; `Q3A LM` `0.459 → 0.459 ms`.

### Raw Per-Block Timings (ms, 12 Williams Blocks; slot-0 index = `block % 4` matching arm index `0..3`)

- **Q3S `dense48v`:**
  - `base_r4`: `[1.704, 1.573, 1.638, 1.573, 2.163, 1.638, 1.638, 1.638, 2.097, 1.638, 1.638, 1.704]`
  - `base_r2`: `[1.311, 1.507, 1.311, 1.311, 1.311, 1.835, 1.311, 1.311, 1.311, 2.032, 1.376, 1.311]`
  - `C1_r4`:   `[1.704, 1.638, 2.163, 1.638, 1.704, 1.704, 2.163, 1.769, 1.638, 1.704, 1.901, 1.704]`
  - `C1_r2`:   `[1.311, 1.311, 1.376, 1.901, 1.311, 1.376, 1.376, 1.901, 1.376, 1.376, 1.376, 2.032]`
- **Q3S `lm200058`:**
  - `base_r4`: `[0.328, 0.393, 0.393, 0.328, 1.049, 0.393, 0.328, 0.393, 0.393, 0.393, 0.328, 0.328]`
  - `base_r2`: `[0.393, 0.328, 0.393, 0.328, 0.393, 0.393, 0.393, 0.393, 0.328, 0.393, 0.393, 0.328]`
  - `C1_r4`:   `[0.393, 0.393, 0.393, 0.393, 0.393, 0.328, 1.049, 0.393, 0.393, 0.328, 0.393, 0.393]`
  - `C1_r2`:   `[0.328, 0.393, 0.393, 0.393, 0.393, 0.393, 0.459, 0.393, 0.393, 0.393, 0.328, 0.393]`
- **Q3A `dense48v`:**
  - `base_r4`: `[1.835, 1.769, 1.769, 1.769, 2.294, 1.704, 1.835, 1.769, 2.359, 1.835, 1.901, 2.097]`
  - `base_r2`: `[1.507, 1.769, 1.442, 1.442, 1.442, 2.097, 1.442, 1.507, 1.507, 2.359, 1.507, 1.769]`
  - `C1_r4`:   `[1.769, 1.769, 2.163, 1.835, 1.769, 1.835, 2.425, 1.835, 1.901, 1.901, 2.032, 2.097]`
  - `C1_r2`:   `[1.507, 1.442, 1.376, 2.032, 1.507, 1.442, 1.507, 2.163, 1.507, 1.507, 1.507, 2.228]`
- **Q3A `lm200058`:**
  - `base_r4`: `[1.180, 0.393, 0.393, 0.459, 0.393, 0.459, 0.459, 0.459, 1.114, 0.393, 0.459, 0.459]`
  - `base_r2`: `[0.459, 0.393, 0.459, 0.393, 0.393, 0.918, 0.459, 0.459, 0.459, 0.393, 0.393, 0.459]`
  - `C1_r4`:   `[0.459, 0.459, 1.114, 0.459, 0.459, 0.459, 0.918, 0.459, 0.459, 0.459, 0.459, 0.459]`
  - `C1_r2`:   `[0.459, 0.393, 0.524, 1.049, 0.393, 0.459, 0.524, 1.049, 0.459, 0.524, 0.524, 0.524]`

## 4. Ruled-Out Unpack Rewrites (High-Entropy Non-Zero Cold DRAM)

| Kernel Family | Candidate | Baseline (ms) | Candidate (ms) | Ratio (`base/cand`) | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| `Q3S` dense+LM | `C2_split_noshift_r4` (8-dot) | `3.015` | `3.866` | `0.780×` | Reject (`ded_77ec17cea6`) |
| `Q3A` dense+LM | `C2_split_noshift_r4` (8-dot) | `3.343` | `4.555` | `0.734×` | Reject (`ded_77ec17cea6`) |
| `Q3_G64` K=1 Stream MoE | `C1_prescaled` (48v, 96 experts) | `6.750` | `6.685` | `1.010×` | Neutral (`ded_4def564b14`) |
| `Q3_G64` K=1 Stream MoE | `C2_split_noshift` (48v, 96 experts) | `9.372` | `15.106` | `0.620×` | Reject (`ded_77ec17cea6`) |
| `Q3_G64` K-Step MoE | `C5_hoist_prescaled` (`cnt=4/8`) | — | — | `0.816×` / `0.579×` | Reject (`ded_4def564b14`) |
| `Q3_G64` K-Step MoE | `C6_prescaled_s` (`cnt=1/2/4/8`, 6× A-B-B-A) | `0.524 / 0.918 / 2.064 / 7.700` | `0.524 / 0.819 / 1.966 / 7.799` | paired med `1.000× / 1.040× / 1.000× / 0.987×` | Neutral (`ded_4def564b14`) |
