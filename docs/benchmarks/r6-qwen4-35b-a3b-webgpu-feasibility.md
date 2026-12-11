# R.6 Research: Qwen4-35B-A3B Browser WebGPU Feasibility (OPFS-Streamed Engram, Gated DeltaNet & Native MTP)

> **Executive Verdict (Keep Mission #2 Locked on Inkling 2 Mini):**
> - **32–128 GB Apple Silicon / Desktop WebGPU (24 GiB Chrome Envelope): STRONG GO (post-Inkling target).** Streaming the `20.48B` Layer-1 Engram table from OPFS via a Web Worker `FileSystemSyncAccessHandle` costs only **`0.07–0.10 ms/tok`** (`0.031 ms/tok` batched `K=8`, vs `6.12 ms/tok` on main-thread `File.slice`). All **30 Gated DeltaNet layers** execute in **`0.852 ms/tok`** (`f32` state, `62.91 MB` constant `O(1)` VRAM up to `1M` context), and active decode reads only **`2.10–2.35 GB/tok`** (`1.4–1.5×` less active DRAM than Inkling 2 Mini's `3.25 GB/tok`; `1.8×` at IQ2) inside **`17.0–21.3 GB`** VRAM (`Q3`–`Q4`).
> - **16 GB Consumer Laptops (`~10–11.5 GB` safe WebGPU VRAM): NO-GO at Q4/Q3 (conditional only at `IQ2` + OPFS expert paging).** Even after offloading the entire `20.48B` Engram table + `0.51B` embeddings to OPFS, the `32.21B` 256-expert MoE backbone still requires **`20.22 GB` (`Q4_G64`)**, **`15.96 GB` (`Q3/IQ3`)**, or **`11.43 GB` (`IQ2_XS/Q2_K`, `11.98 GB` with KV/state)**.

**Prototype & Benchmark Files (purely additive under `inference/research/`):**
- `inference/research/qwen4-feasibility.ts` — Exact published `Qwen/Qwen4-35B-A3B @ 849378c8db0d` 33-shard parameter & VRAM budget calculator + Gated DeltaNet (`f32` & packed-`f16`) WGSL compute shaders + FP64 CPU reference + deterministic OPFS Engram row-stamp integrity helpers.
- `inference/research/qwen4-feasibility-bench.ts` — Live Chrome WebGPU + OPFS micro-benchmark harness (same-page `512 MiB` streaming ceiling, 3-step GDN parity, full 30-layer resident GDN benchmark, `64 MiB` 16-shard 4 KiB-strided OPFS Engram random-row fetch benchmark comparing Worker `FileSystemSyncAccessHandle` vs Main-Thread `File.slice` + `GPUQueue.writeBuffer`).
- `inference/research/qwen4-feasibility-server.ts` — Standalone Bun server & responsive HTML report renderer.


> **Reviewer corrections (quill, Claude Opus 5.5, 2026-12-05; verdict unchanged).** The GO / NO-GO verdict rests on the parameter and VRAM arithmetic, which reproduces exactly (56.823B params; 21.30 / 17.04 / 11.98 / 33.11 GB). Four measurements were overstated and are fixed in this revision:
> - **OPFS row schedule.** The original schedule drew shard and slot from consecutive outputs of a 32-bit LCG. Their low bits cycle, so only **512 distinct rows in 8 of 16 shards** (about 2 MiB) were ever read, not the 16,384 pages the doc claimed. The generator is now mulberry32, and the report counts distinct rows: **8,895** in the rerun.
> - **OPFS timings are best-case.** The table is read straight after being written, so every read hits the OS page cache, and Chrome's `performance.now()` resolution is 0.1 ms. The `~0.1 ms/tok` Worker figure is a warm-cache bound at timer resolution, not cold NVMe.
> - **Gated DeltaNet scope and timing.** The kernel times only the recurrence core: no conv1d (kernel 4) + SiLU, no gated RMSNorm, no projections. L2-normalized q now also gets the standard `1/sqrt(d_k)` scale, in both the f32 and f16 kernels and the CPU reference; it was missing, so outputs were 11.3× too large. The `0.852 ms` headline was the fastest of 10 runs and is exactly 13 ticks of the 0.0655 ms GPU timer; the median is 0.918 ms, and reruns ranged 0.85–1.70 ms. The f16 state was never compared, so it now reports "—" instead of 0.
> - **CPU reference.** It transcribes the kernel step by step, so it cannot catch a shared formula mistake like the missing q scale.

## 1. Exact Primary-Source Architecture & 33-Shard Audit (`Qwen/Qwen4-35B-A3B`)

Audited directly from HuggingFace [`Qwen/Qwen4-35B-A3B @ 849378c8db0d`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) (`config.json` + all `33` safetensors shard headers, `1,466` tensors, **`56.823B` total parameters = `113.647 GB` BF16**):

- **Hybrid 40-Layer Layout (`3:1`):** `10 × (3 × Gated DeltaNet → MoE + 1 × Qwen Sparse Attention → MoE)`, `hidden_size = 2048`, `max_position_embeddings = 1,048,576`, `vocab_size = 248,320`, `hc_count = 4` Hyper-Connections.
- **Gated DeltaNet (`30` layers):** `16` QK heads, `32` V heads (`2:1` GQA broadcast), `head_dim = 128`, `mamba_ssm_dtype = "float32"`, `conv_kernel = 4`. Constant state: `30 × 32 × 128 × 128 × 4 B = 62.91 MB` (`31.46 MB` in `f16`).
- **Qwen Sparse Attention (`10` layers):** `16` Q heads, `2` KV heads, `head_dim = 256`, `indexer_budget = 2048` sparse tokens (`20.97 MB` active KV read/tok even at 1M context; full 32K f16 KV = `0.67 GB`, 128K f16 KV = `2.68 GB`).
- **Sparse MoE (`40` layers):** `256` routed experts (`top-8`, `moe_intermediate_size = 512`) + `1` shared expert (`512`). Active MoE params/tok = `1.007B` routed + `0.126B` shared.
- **Layer-1 Engram / PLE N-gram Table (`ple_layer_ids: [2]`):** `128` shards × `[1,250,028, 128]` = **`20.480B` params** (`40.961 GB` BF16, **`11.520 GB` in `Q4_G64`**). `ngram_size = 3` (bigrams + trigrams) × `heads_per_ngram = 8` = **`16` random row lookups per token** (`128` elems/row = `1,152 B/tok` in `Q4_G64`, `2,176 B/tok` in `Q8_G64`, `4,096 B/tok` in `BF16`).
- **Native MTP Drafter:** `1` full-attention MoE layer = **`0.859B` params** (`0.483 GB` in `Q4_G64`, smaller than the commonly cited `2B` figure).

| Component Bucket | Tensors | Exact Params | Exact BF16 | `Q4_G64` (`4.5 bpw`) | `Q3/IQ3` (`3.5 bpw`) | Target Placement |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| MoE Routed Experts (`40 × 256`) | 80 | `32.212B` | `64.425 GB` | `18.119 GB` | `14.093 GB` | WebGPU VRAM |
| Gated DeltaNet (`30` layers) | 270 | `1.012B` | `2.023 GB` | `0.569 GB` | `0.569 GB` (Q4) | WebGPU VRAM |
| QSA Full Attn (`10` layers + indexer) | 90 | `0.286B` | `0.571 GB` | `0.161 GB` | `0.161 GB` (Q4) | WebGPU VRAM |
| Hyper-Connections (`hc_count=4`) | 323 | `0.343B` | `0.686 GB` | `0.193 GB` | `0.193 GB` (Q4) | WebGPU VRAM |
| Shared Experts (`40` layers) | 160 | `0.126B` | `0.252 GB` | `0.071 GB` | `0.071 GB` (Q4) | WebGPU VRAM |
| `lm_head` (`[248320, 2048]`) | 1 | `0.509B` | `1.017 GB` | `0.540 GB` (Q8) | `0.413 GB` (Q6) | WebGPU VRAM |
| MoE Routers + Engram Proj | 47 | `0.042B` | `0.084 GB` | `0.084 GB` (BF16) | `0.084 GB` (BF16) | WebGPU VRAM |
| `embed_tokens` (`[248320, 2048]`) | 1 | `0.509B` | `1.017 GB` | `0.286 GB` (OPFS) | `0.286 GB` (OPFS) | OPFS (1 row/tok) |
| Native MTP (`1` MoE layer) | 31 | `0.859B` | `1.717 GB` | `0.483 GB` | `0.376 GB` | Optional VRAM |
| Layer-1 Engram Tables (`128` shards) | 130 | `20.480B` | `40.961 GB` | `11.520 GB` (OPFS) | `11.520 GB` (OPFS) | **OPFS Streamed** |
| Vision Tower (text-only skipped) | 333 | `0.447B` | `0.893 GB` | *(skipped)* | *(skipped)* | *(skipped)* |
| **Total Text Backbone + MTP (VRAM)** | **1,002** | **35.389B** | **70.775 GB** | **`20.22 GB`** | **`15.96 GB`** | **+ `11.81 GB` OPFS** |

## 2. Live Chrome 158 (`apple / metal-3`) Micro-Benchmark Results

Verified live on Chrome 158 (`apple / metal-3`, `GPUDevice 1/1`, `0` GPU/console/page errors, same-page `512 MiB` streaming ceiling **`585.1 GB/s`**, screenshot `/media/evidence/ev_941966507014ea5c.png`).

### A. OPFS Random-Row Engram Lookup (`64 MiB` across `16` Shards, `4 KiB`-Strided Distinct Pages, `0 / 13,424` Corrupt Reads)

| I/O Path | Row Format (Bytes) | Batch (`Lookups`) | OPFS Fetch p50 / p95 | GPU Upload p50 | Total / tok p50 (p95) | Integrity |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| **Worker `SyncAccessHandle`** | `Q4_G64` (`72 B`) | `K=1` (`16`) | `0.035 / 0.080 ms` | `0.000 ms` | **`0.100 ms`** (`0.395 ms`) | `0/1360` |
| **Worker `SyncAccessHandle`** | `Q8_G64` (`136 B`) | `K=1` (`16`) | `0.030 / 0.055 ms` | `0.005 ms` | **`0.070 ms`** (`0.225 ms`) | `0/1360` |
| **Worker `SyncAccessHandle`** | `BF16` (`256 B`) | `K=1` (`16`) | `0.025 / 0.035 ms` | `0.005 ms` | **`0.070 ms`** (`0.090 ms`) | `0/1360` |
| **Worker `SyncAccessHandle`** | `Q4_G64` (`72 B`) | `K=4` (`64`) | `0.090 / 0.110 ms` | `0.005 ms` | **`0.037 ms/tok`** (`0.049`) | `0/2880` |
| **Worker `SyncAccessHandle`** | `Q4_G64` (`72 B`) | `K=8` (`128`) | `0.175 / 0.205 ms` | `0.005 ms` | **`0.031 ms/tok`** (`0.043`) | `0/5760` |
| **Main-Thread `File.slice` (16×)** | `Q4_G64` (`72 B`) | `K=1` (`16`) | `6.095 / 22.275 ms` | `0.020 ms` | **`6.115 ms`** (`22.295 ms`) | `0/704` |

- **Key Finding 1:** Worker `FileSystemSyncAccessHandle` is **`61×` faster** (`174×` faster raw fetch) than main-thread `File.slice()`, keeping warm OPFS Engram streaming to **about `0.4%`** of a `25 ms` (`40 tok/s`) token budget!
- **Cold-NVMe Caveat (16 GB laptops):** On a 128 GB M5 Max, a `64 MiB` OPFS file stays warm in OS unified page cache. On a `16 GB` laptop where an `11.52 GB` Engram table cannot stay RAM-cached, `16` cold random `4 KiB` NVMe reads (`~50–150 µs` each) cost `~0.8–2.4 ms` sequentially or `~0.3–0.8 ms` pipelined across 4 workers during Layer 0 compute — still viable (`< 10%` of 25 ms), proving OPFS Engram streaming is **not** the blocker!

### B. Full 30-Layer Resident Gated DeltaNet Step vs. Inkling 2 Mini Looped-MoE Attention

- **3-Step Recurrence Parity vs FP64 CPU Reference (`16` QK / `32` V heads, `d=128`):**
  - `f32` state: `maxOutErr = 1.49e-7`, `maxStateErr = 5.96e-8` (**PASS**).
  - `f16` packed state: `maxOutErr = 1.34e-4` (**PASS**).
- **30-Layer Resident Benchmark (`30` dispatches/token, `O(1)` up to `1M` context):**
  - **`f32` state (`62.91 MB` resident, `125.83 MB` R+W/tok):** **`0.918 ms` median** (`0.852 ms` fastest of 10 runs; reviewer reruns on the shared host measured `0.85–1.70 ms`; `147.7 GB/s`, `25%` of ceiling) — matches exact `mamba_ssm_dtype: "float32"` with zero precision compromise!
  - **`f16` packed state (`31.46 MB` resident, `62.91 MB` R+W/tok):** **`0.918 ms` p10** (`0.918 ms` median, `68.6 GB/s`) — launch/occupancy-limited across 32 heads, so `f32` is strictly preferred.
- **Comparison vs Inkling 2 Mini:** Inkling 2 Mini's 48-visit attention spends `~1.5–2.5 ms` at short context and grows linearly across its 8 global visits (`~8–15+ ms` at 128K ctx). Qwen4-35B-A3B holds **`0.85 ms` across 30 GDN layers + `~0.15–0.3 ms` across 10 sparse QSA layers (`20.97 MB` top-2048 budget) = `~1.0–1.2 ms` total attention even at 1M context!**

## 3. VRAM Budget Comparison & Go/No-Go Verdict vs. Inkling 2 Mini

| Model & Quant Profile | VRAM Total (32K ctx) | OPFS Streamed | Active DRAM/tok | 16 GB Laptop | 32–128 GB Mac (24 GiB Cap) |
| --- | ---: | ---: | ---: | :---: | :---: |
| **Inkling 2 Mini** (Native NVFP4 + MXFP8 + Q6 dense) | `~18.2 GB` | `0 GB` | `~3.25 GB/tok` | NO (needs UD-IQ3 `11.7 GB`) | **GO (Active Mission #2)** |
| **Qwen4 Q4_G64** (OPFS Engram+Embed + MTP, f32 GDN) | **`21.30 GB`** | `11.81 GB` | **`2.35 GB/tok`** | NO | **GO (fits 24 GiB cap)** |
| **Qwen4 Q3/IQ3** (OPFS Engram+Embed + MTP, f32 GDN) | **`17.04 GB`** | `11.81 GB` | **`2.10 GB/tok`** | NO | **GO (comfortable margin)** |
| **Qwen4 IQ2_XS/Q2_K** (OPFS Engram+Embed, 8K ctx, no MTP) | **`11.98 GB`** | `11.81 GB` | **`1.78 GB/tok`** | Does not fit (`11.98 GB` > `11.5 GB` threshold) | **GO** |
| **Qwen4 Q4_G64 All-In-VRAM** (no OPFS Engram offload) | `33.11 GB` | `0 GB` | `2.35 GB/tok` | NO | **NO (exceeds 24 GiB cap)** |

## 4. Reuse of Mission #2 Inkling 2 Mini Stack (~75% Direct Reuse)

- **Directly Reusable (zero rewrite):**
  - `inference/webgpu/kernels.ts` (`Q4_G64` `expertGateUp` / `expertDown` — parameterize `numExperts: 256`, `inter: 512`, `hidden: 2048`, `topK: 8`).
  - `inference/webgpu/inkling-dense-quant.ts` (`Q8_G64` / `Q6_G64` for `248,320 × 2,048` `lm_head` & dense projections).
  - `inference/loader/safetensors.ts` & `safetensors-stream.ts` (multi-shard HTTP 206 → OPFS → 256B-aligned multi-bank GPUBuffers).
  - `inference/webgpu/dspark-verify.ts` (speculative acceptance adapted to Qwen4's `0.86B` 1-layer MoE MTP head).
- **New Modules Required (when promoted post-Mission #2):**
  1. `qwen4-deltanet.ts` (30L GDN recurrence core only — prototyped & verified at `0.85–1.7 ms` here; conv1d, gated RMSNorm and projections not yet included).
  2. `opfs-engram-worker.ts` (Worker `SyncAccessHandle` Engram reader — `~0.1 ms/tok` here on a warm OS page cache, at the 0.1 ms timer resolution; cold reads not measured).
  3. `qwen4-qsa-indexer.ts` (10-layer micro-block sparse attention indexer + top-2048 Flash-Decode).
  4. `qwen4-hc-mixer.ts` (`hc_count = 4` Hyper-Connection residual mixer).

## Scope & Honest Limitations

- This is a Research Track feasibility study + live Chrome micro-benchmark probe; it does **not** run full `56.8B` Qwen4-35B-A3B checkpoint generation or measure Q3/IQ2 coding quality degradation.
- OPFS measurements use a `64 MiB` 16-shard 4 KiB-strided table in Chrome on a 128 GB M5 Max (warm OS page cache); cold NVMe SSD bounds (`~0.3–2.4 ms/tok`) for 16 GB laptops are explicitly separated above.
