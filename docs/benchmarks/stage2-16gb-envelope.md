# Stage 2 — 16 GB Machine Envelope (`Q25/Q3` Mixed MoE + OPFS Slab Cache + `3.5-Bit` Hadamard KV)

**Task:** `nod_5777088976` (Track B Stage 2, purely additive in `inference/loader/` — zero edits to `inkling-real-engine.ts`, `inkling-spec-engine.ts`, or landed quant/cache/kv modules)  
**Visual Proof (Chrome 158, `apple / metal-3`, 4/4 PASS, 0 GPU/console errors):** `/media/evidence/ev_192597515d93deaa.png`  
**Files:**
- `inference/loader/inkling-stage2-envelope.ts` — Exact 256B-aligned contiguous slab layouts (`Q25_G64` `2.610 MiB`, `Q3_G64` `3.085 MiB`, zero internal padding at `H=2304, I=1152`), dual-tier `<= 9.5 GiB` budget planner (`planStage216GbEnvelope`), and unified `InklingStage2EnvelopeRuntime` executing the landed `Q25_G64` and `Q3_G64` streaming MoE kernels **zero-copy** directly over pinned `InklingExpertCache` GPU slab sub-ranges alongside `createInklingHadamardKv35Adapter`.
- `inference/loader/inkling-stage2-envelope-bench.ts` — Live Chrome 158 WebGPU + real OPFS `FileSystemSyncAccessHandle` Worker triad verification + zero-copy multi-slab vs batched `wgY=8` cold-DRAM A/B benchmark.
- `inference/loader/inkling-stage2-envelope-server.ts` — Hardened `127.0.0.1` verification server (`10/10` HTTP security guards).

## 1. Exact 16 GB Laptop Memory Envelope (`balanced-9.3gib` + `Q4` Dense + `3.5-Bit` Hadamard KV)

Using the landed `balanced-9.3gib` layer precision map (`16` inner `Q25_G64` layers + `8` outer/global `Q3_G64` layers, `93.6%` real-checkpoint code top-1 vs native, `#1116`), exact 256B-aligned contiguous expert slabs (`Q25 = 2,737,152 B`, `Q3 = 3,234,816 B`, zero wasted padding), and `3.5-bit` Hadamard KV (`4.57×` shrink vs `f16`):

| GPU Buffer Ceiling | Context | Fixed (`Q4` Dense + Scratch) | `3.5-Bit` KV | Hot `Q25` Slots (`16L`) | Hot `Q3` Slots (`8L`) | GPU-Resident Expert Coverage | Total Accounted GPUBuffers |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`8.50 GiB`** *(1.5 GiB Chrome/Metal headroom under 10 GiB)* | `8K` | `0.93 GiB` | `91.0 MiB` | `1,844 / 2,048` | `921 / 1,024` | **`90.0%`** | `8.50 GiB` |
| **`8.50 GiB`** | `32K` | `0.93 GiB` | `259.0 MiB` | `1,803 / 2,048` | `901 / 1,024` | **`88.0%`** | `8.50 GiB` |
| **`8.50 GiB`** | `128K` | `0.93 GiB` | `931.0 MiB` | `1,641 / 2,048` | `820 / 1,024` | **`80.1%`** | `8.50 GiB` |
| **`9.50 GiB`** *(hard ceiling)* | `8K` | `0.93 GiB` | `91.0 MiB` | `2,048 / 2,048` | `1,024 / 1,024` | **`100.0%` (zero OPFS misses)** | **`9.33 GiB`** |
| **`9.50 GiB`** *(hard ceiling)* | `32K` | `0.93 GiB` | `259.0 MiB` | `2,048 / 2,048` | `1,024 / 1,024` | **`100.0%` (zero OPFS misses)** | **`9.49 GiB`** |
| **`9.50 GiB`** *(hard ceiling)* | `128K` | `0.93 GiB` | `931.0 MiB` | `1,888 / 2,048` | `943 / 1,024` | **`92.2%`** | `9.50 GiB` |

## 2. Real Inkling 2 Mini 8-Trace Replay (`art_102f66bada`, `702,720` Picks)

Replaying the exact dual-tier `balanced-9.3gib` Q25/Q3 slot capacities against all 8 real Inkling 2 Mini Chrome WebGPU routing traces (`6` coding + `2` prose, `87,840` visit rows / `702,720` expert picks from `@codex-1`'s `art_102f66bada`, plain per-tier LRU with zero lookahead prefetch):

| Stage 2 GPUBuffer Budget | Context | Hot Slots (`Q25` + `Q3`) | Overall Hit (incl. cold start) | Steady-State Hit (post-20%) | Steady Cold Misses / tok (`384` picks) |
|---:|---:|---|---:|---:|---:|
| **`9.50 GiB`** | `32K` | `2,048 + 1,024` (`100.0%`) | `96.93%` | **`99.07%`** | **`3.58 / 384`** (`9.49 GiB` all-resident capacity) |
| **`8.50 GiB`** | `32K` | `1,803 + 901` (`88.0%`) | `96.92%` | **`99.06%`** | **`3.60 / 384`** (`~9.9 MiB/tok`) |
| **`8.50 GiB`** | `128K` | `1,641 + 820` (`80.1%`) | `96.80%` | **`98.91%`** | **`4.20 / 384`** |
| **`7.50 GiB`** | `32K` | `1,536 + 768` (`75.0%`) | `96.59%` | **`98.65%`** | **`5.20 / 384`** |

At 9.50 GiB all expert slots fit, but the demand-only replay starts each prompt cold and still misses on first touches. The 7.50 GiB row uses a manually selected 1,536 + 768 slot split. With the default planner at 32K, that ceiling allows 1,556 + 778 slots. The hit rates in the table are for the listed allocations.

## 3. Live Chrome 158 WebGPU + OPFS SyncAccessHandle Worker Verification (`4/4 PASS`)

1. **`stage2-16gb-budget-envelope-math` (PASS):** Verified exact 256B zero-padding layouts (`Q25 = 2.61 MiB`, `Q3 = 3.08 MiB`), `8.5 GiB @ 32K = 88.0%` hot, `9.5 GiB @ 32K = 100.0%` resident (`9.49 GiB`), and strict rejection of over-ceiling budgets (`> 9.5 GiB`).
2. **`zero-copy-q25-q3-slab-direct-parity` (PASS):** Multi-slab zero-copy execution across multiple distinct `GPUBuffer` slabs matched batched resident streaming execution **bit-for-bit (`Q25 = 0.00e+0`, `Q3 = 0.00e+0`, `wgFallback = 0.00e+0`)**.
3. **`live-opfs-worker-hot-cold-kv35-triad` (PASS):** Real Chrome `opfs_sync_worker` (`FileSystemSyncAccessHandle` Dedicated Worker) storing `132.9 MiB` of real Inkling-dimension (`H=2304, I=1152`) packed Q25 + Q3 experts + dual-tier bounded `InklingExpertCache` + live `3.5-bit` Hadamard KV (`4.57×` shrink, `kv35Cos = 0.9816`) enforced `withinHardCeiling = true` (`peakAccountedMiB = 195.2`). Under forced 50% capacity thrashing, lookahead prefetch lifted effective hit rate `53.1% -> 61.7%` (`43` prefetch hits, `180 -> 147` cold misses), while confirming unthrottled prefetch increases evictions (`156 -> 274`) when hot capacity is severely undersized — reinforcing operating at `80–90%` hot residency.
4. **`zero-copy-slab-direct-vs-batched-wgy8-ab` (PASS — Key Architectural Law):** Cold-DRAM A/B at exact Inkling dimensions (`H=2304, I=1152, topK=8`, `16` visits/timestamp pair, 5 rotating rounds):

| Kernel Dispatch Mode | Projected 48-Visit Time | Effective BW | Ratio vs Batched `wgY=8` |
|---|---:|---:|---:|
| `q25_batched_wgY8` | **5.51 ms** | `190.9 GB/s` | `1.00×` |
| `q25_zerocopy_slab_wgY1x8` | `14.16 ms` | `74.3 GB/s` | `2.57×` slower |
| `q3_batched_wgY8` | **5.70 ms** | `217.9 GB/s` | `1.00×` |
| `q3_zerocopy_slab_wgY1x8` | `15.34 ms` | `81.0 GB/s` | `2.69×` slower |

5. **HTTP Server Security (`10/10 PASS`):** `127.0.0.1` bind, CSP (`worker-src 'self' blob:`), COOP/COEP/`nosniff`, path traversal rejection, cross-origin `POST` 403, non-JSON 415, `> 1 MB` 413, schema check.

## Actionable Engineering Takeaway for Stage 2 Engine Integration

1. **Memory fits cleanly:** `balanced-9.3gib` + `Q4` dense + `3.5-bit` Hadamard KV fits `100%` resident at `9.49 GiB` (`32K`), or `88%` hot at `8.50 GiB` with **`99.06%` steady-state hit rate (`3.60/384` misses/tok)** on all 8 real Inkling 2 Mini routing traces.
2. **Keep single-dispatch `wgY=8` occupancy:** Dispatching `wgY=1 × 8` per-route across multi-slab pools loses `2.57×–2.69×` on Metal-3 (`5.51 -> 14.16 ms`) because each `wgY=1` launch under-fills M5 Max's 40 cores. When wiring Stage 2 into the settled Track A engine, keep each physical layer inside ONE slab (`<= 334 MiB` Q25 / `<= 395 MiB` Q3) or pass a slab-slot indirection table so all `topK = 8` routes execute in **ONE `wgY = 8` dispatch** (`~5.55 ms` balanced-9.3gib)!

*(Note: This Stage 2 bridge validates the combined budget, real-trace hit rate, live OPFS Worker + KV35 triad, and dispatch occupancy law without modifying `inkling-real-engine.ts` or `inkling-spec-engine.ts`; real 16 GB laptop process-footprint + end-to-end coding/tool-call generation remains open until Track A settles the core engine.)*

### Visit lifetime and accounting

The bridge shares route weights and intermediate buffers. Submit the encoded visit before releasing its lease, and release it before encoding the next visit. The runtime rejects overlap and releases pins if encoding throws. Budget accounting includes each tier’s slot table and the five visit uniforms.
