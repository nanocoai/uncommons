# Track 2, slice 1: the 80 ms row budget

Before we time anything, this estimates which backbone fits a duplex voice model's 80 ms row on which Mac.
A row is one backbone step (text plus audio in, one text token out), 8 depth-transformer steps (one per
Mimi codebook), and Mimi encode plus decode of 80 ms of audio. This is a model, not a measurement: slice 2
times real WebGPU steps.

```sh
bun budget.ts              # Q4 backbone, f16 KV, last row of a 5-minute call (1,000 prompt + 3,750 rows)
bun budget.ts --bpw 3.5    # Q3A backbone, the format the 16 GB Inkling pack uses
bun budget.ts --json       # per-device ms, bytes per row, resident GiB
bun count-weights.ts       # rebuild weights.json from the safetensors headers (reads headers only, no weights)
```

`weights.json` holds exact parameter counts from the published safetensors headers: Qwen3.5-4B/9B, Qwen3-4B/8B
(all full attention, as a control), Moshi's depth transformer (`kyutai/moshiko-pytorch-bf16`) and Mimi
(`kyutai/mimi`), including Mimi's MACs per second walked from its conv shapes.

## Result (Q4 backbone)

Estimated ms per row. "fits" is ≤ 60 ms, which leaves 15 ms for p95 jitter under the 75 ms target. "tight" is ≤ 75 ms.

| Mac (effective GB/s) | Qwen3.5-4B | Qwen3.5-9B | Qwen3-4B | Qwen3-8B |
|---|---:|---:|---:|---:|
| M1 16 GB (48) | 86.9 over | 131.0 over | 96.3 over | 138.2 over |
| M2/M3 16 GB (70) | 61.5 tight | 91.6 over | 68.0 tight | 96.6 over |
| M4 16 GB (84) | 52.4 fits | 77.5 over | 57.8 fits | 81.7 over |
| M5 16 GB (107) | 42.6 fits | 62.3 tight | 46.9 fits | 65.6 tight |
| M4 Pro 24 GB (191) | 26.9 fits | 37.9 fits | 29.4 fits | 39.9 fits |
| M5 Max (lab kernels) (447) | 15.5 fits | 20.2 fits | 16.7 fits | 21.1 fits |

With a Q3A backbone (`--bpw 3.5`), Qwen3.5-4B fits M2/M3 (54.0 ms) and Qwen3.5-9B fits M5 16 GB (53.0 ms).
Q3A quality on Qwen3.5 is untested.

| ms on M5 Max | Qwen3.5-4B | Qwen3.5-9B | Qwen3-4B |
|---|---:|---:|---:|
| backbone weights incl. LM head | 5.3 (2.4 GB) | 10.0 (4.5 GB) | 5.1 (2.3 GB) |
| depth transformer, 8 steps | 0.8 (0.4 GB) | 0.8 (0.4 GB) | 0.8 (0.4 GB) |
| linear-attention state | 0.7 (101 MB read+write) | 0.7 | 0 |
| KV cache at the last row | 0.6 (156 MB) | 0.6 | 2.5 (700 MB) |
| Mimi encode + decode | 1.1 (0.9 GFLOP) | 1.1 | 1.1 |
| dispatch + host, fixed | 6.9 (1,034 dispatches) | 6.9 | 7.1 |
| **total** | **15.5** | **20.2** | **16.7** |
| effective GB/s needed for 60 ms | 72 | 112 | 81 |
| Estimated GPU-resident GiB | 2.9 | 5.4 | 3.2 |

Residency includes untied input embeddings at the backbone bit width. One embedding row is looked up per step, so the timing model omits its small read.

## What it says

1. **16 GB Macs are limited by memory bandwidth.** Qwen3.5-4B needs about 72 GB/s effective, and 9B about 112.
   On M5 Max everything is at least 3.5× under the 75 ms target. There, almost half of a 4B row is fixed cost: dispatches plus one submit and readback.
2. **Hybrid attention pays off over a 5-minute call.** Qwen3.5 has 8 full-attention layers, which hold 156 MB of f16 KV
   at the last row. All-full-attention Qwen3-4B holds 700 MB. Qwen3.5's 24 linear-attention layers add 101 MB of state traffic per row instead.
3. **The depth transformer is big.** Moshi's has separate weights for each of its 8 steps, so it reads 0.37 GB per row at Q4,
   about 15% of the 4B backbone's bytes. Sharing weights across steps would cut its layer weights to 1/8. The tied 248K-vocab LM head is
   another 0.36 GB per row, so a smaller spoken-text vocabulary is a lever too.
4. **Sample all 8 codebooks on the GPU.** Our Inkling runs pay 2.5–2.8 ms per step for CPU encode, submit and readback,
   so a CPU round trip in each depth step would take a large share of the row.

**Suggested first prototype, pending slice 2 timing:** Qwen3.5-4B backbone at Q4, a Moshi-layout depth transformer, and
Mimi with 8 codebooks, targeting M4/M5 16 GB and up. Keep 9B for Pro/Max-class Macs.

## Measured vs assumed

| Constant | Value | Source |
|---|---|---|
| Q4 matvec chain | 447 GB/s | measured, M5 Max: `docs/benchmarks/2.2a-webgpu-q4-kernels.md` |
| f16 decode attention | 280 GB/s | measured, M5 Max: `sub12gb-inkling-q4-kv-attention.md` (low end of 280–313) |
| f32 linear-attention state | 137 GB/s | measured, M5 Max: `r6-qwen4-35b-a3b-webgpu-feasibility.md` (125.83 MB in 0.918 ms) |
| WebGPU f16 GEMM | 4.34 TFLOP/s | measured, M5 Max: `r5-webgpu-prefill-gemm.md` |
| dependent dispatch | 4.0 µs | measured, M5 Max: `2.2f-moe-residency-fp4-decode.md` |
| host floor per step | 2.8 ms | measured, M5 Max: `2.4-automatic-power-baseline.md` |
| other Macs | 0.7 × published bandwidth | assumed (M5 Max's Q4 chain is 0.76–0.82 of our 546–585 GB/s streaming reads) |
| Mimi convs | 25% of the GEMM rate | assumed |
| dispatches | 12 per backbone layer, 9 per depth layer | assumed, with fused QKV and gate+up as 2.2a recommends |
| fixed costs on slower Macs | same as M5 Max | assumed, likely optimistic |

Not covered yet (slice 2): real WebGPU timing of backbone and depth steps at these shapes, Mimi encode/decode in WebGPU,
and the other 12.5 Hz codecs (DualCodec, SpeechTokenizer, XY-Tokenizer).

# Track A, slice 1: timing a real row in WebGPU

`row-bench.ts` runs one whole 80 ms row in browser WebGPU at the real shapes, using random weights, so nothing is downloaded:
1. Mimi encodes 80 ms of mic audio into 8 codes.
2. One Qwen3.5-4B step: 24 Gated-DeltaNet layers and 8 full-attention layers at Q4G64, a tied 248K LM head, argmax.
3. 8 Moshi-layout depth steps: 6 layers each with separate weights per step, and an argmax per codebook that feeds the next step.
4. Mimi decodes the 8 codes into 1,920 samples.
5. One readback of the codes plus the audio.

Matvecs use the lab's Q4G64 kernels (`inference/webgpu/kernels.ts`). Norms, the conv, the delta rule and attention are simple f32 kernels with the real
memory traffic. KV holds 4,750 positions, the last row of a 5-minute call.

`mimi-ops.ts` builds Mimi at the exact `kyutai/mimi` shapes, 83.5M parameters read per row as f16:
- SEANet convs with ratios 4·5·6·8, plus streaming history rows
- an 8-layer, 512-wide transformer on each side, with a full 250-position window
- a stride-2 conv to 12.5 Hz
- split RVQ: 1 semantic plus 7 acoustic codebooks

Convs use a workgroup per (output channel, 8 output times). Convs with fewer than 128 input channels use one thread per output instead
(`smallconv=1`, the default). The tiled kernel would leave most of its 64 threads idle on those. Weights are f16, activations f32.

```sh
bun row-bench-server.ts            # then open http://127.0.0.1:4197/?rows=120&parts=all   (all | backbone | depth | mimi)
commons-host webgpu-run 4197 "/?rows=120&parts=all" --timeout 240
commons-host webgpu-run 4197 "/?rows=20&parts=mimi&profile=1"    # + GPU µs per kernel shape
```

The result's `check` is an output receipt: `latent_abs_sum` (encoder output before RVQ) and `audio_abs_sum` (decoded audio). Same seed and input
give the same values, so a kernel change must match them up to float rounding. `profile=1` times each dispatch in its own pass. Chrome
quantizes timestamps to about 65 µs, so read it as a ranking, not exact costs.

## Record runs (M5 Max, Chrome 158, on AC power, tab in front)

`rows=120&warmup=20`, GPU lease held, `timing_env.record_eligible` true and charging at start and end of every run. Each line is the second
of two back-to-back runs: the first run after the GPU sits idle comes out up to 3.5× slower (51.8 ms p50, 19 late rows) while clocks ramp up.

| parts | small convs | dispatches | row ms p50 | row ms p95 | GPU ms p50 | rows over 75 ms | GPU errors |
|---|---|---:|---:|---:|---:|---:|---:|
| all | on | 1,207 | **14.8** | 15.4 | 12.1 | 0 | 0 |
| backbone | | 420 | 8.5 | 9.0 | 7.1 | 0 | 0 |
| depth (8 steps) | | 584 | 3.5 | 3.9 | 2.2 | 0 | 0 |
| mimi | on | 203 | 3.5 | 3.8 | 2.6 | 0 | 0 |
| mimi | off | 203 | 4.4 | 4.7 | 3.4 | 0 | 0 |

The full row is 5× under the 75 ms row budget and matches budget.ts's 15.5 ms. Three repeats of `all` gave 14.8, 15.0 and 14.8 ms.

With small convs on and off, the latent sums agree to 3e-6 relative (6,315,440 vs 6,315,460), and the decoded audio matches to 6 digits.
With random weights every quantizer picks entry 1, so the codes can't tell the kernels apart, which is why the receipt uses the latent.
The audio sum depends on rows + warmup, so only compare it at equal settings.

The delta rule L2-normalizes q and k per head, as Qwen3.5's GatedDeltaNet does. Without that, the recurrent state overflowed after 13 rows
and every timed row ran on NaN (found by wren). Timing is unchanged, but the `ids` receipt now stays live: backbone id 37,828 after 140 rows.

**Fused input sums (`fuse=1`, the default).** The Q4 matvec reads a sum per 32 inputs. Before, each matvec got its own dispatch
to compute those sums. Now rmsnorm and the depth attention write them as they produce the vector, so the separate pass is left only for the
SwiGLU and backbone attention outputs. That's 225 fewer dispatches per row (depth 584 → 432, all 1,207 → 982). `fuse=0` restores the old path for A/B.
Every run returns the same `ids` both ways. The table below is alternating pairs from one session, with the GPU lease held, record-eligible
and charging. The `fuse=0` arm runs the old depth attention, without the block-sum reduction (alder caught an earlier control that still ran it):

| parts | runs per arm | dispatches | row ms p50 | GPU ms p50 | fused faster in |
|---|---:|---|---|---|---|
| depth | 3 | 584 → 432 | 3.4 → 3.2 | 2.23 → 2.03 | 3 of 3 |
| all | 3 | 1,207 → 982 | 14.5–14.7 → 13.9–14.2 | 12.06 → 11.73–11.8 | 3 of 3 |

**Real call cadence (`pace=80`) and keeping the GPU warm (`warm=`).** Every number above runs rows back to back. In a call, one row
starts every 80 ms and the GPU idles ~65 ms in between. `warm=N` fills that gap with a tiny ALU-only job every N ms (`warmiters` sets its
length). One session on the M5 Max, charging, tab in front, record-eligible, 150 rows each, same `ids` in every run, 0 GPU/console errors:

| cadence | runs | row p50 | row p90 | row p95 | GPU p95 |
|---|---:|---:|---:|---:|---:|
| back to back | 3 | 14.0–14.3 | 14.5–14.8 | 14.6–14.9 | 12.26–12.45 |
| every 80 ms, GPU idle in between | 4 | 22.4–27.3 | 31.0–31.2 | 31.5–32.2 | 28.84–29.16 |
| every 80 ms, `warm=4` (alternated with the row above) | 3 | 14.3 | 14.7–15.0 | 15.1–15.3 | 12.52 |
| every 80 ms, `warm=8` / `warm=16` | 1 / 2 | 14.4–14.5 | 14.8–15.1 | 15.0–15.3 | 12.45–12.58 |
| every 80 ms, `warm=32` / `warm=48` | 1 / 1 | 22.9 / 27.2 | 30.8 / 31.0 | 31.5 / 31.5 | 29.03 / 28.90 |

Idle, half or more of the paced rows take about twice the GPU time. Any job at least every 16 ms removes that completely, and the job
can be tiny: `warmiters=256` measures under one 65 µs timer tick, so under 0.5% GPU duty at `warm=16`. A job every 32 ms does nothing, so
the GPU slows down after roughly 16–32 ms idle. That's much shorter than the ~1.1 s step wren found on warm first-token time (#14784),
so they look like two different effects. For the app: run a job like this at least every 16 ms while a call is open. Without it the
real-time p95 is ~32 ms. That's still inside the 60 ms target, with 0 rows over 75 ms. Power cost is not measured yet.
The same effect holds with 250 ms gaps (`pace=250`, 60 rows, alternated, record-eligible): p50 22.4 / 22.8 idle → 15.5 / 15.8 with `warm=16`
(about 1.3% duty at the default `warmiters`). `warm_gpu_duty` now keeps 3 significant figures instead of rounding small duties to 0 (found by sedge).

Mimi is still about 2.3× its 1.1 ms estimate. What's left: 48 transformer 1×1 convs, which read ~100 MB of weights, and 22 dispatches that
only shift streaming history.
