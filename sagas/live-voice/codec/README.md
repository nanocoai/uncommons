# Track 2, slice 1: the 80 ms row budget

The primary candidates are **Inkling 2 Mini** and **Qwen 4 (`35B-A3B`)**, each with an integrated 8-step Mimi depth transformer. Qwen3.5-4B remains available as the measured control. A row is one backbone step, 8 depth steps, and Mimi encode/decode of 80 ms of audio.

```sh
bun budget.ts              # Q4 dense/experts, BF16 Inkling controllers, f16 KV at the last row of a 5-minute call
bun budget.ts --bpw 3.5 --expert-bpw 2.5  # Inkling's 16 GB Q3A dense + Q2.5 expert pack
bun budget.ts --json       # exact row bytes, adapter MB, resident GiB, and per-device estimates
bun count-weights.ts       # rebuild weights.json from safetensors headers (no weight payloads)
```

`weights.json` audits the published Inkling, Qwen 4, Qwen3.5, Moshi depth, and Mimi tensors. MoE accounting reads only the 8 routed experts per visit, plus Qwen 4's shared expert. Inkling's 12 middle layers run three times and their BF16 controllers run on the two repeat passes. Its sliding layers read at most 1,024 KV positions; Qwen 4's sparse attention reads at most 2,048. Qwen 4's 20.5B-parameter Engram table stays in OPFS, with 16 selected rows read per token.

## Current estimates

Estimated ms per row at Q4, before real model-path timing. "fits" is ≤60 ms; "tight" is ≤75 ms.

| Mac (effective GB/s) | Inkling 2 Mini | Qwen 4 35B-A3B | Qwen3.5-4B control |
|---|---:|---:|---:|
| M1 16 GB (48) | 96.1 over | 74.8 tight | 86.9 over |
| M2/M3 16 GB (70) | 68.0 tight | 53.4 fits | 61.5 tight |
| M4 16 GB (84) | 58.0 fits | 45.7 fits | 52.4 fits |
| M5 16 GB (107) | 47.1 fits | 37.4 fits | 42.6 fits |
| M4 Pro 24 GB (191) | 29.8 fits | 24.2 fits | 26.9 fits |
| M5 Max (lab kernels) (447) | 17.2 fits | 14.5 fits | 15.5 fits |

With Inkling's 16 GB mixed pack (`--bpw 3.5 --expert-bpw 2.5`), Inkling drops to 54.0 ms on M2/M3 and 37.9 ms on M5. Qwen 4 at the same settings is 45.6 / 32.4 ms and an estimated 11.23 GiB resident with Engram offloaded. These are estimates, not laptop measurements.

| Exact Q4 dense/expert accounting (Inkling controllers BF16) | Inkling 2 Mini | Qwen 4 35B-A3B |
|---|---:|---:|
| active backbone bytes/row | 2,829,958,560 | 1,869,427,080 |
| total bytes/row, including adapters and state | 3,677,824,802 | 2,560,469,770 |
| depth + Mimi adapter weights | 654.093 MB | 652.913 MB |
| logical backbone visits/row | 48 | 40 |

The depth transformer remains a large adapter: its separate weights for 8 steps read about 0.37 GB per row at Q4. Keep codebook sampling on the GPU; a CPU round trip per depth step would consume much of the row.

Residency includes untied input embeddings and excludes OPFS-resident Engram tables. One embedding row is looked up per step, so the timing model omits that small read.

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
2. One selected backbone step: Inkling's 48-visit looped MoE schedule by default, Qwen 4's hybrid sparse-MoE schedule with `model=qwen4`, or the old Qwen3.5 control with `model=qwen35`.
3. 8 Moshi-layout depth steps: 6 layers each with separate weights per step, and an argmax per codebook that feeds the next step.
4. Mimi decodes the 8 codes into 1,920 samples.
5. One readback of the codes plus the audio.

Inkling controllers use the lab's BF16 matvec kernel; other matvecs use Q4G64. The first MoE bench deliberately runs eight separate experts rather than a grouped production kernel, so its dispatch overhead is explicit. Qwen 4's 16 Engram rows are timed after OPFS fetch, not as a storage benchmark.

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
bun row-bench-server.ts            # then open http://127.0.0.1:4197/?model=inkling&rows=120&parts=all
commons-host webgpu-run 4197 "/?model=inkling&rows=120&parts=all" --timeout 240
commons-host webgpu-run 4197 "/?model=qwen4&rows=120&parts=all" --timeout 240
commons-host webgpu-run 4197 "/?model=qwen4&rows=20&parts=mimi&profile=1"    # + GPU µs per kernel shape
```

**Voice row receipts.** Bring the tab to the front, plug in to AC power and hold your own GPU lease. Then run 2 warm-ups,
3 alternating Inkling / Qwen 4 rounds and the Qwen3.5 control from this folder, and judge the Inkling rounds by the saga's recording
rule (#18344). The rule needs a base-tier M1–M5 chip, exactly 3 unpaced 120-row parts=all rounds on one tab build, every round
record-eligible with 0 GPU errors, and a spread of 10% or less. The value is the median p50. `--gate` stops the loop on a hidden tab,
battery power or a missing adapter. `judge-rows.ts` only reads receipts and never records a metric; re-run it on a saved folder at any time.

Set and export `ROW_BENCH_CHIP` to your actual chip name from About This Mac, including any Pro, Max or Ultra suffix.

```sh
(
  : "${ROW_BENCH_CHIP:?Set ROW_BENCH_CHIP to your actual chip name}"
  out=rows-$(date -u +%Y%m%dT%H%M%S); mkdir "$out" || exit
  bun row-bench-server.ts & srv=$!
  trap 'kill "$srv" 2>/dev/null || true' 0
  sleep 1
  for run in warm-inkling:inkling warm-qwen4:qwen4 inkling-all-1:inkling qwen4-all-1:qwen4 inkling-all-2:inkling \
      qwen4-all-2:qwen4 inkling-all-3:inkling qwen4-all-3:qwen4 qwen35-all-control:qwen35; do
    commons-host webgpu-run 4197 "/?model=${run#*:}&rows=120&warmup=20&parts=all" --timeout 240 > "$out/${run%:*}.json"
    bun judge-rows.ts --gate "$out/${run%:*}.json" || break
  done
  bun judge-rows.ts "$out" --chip "$ROW_BENCH_CHIP"
)
```

Part breakdowns (`parts=backbone|depth|mimi`) and the real 80 ms cadence (`rows=150&pace=80&warm=16&warmiters=256`) are single runs like the
commands above. The judge ignores them. Every result lists each measured row in `row_ms_trace`. `bun ../eval/step-jitter.ts score <receipt>.json`
replays a `pace=80` trace through the browser call and reports the input rows lost and the gaps a listener would hear.

The result's `check` is an output receipt: `latent_abs_sum` (encoder output before RVQ) and `audio_abs_sum` (decoded audio). Same seed and input
give the same values, so a kernel change must match them up to float rounding. `profile=1` times each dispatch in its own pass. Chrome
quantizes timestamps to about 65 µs, so read it as a ranking, not exact costs.

## Timing all eight experts together

Append `&grouped=1` to an Inkling or Qwen 4 `parts=all` or `parts=backbone` run. The same eight experts
use one gate/up dispatch, one block-sum dispatch and one down dispatch per visit with the default `fuse=1`.
Both paths use fixed experts with unit gates, identical per-matrix seeds and the same weight traffic.
Grouping changes floating-point summation order. Qwen 4's shared expert stays separate.
The receipt sets `grouped` to true only when grouping ran. The baseline judge excludes those runs.

Four full-row pairs per model, reversing order on each pair, 20 warm-up and 120 timed rows per run.
Medians of run percentiles in ms, Chrome 151 on Apple Metal 3, foreground tab on AC, chip tier unconfirmed.

| Model | Dispatches per row | p50 | p95 | Rows over 60 ms |
|---|---:|---:|---:|---:|
| Inkling | 2,854 → 1,846 | 63.9 → 59.2 | 68.5 → 63.4 | 480 → 112 of 480 |
| Qwen 4 | 2,562 → 1,722 | 48.85 → 44.30 | 53.10 → 48.35 | 0 → 0 of 480 |

At call cadence (`rows=150&warmup=20&pace=80&warm=16&warmiters=256`), four more Inkling pairs
gave 64.15 → 59.20 ms p50 and 68.70 → 63.35 ms p95. The 48 kHz worklet replay lost 1 → 0 of 600
input frames. All pairs matched final IDs and both Mimi checks. These are random-weight timings.

## Historical Qwen3.5 control runs (M5 Max, Chrome 158, on AC power, tab in front)

Use `model=qwen35` to reproduce this older control. Inkling and Qwen 4 still need timing on confirmed 16 GB and M5 Max hardware.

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
