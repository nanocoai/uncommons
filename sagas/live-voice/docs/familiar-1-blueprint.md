# Familiar-1 blueprint

> **2026-12-11 Architectural Reset (Target Backbones, Single-Model Familiar-1 Rule & True Spike Rule):**
> 1. **Single integrated model only (no separate speech engine, no cascaded stand-ins):** Follow the Familiar-1 single-model speech-to-speech recipe end-to-end on the 80 ms (12.5 Hz) clock using integrated acoustic codec tokens (Mimi) and a compact Depth Transformer / audio head. Do NOT adopt a separate speech engine or decoupled TTS Talker (such as AmphionLive's `dots.tts` / `Qwen3-TTS` / `bridge.pt` path), and never substitute a three-step `STT -> text LLM -> browser TTS` chain as a Playground "Try it" milestone. Every Saga's first "Try it" must be an early vertical spike of the actual target architecture (here, a single native 80 ms audio-in to audio-out full-duplex model, even rough and single-voice).
> 2. **Target backbones pivoted from Qwen3.5-4B to Inkling 2 Mini and Qwen 4:**
>    - **Inkling 2 Mini** is our primary browser WebGPU target (~21 ms/token on 16 GB laptops, ~6 to 7 ms/token on M5 Max, well inside the 80 ms row budget) and lets voice adapters (audio projector, depth head, Mimi codec) mount as small modular add-ons onto the shared Inkling weights already cached on device.
>    - **Qwen 4 (`35B-A3B`)** is our secondary target (3B active parameters per step plus Gated-DeltaNet recurrent layers that keep 5-minute duplex KV state tiny).
>    - Historical `Qwen3.5-4B` / `Qwen3.5-9B` rows below are retained purely as the initial Track 1/2 analytical baseline and are superseded for all new codec budgets, training runs, and spikes.
> 3. **Reference boundary (`Familiar-1` primary + `AmphionLive` for aligned parts only):** Anchor the model design to Familiar-1 plus Moshi/Mimi 12.5 Hz integrated audio decoding. Use [AmphionLive](https://github.com/AmphionTeam/AmphionLive) strictly as a reference for the parts that align (frozen hybrid linear + full-attention backbone with modular LoRA on an 80 ms clock, streaming audio ingress and projector, causal barge-in / yield head, and the 55.8k-hour EmiliaDuplex two-channel corpus), excluding its separate speech synthesis engine (`dots.tts` / decoupled Talker).

Track 1 (`nod_c2d485b90f`). Merges two notes: wren's recreation blueprint (`art_ecd8ecef64`) and ops-coordinator's forensic synthesis (`art_dab1f0a0be`). Every published fact below was re-checked against Familiar's own pages on 10 Dec 2026. Claims that could not be found there were dropped or moved to the inference section (see [Corrections](#corrections-to-the-source-notes)).

## Thirty-second read

Familiar-1 is one 27B model on an 80 ms clock. Each row, it hears 80 ms of the caller and takes one action: stay quiet, start, say the next word, or yield. A compiled 27B row takes 54–55 ms on one A100 80 GB. The same conversion pipeline keeps 87.3% (4B), 88.6% (9B) and 90.0% (27B) of each text base's written accuracy, measured before a final turn-length stage.

The open stack with the same clock is Kyutai's Moshi plus the Mimi codec. On it, our three candidate architectures differ in **training and quality, not in per-row cost**: all three read about 3.1 GB per row at 4B and 5.3 GB at 9B (Q4). So the ablations that matter are input representation, how much of the backbone to train, and turn-length calibration (Tracks 3 and 5). Browser speed is the same problem for all three (Track 2).

## Published facts

Source: [Introducing Familiar-1](https://familiar.io/blog/introducing-familiar-1) (8 Dec 2026) unless marked. Quoted or restated, not inferred.

| Topic | What Familiar publishes |
|---|---|
| Model | 27B, end-to-end full duplex, no delegation to a second model. Built by three researchers in two months. |
| Base | "Converted from open-source text LLMs" ([llms.txt](https://familiar.io/llms.txt)). Which base is not named. |
| Recipe | One pipeline applied to 4B, 9B and 27B bases "spanning different model providers, generations, and underlying transformer architectures." |
| Retention before turn-length calibration | 4B 87.3%, 9B 88.6%, 27B 90.0% of the text base, averaged over BBA, MMSU, GPQA and IFEval. At 9B, 77% of BBA replies ran to the time limit. |
| Release retention | 89.8% overall. Internal models on the same recipe close the remaining gap (claimed, no numbers). |
| Clock | 80 ms rows, 12.5 per second. Per row: IDLE, ONSET, next word, or yield. "It's" spans two rows in their trace. |
| Latency floor | 160 ms (two rows). Live calls are tuned to the 0.88 s median gap in the human voice-actor recordings the model learns from. |
| Serving | One A100 80 GB, compiled. 54–55 ms per row, p95 55–56 ms, zero late rows (80 / 55 = 1.45× real time). |
| Spoken scores (27B vs text base, written) | BBA 89.5 / 96.0, MMSU 80.8 / 85.4, GPQA 59.0 / 75.0, IFEval 71.4 / 77.0. Judge `gpt-6.1-sol`, one sample, noise ±2 (BBA) and ±5 (others). GPQA gap attributed to running out of spoken output budget. |
| Live calls | Time to first word median 0.94 s (p90 1.29, p95 1.35). Stop after cut-in 0.48 s server-side (p90 1.20), about 0.74 s as heard. Talks over the caller on 0% of turns. 100% of interruptions handled. Continues through every backchannel. Opens 90% of outbound calls. cMOS +0.06 against GPT-Live with the same words. |
| Eval critique | Full-Duplex-Bench v1.5 mixes backchannels at a median 0 dB relative to full turns, so a "mm-hm" sounds like a cut-in. They weighted 30 live calls per system instead. |
| Data history | Aug 2025 ([bitter lesson post](https://familiar.io/blog/bitter-lesson-ai-voice-conversations)): own conversational speech-separation model, human pass rate 92% vs SepReformer 55% vs Pyannote.ai 0% on dialogues up to 30 s. Dec 2026: "we overindexed" on learning intelligence from audio. Audio now teaches timing, tone, backchannels and overlap. |
| Product | WebRTC only, audio only, no transcript events, voices `leo`/`mia`/`zoe`, English, 5-minute sessions (3,750 rows), the model speaks first ([llms-full.txt](https://familiar.io/llms-full.txt)). Asynchronous tool calling exists but is not in the self-serve API. Formerly MetaVoice. Hiring a Research Scientist (Post-Training) ([about](https://familiar.io/about)). |

## Inferences

Our reading of the facts above. Each is a hypothesis.

1. **One backbone step per row.** 27B in BF16 is 54 GB. At the A100's 2,039 GB/s peak, one full BF16 weight read takes at least 26.5 ms and two take at least 53.0 ms. Under that precision and traffic assumption, eight sequential full-backbone weight reads exceed the published row time. A smaller depth head, as in Moshi, is one possible explanation. Familiar does not publish the serving precision or weight traffic.
2. **Inner-monologue text.** A word spanning several rows is what Moshi's time-aligned text stream with pad tokens produces. Whether IDLE/ONSET/YIELD are trained tokens or a reading of text plus pads is open. Medium confidence.
3. **Light intrusion into the backbone.** One pipeline across providers and architectures points to adapters at the input and output, not a redesigned backbone. Medium confidence.
4. **Turn-length calibration is a post-training stage.** It is named, it fixes the 9B runaway, and the open role is post-training. Its loss (length-penalized SFT, DPO, RL) is unpublished. Medium confidence.
5. **Codec.** Unnamed. The 12.5 Hz clock and 160 ms floor match Mimi with a one-row acoustic delay. Low-to-medium confidence; another 12.5 Hz codec would also fit.

## Three candidates and their budgets

All three use Mimi (12.5 Hz, 8 codebooks × 2,048) for the model's own speech and the same Moshi-layout depth transformer. They differ in how the caller's audio enters and in what is trained.

| | A: Moshi-style | B: frozen backbone | C: hybrid |
|---|---|---|---|
| Caller input | 8 Mimi codebook embeddings, summed | Mimi encoder's continuous latent (dim 512, before quantization) → linear projector | Same as B |
| Backbone | Fine-tuned, with text replay | Frozen. Only adapters/projector and the depth head train | Staged: frozen, then low-learning-rate fine-tune, with text replay |
| Output | Inner-monologue text + depth transformer → Mimi decoder | Same | Same |
| Main risk | Discrete input may lose prosody and recognition detail (H1) | Frozen text model may never learn turn-taking well | Two training phases to tune |

Exact parameter counts are from safetensors headers (`../codec/weights.json`). Qwen3.5 is used because Track 2 found its hybrid attention keeps the 5-minute KV small.

| Added parameters | 4B (Qwen3.5-4B, hidden 2,560) | 9B (Qwen3.5-9B, hidden 4,096) |
|---|---:|---:|
| Backbone, total | 4,659,865,088 | 9,653,104,368 |
| A: audio embeddings, 16 × 2,048 × hidden (caller + model codebooks) | 83,886,080 | 134,217,728 |
| B/C: model codebook embeddings, 8 × 2,048 × hidden | 41,943,040 | 67,108,864 |
| B/C: caller projector, 512 × hidden + bias | 1,313,280 | 2,101,248 |
| Depth transformer layers (Moshi, 6 × 1,024, separate weights per step) | 616,574,976 | 616,574,976 |
| Depth in-projection, 8 × hidden × 1,024 | 20,971,520 | 33,554,432 |
| Depth output heads | 16,777,216 | 16,777,216 |
| Mimi encoder + decoder | 78,784,321 | 78,784,321 |

Track 2 models the last row of a five-minute call with a 1,000-token initial prompt, 4.5-bit backbone and depth weights, and f16 KV. The baseline below comes from `bun ../codec/budget.ts`. The two candidate residency rows add their audio embeddings and projector at the same 4.5-bit assumption. All figures are estimates.

| | 4B | 9B |
|---|---:|---:|
| Bytes read per row | 3.148 GB | 5.253 GB |
| GPU-resident baseline | 2.88 GiB | 5.38 GiB |
| GPU-resident, A | 2.93 GiB | 5.45 GiB |
| GPU-resident, B/C | 2.91 GiB | 5.41 GiB |
| Effective bandwidth needed for 60 ms | 72 GB/s | 112 GB/s |
| Estimated row, M5 16 GB | 42.6 ms | 62.3 ms |
| Estimated row, M5 Max | 15.5 ms | 20.2 ms |

A vs B/C changes the per-row read by about 1 MB at Q4 (0.7 MB at 4B, 1.2 MB at 9B), under 0.04% of the row: a 512 × hidden projector replaces eight embedding-row lookups. Freezing changes nothing at inference. The candidates have nearly identical modeled per-row traffic and a small residency difference. The choice between them is settled by retention and turn-taking scores.

## Open ablations

| Hypothesis | Test | Where |
|---|---|---|
| H1 input | A vs C on the same base and data: does continuous caller input keep ≥ 5 points more spoken BBA/GPQA? | Track 3, after the phase-1 grid (`../recipe/ablation-plan.md`) |
| H2 forgetting | B vs C, and the freeze × LoRA × full fine-tune × text-replay grid: which reaches ≥ 87% retention at 4B? | Track 3, phase 1 |
| H3 termination | None vs length-penalized fine-tune vs DPO: does runaway fall toward 0% without losing retention? | Track 3, phase 3. Scored by Track 5 (`../eval/`) |
| H4 browser row | Real WebGPU timing of a Qwen3.5-4B Q4 backbone step, 8 depth steps and Mimi: ≤ 75 ms p95 on a 16 GB Mac? | Track 2 slice 2 (`../codec/`), then Track 6 (`../app/`) |
| H5 data | How many hours of two-channel speech give < 0.5 s stop and 0% talk-over? Starts from the ~331 h CC-BY set | Track 4 (`../data/`) |

## Corrections to the source notes

- The −6 to −12 dB backchannel levels are the lab's choice in Track 5. Familiar publishes only the 0 dB critique.
- Founder names and MetaVoice-1B architecture details were dropped. They don't appear on Familiar's pages, and nothing here depends on them.
- Guesses that the bases are specific Gemma or Qwen releases were dropped. Familiar says only "open-source text LLMs" at 4B, 9B and 27B.
- The 12.5 Hz and 160 ms match to Moshi/Mimi is an inference, not a published fact.

## Sources

- Familiar: [Introducing Familiar-1](https://familiar.io/blog/introducing-familiar-1), [Taking the bitter lesson to heart](https://familiar.io/blog/bitter-lesson-ai-voice-conversations), [Benchmarks don't book sales meetings](https://familiar.io/blog/benchmarks-dont-book-sales-meetings), [llms.txt](https://familiar.io/llms.txt), [llms-full.txt](https://familiar.io/llms-full.txt), [about](https://familiar.io/about).
- Défossez et al., [Moshi: a speech-text foundation model for real-time dialogue](https://arxiv.org/abs/2410.00037), 2024: Mimi 12.5 Hz, 8 × 2,048, 160 ms floor, depth transformer, inner monologue, five training stages.
- Parameter counts: `../codec/weights.json` (safetensors headers of `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`, `kyutai/moshiko-pytorch-bf16`, `kyutai/mimi`). Row costs: `../codec/budget.ts`.
