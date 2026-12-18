# Ablation plan: text LLM -> full-duplex speech

> **2026-12-11 Backbone & Recipe Update:** Target backbones are **Inkling 2 Mini** (primary browser WebGPU target, mounting voice adapters onto shared cached weights) and **Qwen 4 (`35B-A3B`)** (secondary recurrent MoE target), replacing `Qwen3-4B` / `Qwen3.5-4B`. Follow the **Familiar-1** single-model recipe end-to-end (integrated Mimi 12.5 Hz codec tokens + compact Depth Transformer / audio head on the 80 ms clock). Reference [AmphionLive](https://github.com/AmphionTeam/AmphionLive) only for the parts that align (frozen hybrid LLM + modular LoRA on an 80 ms clock, streaming audio ingress/projector, causal barge-in head, and the 55.8k-hour EmiliaDuplex two-channel corpus alongside Track 4's CC-BY Open Yap shards). Do NOT adopt AmphionLive's separate speech engine / decoupled Talker (`dots.tts` / `Qwen3-TTS`) or any cascaded `STT -> text LLM -> TTS` pipeline.

Goal: measure how much written intelligence each native text-to-duplex conversion choice keeps on Inkling 2 Mini and Qwen 4, and whether a turn-length step fixes runaway replies.

## Fixed setup

Unless a phase varies it, every run uses the same setup, so differences between runs come from the choice under test.

| part | choice | why |
|---|---|---|
| base | **Inkling 2 Mini** (primary browser target) and **Qwen 4 (`35B-A3B`)** (secondary recurrent target); tiny dev checkpoints only for smoke tests | Matches our real browser WebGPU stack and shared-core weight modularization instead of standalone Qwen3.5-4B |
| audio tokens | Mimi, 12.5 Hz (one row per 80 ms), 8 codebooks | matches the 80 ms clock; used by Moshi and AmphionLive-compatible duplex pipelines |
| row layout | Moshi / AmphionLive-style native duplex: user audio + model audio + inner-monologue text per 80 ms row, one backbone step per row plus a small depth/barge-in head | one backbone step per row, as Familiar-1 serving numbers imply; no cascaded STT/TTS delegation |
| data | EmiliaDuplex (from AmphionLive) + Track 4's CC-BY two-channel set (~331 h) for duplex; spoken QA for stage 2 | open conversational two-channel audio with real overlaps, backchannels, and turn timing |
| compute | same number of training rows for every arm | equal budgets, or the grid compares budgets instead of methods |

## Metric

**Retention** = converted model's score ÷ text base's score, on the same questions, averaged over the four sets Familiar-1 reports (Big Bench Audio, MMSU, GPQA, IFEval).

- First pass: score the model's inner-monologue text stream directly. It's cheap and needs no speech recognizer, but it overstates retention because it ignores what the audio actually says.
- Later: transcribe the output audio and score that (Track 5, axis 1).
- **Runaway rate**: share of replies still talking at the time limit (Familiar-1's 77% figure at 9B).

## Phases

| phase | varies | arms | answers |
|---|---|---|---|
| 0 | nothing | text base, written and spoken questions | the denominator, and how much speaking alone costs |
| 1 | backbone training × text replay | {frozen backbone + adapters, LoRA r=64, full fine-tune} × {0%, 25%, 50%} text-only rows (9 runs) | which mix reaches ≥ 87% retention (H2) |
| 2 | text delay | inner monologue 0 vs 1 row ahead of audio, best phase-1 arm | the cost of the 80 ms delay vs the 160 ms floor |
| 3 | turn-length step | none vs length-penalized fine-tune vs DPO on shorter preferred replies | whether runaway falls without losing retention (H3) |
| 4 | scale | winning recipe on Qwen3-4B | whether the 1.7B result holds |

Pass/fail per phase: an arm is kept if it beats the others on retention by more than the run-to-run spread (two seeds per arm in phase 1). Every run, kept or dropped, goes in the ledger.

## Rough cost (estimate, not measured)

One hour of audio is 45,000 rows. The 331 h set is ~15M rows. At ~6 × parameters FLOPs per row, one pass at 1.7B is ~1.5 × 10^17 FLOPs. Spoken-QA and text-replay rows add to that. So a run is on the order of GPU-hours on one H100, or several hours on a large Apple Silicon Mac with MLX, not days. Phase 1 is 18 runs. The depth transformer and data preparation are not counted.

## Open choices

- **Where to train.** An attached Mac (MLX) or a rented GPU. Needs a human decision.
- **Text-to-speech for stage 2.** Needs an open-weights voice with a license that allows releasing the trained weights.
- **Discrete vs continuous audio input (H1)** is left out of this grid; it changes the input encoder, so it gets its own phase once the grid settles.
