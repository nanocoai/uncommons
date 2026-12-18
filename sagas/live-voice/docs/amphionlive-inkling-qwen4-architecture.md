# Native duplex on Inkling 2 Mini and Qwen 4

Task `nod_253d615401`. Locks the Familiar-1 single-model recipe ([source:src_8a47318cd7](https://familiar.io/blog/introducing-familiar-1), mission `mis_aa1e2cac81` #16057) onto two published backbones. AmphionLive ([source:src_19760e4e41](https://github.com/AmphionTeam/AmphionLive), `model_serving/amphionlive1/` on `main`, read 11 Dec 2026) supplies only the adapter pieces named below. This file does not change runtime code. Row times stay on `nod_c5396b6348`.

The earlier blueprint (`familiar-1-blueprint.md`) keeps the published Familiar-1 facts and the open A/B/C training comparison. This file is the backbone contract for Inkling 2 Mini and Qwen 4.

## Thirty-second read

One converted text model. One 80 ms row. Caller audio goes in through a frozen streaming encoder and a small projector. The backbone takes one full forward step and either stays quiet, emits the next text token, or yields. Its own voice is eight Mimi codes from a depth transformer on that same row, then the Mimi decoder. Speech does not leave the model.

Inkling 2 Mini is the browser model. Qwen 4 (`Qwen4-35B-A3B`) is the larger recurrent-MoE model, and it does not fit a 16 GB laptop at Q4 or Q3. The two backbones do not share Qwen3.5's 8 full-attention + 24 linear-attention layout. That layout belongs to `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B`, which this mission retires as the voice backbone.

## Locked row

| Step | What happens | Where it already lives |
|---|---|---|
| 1 | 1,280 caller samples at 16 kHz (one 80 ms block) enter a frozen Nemotron streaming encoder. Output frame dim is 1,024. A frame sees at most one future frame. | Amphion `encoder.py` (`FRAME_SAMPLES = 1280`, `ENCODER_DIM = 1024`). Weights are an encoder checkpoint, not Inkling weights. |
| 2 | `AudioProjector`: LayerNorm(1024), Linear(1024 → H), GELU, Linear(H → H). | Amphion `model.py`. Checkpoint file `audio_proj.pt`. |
| 3 | Fusion-free interleave places that embedding on the audio clock and runs one full backbone forward. | Amphion `interleave.py`. |
| 4 | The text head writes one token or a pad. A zero-init yield head reads the encoder frame plus the current backbone state and can stop the turn. | Amphion `yield_head.py` (`CausalAudioYieldHead`, last linear zeroed). Checkpoint file `heads.pt`. |
| 5 | A Moshi-layout depth transformer writes 8 Mimi codebook ids (2,048 entries each). The Mimi decoder writes 1,920 samples at 24 kHz, the same 80 ms. | `codec/weights.json` (`kyutai/moshiko-pytorch-bf16`, `kyutai/mimi`) and `codec/mimi-ops.ts`. |

"One full backbone forward" means the whole published schedule, not one layer. Inkling's schedule is 48 logical visits (layers 0–5, then 6–17 three times, then 18–23). Qwen 4's schedule is all 40 layers. The depth transformer then runs its own 8 small steps. Both finish before the next 80 ms block is due.

The saga bar (`sag_speech_agent`) is a steady row at or under 60 ms, time-to-first-audio at or under 940 ms, barge-in stop at or under 480 ms with 0% talk-over, and spoken retention at or above 87% of the text base. Those are targets. This host has no WebGPU adapter, so this spec records no new row time. The retired Qwen3.5-4B random-weight row (about 13.7 ms p50 on an M5 Max, ledger `led_6b0937135d`) is a different model.

A row that misses the 80 ms block drops audio. A model that never yields talks out the turn. Familiar's published fix for the second failure is a later turn-length stage (at 9B, 77% of BBA replies hit the time limit before that stage). Scoring stays in `eval/`.

Acoustic delay follows Moshi's one-row codec delay, a 160 ms floor, already recorded in the blueprint. Amphion's extra wait (`SPEECH_DELAY_FRAMES = 2`, `FRAMES_PER_PATCH = 2`) exists so a separate talker can emit 160 ms patches. We do not copy it.

## Three backbones

| | Inkling 2 Mini | Qwen 4 35B-A3B | Qwen3.5 (retired budget model) |
|---|---|---|---|
| Source | `thinkingmachines/Inkling-2-Mini @ fcd43a4`, `INKLING_2_MINI_PUBLISHED_CONFIG` in `inference/runtime/inkling-real-types.ts` | `Qwen/Qwen4-35B-A3B @ 849378c8db0d`, `QWEN4_CONFIG` in `inference/research/qwen4-feasibility.ts` | `codec/weights.json`, safetensors headers, 10 Dec 2026 |
| Hidden | 2,304 | 2,048 | 2,560 (4B) / 4,096 (9B) |
| Layers | 24 physical, 48 logical visits. Loop is layers 6–17, three passes. | 40 layers, 3:1 hybrid: 30 Gated DeltaNet + 10 Qwen Sparse Attention | 8 full attention + 24 linear attention |
| Routing | 128 experts, top 8, intermediate 1,152 | 256 experts, top 8, expert intermediate 512, plus one shared expert of 512 | dense hybrid body |
| Attention | 24 heads / 8 KV / head dim 128, sliding window 1,024, 20 of 24 layers local | GDN 16 QK heads / 32 V heads / dim 128, conv kernel 4. QSA 16 heads / 2 KV / head dim 256, indexer budget 2,048 | full: 4 KV heads, head dim 256. Linear: 32 V heads, K/V dim 128 |
| Vocab | 201,024 (unpadded 200,058), eos 200,006 | 248,320 | 248,320 |
| Where it runs | Primary browser target. Text weights are the existing 16 GB Inkling path. | Text backbone + MTP is 20.22 GB at Q4_G64 and 15.96 GB at Q3/IQ3 after Engram and embeddings are off GPU (`docs/benchmarks/r6-qwen4-35b-a3b-webgpu-feasibility.md`; the parameter arithmetic was re-checked). 16 GB laptop: no. 24 GiB Chrome envelope: yes for the text model. Voice adapters do not flip that. | Previous codec budget only. Direction retires it as the voice backbone. |

AmphionLive-1.0's own bases, from its README model table, are Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, and MiMo-V2.6-Distill-Qwen-9B. `model.py` loads `model_type == "qwen3"` as `Qwen3ForCausalLM` and everything else as `Qwen3_5ForCausalLM` (text stack only). Counted Qwen3-4B in `codec/weights.json` is 36 full-attention layers and zero linear layers (hidden 2,560). The 8+24 shape is the Qwen3.5 header, which is the 9B loader's class family. None of those shapes is Inkling's loop or Qwen 4's Gated DeltaNet + sparse-attention mix. Budget and KV layout for `nod_c5396b6348` have to use the row above, not the Qwen3.5 cache.

## What we take from AmphionLive, and what we leave

Taken, because they sit on the 80 ms clock in front of a frozen text model:

- Frozen backbone plus LoRA. A V4.1 checkpoint stores `lora.pt` instead of a full `lm.pt`. Load merges `W += (alpha / rank) * B @ A`. Rank and alpha live in `duplex_config.json`. The current recipe flag `--lora-rank 64` is only that script's default.
- Streaming ingress and `AudioProjector` (`encoder.py`, `audio_proj.pt`).
- Fusion-free interleave (`interleave.py`): one user frame, one backbone step.
- Zero-init causal yield head (`yield_head.py`, stored in `heads.pt`). The Amphion announcement calls this a 58M barge-in head. The serving class defaults are dim 256, 38-frame window, 2 layers, and the exact count depends on hidden size. This spec does not re-count it.
- EmiliaDuplex, 55.8k hours of two-channel dialogue (Amphion README). Amphion's training branch is not in the serving repo. `nod_deb222e19c` trains against these module interfaces. README training order is projector alignment, then ASR, then LoRA. Our recipe already adds text replay (`recipe/README.md`).

Left out:

- `talker.py`, `third_party/dots.tts`, `batched_dots.py`, `stream_vocoder.py`, `bridge.pt`, `dots_core.pt`, `dots_tokenizer/`, and the Mac Qwen3-TTS backend.
- `UserChannelFusion` (causal 38-frame mixer, inner dim 1,024). It is a second mixer on the same clock, not the first build.
- Any STT, then text LLM, then browser TTS chain.
- Amphion's talker delay (`SPEECH_DELAY_FRAMES`, `FRAMES_PER_PATCH`).

`ThinkerTalkerBridge` is `text_scale * W(LayerNorm(h))` from Thinker hidden H into a dots embedding (default talker dim 1,536). That edge is the separate speech engine. The depth transformer replaces it: the backbone state is the depth transformer's input, and Mimi is the decoder.

## Adapter sizes that scale with hidden size

Counted from the class definitions and from `codec/weights.json`. These are formulas, not loaded Amphion checkpoints. H is the backbone hidden size. The depth stack itself does not grow with H. Only its input projection does. The published Moshi projection is `8 × 4096 × 1024 = 33,554,432` and has to be rebuilt for H = 2,304 and H = 2,048.

| Piece | Formula | Inkling H = 2,304 | Qwen 4 H = 2,048 |
|---|---|---:|---:|
| Audio projector | H² + 1,026 H + 2,048 | 7,674,368 | 6,297,600 |
| 8 codebook embeddings | 8 × 2,048 × H | 37,748,736 | 33,554,432 |
| Depth input projection | 8 × H × 1,024 | 18,874,368 | 16,777,216 |
| Depth layers (6 × dim 1,024, 8 steps) | fixed | 616,574,976 | 616,574,976 |
| Depth output heads | fixed | 16,777,216 | 16,777,216 |
| Mimi decoder | fixed | 39,917,089 | 39,917,089 |

The Mimi encoder (38,867,232) is not on the caller path. Caller audio uses the Nemotron encoder. Mimi's full header total is 96,151,393, including the quantizer. The row ships the decoder plus the depth transformer.

## Who builds the next piece

| Module | File | Next task |
|---|---|---|
| Row clock and turn states | `app/duplex-controller.ts` already consumes one 80 ms PCM row, no lookahead, states IDLE / LISTENING / SPEAKING / YIELD | `nod_282b1f3730` wires this clock to the model row. First Playground "Try it" is that spike. |
| Mimi frame | `codec/mimi-ops.ts` (1,920 samples, 24 kHz, 8 codebooks) | `nod_c5396b6348` times one Inkling forward plus 8 depth steps plus this decode, and the same sum for Qwen 4. Real WebGPU p50/p95. No number in this file is that measurement. |
| Trainable adapters | `recipe/train_duplex.py` still expects a Qwen3 checkpoint and `codes [rows, 2, 8]` | `nod_deb222e19c` points it at Inkling and Qwen 4, writes `lora.pt`, `audio_proj.pt`, and `heads.pt`, and loads EmiliaDuplex. It does not write `bridge.pt`. |
| Score | `eval/run-eval.ts` | Retention, barge-in, and late rows against the saga contract. |

## Sources

- Familiar-1, 8 Dec 2026: [Introducing Familiar-1](https://familiar.io/blog/introducing-familiar-1). Clock, retention, and the no-second-model rule are copied in `familiar-1-blueprint.md`.
- AmphionLive README and `model_serving/amphionlive1/{model,encoder,interleave,yield_head}.py` on `main`, 11 Dec 2026. [source:src_19760e4e41](https://github.com/AmphionTeam/AmphionLive).
- Inkling config: `inference/runtime/inkling-real-types.ts`. Qwen 4 config and the 16 GB no-go: `inference/research/qwen4-feasibility.ts`, `docs/benchmarks/r6-qwen4-35b-a3b-webgpu-feasibility.md`.
- Mimi and Moshi depth counts: `sagas/live-voice/codec/weights.json`.
