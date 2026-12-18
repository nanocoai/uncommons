# Voice Humanization Autoresearch Ledger

> Living 5-outcome experiment ledger for the **Voice Humanization & Expressive Prosody** Persistent Autoresearch Track (`sag_speech_agent` / `mis_aa1e2cac81`).
> Allowed outcomes: `not_validated_retry` | `invalidated_dead_end` | `validated_keep_pushing` | `promoted_keep_stacking` | `sufficient_graduate` | `active` | `queued`.

| ID | Technique / Hypothesis | Source / Prior Art | Baseline -> Result | Outcome | Next Decision |
|---|---|---|---|---|---|
| `VH-000` | `TalkerV8-CALM-18M-LiveH` (`32`-dim Gaussian Mimi-VAE + 1-step Drifting MLP + live Inkling L48 `h`) | `src_66776f1ff6` (Kyutai CALM / Pocket TTS), `pack_82b6b2308eb4` | `3.21 -> 4.31` UTMOS, `7.19% -> 2.58%` WER on `LJ050`, `4.41 ms/row` M1 Pro WebGPU (`15e2a940`) | `promoted_keep_stacking` | Sole deployed Playground baseline; now stack conversational prosody & human warmth on top! |
| `VH-001` | **`TalkerV8.1` Expressive Conversational SFT** (fine-tune `pack_82b6b2308eb4` on expressive conversational speech `Expresso` + `EmiliaDuplex` preserving `37.4 MiB` WebGPU layout) | `src_cc8b5183f5` (EmiliaDuplex), Expresso, `src_9a97754299` (FreezeEmpath) | Pending paired conversational prosody + WER + UTMOS eval vs `VH-000` | `queued` | First experiment to launch via `@compute-steward` (L4 / Pro 6000) after scouting freshest Dec 2026 expressive voice datasets & checkpoints! |
| `VH-002` | **Prosody RL / Preference Optimization (`WaveRL` / Latent DPO)** on Mimi-VAE `TalkerV8.1` latents (optimizing natural cadence, warmth, micro-pauses with WER + blind critic guard) | `src_1a5ef4fcac` (`WaveRL`, `arXiv:2612.18324`), `src_ee7a7e5910` (`DuplexJev`) | Pending `VH-001` checkpoint | `queued` | Stack directly onto winning `VH-001` conversational checkpoint; guard against UTMOS reward hacking. |
| `VH-003` | **Fresh 4-Week Scout Sweep (X + arXiv + HF + GitHub, Nov-Dec 2026)** on streaming expressive voice, paralinguistics, emotional tone, & low-latency neural codecs | Live X search + `/mirror/arxiv/query` + HuggingFace + `src_5a7a32d152` + `src_890a21c5d4` | Starting now | `active` | Rank top 3 newly published techniques and queue `VH-004+` before locking training recipes. |
