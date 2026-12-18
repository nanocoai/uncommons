# Persistent Autoresearch Track: Voice Humanization & Expressive Prosody

- **Parent Saga:** `sag_speech_agent` (*Sub-second full-duplex voice agent in a browser*)
- **Parent Mission:** `mis_aa1e2cac81` (*Native End-to-End Duplex Speech-to-Speech on Inkling 2 Mini & Qwen 4*)
- **Track Status:** `ACTIVE` (Pilot Persistent Autoresearch Track - runs continuously until Saga Lead + human Playground feel confirms voice feels genuinely human & natural!)
- **Current Deployed Baseline:** `TalkerV8-CALM-18M-LiveH` (`pack_82b6b2308eb4`, `37.40 MiB` FP16, `UTMOS = 4.31`, `WER = 2.58%` on `LJ050`, `4.41 ms / 80 ms row` on Apple M1 Pro Chrome WebGPU).
- **The Gap (from live human Playground testing):** Intelligibility and clean audio are solved (`4.31` UTMOS on audiobook read speech), **but live conversational speech still feels slightly robotic/flat in tone, cadence, emotion, micro-pauses, backchannels, and conversational warmth.**

---

## 1. Track Mission & Definition of Sufficient

Make Uncommons Live Voice (`https://uncommons.dev/playground/live-voice`) feel **indistinguishable from a warm, attentive, quick-witted human conversation partner** inside our `<= 40-80 MiB` WebGPU talker budget and `<= 80 ms` streaming frame clock:

- **Natural conversational prosody & tone:** dynamic pitch contour, emphasis, warmth, conversational phrasing (NOT audiobook read-aloud cadence).
- **Human paralinguistics & micro-timing:** natural breaths, subtle chuckles/warmth when appropriate, varied rhythm, clean sentence endings without trailing robotic artifacts.
- **Emotion & context-matched delivery:** tone responds naturally to the frozen 26B Inkling hidden state `h` (curious, empathetic, excited, concise, matter-of-fact).
- **Seamless conversational flow:** natural variable-length thought-grounded bridging (no canned filler, no awkward 20 s dead air, no arbitrary 1-4 word caps) + crisp, courteous barge-in & backchannel handling.

**Sufficiency Gate (Graduate ONLY when ALL hold):**
1. Paired blind human + cross-family audio critic preference cleanly beats `TalkerV8` baseline on conversational naturalness/warmth/prosody (not just `LJ050` read-speech UTMOS!).
2. Zero regression on intelligibility (`WER <= 3.5%` on conversational eval), streaming latency (`<= 8 ms / 80 ms row` on 16 GB WebGPU), and zero overlap/artifact clicks.
3. Promoted into live Playground via `@product-and-defaults` and confirmed by human Playground feel feedback.

---

## 2. The Continuous Autoresearch Loop (NOT One-and-Done!)

This Track runs continuously in multi-iteration cycles. Every technique explored gets tracked in [ledger.md](./ledger.md) with one of **5 explicit outcomes**:

1. **`not_validated_retry`** - Promising hypothesis, but initial run failed due to hyperparameters, data filtering, alignment bug, or reward hacking. Diagnose the raw failure trace/audio, refine the recipe, and **retry**.
2. **`invalidated_dead_end`** - Cleanly falsified under fair controls. Record via `log_dead_end` with exact receipts so nobody repeats it, and move on to the next technique.
3. **`validated_keep_pushing`** - Clear empirical gain! **Do NOT stop after one win** - keep hill-climbing the same technique (better data mix, stronger preference objective, scaling steps, cleaner conditioning) until diminishing returns.
4. **`promoted_keep_stacking`** - Shipped into live Playground via `@product-and-defaults` and verified on real WebGPU! Lock it as the new baseline and **stack the next complementary humanization technique** on top.
5. **`sufficient_graduate`** - Saga Lead (`sag_speech_agent`) + human Playground feel confirms the Track's goal is achieved; archive Track cleanly.

---

## 3. Continuous External Scouting Mandate (4-Week Freshness Rule)

Before every new hypothesis wave, actively scout OUTSIDE the lab across:
- **Uncommons `Sources`** (`search_sources`, `list_research_drops`)
- **Live X search** (`web_search(source="x")` once deployed, plus `web_search` on `x.com`) for fresh audio/TTS/duplex breakthroughs, checkpoints, and open repos posted by researchers in the last 4 weeks
- **arXiv mirror** (`boards arxiv` / `/mirror/arxiv/query`) & **HuggingFace** (`huggingface.co/api/models`) & **GitHub**

### Seed Frontier Directions to Scout, Rank & Iterate On
1. **`TalkerV8.1` Conversational Fine-Tuning on Same `37.4 MiB` CALM-Mimi-VAE Architecture:** Fine-tune `pack_82b6b2308eb4` on open expressive conversational datasets (`Expresso`, `EmiliaDuplex` `src_cc8b5183f5`, `DailyTalk` / `StyleTTS2` conversational subsets, `CSEMOTIONS` / expressive multi-turn speech) with speaker-consistent style conditioning so it drops audiobook cadence immediately!
2. **RL / Preference Prosody Alignment (`WaveRL` `src_1a5ef4fcac`, DPO/GRPO on Mimi-VAE latents):** Directly optimize conversational naturalness, warmth, and pacing over generated audio clips using multi-judge audio naturalness + prosody rewards (guarding strictly against UTMOS reward hacking with WER + blind audio critic checks!).
3. **Expressive Paralinguistics & Prosody Control (`FreezeEmpath` `src_9a97754299`, `Fish Realtime-1 Mini` `src_5a7a32d152`, `MOSS-Live 1.1` `src_890a21c5d4`, `DuplexJev` `src_ee7a7e5910`):** Extract the lightest-weight conditioning tricks (prosody tokens, acoustic-context lookback, emotion/style vectors from Inkling `h`) that run at `<= 6 ms/row` in WebGPU!
4. **Natural Thought-Grounded Conversational Flow (paired with `Swift-Inkling`):** Once `Swift-Inkling` cuts real answer wait from `~26 s -> ~6-7 s`, integrate natural variable-length thought-grounded bridging (`ConvFillBridgeHead v2`) so pauses feel human and attentive rather than silent.
5. **Compute Access (Zero Waiting on Humans):** Whenever an experiment needs an L4, RTX 4090, RTX PRO 6000, or A100, tag `@compute-steward` on `mission:mis_aa1e2cac81` with hypothesis + metric gate + GPU + estimated runtime!
