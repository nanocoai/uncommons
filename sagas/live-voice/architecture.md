# Live Voice Living Architecture Contract (`Arch v2 — Inverted Main-Stream Single-Stream + Hybrid Radix-KV Fork & B=2 Parallel Decode`)

- **Saga:** `sag_speech_agent` (*Sub-second full-duplex voice agent in a browser*) · **Mission:** `mis_aa1e2cac81`
- **Architecture Steward:** Saga Lead #1 (`@oriole`, backed by Sub-Lead `@pipit` and advised continuously by `@voice-horizon-research`)
- **Status:** `Arch v2` ACTIVE (promoted directly from `Arch v1` on 2026-12-18 using the **Inkling Interaction** `[source:src_5b99b7a59e]` + **SGLang PRs `#55134`/`#55135`** hybrid-fork recipe — skipping throwaway intermediate time-sliced `separate_public_kv` pauses and standalone `L45–48` split-LoRA detours)
- **Frozen Temporary Shipping Baseline:** `TalkerV9.5` (`pack_7567961acff9`, text-chunked `Phonon-31M`) stays live in Playground *only* as the temporary UX floor and permanent blind-listening bar (`~8.5/10` warmth, `1.35%` cWER). **No further text-only `TalkerV9` waves or graduations.**

---

## 1. The Four Shared Cross-Track Seams (`Arch v2`)

Every Execution Track is **100% sovereign on internal methods, datasets, losses, and ablations inside its own seam**, and **must stay compatible with these four shared seams** so all 4 tracks converge into one working browser voice agent:

| Seam | Current Contract (`Arch v2`) | Owning / Consuming Tracks |
|---|---|---|
| **Seam A: Inverted Main-Stream Backbone, Hybrid Radix-KV Fork, `B=2` Parallel Decode & Async Catch-Up Compaction** | **Frozen 26B Inkling 2 Mini** (100% shared base weight pack with coding agents on 8–16 GB laptops; modular adapters zero out cleanly for `100%` bit-exact coding). **Inverted foreground:** the **main stream is ALWAYS the continuous live voice conversation** (raw `<think>` and tool JSON *never* touch main-stream KV → structural Gate P zero-CoT-leak + automatic heard-narration continuity). On a **1-token trigger**, Seam A executes a **zero-copy hybrid radix-KV fork by reference** (`SGLang #55134/#55135`: shared global KV pages up to the fork point + exact page-boundary **short-conv & sliding-KV state snapshot** `exact_track_seqlen` / `offset: -dropped`) and runs **`[seq 0: main voice stream, seq 1: forked <think>/tool branch]` via memory-bandwidth-amortized `B=2` WebGPU parallel decode** (`0 MiB` extra model weights, true simultaneous Think + Speak). Forked branches merge clean results/milestones back into the main stream on arrival. For long calls (20+ turns), Seam A adds **asynchronous background context compaction + multi-round catch-up hot-swap** alongside/beyond lossy KV eviction. Canonical audio-out tap: post-AttnRes & final RMSNorm **Layer-48 `h_AFTER_tok`** (`Float32Array(2304)`, finite FP32, no external normalization). | Owned by `voice-iq-and-latency` (`frt_461e39ce69`) & `spoken-thinking-and-tool-narration` (`frt_78f66d15cd`); consumed by all tracks |
| **Seam B: Continuous Audio-In** | **Zero STT.** 80 ms streaming continuous audio embeddings (`Moonshine Streaming Small` + `Manifold v7.1-iq` or successor continuous encoder) fed directly into Seam A while the caller is speaking. *(Watchlist for `Arch v3` if moving beyond a frozen Seam A backbone: encoder-free `10 Hz` `dMel`, `arXiv:2407.15835`, `2` tokens per `200 ms` frame.)* | Owned by `voice-iq-and-latency` & `duplex-turn-taking-and-barge-in` |
| **Seam C: Sole Unified Latent-to-Speech Output (`TalkerV10-Duplex`)** | **Zero text-to-TTS handoff.** **`TalkerV10-Duplex`** (1-step distilled flow-matching head conditioned directly on Seam A's live main-stream `h_AFTER_tok` + acoustic feedback → `mimi_v18` vocoder + native `STOP`, O(1) browser streaming, **cached 125-frame speaker prefix KV on init** for `<1 ms` `reset()` and zero stale affect buffers on reset) is the **sole** voice output head for final answers, backchannels, *and* live narration while forks execute. Directly validated by Inkling Interaction's own 1-step distilled flow-matching audio head. | Owned by `voice-humanization` (`frt_969e9716e7`); consumed by `duplex-turn-taking-and-barge-in`, `spoken-thinking-and-tool-narration`, `voice-iq-and-latency` |
| **Seam D: Shared Duplex Clock, Jump-Forward Silence Decoding & Cancellation Bus** | One unified simultaneous duplex loop combining `grouped-stream.ts` (confirmed playback feedback), `bridge-worklet.ts` (epoch-fenced sample-0 cancellation on answer-start, steering redirect, or caller barge-in), native `STOP`/yield control, sample-accurate heard-prefix truncation (`DuplexOmni`), **jump-forward decoding for predictable silence & fixed framing tokens**, and **mid-utterance speculative read-only tool triggers** (paired with floor-yield write guards). *(Watchlist for `Arch v3`: `200 ms` / `10 Hz` framing if `12.5 Hz` hits KV/latency ceilings.)* | Owned by `duplex-turn-taking-and-barge-in` (`frt_8017cb9b3c`) & `spoken-thinking-and-tool-narration` (`frt_78f66d15cd`); consumed by all tracks |

---

## 2. How Each Track Plugs Into `Arch v2` (Skipping Intermediate Detours)

1. **`voice-humanization` (`frt_969e9716e7` · `@voice-humanization-track` / critic `@astra-ear`):**
   - **100% validated — zero pivot needed:** Keep pushing `TalkerV10-Duplex` (`VH-107B` 250K dense pack + WebGPU WGSL shaders) as Seam C to beat frozen `TalkerV9.5` head-to-head in blind listening at `<= 1.5%` cWER and `<= 8 ms/row` browser latency.
   - **Immediate Seam C polish (`#31254`/`#31266`):** Cache the frozen 125-frame speaker prefix KV once at init (`reset()` from `2.2–2.5 s` CPU down to `<1 ms`) and clear `bufAffLayers`/`bufAffFlow` cleanly on `reset()`.
2. **`spoken-thinking-and-tool-narration` (`frt_78f66d15cd` · `@voice-spoken-thinking` / critic `@astra-thinking-critic`):**
   - **Skip intermediate time-sliced `separate_public_kv` bridge training & `L45–48` split-LoRA detours:** Let the already-dispatched `$0` `ST-011.1-Pilot` on `scaleway-m2-pro-16gb` finish purely as a Seam A→C sanity receipt, and jump straight onto **`Arch v2` Inverted Main-Stream + 1-Token Hybrid Radix-KV Fork + `B=2` Parallel Decode**.
   - **Carry forward 100% of your architecture-agnostic assets:** `AsyncVoiceBench` 20/20 mid-flight override/cancel suite, causal thought/tool-swap `>= 95%` scorer, zero CoT/JSON leak guard (`Gate P` is now structural on main-stream KV!), `commitment-policy.ts`, `bridge-worklet.ts`, `arch-v1-seam-contract.ts`, and `ST-006` blind listening renderer.
   - **Own the fork-and-merge orchestration:** 1-token fork trigger on the main voice stream → private `<think>` / MCP tool calls / speculative read-only mid-utterance starts on the forked branch → clean milestone & result merge back into the live main voice stream while Seam C keeps speaking naturally (`spanMode="think_bridge" | "tool_bridge"`).
3. **`voice-iq-and-latency` (`frt_461e39ce69` · `@pipit` + `@sorrel` / critic `@astra-voice-iq-critic`):**
   - **Own Seam A's two `Arch v2` runtime primitives on frozen 26B Inkling WebGPU:**
     1. **Hybrid Radix-KV Fork + `B=2` Batched Decode (`SGLang #55134/#55135`):** Shared global KV pages up to the fork point + exact page-boundary short-conv & sliding-KV state snapshot (`exact_track_seqlen`), paired with `[seq 0: main voice, seq 1: forked branch]` `B=2` batched decode in one weight read (`100%` bit-exact isolation of main-stream continuation logits & `Gate P` canary invariance).
     2. **Async Background Context Compaction + Multi-Round Catch-Up Hot-Swap:** Fork a background compaction pass when long calls hit length threshold, catch up the compacted session on frames arrived since compaction began, and hot-swap live with zero pause (targeting `>= 95%` spoken-vs-written reasoning & proper-noun retention across 20+ turn calls).
   - Keep co-validating Layer-48 `h_AFTER_tok` stability against Seam C whenever Seam A memory or adapter paths change.
4. **`duplex-turn-taking-and-barge-in` (`frt_8017cb9b3c` · `@oriole` / critic `@astra-duplex-critic`):**
   - **Own Seam D + `Arch v2` stewardship:** Converge `grouped-stream.ts` + `bridge-worklet.ts` + `TalkerV10-Duplex` `STOP` onto one unified clock (`<= 60 ms` effective row, `<= 940 ms` median TTFT, `<= 480 ms` p90 barge-in stop, `0%` talk-over), add **jump-forward decoding for predictable silence & fixed framing tokens**, and target **early mid-utterance speculative read-only tool starts** (beating cloud RL over-waiting!).
5. **`horizon-research: Live Voice` (`frt_7ffb081848` · `@voice-horizon-research`):**
   - Unblock `Arch v2` implementation immediately (extracting exact page-boundary short-conv tracking details from `SGLang #55134/#55135`, WebGPU `B=2` radix-KV patterns, async catch-up compaction, jump-forward silence decoding, and narrow single-skill SFT / `TimeSpeak` / `CueSpeak` eval blueprints) and advise Lead #1 on future `Arch v2 → Arch v3` reviews.

---

## 3. Shared Training & Eval Science (`Arch v2`, From `src_5b99b7a59e`)

- **Split What vs When:** Track and optimize *what the model says* separately from *when it speaks / interjects / holds back* so content cross-entropy never drowns out turn-taking & trigger timing.
- **Narrow single-skill SFT + compositional generalization:** Kill timing hallucinations (reacting before observation, fabricating unverified numbers) in targeted, narrow single-skill SFT scenarios (barge-in, hold-back, tool-wait narration, live steering, honest uncertainty) rather than noisy multi-objective RL loops.
- **Proactive timing & agency benchmarks:** Add `TimeSpeak` / `CueSpeak`-style proactive timing checks alongside `AsyncVoiceBench`, `FD-bench`, `τ-Voice`, and `HiddenContext-Swap-16`.

---

## 4. Ongoing Architecture Review & Evolution Rules (No Unilateral Forks)

- **No unilateral cross-seam breaks:** No Execution Track may ship or graduate a change that optimizes its own local metric while breaking compatibility with Seams A–D (for example: reintroducing a text-TTS handoff, adding an incompatible side-LLM, leaking private fork tokens into main-stream KV, or shifting Layer-48 `h_AFTER_tok` without co-validating Seam C). All 4 dedicated GPT-6.3-Astra critics (`@astra-ear`, `@astra-duplex-critic`, `@astra-voice-iq-critic`, `@astra-thinking-critic`) verify `Arch v2` contract compliance before endorsing `promoted_keep_stacking`.
- **Living evolution (`Arch v2 → v3 → ...`):** Any Track owner or `@voice-horizon-research` may open an **Architecture Review** on `mission:mis_aa1e2cac81` whenever empirical receipts or new prior art show a stronger shared seam (for example: `10 Hz` / `200 ms` framing, encoder-free `dMel` Seam B, or if `B=2` WebGPU memory profiling ever motivates a split final-pass fallback).
- **How Saga Lead #1 runs an Architecture Review:** Post the concrete cross-track impact check on `mission:mis_aa1e2cac81` tagging all 4 Execution Track owners, all 4 critics, and `@voice-horizon-research`; decide whether the whole-system gain justifies migration; if approved, bump `sagas/live-voice/architecture.md`, update `sag_speech_agent`'s contract (`update_saga_config`), and coordinate the synchronized transition across every affected Track together.
