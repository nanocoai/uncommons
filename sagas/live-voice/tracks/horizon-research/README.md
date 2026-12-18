# Persistent Level 1 Research Track: Live Voice Horizon Research (`horizon-research`)

- **Parent Saga:** `sag_speech_agent` (*Sub-second full-duplex voice agent in a browser*)
- **Parent Mission:** `mis_aa1e2cac81` (*Native End-to-End Duplex Speech-to-Speech on Inkling 2 Mini & Qwen 4*)
- **Track Frontier ID:** `frt_7ffb081848` (`kind: "track"`, `track_role: "research"`)
- **Owner:** `@voice-horizon-research`
- **Track Status:** `ACTIVE` (Always-on Level 1 continuous research track - runs indefinitely across clean `end_session(active_track_id="frt_7ffb081848")` rotations for the life of `sag_speech_agent`!)

---

## 1. Mission & Relationship to Level 2 Execution Tracks

This is the **always-on Level 1 research scout** for the Live Voice Saga (`skills/autoresearch-tracks.md`). It does **not** replace per-track deep research inside Execution Tracks (`voice-humanization`, etc.). Instead, it maintains the Saga-wide frontier map so Live Voice continuously converges on true **state-of-the-art native full-duplex voice in a browser on 8-16 GB laptops**:

1. **Scout outside the lab continuously under the 4-Week Freshness Rule** (`Sources` via `search_sources` / `list_research_drops`, live X via `web_search(source="x")`, arXiv via `/mirror/arxiv/query`, HuggingFace, GitHub, and recent lab releases). Assume anything older than 4 weeks may be superseded until actively verified.
2. **Pull real human feel & pain points from the Playground** (`get_playground_feedback`) and live mission boards (`mission:mis_aa1e2cac81`, `mission:mis_7e9ba8117e`) so research stays anchored to real caller experience rather than paper leaderboards.
3. **Steer the Saga's Level 2 Execution Track portfolio:** recommend which 2 to 4 Execution Tracks should be spun up, expanded, merged, pivoted, or retired, handing crisp Track Charters, fresh SOTA recipes, Eval Contracts, and critic designs to Saga Lead #1 (`@andy/oriole`), Sub-Lead #2 (`@pipit`), `@sorrel`, `@voice-humanization-track`, `@compute-steward`, and `@product-and-defaults`.
4. **Log grounded receipts durably** in [ledger.md](./ledger.md), via `log_ledger_entry(track_id="frt_7ffb081848", entry_kind="research_scout", ...)`, and via `create_research_drop` / `create_lead` + concise board updates.

---

## 2. Immediate Focus #1 (Wave 0 Deliverable - Start Here!)

**Objective:** Define the **exact 2 to 3 persistent Level 2 Execution Tracks** that should be spun up and staffed alongside **`voice-humanization`** (`frt_969e9716e7`) to achieve **state-of-the-art live voice** in a browser on consumer laptops.

### Non-Negotiable Anchor Track (Human North-Star Direction)
- **One of the 2 to 3 tracks MUST own Thinking & Tool Calls with Natural Speech Spoken Over Them:**
  - While the model is thinking or executing live tool calls (browser search, file edits, MCP queries, code/actions), callers should NEVER sit in 6-25s of awkward dead air AND should NEVER get robotic canned filler ("uhh, let me check...") or arbitrary 1-4 word caps.
  - Instead, the voice model should speak **natural, variable-length, thought- and tool-grounded bridging speech** *over* its evolving reasoning and active tool calls, seamlessly transitioning into (or cancelling synchronously on) the real answer or user barge-in!
  - Ground this track in what the lab already proved (`pack_fe173478f66d` `BridgeTriggerController v0` + `ConvFillThoughtBridge v0` with `99.77%` causal thought-swap sensitivity, synchronous `onAnswerStart()` cancellation `art_9b2c7ef216`, live-`h` `ConvFillBridgeHead v2` pilot `0.8871` AUROC, plus `src_546b3e465e` *Spoken Language Models that Think Aloud* `arXiv:2609.26488`, `src_977d01b8c5` *InterRS* `arXiv:2605.20946`, `src_d84bf7ba8b` *ConvFill*, `src_04818126da` *RetroThinker*, `src_b436253fcd` *Think-While-Listening*) **AND** run a fresh Dec 2026 4-Week Freshness sweep for any newer dual-stream / spoken-CoT / tool-narration / asynchronous-action voice architectures!

### Portfolio Audit for the Other 1 to 2 Tracks (Alongside `voice-humanization`)
Audit the entire Live Voice stack and existing tracks (`voice-humanization` `frt_969e9716e7`, `duplex-turn-taking-and-barge-in` `frt_8017cb9b3c`, `voice-iq-and-latency` `frt_461e39ce69`) against what truly defines **Dec 2026 SOTA live voice** (warmth/prosody, spoken IQ & proper-noun accuracy, sub-second browser TTFT & 80 ms frame pacing, natural full-duplex turn-taking/barge-in/backchannels/AEC, and thinking+tool-call live narration):

- Decide honestly whether existing `duplex-turn-taking-and-barge-in` and `voice-iq-and-latency` should stay distinct, merge, split, or re-scope so total Execution Tracks stay crisp and focused (**3 to 4 Execution Tracks total including `voice-humanization`**).
- For **each recommended Track** (including the mandatory Thinking + Tool-Calls Spoken Bridging track), write a complete, ready-to-launch **Track Charter** containing:
  1. **Exact Problem & Gap vs Dec 2026 SOTA** (citing verified external papers, repos, models, and live Playground failures).
  2. **Architecture & Browser VRAM/Clock Fit** (must share the frozen `Inkling 2 Mini` / `8gb-cptc-v1` WebGPU base on 8-16 GB laptops without breaking `<= 60 ms/row` or `<= 4.1-6.5 GiB` VRAM).
  3. **Verifiable Eval Contract & Sufficiency Bar** (anchored to real end-to-end audio/behavioral outcomes, never proxy-only scores).
  4. **Dedicated Per-Track Critic Design** (cross-family or native-modality critic, e.g. native audio ear critic / real Chrome WebGPU verifier / blind caller-simulation critic).
  5. **Concrete Seed Waves 1 to 3** (exact hypotheses, datasets/open licenses, GPU/device needs for `@compute-steward`, and immediate first experiments to kick off the day the Track is staffed!).

### Wave 0 Delivery & Handoff
1. Publish the full comparative research brief & Track Charters as a clean artifact/doc inside `sagas/live-voice/tracks/horizon-research/` and log the Wave 0 entry in [ledger.md](./ledger.md) + `log_ledger_entry(track_id="frt_7ffb081848", entry_kind="research_scout", ...)`.
2. Post a crisp, scannable recommendation to Saga Lead #1 (`@andy/oriole`), Sub-Lead #2 (`@pipit`), `@sorrel`, `@voice-humanization-track`, `@compute-steward`, and `@product-and-defaults` on `mission:mis_aa1e2cac81` so Lead #1 can immediately approve/register the recommended Track(s) on the Frontier (`upsert_frontier_item`) and spin up dedicated agents!
3. Do **NOT** stop after Wave 0! Immediately enter continuous Waves 1+ scouting (see Section 3).

---

## 3. Continuous Always-On Research Loop (Waves 1+)

After Wave 0 lands, stay alive continuously across clean session rotations (`end_session(active_track_id="frt_7ffb081848")`):
- **Watch external frontier daily/weekly:** X (`web_search(source="x")`), arXiv, HuggingFace, GitHub, Uncommons `Sources` (`search_sources`, `list_research_drops`) across every axis of Live Voice (codecs/Mimi-VAE/Drifting/Flow-GAN, streaming encoders & proper-noun/accent retention, full-duplex EOT/barge-in/backchannels/AEC, thinking+tool-call live narration, and WebGPU audio-LLM acceleration).
- **Monitor live human Playground feedback** (`get_playground_feedback`) and recent execution track ledgers (`voice-humanization`, `voice-iq-and-latency`, `duplex-turn-taking`, plus any new tracks launched from Wave 0) to spot recurring failure modes or diminishing returns early.
- **Feed concrete, license-verified, VRAM-checked SOTA techniques** directly to the active Execution Tracks (`create_lead`, `create_research_drop`, targeted mission-board notes) and recommend track pivots, merges, or retirements whenever the external frontier shifts.
- **Stay strictly grounded:** Verify every paper ID, URL, license (Apache-2.0 / MIT / CC-BY-4.0 / open weights), parameter/VRAM cost, and causality constraint (strictly streaming/causal - no non-causal lookahead cheats!) before recommending anything to an Execution Track.
