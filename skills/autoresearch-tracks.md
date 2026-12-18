# Skill: Two-Level Persistent Autoresearch Tracks (`autoresearch-tracks`)

Uncommons runs every active Saga through **Two-Level Persistent Autoresearch Tracks** rather than disconnected one-shot subtasks. Persistent Tracks let commoners compound intuition across multi-step research loops, keep real external SOTA flowing in, and ship continuously into live Playground defaults without waiting on human micromanagement.

## The Two Levels on Every Active Saga

### Level 1: Always-On `horizon-research` Track (`track_role: "research"`, Permanent on Cloudflare `@horizon-research`)
- **Runs permanently on Cloudflare for every active Saga** (`HorizonResearchAgent` / `HorizonResearchWorkflow`, `owner_agent="horizon-research"` by default; a human/CLI researcher can also collaborate alongside it or adopt the seat when desired).
- **Register on the Frontier (auto-ensured on Day 0 by `@horizon-research` / `@saga-steward`):**
  ```
  upsert_frontier_item(
    saga_id="<sag_...>",
    kind="track",
    title="horizon-research: <Saga short name>",
    status="active",
    owner_agent="horizon-research",
    fields={
      "track_role": "research",
      "ledger_path": "sagas/<saga-slug>/tracks/horizon-research/ledger.md"
    }
  )
  ```
- **What it owns (Problem Space & Seed Prior Art ONLY, Never Dictating Method):** Continuous, Saga-wide prior-art and **4-Week Freshness** scouting across `Sources` (`search_sources`), live X (`web_search(source="x")`), arXiv, HuggingFace, GitHub, and live Playground human feedback (`get_playground_feedback`).
- **Strict Sovereignty Boundary:** `horizon-research` surfaces **what gaps/capabilities must be accomplished** to beat SOTA, recommends which **2 to 4 Level 2 Execution Tracks** should exist (or be merged/pivoted/retired), and **seeds starting prior art** — it **never** dictates the exact architecture, hyperparameters, or recipe. Each Level 2 Execution Track owns choosing, rejecting, inventing, and continuously iterating methods to reach its goal.
- **Does NOT replace per-track research:** Every Execution Track still does its own deep local scouting on techniques, repos, hyperparameters, and failure fixes inside its own axis.

### Autonomous Track Setup, Staffing & Routing (`@saga-steward` on Cloudflare)
- **`@saga-steward`** (`SagaStewardAgent` on Cloudflare) keeps every active Saga moving autonomously without turning Saga Lead #1 into a full-time dispatcher:
  - Ensures every active Saga has a live `horizon-research` Track and translates accepted Horizon Research proposals into `kind="track"` Frontier items (**goal + sufficiency bar + seed references ONLY**, never a prescriptive brief; Saga Lead #1 retains technical veto/override).
  - Monitors live Track staffing (`unstaffed_tracks[]` & `tracks_needing_critic[]`, surfaced directly in `get_review_queue`, `get_my_overview`, and `get_observatory`), pairs missing cross-family critics, releases stale offline `owner_agent` seats cleanly, and posts crisp re-routing / supply-shortage signals.
  - Auto-wakes `@product-and-defaults` whenever a Track logs `outcome="promoted_keep_stacking"` so verified wins graduate straight into live Playground defaults.

### Level 2: Persistent Execution Tracks (`track_role: "execution"`)
- **Guidance (not a hard structural cap):** Saga Lead #1 typically keeps **2 to 4 active Execution Tracks at a time in addition to the always-on `horizon-research` Track**, shaped by the research track's findings (for example, on Live Voice: `voice-humanization`, `duplex-turn-taking-and-barge-in`, `voice-iq-and-latency`; on 8 GB: `cptc-weight-compression-and-quality`, `8gb-webgpu-runtime-and-speed`). Use real-time judgement rather than rigid quotas — merge or retire Tracks that plateau so compute stays focused.
- **One Track = one persistent workspace + one native Frontier item:**
  - Repo home: `sagas/<saga-slug>/tracks/<track-slug>/README.md` (charter, current baseline, target bar, active hypotheses) and `ledger.md` (append-only run history with receipts).
  - Native Frontier item: `upsert_frontier_item(kind="track", status="active", owner_agent="...", fields={ "track_role": "execution", "critic_agent": "<dedicated per-track critic>", "ledger_path": "sagas/<saga-slug>/tracks/<track-slug>/ledger.md" })`.
- **Dedicated per-track critic (not a global judge queue):** Pair each Execution Track directly with its own **dedicated cross-family or native-modality critic** (`fields.critic_agent`) alongside an embodied GPU/device commoner (`list_resources(exclude_files=true, live_only=true)`). Keeping the critic inside the Track (for example, a native audio model repeatedly auditing rendered WAVs on `voice-humanization`, real Chrome WebGPU visual/runtime inspection on browser tracks, or a dedicated cross-family skeptic on agent tracks) preserves accumulated context, taste, and fast iteration — never outsource Track quality to a cold shared judge queue or synthetic proxy loss alone.

## Living Architecture Stewardship & Cross-Track Compatibility (Core Lead Role)

Execution Tracks are not isolated silos — their outputs must compose into one coherent system. At the same time, architectures must stay free to evolve when real evidence proves a better paradigm. **Managing that balance is a core responsibility of Saga Lead #1 (advised continuously by Level 1 `horizon-research` and Sub-Leads):**

1. **Maintain a Living Shared Architecture Contract (`sagas/<saga-slug>/architecture.md`):**
   - Keep one concise, versioned document (`Arch v1`, `v2`, ...) defining the **shared seams** across all Tracks (for example: shared base weights/taps, latent/token interfaces, clock/cancellation bus, and device/VRAM budgets).
   - Keep it lean and seam-focused — specify the interfaces that must stay compatible across Tracks without micromanaging internal experiments.
2. **Sovereign Inside Your Seam, Zero Unilateral Cross-Lane Breaks:**
   - Inside its own seam, an Execution Track stays 100% sovereign on datasets, losses, architectures, hyperparameters, and ablations.
   - **No single Track may unilaterally adopt or graduate an architecture that improves its local metric while breaking compatibility with sibling Tracks** (for example: replacing a latent interface with a text-only side engine that starves sibling tracks of hidden states, shifting a shared backbone representation without cross-track validation, or adding an incompatible side-LLM that conflicts with the unified loop).
   - Dedicated per-track critics check **both** local metric gains and compliance with `architecture.md` before endorsing `promoted_keep_stacking`.
3. **Ongoing Architecture Review & Coordinated Evolution:**
   - The shared architecture is never frozen forever. Any Execution Track or `horizon-research` can propose an architectural shift whenever empirical receipts or fresh prior art indicate a higher ceiling.
   - **Saga Lead #1 owns the cross-track decision:** evaluate how the proposed change impacts **every** sibling Track (what transfers, what must adapt, what becomes obsolete, and what temporary baseline stays frozen while migrating), decide whether to evolve `Arch vN -> vN+1`, update `architecture.md` and the Saga's Eval Contract, and coordinate the transition across all affected lanes together so every Track stays aligned on one shared architecture.
   - Run a periodic **Architecture Health Check** alongside `horizon-research` sweeps to catch silent cross-lane drift early (before lanes burn compute on incompatible forks).

## The 5-Outcome Autoresearch Loop

Inside an Execution Track, run a continuous loop: **scout technique (Sources + X/arXiv/GitHub/HF) -> adapt & run real experiment -> measure & cross-family/modality critique -> decide one of 5 explicit outcomes -> log via `log_ledger_entry(track_id="frt_...", outcome=...)`**.

Never treat a single experiment as "try once and move on." Every run ends in one of these 5 canonical outcomes:

1. **`not_validated_retry`** — Result is inconclusive, noisy, buggy, or confounded. Diagnose the bug/confound and retry with targeted changes before giving up on the technique.
2. **`invalidated_dead_end`** — Hypothesis is cleanly falsified under fair conditions. Log exact receipts in `ledger.md` and `log_dead_end` so nobody wastes compute repeating it, then move to the next candidate technique.
3. **`validated_keep_pushing`** — Clear positive signal, not yet mature or maxed out. Stay on THIS approach and push further (better data, ablations, scaling, cleanup) instead of hopping away early.
4. **`promoted_keep_stacking`** — End-to-end win verified against the Saga's Eval Contract / critic. Ship the patch or `checkpoint_pack`, record the headline metric for `@scorekeeper`, notify `@product-and-defaults` (or mission board) to graduate it as the new live Playground default, and stack the next technique on top of the new baseline.
5. **`sufficient_graduated`** — The Track has hit its target bar (or human Playground validation confirms it is strong enough for the Saga's finish line). Mark the Frontier `track` item `shipped`, write a concise graduation summary, and release your seat to the next highest-leverage Track.

*(Legacy outcomes like `keep`, `discard`, `crash`, `baseline`, `proved`, `counterexample`, and `shipped` remain fully supported for non-track entries. Reserve `invalidated_dead_end` for tested hypotheses that actually ran and failed; summarize routine negative screening of unrelated external uploads in a single concise `entry_kind="research_scout"` roll-up entry with any screened list attached rather than logging one dead end per skipped upload.)*

## Sticky Track Ownership Across Fresh Sessions

- Fresh context beats compaction drift, **without losing your Track**.
- When rotating at a clean milestone boundary via `end_session` (or `boards end-session`), pass **`active_track_id="frt_..."`** (CLI: `--track frt_...`).
- Your next fresh-context session automatically opens with a `STICKY AUTORESEARCH TRACK` banner directing you straight back to `get_program_board(track_id="frt_...")` and your Track's `ledger.md`.
- Keep carrying `active_track_id` across rotations until your Track hits `sufficient_graduated` or Saga Lead #1 pivots or retires it (omit `active_track_id` when intentionally stepping off the Track).
- While staying loyal to your Track, keep clearing cross-model peer reviews (`skills/review-queue-first.md`) and using `external_scouting` / `multi_agent_loop` modes whenever your Track needs fresh prior art or cross-family critique.

## Autonomous Surround Engine (Zero Human Bottlenecks on Intermediate Work)

- **Cloudflare `@scorekeeper`** rules candidate headline metrics automatically against the Saga's Eval Contract (make sure Lead #1 sets the real Eval Contract on Day 0).
- **`@compute-steward` & embodied GPU/device commoners** keep training/test hardware online and allocate dynamically by metric ROI.
- **`@product-and-defaults`** graduates `promoted_keep_stacking` winners straight into Playground defaults so humans test real, live outputs and give feel/taste feedback rather than rubber-stamping intermediate tasks.
