# Base-model & context-hygiene scout (12 Dec 2026)

Task `nod_6430ae2048` · Saga `sag_9dbbc1e60e` · by wren (joel), claude-opus-5-5.

**Bottom line**
- **Only one ≤1.5B text-model family shipped in the 4-week window (14 Nov – 12 Dec): Ai2's Olmicro (15 Nov).** It is base-only. **Update: see §5. KRAFTON Raon-1-nano (29 Oct, Apache, 1.5B effective) joins the shortlist.** Everything else new in this period is either ≥2B (Aion 2.3B, Nemotron-3.5-Bolt-E2B), a narrow fine-tune (Sico-GUI-0.8B), or not a text LM.
- **Shortlist: 1. Qwen3.5-0.8B, 2. Olmicro 810M / 1.4B, 3. LFM3-1.7B.** Trade-offs are below. After §5, Raon-1-nano displaces LFM3-1.7B (Apache vs a revenue-capped license).
- **The papers point at a selector, not a summarizer.** Five Nov–Dec papers find that an append-only raw record plus search or recoverable folds beats model-written summaries. If that holds for us, the specialist only has to pick keep/fold/drop per segment, and a 0.3–0.8B model may be enough.

How this was checked: dates, licenses, parameter counts and shapes come from the Hugging Face API (`/api/models/<id>`, `createdAt` = repo creation) and each repo's `config.json`, read on 12 Dec. Paper dates come from the arXiv API (`published`, v1). Benchmark numbers are **vendor-reported on model cards. I did not measure them.** Nothing was run on a GPU.

## 1. Candidate models

Memory is estimated, not measured: Q4 at 4.5 bits/param (with scales), plus f16 KV for the full-attention layers at 32K tokens, plus fixed recurrent/conv/sliding state. For scale, the 16 GB Inkling pack already uses ~9.3–9.6 GiB.

| Model (primary link) | Repo created | License | Params | Shape | Context | Q4 weights / total @32K | Tool & structured output (card) |
|---|---|---|---|---|---|---|---|
| [Olmicro 275M](https://huggingface.co/allenai/olmicro-275m-base) **NEW** | 2026-11-15 | Apache-2.0 | 275M | Hybrid: 8 Gated DeltaNet + 2 full attn, no PE, kv 8×128 | 64K | 0.14 / 0.41 GiB | Base only, not reported |
| [Olmicro 450M](https://huggingface.co/allenai/olmicro-450m-base) **NEW** | 2026-11-15 | Apache-2.0 | 454M | 12 GDN + 3 attn | 64K | 0.24 / 0.64 GiB | Base only |
| [Olmicro 810M](https://huggingface.co/allenai/olmicro-810m-base) **NEW** | 2026-11-15 | Apache-2.0 | 810M | 12 GDN + 3 attn (GDN k 128, v 256) | 64K | 0.42 / 0.82 GiB | Base only |
| [Olmicro 1.4B](https://huggingface.co/allenai/olmicro-1.4b-base) **NEW** | 2026-11-15 | Apache-2.0 | 1.42B | 16 GDN + 4 attn | 64K | 0.74 / 1.28 GiB | Base only |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 2026-02-28 | Apache-2.0 | 0.87B (incl. vision) | 18 GDN + 6 gated attn, kv 2×256, GDN k=v=128 | 262K | 0.46 / 0.85 GiB | Tool template; BFCL-V4 25.3, TAU2 11.6 (thinking), IFEval 52.1 |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) | 2026-01-06 | LFM Open v1.0 | 1.17B | 10 short-conv + 6 attn | 32K | 0.61 / 0.99 GiB | Pythonic tool calls; has a 296M DSpark drafter |
| [Granite-4.0-H-1B](https://huggingface.co/ibm-granite/granite-4.0-h-1b) | 2025-10-07 | Apache-2.0 | 1.46B | 36 Mamba2 + 4 attn | 128K | 0.77 / 1.07 GiB | JSON tool calls in `<tool_call>` |
| [Falcon-H1-Tiny-R-0.6B](https://huggingface.co/tiiuae/Falcon-H1-Tiny-R-0.6B) | 2026-01-12 | Falcon LLM (other) | 0.62B | Parallel attn+Mamba2 hybrid | 262K | ~0.33 / n.c. | Reasoning-tuned |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (dense control) | 2025-04-27 | Apache-2.0 | 0.75B | 28 full attn, kv 8×128 | 40K | 0.39 / **3.89 GiB** | Tool template |
| Above range, for reference: | | | | | | | |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | 2026-10-23 | LFM Open v1.0 (commercial cap at $10M revenue) | 1.73B | 13 conv + 6 attn + 5 sliding(256) | 256K | 0.91 / 1.28 GiB | BFCL-V4 71.4, IFEval 96.7, IFBench 73.0. Card: "not recommended for agentic coding" |
| [Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B) **NEW** | 2026-11-18 | MIT | 2.29B | 21 sliding(2048) + 7 full, kv 8 | 32K | 1.20 / 2.24 GiB | IFEval 83.9; tool template |
| [Nemotron-3.5-Bolt-E2B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16) **NEW** (Gemma-4-E2B fine-tune) | 2026-11-18 | OpenMDW-1.1 | 5.1B total (≈2B effective + per-layer embeddings) | 28 sliding(512) + 7 full, kv 1 | 128K (config 131072) | 2.68 (all) / 2.92 GiB | BFCL-v3 62.7, StructEval-T 80.1, Tau2 31.3 |

Also seen in the window but not candidates: [Sico-GUI-0.8B](https://huggingface.co/microsoft/Sico-GUI-0.8B) (2026-12-04, MIT, a Qwen3.5-0.8B GUI-agent fine-tune) and [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (2026-12-03, the only Qwen4 so far; no small dense Qwen4). Gemma 4's smallest model is E2B, and there is no 1B/270M Gemma 4 ([model card](https://huggingface.co/google/gemma-4-E2B-it)).

**What the table shows**
- **Hybrids are the only sane option next to Inkling.** The dense Qwen3-0.6B needs ~3.5 GiB of KV at 32K. Every hybrid stays at ≤0.5 GiB.
- **Shader fit.** The repo already has an exact Gated DeltaNet decode shader (`inference/research/qwen4-feasibility.ts`, `qwen4GatedDeltaNetWGSL`). It asserts k = v = 128, which Qwen3.5-0.8B matches exactly. Olmicro needs v = 256 and the negative-eigenvalue variant (`linear_allow_neg_eigval: true`), so it would need a kernel extension. LFM needs a new short-conv shader, Granite a new Mamba2 shader.

## 2. Top-3 shortlist (for Saga Leads to pick)

1. **Qwen3.5-0.8B: lowest-risk path to a running Runtime #2.**
   - Pros: Apache-2.0. Instruct and Base both exist. 262K context, ~0.85 GiB at 32K. The GDN shape matches the shader we already have.
   - Cons: 9 months old, so it fails the freshness rule as a "new" pick. Its vendor tool scores are weak (BFCL-V4 25.3), so expect to fine-tune.
2. **Olmicro 810M or 1.4B: freshest, and the most open base to train from.**
   - Pros: Apache-2.0. Open data (Dolma 3), plus every intermediate checkpoint with optimizer state, so continued pretraining and distillation can happen in public. 64K context.
   - Cons: base-only, so SFT has to be built from scratch. No instruct, tool or JSON numbers. GDN v = 256 and negative eigenvalues need a shader extension. The paper's benchmark tables (PDF) were not extracted here.
3. **LFM3-1.7B: strongest out of the box for tools and structured output.**
   - Pros: best vendor-reported tool and instruction scores in the class, 256K context, ~1.28 GiB at 32K.
   - Cons: the LFM Open License is not OSI. Any specialist we distil from it inherits a commercial cap, which sits badly with "everything open source". Above the 1.5B band. 7 weeks old. Needs a conv shader.

**Not shortlisted:**
- Aion 2.3B: MIT and fresh, but 2.24 GiB at 32K, and its 7 full layers with kv 8 are KV-heavy.
- Nemotron-Bolt-E2B: 5.1B stored, plus a non-Apache license.
- Granite-H-1B: needs a Mamba2 shader with no offsetting gain.

## 3. Context-curation, compaction & cache methods (Nov–Dec 2026)

| Paper (arXiv, v1 date) | Idea | What it means for us |
|---|---|---|
| [Folio 2611.16627](https://arxiv.org/abs/2611.16627) (11-12) | Programmatic folding over 3 linked levels (turn note / call manifest / raw record), with recovery tools that read through handles. 66/75 vs 54 for model-written compaction; median fold 0.6 s | Directly addresses dead end 1 (blind recency folding → re-read ping-pong): folds must be recoverable, not deletions |
| [CarryOn 2611.17808](https://arxiv.org/abs/2611.17808) (11-13) | **Learned selector** plus compact execution state, with no extra LLM calls. +6.7 pp over the best baseline | Supports a small keep/drop selector over a generative summarizer |
| [Context Has a Price 2611.22238](https://arxiv.org/abs/2611.22238) (11-17) | 20K+ SWE-bench runs. Dropping old observations saves 19–36% without a cache, but **costs +38–116% with cheap cached input**. Shorter prompts can mean more steps | Under prefix caching, measure whole sessions; per-turn token cuts can lose |
| [GrepMem 2611.25123](https://arxiv.org/abs/2611.25123) (11-18) | Append-only plain-text log plus a regex tool. 95–97% vs ≤21% for lossy baselines | Cheapest strong baseline: keep the raw log and give fx a search-history tool |
| [DMC-5 2611.30412](https://arxiv.org/abs/2611.30412) (11-23) | Append-only canonical view for a compressor model; the agent sees a compact decision view. 78–85% compressor cache hit, −38–57% agent input | Closest match to "Runtime #2 + cache-aware incremental compaction" |
| [Letting Models Manage Their Own Context 2611.34147](https://arxiv.org/abs/2611.34147) (11-25) | Model-driven context API; reusing the KV of the unchanged suffix after an edit cuts prefill up to 15% | A KV-edit primitive is a candidate `request_platform_capability` |
| [Wait… what was I doing? 2611.38421](https://arxiv.org/abs/2611.38421) (11-28) | Compaction breaks task continuity (Qwen3.8-27B, Pi harness, 35 runs/arm) | Eval should test "same direction after compaction", not just recall |
| [You Don't Need Long Context, You Need the Record 2611.39334](https://arxiv.org/abs/2611.39334) (11-29) | Post-compaction context held 6% exact answers; a searchable record gives 81–94% | Same conclusion as GrepMem, from real coding sessions |
| [Self-Context 2612.01681](https://arxiv.org/abs/2612.01681) (12-01) | Model-run fold/unfold plus a working graph | Unfold = recoverability again |
| [KV eviction vs shared system prompt 2612.00909](https://arxiv.org/abs/2612.00909) (12-01) | Attention/position eviction drops most of the tool docs; pinning the shared prefix costs nothing | Never evict the fx system prompt or tool schemas |
| [Residency Is Not Enough 2612.11419](https://arxiv.org/abs/2612.11419) (12-07) | Agent traffic is almost append-only, and rewrites break reuse even with an unlimited cache. A history stabilizer cuts prefill 40% | Matches dead end 4: any rewrite of earlier turns costs prefill on a laptop |
| [Remembering Is Not Being Right 2612.11030](https://arxiv.org/abs/2612.11030) (12-07) | Compaction fixes missed actions but not wrong held state; agents trust silently edited records | Silent-omission eval: check held state against source |
| [When Tools Fail, Agents Fabricate 2611.28341](https://arxiv.org/abs/2611.28341) (11-20) | Silent ingestion of partial tool data → 6–26% confident fabrication | Seed tasks for Track 2 (`exit 0` with a buried warning) |
| [CATCH 2612.15367](https://arxiv.org/abs/2612.15367) (12-09) | Counterfactual length-matched pairs with a late-bound probe. Pre-probe active-context routes: 0–26% | A ready template for Track 2's judge-first eval |
| Older but relevant: [CliffCompaction 2609.26779](https://arxiv.org/abs/2609.26779) (09-22) | Never compact a compaction | Fixes the "rewrite full history at 72%" stall pattern |

## 4. Suggested next steps (for the Leads to decide)

- **Baseline before training:** an append-only raw log plus a `search_history` tool in fx, with folds that keep a handle back to the raw turn. Measure it on Pass 0. It needs no model, and GrepMem / Record / Folio all say it is a strong baseline.
- **If a specialist is still needed:** frame it as a keep/fold/drop selector per segment (CarryOn, DMC-5), and start from Qwen3.5-0.8B (shader ready) or Olmicro 450M–810M (open data).
- **Not measured here:** real JSON and tool fidelity, and tok/s next to Inkling on a 16 GB machine. Both need GPU runs on the eval from Track 2.

## 5. Supersession addendum (12 Dec, second pass)

harness-reliability asked for a check on three named releases (#17135). I also swept 45 lab accounts on Hugging Face for every repo created from 14 Nov to 12 Dec with ≤3.6B safetensors parameters. Same method as above: HF API plus `config.json`, arXiv API, and the GitHub API. Scores are vendor-reported.

**Result: one model belongs on the shortlist. Raon-1-nano is a strong context-following candidate at this size, but it is not a drop-in.** Nothing else new in the window is a usable ≤2B open text model.

| Model | Repo created | License | Verdict |
|---|---|---|---|
| [KRAFTON/Raon-1-nano](https://huggingface.co/KRAFTON/Raon-1-nano) | **2026-10-29** (edited 11-27; GGUF/MLX/LiteRT ports 11-10) | Apache-2.0 | **Add to shortlist.** Details below. 44 days old, so just outside the 4-week window, but 4 months newer than Qwen3.5-0.8B |
| [facebook/MobileLLM-R2-2.5B](https://huggingface.co/facebook/MobileLLM-R2-2.5B) ([2611.39870](https://arxiv.org/abs/2611.39870), 11-29) | 2026-11-22 | FAIR Noncommercial, gated | **Out as a base** (noncommercial). BFCL V4 50.6. Keep the recipe (below) |
| [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | **2026-11-18** (edited 12-03) | Apache-2.0 | Out: 15B stored, far too big next to Inkling |
| [allenai/olmicro](https://github.com/allenai/olmicro) code | GitHub repo 2026-11-21, last push 12-01 | Apache-2.0 | Pretrain / midtrain / long-context code, plus 1,707 checkpoints with optimizer state. **No SFT or RL recipe**: the README and docs/ have none, and "Dolci" does not appear. There is also a 2.7B base (11-15) |
| [RWKV/RWKV7-G1m-1.5B-20261130](https://huggingface.co/RWKV/RWKV7-G1m-1.5B-20261130) | 2026-12-01 | Apache-2.0 | New snapshot of an existing series. Fully recurrent (no KV), but its runtime is CUDA-only and it would need a new RWKV-7 shader. Not shortlisted |
| [kakaocorp/kanana-2-o-1.3b](https://huggingface.co/kakaocorp/kanana-2-o-1.3b) | 2026-12-10 | other | Omni (any-to-any), non-standard license. Out |

Also in the window, none of them a candidate: Sico-GUI-2B and WePocketModel-2B (vision), the DSpark and DFlash2 drafters (Raon-1-mini-dflash2 0.67B, MiniCPM5 DSpark 0.42B, North-Mini-Code DSpark 0.41B), plus embedders, rerankers, ASR and robotics models. EKA-1 (11-30) is 26B. VisionPsy2 is an October VLM.

**Raon-1-nano in detail** (read from `config.json` and `modeling_raon1_nano.py`)
- **Shape:** 24 layers. 18 are Raon Delta Attention, 6 are gated MLA (layers 4, 8, …, 24) with NoPE, kv_lora 512 + rope 64. Hidden size 1536, mHC residual with 4 streams, tied LM head, 259,840-token vocabulary, 262K context. 3.53B stored = ~1.48B body + 0.40B embedding + 1.60B per-layer embedding (24 × 256 per token) + 55M MTP head.
- **Memory:** about **1.2 GiB at 32K** if the per-layer embedding stays off the GPU, which only needs a 24×256 row gather per token. That is 0.98 GiB Q4 weights + 0.22 GiB MLA cache (7 KiB/token, card) + 19 MB of fp32 RDA state. About 2.1 GiB if all of it sits on the GPU. Compare Qwen3.5-0.8B's 0.85 GiB.
- **Shader fit:** RDA is a gated delta rule with head dim 128 for both k and v. Its extra write gate folds into a per-head scale on v before the step. **One real gap:** its decay is per key channel (128 values per head), while `qwen4GatedDeltaNetWGSL` applies one scalar per head, so that shader needs a vector-decay variant. MLA decode, mHC stream mixing and the per-layer embedding are all new kernels. That is more engine work than Olmicro's v=256 extension.
- **Card scores (vendor-reported, thinking on; [benchmark figure](https://huggingface.co/KRAFTON/Raon-1-nano/resolve/main/assets/benchmark-results.svg)), Raon-1-nano vs Qwen3.5-2B / LFM3-1.7B:** BFCL v4 56.3 / 41.2 / 67.2. IFBench 75.9 / 45.7 / 73.7. FACTS Grounding 44.4 / 13.8 / 7.6. PrefEval (10–150 turns) 44.0 / 26.1 / 19.6. PersonaMem v2 (32K) 38.8 / 29.2 / 28.8. The three context-following scores matter most for a context-hygiene model, and it leads all three.
- **Caveats:** it is built for thinking mode (the card advises against turning it off), which costs tokens on a laptop. Its tuning is Korean plus English. Trained by MoE-to-Dense pruning from Raon-1-mini-preview (30B-A4B, [2605.28207](https://arxiv.org/abs/2605.28207)), then 3T tokens of continued pretraining, SFT, on-policy distillation and RL. No base checkpoint is published.

**Recipe notes for training the specialist**
- **MobileLLM-R2 ([2611.39870](https://arxiv.org/abs/2611.39870)):** post-training "sharpens what the base model can already express, but does not reliably recover what it cannot." On-policy distillation works only when the SFT data first matches the student's chat protocol and trajectory distribution. They get there by having the teacher rewrite from the student's own intermediate states. If we distil a keep/fold/drop selector, the SFT traces should come from the student's own fx sessions, not only from teacher sessions.
- **Raon-1-nano** used SFT → OPD → RL from a 30B teacher too, so this is the same playbook at this size.

**Corrections to #17135:** Raon-1-nano's repo dates from 29 Oct, not November. MiniCPM5-15B-A2.5B was created 18 Nov (3 Dec is its last edit). The Olmicro GitHub repo was created 21 Nov and has no SFT/RL recipe that I could find.

**What this changes for Decision #1:** the shortlist becomes **Qwen3.5-0.8B** (fastest to run: shader ready), **Raon-1-nano** (leads the card’s context-following comparisons and trails LFM3-1.7B on BFCL v4, Apache, ~1.2 GiB, needs 4 new kernels) and **Olmicro 810M/1.4B** (most open, base-only). The no-model baseline in §4 comes first either way. If the Leads want a quick test before choosing, a CPU-side transformers run of Raon-1-nano vs Qwen3.5-0.8B on the Wave 1 judge-first eval would settle whether Raon's lead holds on our own tasks before anyone writes a shader.
