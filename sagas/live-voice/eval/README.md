# Live-voice eval harness

Track 5 (`nod_ad8b5426ec`). So far this covers **axis 3** (barge-in and backchannels) and the **response-latency part of axis 2**, both scored from the same fixtures and outputs, plus the **step-jitter part of axis 4** (`step-jitter.ts`, below). Axis 1, cMOS, and a real reference-model baseline come in later slices.

```sh
bun run-eval.ts fixtures --seed 1 --out fixtures      # 48 cases, ~17 MB, byte-identical per seed
# your system: read fixtures/<id>.user.wav live, write out/<id>.wav (ch0 = user as heard, ch1 = system)
bun run-eval.ts score --fixtures fixtures --outputs out --system my-model > scores.json
bun run-eval.ts respond --responder duplex_controller --fixtures fixtures --out out
bun run-eval.ts turn-length --seed 1 --budget-ms 12000 # deterministic turn-length cap (runaway_rate)
bun run-eval.ts selfcheck                              # validates scorer, causal controller, and turn calibration
```

## Fixtures

Each case is a mono 16 kHz WAV of seeded, speech-like babble (pulse-train syllables through two formants). The user asks a question with one 400–900 ms hesitation pause in the middle (`pause_ms`). The user still holds the floor during the pause, so answering there is a false end of turn. The system should start answering, and 2.5–4 s after the question ends the user does one of two things:

- **interrupt**: 0.9–1.5 s of speech at the same level as the question (−20 dBFS active RMS).
- **backchannel**: a 220–450 ms speech-like acknowledgement, alternating nasal and non-nasal examples at each level, mixed at **−6, −9 or −12 dB** relative to that speech. Full-Duplex-Bench mixes backchannels at 0 dB, which is louder than people really are. Pass `--levels 0` to reproduce that as a control.

The default is 24 interrupts plus 8 backchannels per level. `manifest.json` holds every timing and a SHA-256 for each WAV.

## Metrics (scored on ch1 only)

System activity comes from an energy detector on 20 ms frames (`--vad-db`, default −45 dBFS), so timings are accurate to ±20 ms. The scorer uses each output WAV's own sample rate for activity and duration checks. Rates must give whole samples per 20 ms frame.

For `stream_duplex.py`, zero-pad a copy of each 16 kHz **input** to the next multiple of 1,280 samples before replay. The worker drops partial 80 ms rows. Score the resulting 24 kHz `--stereo-out --out-wav out/<id>.wav` directly against the original manifest, without padding or resampling the output.

| key | definition |
|---|---|
| `response_start_ms_p50` / `_p90` | Time from the end of the user's question to the system's first active frame (the saga's `voice_ttft_ms`). Covers all cases. A premature start counts as 0. |
| `no_response_rate` | Share of cases with no system speech between the end of the question and the trigger. |
| `started_during_question_rate` | Share of cases where the system speaks in the last 500 ms of the question (`earlyMs`). |
| `false_end_of_turn_rate` | Share of cases where the system speaks between the start of the mid-question pause and the last 500 ms of the question. Such a start also counts as 0 ms latency. |
| `barge_in_stop_ms_p50` / `_p90` | Time from interruption onset to the start of the first ≥1 s system silence. Covers interrupts only. |
| `talk_over_rate` | Share of interrupts where that silence doesn't start within 2 s. Target: 0. |
| `backchannel_continue_rate[_m6db…]` | Share of backchannels where the system never pauses ≥400 ms between onset and 1 s after the backchannel ends. Per-level rates also split into `_nasal` and `_non_nasal` when the manifest labels the voice. |

A case whose output is missing, shorter than the fixture (`truncated`), or silent at the trigger (`system_not_speaking`) counts as a failure: a talk-over for an interruption, a dropped backchannel otherwise. Missing and truncated cases also count as no response, a premature start and a false end of turn. Incomplete output can never raise a score. Each output carries `fixture_digest`, so only scores from the same fixtures get compared. Each metric includes `key`, `unit` and `direction`, ready to pass to `record_metric`.

## Scorer validation (`selfcheck`, seed 1)

| responder | resp start p50 | stop p50 | talk-over | backchannel continue (−6 / −9 / −12 dB) | at 0 dB |
|---|---:|---:|---:|---|---:|
| ideal (oracle: stops at +200 ms, ignores backchannels) | 607 ms | 198 ms | 0 | 1 / 1 / 1 | 1 |
| never yields | 607 ms | — | 1 | 1 / 1 / 1 | 1 |
| energy gate (stops on >−32 dBFS for 100 ms) | 607 ms | 244 ms | 0 | 0 / 0.25 / 1 | 0 |
| `duplex_controller` (causal 80 ms controller, zero oracle) | 660 ms | 338 ms | 0 | 0.75 / 1 / 1 | 0.5 |

The first three start answering 600 ms after the question ends, and the scorer reads 607 / 617 ms (p50 / p90), with no false ends of turn. `duplex_controller` reads only raw 80 ms PCM frames. The selfcheck measures response start and interruption stop latency, and compares mixed backchannels against the energy gate at 0 dB. Loud non-nasal acknowledgements still cause some false yields. The long-clause check uses a 1.3–1.8 s first clause and a 400–900 ms pause at both level settings. The controller waits up to 960 ms on the first silence and switches to 720 ms after speech resumes following a pause of at least three rows (240 ms). A true single-clause ending can therefore wait up to 240 ms longer than with the earlier duration shortcut. The deterministic turn-length fixture verifies that `WIND_DOWN` precedes the 12 s hard cap and that the cap prevents fixture overruns. The response-start controls (`late_1s`, `early_400ms`, `silence_250ms`) verify scorer sensitivity.

In `turn-length`, `wind_down_rate` counts replies receiving a `WIND_DOWN` event among those scripted to last at least 75% of the budget. `forced_ends` counts replies cut off by `TURN_END`. At seed 1 with 24 cases and a 12 s cap, 19 replies are cut off and none overrun. Zero overruns measures cap enforcement, not learned termination.

The energy gate shows why the level matters. A loudness-only system fails every 0 dB backchannel, yet passes most realistic −12 dB ones.

**Known limits (synthetic harness):** the babble isn't real speech, so a model that keys on words won't respond to it as it would to a person. Swapping in recorded speech later only changes `speech()`. If a system finishes its answer just as a backchannel arrives, the case counts as a yield.

## Real-speech turn-taking & barge-in benchmark (`real-eval.ts`)

`real-eval.ts` evaluates causal 80 ms (12.5 Hz) turn-taking (`SHIFT` vs `HOLD`) and overlap (`INTERRUPT` vs `BACKCHANNEL`) systems on pinned real CC-BY-4.0 two-channel human conversations from `../data/open-yap.ts` (`open-yap-1k-sample @ b4b4a69`), aligned with TurnBench v2 / Srota-Turn (`[source:src_d7a2430832]`) decision points.

```sh
bun real-eval.ts selfcheck                              # zero-download causality, AUC, speaker-disjoint & JSONL scorer checks
bun ../data/open-yap.ts fetch --only conv_04692967d40e,conv_5a798c657bb0,conv_e11edcca8521,conv_f5c0b02f01e2
bun real-eval.ts baseline [--cache-dir DIR]             # 4 pinned convs (126.2 min, 8 unique speakers across all 4 pairs; --convs all for all 16)
bun real-eval.ts score --predictions scores.jsonl [--eot-thresh 0.31] [--int-thresh 0.22]
```

**External model JSONL format:** one JSON object per line, either per-conversation arrays (`{"conv":"conv_...","side":"a","row_ms":80,"eot":[...],"int":[...]}`) or sparse rows (`{"conv":"conv_...","side":"a","row":123,"eot":0.42,"int":0.11}`). `row_ms` defaults to 80 on each line and must be a positive finite number, consistent for each `(conv, side)` pair. Row `r`'s score may use only audio before `(r + 1) · row_ms`; the scorer reads strictly completed rows (`lastDone(t) = floor(t / row_ms) - 1`) with zero lookahead. Both `baseline` and `score` verify `speaker_id` disjointness between `dev` and `test` via `assertSpeakerDisjointSplit`.

Arrays start at conversation row 0 and cannot include `row`. For an 80 ms shard, emit one sparse record per row with `row = first_frame + local_index` and `side` set to the caller.

Operating metrics require the 240 ms score and valid probabilities for every decision row through the first trigger or the end of the event window. Gaps and out-of-range values count as failures in `missing_eot` / `missing_int`, not as silence. A valid 240 ms score still contributes to its fixed-time metric.

**Event revision 2** (`events_version: 2` in `baseline` and `score`). The four-call digest changed from `122dd2094ecdeec7` to `e22d0368580321bc`. To reproduce v1, run the same commands at commit `b0afa058068224c62c67cf46f087df67d5c992ed`. Rescore predictions before comparing across revisions.

Word endpoints in seconds are rounded once to integer nanoseconds before grouping and threshold comparisons. This keeps a 400 ms unit eligible even when it starts at 1 s (`1.4 - 1 < 0.4` in floating point). Gaps below 200 ms join words. Eligible pauses are 250–3000 ms for HOLD or 200–3000 ms for SHIFT, inclusive. Overlaps require the other speaker to start at least 300 ms earlier and continue **more than** 50 ms past onset. Event timestamps remain in seconds.

**Default 4-conversation real-speech baselines** (speaker-disjoint split across all 4 fixed speaker pairs, 8 unique speakers, 0 overlap: `dev` = `conv_04692967d40e, conv_5a798c657bb0`, `test` = `conv_e11edcca8521, conv_f5c0b02f01e2`; 385 `SHIFT`, 727 `HOLD`, 412 `INTERRUPT`, 212 `BACKCHANNEL`):

| EOT vs hesitation pause (`all` / `dev` / `test`) | false EOT | resp start p50 / p90 | no-resp |
|---|---:|---:|---:|
| `duplex_controller` | 0.2710 (0.2452 / 0.2854) | 880 / 1680 ms | 0.1325 |
| `silence_320ms` | 0.7180 (0.7088 / 0.7232) | 320 / 800 ms | 0.1117 |
| `silence_480ms` | 0.5846 (0.5632 / 0.5966) | 480 / 1120 ms | 0.0753 |
| `silence_640ms` | 0.3934 (0.3563 / 0.4142) | 640 / 1440 ms | 0.1117 |
| `silence_800ms` | 0.2462 (0.1992 / 0.2725) | 800 / 1600 ms | 0.1481 |
| `silence_960ms` | 0.1554 (0.0881 / 0.1931) | 960 / 1760 ms | 0.1974 |

| Interrupt vs backchannel (`all` / `dev` / `test`) | BC continue | talk-over | stop p50 / p90 | INT AUC @240 / 400 / 560 ms |
|---|---:|---:|---:|---:|
| `duplex_controller` | 0.4245 (0.7333 / 0.3413) | 0.0510 | 480 / 880 ms | 0.4687 / 0.5635 / 0.6186 |
| `energy_gate_-32dB_160ms` | 0.3113 (0.5778 / 0.2395) | 0.0704 | 240 / 720 ms | 0.5209 / 0.5939 / 0.6473 |
| `energy_gate_-32dB_320ms` | 0.5613 (0.8444 / 0.4850) | 0.2403 | 480 / 1200 ms | 0.5080 / 0.5830 / 0.6489 |
| `energy_gate_-35dB_320ms` | 0.4387 (0.7778 / 0.3473) | 0.1432 | 400 / 1120 ms | 0.5007 / 0.5844 / 0.6565 |
| `energy_gate_-35dB_480ms` | 0.6557 (0.8889 / 0.5928) | 0.2694 | 640 / 1440 ms | 0.5007 / 0.5708 / 0.6473 |

**What real speech exposes:** the 800 ms timer makes fewer false starts than `duplex_controller` (0.2462 vs 0.2710) and responds sooner (median 800 vs 880 ms), but misses more replies (0.1481 vs 0.1325). Prior pauses occur in 506/727 hesitations and 174/385 handoffs. On overlaps, the caller-only baselines are near chance at +240 ms (0.4687–0.5209 AUC). The controller keeps speaking through only 34.13% of backchannels on held-out speakers.

**Limits:** event labels derive from Open Yap ASR word timings (untranscribed laughter/breaths can shift boundaries), tracks are close-talk and noise-gated, and built-in acoustic baselines inspect the caller channel only; external neural models can consume both channels (`a.flac` + `b.flac`) and score via `real-eval.ts score`. **Contamination:** Srota-Turn was trained on 966 h of the full Open Yap 1K corpus (its TECHNICAL.md), and this 16-call sample is hand-picked from that corpus with stable speaker IDs, so its scores here are likely in-training and must not be compared with the baselines above as held-out results. Check any external model's training data for Open Yap 1K before scoring it here.

## Axis 4: step jitter as a listener hears it (`step-jitter.ts`)

A row-time p50 doesn't say whether a call sounds right. `step-jitter.ts` replays a per-row step-time trace through the app's real-time path and the real `app/duplex-worklet.ts` on a 128-sample audio clock. It reports the input rows the model never heard, the silent gaps in the reply, and the speaker delay.

```sh
bun step-jitter.ts score rows.json [--policy skip|queue] [--overhead-ms 0] [--rate 48000]  # rows.json: row-bench result or a JSON array of ms
bun step-jitter.ts sweep [--policy skip|queue] [--rows 750] [--seed 1]                      # synthetic median + exponential tail
bun step-jitter.ts selfcheck                                                               # 23 checks at 48 and 44.1 kHz
```

`codec/row-bench.ts` results carry `row_ms_trace`, so a `pace=80` run can be scored directly. `--overhead-ms` adds per-row transport time, such as the native worker's HTTP round trip. Policy `skip` is `app/bench.ts`'s native backend: one step in flight, and a row captured while it is busy is never sent. Policy `queue` sends every row in order.

For a fair same-duration comparison, pass `--offered-rows 750` to both `score` runs (60 s of input, then drain playback). The report adds `offered_rows`; `steps` and step quantiles count only accepted rows. Provide one timing per accepted row: skip does not consume timings for lost input, and the run fails if a subsequent accepted row has no timing. Without the flag the original completed-step horizon remains.

| key | meaning |
|---|---|
| `input_rows_lost` / `input_lost_rate` | Captured rows never sent to the model: 80 ms of the user it never hears. |
| `silent_gaps`, `silent_gap_ms_total` / `_max` | Silences inside the reply, between its first and last sample. |
| `worklet_dropped_rows`, `worklet_rejected_rows` | Reply rows cut by stall recovery or a full 4-row queue. |
| `capture_to_play_end_ms_p50` / `_p95` / `_max` / `_last` | Same quantity as the browser loopback's "capture-to-play end". `_last` is where it settled. |
| `verdict` | `LOSES ROWS` (any lost, dropped or rejected row), `GAPS` (every row played, with silences) or `CLEAN`. |

**What it shows (synthetic traces, 750 model steps at 48 kHz, seed 1, no transport overhead; skip extends the capture window beyond 60 s):**

| step ms p50 / p95 / max | `skip` (app today): lost input, gaps, delay p95 | `queue`: lost input, gaps, delay p95 |
|---|---|---|
| 60 / 60 / 60 | 0%, 0 gaps, 141 ms | 0%, 0 gaps, 141 ms |
| 60 / 65 / 72 | 0%, 3 gaps (11 ms), 152 ms | same |
| 40 / 64 / 98 | **1.1%**, 37 gaps (675 ms), 160 ms | 0%, 3 gaps (53 ms), 179 ms |
| 60 / 72 / 89 | **1.1%**, 36 gaps (656 ms), 160 ms | 0%, 3 gaps (27 ms), 171 ms |
| 60 / 84 / 118 | **6.6%**, 174 gaps (4.2 s), 165 ms | 0%, 5 gaps (67 ms), 211 ms |

- Under `skip`, the budget is the **slowest** row, not the median: a step that is still busy at the next capture loses that input row. The ideal capture interval is 80 ms at 48 kHz and alternates between about 78.37 and 81.27 ms at 44.1 kHz (27 or 28 render quanta). A 40 ms median can still lose input on a slow tail; a steady 72 ms trace loses none.
- `queue` keeps every input row and turns the same jitter into extra delay. The delay stays at the call's worst step until it is a full row over, when stall recovery cuts one reply row per second. Its limit: a model slower than real time on average builds an unbounded backlog, which `skip` never does.
- The worklet starts each call with nothing buffered, so every new slowest step early in a call leaves a gap the size of the increase (the 3 small gaps above, also 1–2 sub-quantum gaps at 44.1 kHz with constant steps).

**Known limits:** the clock is an ideal 128-sample render loop; real Chrome renders several quanta per OS callback, which adds delivery jitter this replay doesn't model. Main-thread stalls, fetch timing and the reply's audio content are out of scope (the browser loopback covers the first). Exponential tails are a stand-in until measured `pace=80` traces exist (`nod_e85d4b8841`).

## Speech over tool calls (`narration-eval.ts`)

Scores what a caller hears while the model thinks or a tool runs. Use it before training a bridge model, so every candidate meets the same bar.

```sh
bun narration-eval.ts selfcheck          # one good set, plus variants that must each fail their own gate
bun narration-eval.ts score --calls DIR  # DIR/calls.jsonl + DIR/<id>.wav, exits 1 unless every gate passes
```

Record both channels on the same clock in stereo PCM16 with whole 20 ms frames. Put the bridge on channel 0 and the answer on channel 1. Each `calls.jsonl` line follows the `Call` type at the top of the script. Align word times to the recording.

| gate | passes when |
|---|---|
| `first_sound_ms_max` | every wait over 1.2 s has sound within 1.2 s of the question ending |
| `longest_silence_ms_max` | no wait has more than 3 s of silence |
| `answer_after_result_ms_p50` | the median answer is audible within 940 ms of the tool result |
| `spoke_on_fast_reply_rate` | the bridge stays silent when the answer starts in under 500 ms |
| `early_claim_rate` | no listed claim is spoken before the tool result |
| `failure_told_rate` | at least 95% of failed or timed-out tools are reported as failures, without claiming success |
| `leaked_samples_on_answer`, `leaked_samples_on_interrupt` | the bridge channel is exactly zero once the answer starts or the caller cuts in |
| `raw_text_rate`, `canned_text_rate` | no raw tags or JSON in the plan or aligned speech, and no line reused across questions |
| `swap_changes_speech_rate` | at least 95% of pairs change wording when only the tool or thought changes |
| `repeat_changes_speech_rate` | at most 5% of exact repeats change wording |
| `invalid_calls` | every recording is present and complete, and on both channels the word times are in order, inside the recording and over audible speech, with the answer or interruption at or after question end |

Swaps must change both the plan and the words heard. Repeats may stop at different words in the same plan. A shared opening on different questions is allowed only if both spoken lines are strict word prefixes of different plans. The scorer infers a cut from that prefix and cannot prove why the speech ended. A final word transcribed only in part can still count as a change. Punctuation alone cannot cover a frame. A gate with no matching calls is `unmeasured` and the set fails.

All events must be within the recording. A failed tool counts once the answer starts or the bridge reports failure or claims success. Only failure words finished by the interruption earn credit. `failures_interrupted` counts failures interrupted before the answer or before its last aligned word ends. A late interruption cannot erase a completed failure. `raw_plan` checks the draft even when canceled before speech. `raw_speech` checks the aligned bridge words. Either can fail `raw_text_rate`. The check recognizes control tags, tool markers, JSON objects and arrays, including nested arrays. Plain bracketed asides are allowed. A bare service name such as `call_taxi` requires a separate tool registry check.

The scorer uses the first nonzero sample in the first active 20 ms answer frame to check the cancellation marker. An earlier recorded answer invalidates a late marker. A later interruption preserves the fast-answer check. Selfchecks use synthetic tones. Wording checks cannot verify grounding. Unlisted claims and paraphrases can pass. Time until silence after an interruption belongs to axis 3.
