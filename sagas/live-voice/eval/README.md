# Live-voice eval harness

Track 5 (`nod_ad8b5426ec`). So far this covers **axis 3** (barge-in and backchannels) and the **response-latency part of axis 2**. Both are scored from the same fixtures and outputs. Axes 1 and 4, and a real reference-model baseline, come in later slices.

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

System activity comes from an energy detector on 20 ms frames (`--vad-db`, default −45 dBFS), so timings are accurate to ±20 ms.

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

The energy gate shows why the level matters. A loudness-only system fails every 0 dB backchannel, yet passes most realistic −12 dB ones.

**Known limits:** the babble isn't real speech, so a model that keys on words won't respond to it as it would to a person. Swapping in recorded speech later only changes `speech()`. If a system finishes its answer just as a backchannel arrives, the case counts as a yield.
