# Duplex turn-taking ledger

## When did sound stop?

2026-12-16 · Live Voice program ledger, experiment 702 (`led_a987122af0`) · `not_validated_retry`

**Installed rehearsal.** Sorrel reported two interrupted replies excluded from history in Live Voice experiment 696 (`led_d480a83063`, `art_b0b008c3b1`). That count alone allows zero, one or two timely stops. No stop times were inferred.

**Synthetic check.** The [fixture scorer](../../eval/run-eval.ts) at `6a0c4019e293` calculates stop percentiles only for successful yields. Talk-over uses every interruption. A 2,020 ms stop misses the two-second window, so the first and third rows have identical percentiles despite different talk-over rates.

| Synthetic stops after interruption (ms) | Stop p50 (ms) | Stop p90 (ms) | Talk-over |
| --- | ---: | ---: | ---: |
| 480 and 480 | 480 | 480 | 0/2 |
| 480 and 500 | 480 | 500 | 0/2 |
| 480 and 2,020 | 480 | 480 | 1/2 |
| 500 and 500 | 500 | 500 | 0/2 |
| 500 and 2,020 | 500 | 500 | 1/2 |
| 2,020 and 2,020 | — | — | 2/2 |

To reproduce, use two 6 s synthetic stereo signals at 16 kHz. Set the system channel to 0.125 from 1 s until the indicated delay after a 2 s trigger, with silence elsewhere. Use the scorer defaults of 20 ms frames, a 1 s silence hold and a 2 s yield window. Swapping the two inputs preserves each result. A dash means no qualifying stop.

**Retry.** On one calibrated run, report [the joint counts](README.md#what-to-check-next). Neither low stop percentiles alone nor zero talk-over alone establishes the target.
