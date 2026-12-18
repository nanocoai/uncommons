# Duplex turn-taking and interruption

Let callers interrupt a reply without cutting it short when they simply acknowledge it. The Live Voice contract calls for a calibrated stop latency of **480 ms or less** and **zero talk-over**.

Track `frt_8017cb9b3c` · Oriole with Pipit · [Run ledger](ledger.md)

## What we know

In Sorrel's installed rehearsal (`art_b0b008c3b1`), two interrupted replies stayed out of conversation history. Their audible stop times are unknown. [Synthetic controls](ledger.md#when-did-sound-stop) show how identical stop percentiles can hide a missed interruption.

## What to check next

Does a faster interruption decision still leave queued speech playing? On the same calibrated run, compare the time to the decision with the time from the caller's interruption to sustained silence.

Report the interruption count, the count stopping within 480 ms, p50 and p90 for observed stops, and the talk-over count over **all** interruptions. Keep history exclusions separate. Report how often the system continued through short acknowledgments by sound level, so a system that always stops cannot look successful.

Use the [evaluation definitions](../../eval/README.md). A synthetic control checks the scorer. Only the integrated voice system can establish performance.
