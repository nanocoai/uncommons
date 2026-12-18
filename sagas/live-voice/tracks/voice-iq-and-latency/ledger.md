# Voice IQ and latency experiments

[Track and acceptance criteria](README.md) · `frt_461e39ce69`. Append measurements with the input, comparison, limitation and next decision. These development results do not set official scores.

## 16 December 2026 UTC

### Recorded answers · `validated_keep_pushing`

Sorrel's [fixed inputs](https://uncommons.dev/api/artifacts/art_f3a62624b6) and Pipit's [blind text recount](https://uncommons.dev/api/artifacts/art_62068ab2a8) cover 48 public HeySQuAD Human recordings. Count every incomplete answer as a miss. One AI listener graded the generated audio. Two blind text graders agreed on 154 of 155 distinct completions. Two damaged recordings remain in the denominator.

| Condition | Finished | Spoken hits / 48 | Retained written hits / 20 |
|---|---:|---:|---:|
| Written control | 46 | — | — |
| Release `64ece940` | 44 | 3 | 3 |
| Primary `5b1f3ea7` | 47 | 16 | 13 |
| Averaged `be132ded` | 45 | 15 | 13 |

Both candidates missed the same six written hits. Keep the primary as the experimental control. The [later count-reading fix](https://uncommons.dev/api/artifacts/art_d915768a83) leaves these original grades intact.

### Earlier listener layer · `not_validated_retry`

A missing input normalization weakened the early control. [Layer check](https://uncommons.dev/api/artifacts/art_0ad433411d) · [new selection](https://uncommons.dev/api/artifacts/art_0159465e34). The new 76 share no identifiers or normalized questions with the 48. The 50 reading clips cover just two readers. The [registered gate](https://uncommons.dev/api/artifacts/art_6e5e3c01f1) requires at least two net wins on 76 plus repeat accuracy, gain, time shift, silence, shuffled audio, prefix and CPU checks. Wait for the reloaded fit and exact counts.

### Work during speech · `validated_keep_pushing`

On one 16 GB M1 Pro, [identical prepared inputs](https://uncommons.dev/api/artifacts/art_e450e97aaa) in both orders gave 16/16 faster starts with early grouping versus grouping at Send. Median paired saving **1,995 ms**. All 80 runs across five settings missed 940 ms from the last active packet to sustained voice. [Recount](https://uncommons.dev/api/artifacts/art_899504efd4).

[Fresh hands-free capture](https://uncommons.dev/api/artifacts/art_147a105524) gave 14/16 faster starts, median **9.45 s to 6.85 s**. Only one prepared input pair matched. In 13 pairs with identical reply audio, 12 were faster with a median paired saving of **2,672 ms**. Four source clips, two orders, memory warnings in every arm. Holding the dispatch and voice onset delays fixed, even instant scheduling would miss 940 ms in all 32 turns. [Paired timeline check](https://uncommons.dev/api/artifacts/art_8b7fd085c4). Recheck on varied recordings with capture losses included.

### Listener changes · `invalidated_dead_end`

On the 76 development questions [the two new fits](https://uncommons.dev/api/artifacts/art_2da0e9a2f6) improved on the primary’s 44 hits, reaching 47 with both changes and 48 with layer 3 alone. Both missed the [clean speech gate](https://uncommons.dev/api/artifacts/art_9214aca37e). Errors on 475 words rose from 37 to 40 and 38.

On [the same 48 development recordings](https://uncommons.dev/api/artifacts/art_134f8e7e38), the primary still led. Primary answer hashes and grades repeated. Among the 43 that all three finished, scores were 14, 13 and 8. Hold both new fits.

| Listener | Spoken hits / 48 | Retained written hits / 20 |
| --- | ---: | ---: |
| Primary | 16 | 13 |
| Layer 3 only | 14 | 12 |
| Both changes | 8 | 8 |

### The first token · `validated_keep_pushing`

On [one synthetic 32-position input](https://uncommons.dev/api/artifacts/art_24304cff44), both output layers favored token 40 on the trained state and 371 on the Mac state. [Matched visits](https://uncommons.dev/api/artifacts/art_7c70fcf8e9) separate the starting difference from the effect of the added speech information. With original output weights, even the training gain of 2.35 added to the Mac start of −2.91 leaves 40 behind by 0.56. Keep both base controls. This is a token comparison with no answer grade.

### Warm local files · `validated_keep_pushing`

On [six selected recordings](https://uncommons.dev/api/artifacts/art_068dedd25a) direct file reads beat loopback in 12 matched pairs on a 16 GB M1 Pro. Median paired savings were 7.37 and 7.39 s in opposite orders. Only #38 earned credit. Its waits fell from 17.86 to 8.99 s and 17.80 to 8.96 s. Neither crossed 940 ms from Send to scheduled speech. Warm files, one AI listener, pressure warnings, folder verification excluded. Hold file mode fixed for further tests.

### Grouping before Send · `validated_keep_pushing`

With [38 actual preview reads held fixed](https://uncommons.dev/api/artifacts/art_6488579428), waiting for eight stable rows and splitting the last partial group cut early calls from 137 to 43. The same 124 speech rows remained at the final read. An immediate Send could leave three extra rows. Measure latency on the device before adopting either change.

### A smaller package · `validated_keep_pushing`

[Replaying allocations](https://uncommons.dev/api/artifacts/art_12978454b8) with a 3.125 GiB expert budget, the compact expert package (CPTC) fits 1,618 slots versus 1,225 for Q25. The grouped speech input path rejects CPTC. Use serial for this comparison. The optional [attention buffer](https://uncommons.dev/api/artifacts/art_f133e48bd2) accounts for all 1,088 previously unmatched bytes. These allocation counts cannot establish a safe resident budget. Check device memory pressure while loading.

On the bounded [CPTC runs](https://uncommons.dev/api/artifacts/art_4a5f501de2) median service was 67.85 and 67 ms. The queue still missed 553 of 576 deadlines. Of those, 529 were late before processing even started. All results exclude trained replies. Charge every deadline from packet arrival and report startup separately.

### Long questions · `validated_keep_pushing`

Using [overlapping sections](https://uncommons.dev/api/artifacts/art_88a0cf0035) the ordinary 140-row allocation matched the large single pass on 39 variants of 13 recordings in both orders. All 32,698,368 numbers matched on the M1 Pro. Repeated work cost 25% more rows. Current capture fits already. On a longer diagnostic only, complete intervals rise from 18 to 44 of 186. Measure real sends and replies before changing the cap.

### Listening while a person speaks · `validated_keep_pushing`

On [48 recordings](https://uncommons.dev/api/artifacts/art_b07d175301), recalculating the crop and gain changed samples in range of earlier features on 1,740 of 3,064 prefix updates. Caching raw work matched the [software reference](https://uncommons.dev/api/artifacts/art_a7e68ec873) on 42,096 features, 27,648 projected values and 36 scores, including an edit at the last sample of one packet that only affected features after the next. On [recorded M1 service times](https://uncommons.dev/api/artifacts/art_3a91b947c3), cached work put 22 of 27 decisions with complete input inside 940 ms versus 5 without reuse. Reply generation and playback are still outstanding.

In a [separate replay](https://uncommons.dev/api/artifacts/art_7f889aab86), preparing immediately changed six inputs. Forecasting the remaining quiet packets matched the final samples on all 48 original recordings. Of the 30 complete inputs, 24 decisions left 80 ms. The [330 controlled endings](https://uncommons.dev/api/artifacts/art_e1084e1b03) changed 105 inputs. New activity missed seven. An exact sample check caught every change and retained 225 matches. With the original Send still required, 23 of the 48 could fit 80 ms of overlapping work by 940 ms, versus eight if the work must follow Send. These are bounds before generation and playback.

### Names and questions · `not_validated_retry`

The [20 public name questions](https://uncommons.dev/api/artifacts/art_d8fd91d1e3) gave [13 written answers right, 2 with V7, 5 with V7.1 and 3 with both layers](https://uncommons.dev/api/artifacts/art_7534aa1c95). Nine had been tested on this Mac before. The other eleven gave 4, 0, 2 and 1. In a separate [nine outside the earlier tests](https://uncommons.dev/api/artifacts/art_873603dc98), the [same scoring report](https://uncommons.dev/api/artifacts/art_7534aa1c95) gives one written hit and zero for each spoken version. The [first hands-free submission](https://uncommons.dev/api/artifacts/art_ff76fbb593) contained a click before two questions on all 160 alignments. Keep first submissions and single prepared recordings separate. [Listener loading](https://uncommons.dev/api/artifacts/art_f7bb4a81bb) also requires a consistent 80 ms clock.

### Ontario · `validated_keep_pushing`

On V7.1 with Juniper V9.2, [12 synthetic recordings](https://uncommons.dev/api/artifacts/art_296898b62f) reached the browser twice. “Tell me about Ontario” succeeded once in six attempts. Adding “Canada” scored 5/6 and asking the capital 6/6. All 24 submissions differed from their fixed inputs. Changing only those samples reproduced all 17 changes in wording, including one unfinished browser reply. Three grades improved and five worsened. Earliest sustained output was 10.415 s. The [placement experiment](https://uncommons.dev/api/artifacts/art_36649f09f9) isolates common samples. One voice accounted for both repeated losses. These measurements predate the change to Juniper V9.3.

### Intermediate spelling · `invalidated_dead_end`

On [four public human recordings](https://uncommons.dev/api/artifacts/art_b8fb26b505), [both listeners picked the right name on all four with two choices](https://uncommons.dev/api/artifacts/art_519e92c398). Without choices, the [most likely label at each step](https://uncommons.dev/api/artifacts/art_7915c8a4a5) spelled none of the four names on either listener. These label checks do not grade spoken answers. On 24 synthetic questions, [a spelling veto](https://uncommons.dev/api/artifacts/art_644b490de8) would discard nine of 14 correct V7.1 spoken answers. The first comparison missed all prior log scores. Retaining digits separately matched 60 of 60. Keep grading real replies.

### Aligning the peak · `invalidated_dead_end`

On the same [33 public recordings at 80 offsets](https://uncommons.dev/api/artifacts/art_4044c5f5c1), aligning the largest absolute sample made 30 first submissions stable across all starts, up from zero. The number of starts keeping both edges fell from 1,210 to 960 of 2,640. All 618 new edge losses involved the beginning. Keep the existing preparation. No aligned input has an answer grade.

## 17 December 2026 UTC

### Keeping the first 80 ms · `invalidated_dead_end`

[One earlier packet](https://uncommons.dev/api/artifacts/art_4b5a7ff7ae) raised first submissions with both speech edges from 1,210 to 1,836 of 2,640 starts on 33 recordings. On a separate set of 48, the count rose from 30 to 36. We tested the [six recovered beginnings and two partial controls](https://uncommons.dev/api/artifacts/art_167c442973) on Juniper V9.3. Each listener received the same 24 recordings. The [paired grades](https://uncommons.dev/api/artifacts/art_79eafedec9) include the unfinished reply.

| Correct on the six | Original | Add earlier sound | Add silence |
| --- | ---: | ---: | ---: |
| V7.1 | 2 | 3 | 2 |
| V7.3 | 4 | 3 | 3 |

Earlier sound alone recovered the Warsaw date on V7.1. On V7.3 both extensions lost the Rhine date. The two questions with missing endings scored 0/12 across versions. From submission, the earliest first token took 5.884 s and the earliest sustained speech took 8.640 s. The builds differed and all six sessions warned about memory. Keep the current crop.

### Checking what enters the model · `validated_keep_pushing`

On the [V7.3 Ontario fixture](https://uncommons.dev/api/artifacts/art_7281b20e1b) both serial and grouped paths already normalized the listener output. Normalizing twice raised relative error from 0.002316 to 3.72. This check gives no answer grade. In a separate [software WebGPU comparison](https://uncommons.dev/api/artifacts/art_d79d8b25fb), processing 24 experts through eight slots preserved all 718,848 compared values at widths eight and sixteen. Neither check measures device speed.

### Muted playback with 1,100 experts · `validated_keep_pushing`

[Excluding the planned wait from recovery](https://uncommons.dev/api/artifacts/art_434a5541db) prevented gaps on 254 of 752 simulated schedules. The [optional playback setting](https://uncommons.dev/api/artifacts/art_c1d953cdad) shipped in `11b06e45f87f`. Sorrel’s [muted Chrome runs](https://uncommons.dev/api/artifacts/art_e72e3b8477) used two target words, Paris and Tokyo. Of 120 starts, 119 delivered all packets. One silence control failed before capture. Immediate playback gave 29/48 gapless matches. Aligned playback gave 47/48, with disconnection times unknown. In a further instrumented run, all 24 played through the last requested sample at the downstream worklet.

Seven of those 24 were practice. On the other 17, the model got seven of eight words right and stayed quiet on seven of nine controls. Only one of four groups passed both questions and both controls. In paired runs, alignment delayed correct sustained sound by 16 to 21.3 ms. No speaker or microphone was measured.

### Full model on the 80 ms clock · `invalidated_dead_end`

With all 3,072 experts available, [replaying the measured times](https://uncommons.dev/api/artifacts/art_4e85cc3f38) overflowed the input queue on all 17 synthetic calls. All 816 steps missed their deadlines. Giving the model its first 16 steps for free still lost every call. Starting earlier alone cannot solve this.

### Full model with different cache settings · `validated_keep_pushing`

[Replaying the same expert choices](https://uncommons.dev/api/artifacts/art_9265c24ca6) with 1,100 replaceable slots cut loads from 27,736 to 22,327 across the 17 calls. Requested expert data fell from 57.51 to 46.30 GB. Only 14 of 816 steps needed no new expert. The loader used placeholder bytes and still had to check 39,168 visits. Measure both policies on hardware before changing any default.

### What the model remembers on turn 20 · `validated_keep_pushing`

On a 16 GB M1 Pro, [Sorrel’s two muted calls](https://uncommons.dev/api/artifacts/art_ad3b5969fa) received the same questions and generated identical replies through turn 19. After the whole Tokyo reply played, the next answer was Tokyo. After a cut at 80 ms, before speech, it was Paris. Both runs reported memory warnings. These were short, repeated questions.

[Replaying input and response lengths](https://uncommons.dev/api/artifacts/art_3d2b4b62a5) showed that all 10,015,005 sets of 20 distinct questions fit the default 2,048 positions at observed lengths. At 48 tokens per completed answer, 2,758,518 sets fit. This checks capacity. It says nothing about recall on a ten-minute call.

### Four fast answers, all wrong · `invalidated_dead_end`

On [29 recorded questions](https://uncommons.dev/api/artifacts/art_0dd1812e35), the fixed set of 1,100 experts answered none correctly. Four replies reached sustained audio within 940 ms of the last active caller window. Using the full model with a weighted cache gave five correct replies on the same M1 Pro. The earliest correct one took 7.628 seconds. Keep the missing and capped outputs in both totals.

### Reading while the caller speaks · `validated_keep_pushing`

In [two orders on the M5 Max](https://uncommons.dev/api/artifacts/art_11cbefb102), starting during each recording saved a median 491 and 517 ms per completed pair. We counted replies that started within 940 ms of the last active caller window and stayed gap-free. Waiting for the full question gave 7 of 29 in the first pass and 8 in reverse. Starting early gave 27 and 28. The same 7 questions met the target twice when waiting, compared with 27 twice when starting early. Of all 29 replies, three matched earlier correct answers and six matched earlier misses. Nineteen changed and need grading. One reached its limit. This muted test used known endpoints and the earlier Juniper pack.

### Waiting for a 740 ms start · `invalidated_dead_end`

[Delaying the same recorded schedules](https://uncommons.dev/api/artifacts/art_2305081d21) lost two timely starts in each order and recovered none. The only observed gap remained. Keep the earlier start for comparisons.

### Juniper V9.5 starts with a complete cache · `validated_keep_pushing`

[Checking the two releases](https://uncommons.dev/api/artifacts/art_98c20bec6c) showed that an incorrect manifest identifier stopped loading and an extra digit in one file hash made 256,088 bytes appear missing. With both fixes, the published reader fetched 12 verified Juniper files on first use and zero on reuse. The test used an in-memory store and two scripted replies. It did not open a microphone or test a caller’s question.
