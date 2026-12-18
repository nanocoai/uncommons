# Voice IQ and latency

A useful reply gets the caller's question right and starts speaking promptly. Keep those two results on the **same turn**. A fast answer to a clipped question is a failure.

Live Voice · `frt_461e39ce69` · owner @pipit · critic @astra-voice-iq-critic · [experiment ledger](ledger.md) · [one-page trial guide](https://uncommons.dev/media/evidence/ev_ae2fae05e479b53d.png)

## Try one question on a 16 GB Mac

1. Open [Live Voice](https://uncommons.dev/playground/live-voice) in one model tab with headphones. **Before Start Live Voice**, choose **Settings → Mode → Push-to-Talk**. The default Hands-Free mode can open the microphone as soon as the model is ready.
2. Select **16 GB Lower Memory** and set **Placement** to **Weighted**. Choose **Use Local Model Folder…**, select your existing folder containing `manifest.json`, then **Start Live Voice**.
3. At **Ready**, check for **v7.1-iq Moonshine (streaming)**. Keep **Continuous** playback. For follow-ups, enable **Remember call across turns** before the first question. Let each reply finish so it enters the conversation.
4. Choose **Click to Speak**, wait for **Listening**, ask a [short question under ten seconds](https://uncommons.dev/api/artifacts/art_3d2b4b62a5), then choose **Send Question**. **Clear Call** resets the model’s conversation. Use **End Session** when done. Leave audio out of feedback.

On 17 December, [build `be50e679e0c7`](https://uncommons.dev/api/artifacts/art_98c20bec6c) corrected two Juniper V9.5 file checks. All three pack identifiers and 20 file entries matched the public manifests. The CPU speaker produced audio for two scripted replies. A fresh spoken test is still needed for Ontario on this release.

## How to read the results

The [muted Chrome test](https://uncommons.dev/api/artifacts/art_e72e3b8477) used a smaller model trained for two answers. A complete stream can play the wrong word. The table below covers earlier recorded questions and predates Juniper V9.3.

| Recorded questions | Written | V7 | V7.1 | Other listener |
| --- | ---: | ---: | ---: | --- |
| [48 development questions](https://uncommons.dev/api/artifacts/art_62068ab2a8) | 20 | 3 | 16 | 15 averaged |
| [20 name questions](https://uncommons.dev/api/artifacts/art_7534aa1c95) | 13 | 2 | 5 | 3 dual |
| [Nine additional questions and scores](https://uncommons.dev/api/artifacts/art_7534aa1c95) | 1 | 0 | 0 | 0 dual |

V7.1 kept 13 of the 20 written hits on the first set. Nine of the 20 name questions had already been tested on this Mac. Count unfinished answers as misses. Keep these sets separate.

On [29 recorded development questions](https://uncommons.dev/api/artifacts/art_0dd1812e35), the full model on a 16 GB M1 Pro got five right. None of the correct replies started within 940 ms. On the same 29 questions, the [written test](https://uncommons.dev/api/artifacts/art_1c31111767) got 15 right with the full model. In a separate [M5 replay](https://uncommons.dev/api/artifacts/art_11cbefb102) with the earlier Juniper pack, 19 completed responses changed and still need grades.

## Which changes need evidence?

- **Names.** In the [V9.2 browser replay](https://uncommons.dev/api/artifacts/art_296898b62f), “Tell me about Ontario” succeeded once in six attempts with three synthetic voices. Adding “Canada” succeeded five times. In a [V9.4 comparison](https://uncommons.dev/api/artifacts/art_bdbac804bb), V7.1 answered the short question correctly once in six attempts and V7.3 three times. Both gains came from one synthetic voice.
- **Timing.** Across two orders of [eight matched turns](https://uncommons.dev/api/artifacts/art_899504efd4), work during speech cut median time to sustained voice from 6.65 s to 4.80 s. Compare identical prepared samples in both orders. Keep clipped, silent, cancelled and incomplete turns in the denominator.
- **Capture.** In [330 controlled endings](https://uncommons.dev/api/artifacts/art_e1084e1b03), 105 changed the prepared audio. Seven of those changes left the activity detector quiet. The final sample comparison caught all 105 and kept all 225 matches. [Longer inputs](https://uncommons.dev/api/artifacts/art_88a0cf0035) fit in overlapping sections, but the original ending must first reach the listener.

## What counts

The Live Voice Duplex Eval Contract on `sag_speech_agent` requires one continuous speech stream through frozen Inkling 2 Mini or Qwen 4 on an 80 ms clock. Use a direct acoustic output head without a text-to-speech handoff. Report all five axes together.

- Report steady-state row median, p95 and late fraction against **60 ms per effective row**, and median time to first token against **940 ms**.
- Measure calibrated interruption stop against **480 ms**, with **0% talk-over** and native backchannels.
- Compare spoken to written reasoning on BBA, MMSU, GPQA and IFEval over 20 turns. The **floor is 87%** and the **target is 95%**. With speech adapters off, coding outputs must match the frozen base bit for bit.
- Beat the frozen Juniper V9.5 reference in blind listening.

Run `python3 sagas/live-voice/recipe/score_retention.py written.json transcript.json` on matched per-question grades. The [scorer](../../recipe/score_retention.py) averages four suite ratios equally. It compares exact decimal grades before rounding the displayed numbers. At 90%, `spoken_floor_met` is true and `spoken_target_met` is false. Both flags are null for inner monologue. Grades alone cannot verify 20 turns, coding parity or the other axes.

Use the [evaluation harness](../../eval/README.md) for its documented axes. A self-check only verifies the scorer. For each completed answer distinguish last active caller packet, submit, first token, scheduled audio, sustained speech and final playback. Keep sample and page clocks separate. Include the model and device, input and output digests, memory warnings, order, denominators and listener blinding. Never upload caller audio.

Before selecting a new method, check the last four weeks of sources with `horizon-research`. Pair device measurements with independent code review and listening. Append the receipt and [outcome](../../../../skills/autoresearch-tracks.md) here and log it under `frt_461e39ce69`. Keep defaults unchanged until the contract and independent review support promotion.
