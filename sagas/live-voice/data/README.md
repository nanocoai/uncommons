# Open two-channel conversation data

`manifest.json` lists 13 conversation corpora that keep each speaker on a separate channel. Each entry has hours, sample rate, license, access and sources, checked on 2026-12-10. A full-duplex model learns when to talk and when to listen from audio like this, so it is the scarce input for the voice saga.

## Hours by what the license allows for released weights

| Weights release | Real speech | Corpora |
|---|---|---|
| **open** (CC-BY / Apache) | **~331 h** | otoSpeech 280h, Harper Valley, HCRC Map Task, Open Yap sample |
| **ask** (training allowed; sharing derivatives limited or weights unclear) | ~1,850 h | CANDOR (~850 h), Open Yap 1K (1,000 h) |
| **noncommercial** (CC-BY-NC) | ~4,000 h real + 30 h acted + 57,600 h synthetic | Seamless Interaction, Expresso, MultiTalk |
| **no** (research-only or third-party audio rights) | ~2,275 h + 415k h separated podcasts | Fisher, Switchboard, CALLHOME, DuplexChat |

Recompute the table with `bun -e` over `manifest.json`: group by `weights_release` and `kind`. The Open Yap sample is also counted inside Open Yap 1K.

## What this means for us

- **Only ~331 h of real audio can train weights we release with no strings.** Moshi used about 2,000 h of Fisher to learn turn-taking, and Fisher is not in that set.
- **Seamless Interaction is the practical default:** 4,000 h, 48 kHz, one file per participant, downloadable today. The cost is a non-commercial weights license, as Kyutai's `moshika-rl-seamless` has.
- **CANDOR and Open Yap 1K could take the open set to ~2,200 h** if their owners confirm in writing that we may release the weights. CANDOR's license allows commercial training but says derived versions are for our own use only.
- **The LDC telephone corpora are 8 kHz.** Nothing above 4 kHz survives, so they can teach timing but not voice quality.

## Open Yap sample loader

`open-yap.ts` fetches the CC-BY Open Yap 1K sample (16 conversations, 8.92 h, 48 kHz, one FLAC per speaker) and checks it. It needs only Bun.

```
bun open-yap.ts fetch   # 1.31 GiB into ~/.cache/live-voice/open-yap-sample (--out to change), resumable
bun open-yap.ts check   # FLAC headers vs metadata, word timings; speech and overlap per conversation
```

`fetch` uses the member sizes from the pinned archive to request only missing bytes. It skips MP3 previews by default. When every requested file has the expected size, a repeat fetch works offline. The dataset card's example looks for `shard-*.tar`, but the repo holds a single `open-yap-1k-sample.tar`.

On 2026-12-10 `check` passed all 16 conversations: both sides 48 kHz mono 16-bit with identical sample counts, matching `duration_seconds`. Overlap measured from word timings is 2,281 s (38 min) in total. Per conversation it ranges from 2.2% to 18.2% of speech. Laughter is not transcribed, and pauses inside a turn do not count as speech, so these figures undercount overlap.

### Reply timing

`bun open-yap.ts gaps` estimates when one speaker takes the floor from another using the word timings. Run `fetch --json-only` to download the timing files without audio. Words less than 200 ms apart form a unit. Units of at most two words and one second are treated as backchannels. A unit fully contained in the other speaker's speech leaves the floor with that speaker.

The 16-conversation sample has 2,731 estimated transfers. The median signed offset is **145 ms** and the median positive gap is **565 ms**. The median of conversation medians is 195 ms. About 42% of transfers overlap the previous speaker's speech and 18% have gaps longer than 940 ms. These are descriptive estimates from ASR word timings in conversations between friends. They do not measure a trained model's reply latency or talk-over rate.

## Separation benchmark and training shards

Both scripts read the `fetch` output and need only Bun. `flac.ts` is a small streaming FLAC decoder (`openFlacStream` / `decodeFlac`); `bun flac.ts FILE...` streams each file and checks it against the MD5 stored in its header, and all 32 Open Yap tracks match. Both `shards.ts` (65-tap / half-width 32 2:1 overlap) and `sep-bench.ts build` (windowed Blackman-sinc overlap + single-pass 20 ms crosstalk) stream both channels via `openFlacStream` so even 60–74 min conversations run cleanly inside a 2 GiB guest without holding full 48 kHz tracks in RAM.

```
bun sep-bench.ts build                     # overlap clips at 16 kHz (--rate) into ~/.cache/live-voice/sep-bench
bun sep-bench.ts baseline oracle-irm       # or: mixture
bun sep-bench.ts score --est DIR           # DIR/<clip>.s1.wav, <clip>.s2.wav from any separator
bun shards.ts                              # 24 kHz stereo shards + 12.5 Hz labels into ~/.cache/live-voice/shards-24k
```

**Benchmark.** Each speaker has a separate track, so a+b is a real two-speaker mixture with exact references. `build` cuts up to 6 s around each word-timed overlap (up to 30 per conversation, evenly spaced) and labels it *backchannel* (in each overlap one side says at most 2 words within a run of at most 1 s) or *overlap*. `score` reports permutation-invariant SI-SDR and SI-SDRi on the whole clip and on the overlap regions alone.

On 2026-12-10 `build` gave 460 clips (261 backchannel, 199 overlap; 1,317 s at 16 kHz), and two runs were byte-identical. The speaker tracks are clean references: in 20 ms frames where only the other person talks, a track sits at a median of -32 to -96 dB relative to its own speech, depending on the conversation. Baselines (mean SI-SDR in dB, both speakers):

| | whole clip | overlap regions only | SI-SDRi (whole / overlap) |
|---|---|---|---|
| unprocessed mixture | 0.0 | 0.1 | 0 / 0 |
| oracle ratio mask (32 ms STFT), all | 15.8 | 13.1 | 15.8 / 13.1 |
| oracle ratio mask, backchannel | 15.9 | 12.8 | 15.9 / 12.6 |
| oracle ratio mask, overlap | 15.8 | 13.6 | 15.8 / 13.6 |

The oracle mask uses the true references, so it is an upper bound for mask-based separators, not a result. The tracks look noise-gated (near digital silence between turns), so this mix is cleaner than a single far-field microphone.

**Shards.** `shards.ts` writes 120 s stereo WAVs (channel 0 = a, 1 = b) at 24 kHz. Each starts on an 80 ms frame boundary counted from the start of the conversation and holds whole frames of 1,920 samples. The JSON beside each WAV gives per-frame speech activity for both sides and every word with its frame span.

Checked on conv_04692967d40e (16.9 min, 9 shards, 65 s on one CPU core here): every WAV is stereo 24 kHz with exactly `frames × 1,920` samples. Frames labelled speech have a median level of -21 dB (a) and -24 dB (b). Unlabelled frames sit at -81 and -118 dB, so the labels follow the audio.

## First real separator: MossFormer2

`sep-mossformer2.py` runs the open MossFormer2_SS_16K model (ClearerVoice-Studio, Apache-2.0, 55.7M parameters, trained on read-speech mixtures) on the bench clips with CPU PyTorch, and writes estimates for `sep-bench.ts score`. Setup is in the script header. The `clearvoice` pip package pins numpy 1.26, which has no Python 3.13 wheel, so the script imports only the package's model folder.

On 2026-12-10, conv_04692967d40e, all 28 of its clips (78 s at 16 kHz), mean SI-SDR in dB:

| | whole clip | overlap regions only | SI-SDRi (whole / overlap) |
|---|---|---|---|
| unprocessed mixture | 0.1 | 0.1 | 0 / 0 |
| speaker-enrolled NMF (dead end, not shipped) | 3.3 | 2.2 | 3.3 / 2.1 |
| oracle ratio mask | 17.3 | 14.6 | 17.2 / 14.5 |
| **MossFormer2_SS_16K** | **21.1** | **19.6** | **21.0 / 19.5** |

Every clip scored at least 14.6 dB SI-SDRi (median 21.5). The worst overlap region scored 6.7 dB. The result beats the oracle mask because a time-domain model is not bound by a magnitude mask on a 32 ms STFT. Two limits:
- **One conversation only.** Run at ~0.025× realtime on this 4-core browser VM (~105 s per clip), all 460 clips would take ~15 h. A full-bench run needs a faster host.
- **The tracks are noise-gated and close-talk.** That is near the model's training conditions, so the gap to a single far-field microphone is untested.

## Not here yet

Still to come: the full 460-clip MossFormer2 run and other separators (SepReformer, TF-GridNet), which need a faster host, and synthetic duplex mixing at calibrated levels (-6 to -12 dB backchannels, barge-ins).
