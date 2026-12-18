# When one spoken word changes the answer

Ask which is faster, a jet or a bicycle. Now ask which is slower. If the model answers “a jet” both times, scoring the first answer alone hides the failure. This original MIT text supplement groups paired questions for supervised speech training. It also includes two phrasings each of 112 practical and general knowledge questions. It ships no recordings or model outputs.

## Generate the training text

Use Python 3.10 or newer from this directory. Choose new output filenames. The generator uses the standard library and the adjacent `voice_pairs.py`.

```sh
python3 -B -m unittest test_voice_pairs test_voice_contrasts
python3 -B voice_contrasts.py /tmp/voice-contrasts.jsonl
python3 -B voice_contrasts.py --qa /tmp/voice-contrasts-qa.jsonl
```

Use one export. Both contain the same turns. The first uses the [voice conversation format](VOICE_PAIRS.md) with two speaker entries per session. The second puts `question` and `answer` on each row. Both preserve `session_id`, `origin` and `split`. **Filter for `split == "train"` before synthesis or sampling.** Keep the other examples for validation. The original conversation set remains useful for follow-ups, quiet inputs and turn taking.

In the first pair, Rosa is seven years old and Dean is eight. “Who is younger?” selects Rosa. “Who is older?” selects Dean. The next pair switches their ages. All four stay together under one origin. For every skill except `knowledge`, adjacent lines form a pair. Remove the final `-0` or `-1` from `session_id` to recover the pair ID. The two targets always differ. A knowledge pair has two distinct questions and one target, grouped by `origin`.

Render both sides of a contrast with the same voice and pace. Shuffle groups before drawing a subset so the order in the file cannot select the task. Track renderer provenance separately. For a precise test of when a word reaches the model, verify actual waveform prefixes and word times. Matching written prefixes alone cannot guarantee identical audio.

## Default fold

| Skill | Train | Validation |
| --- | ---: | ---: |
| Measurements | 292 | 92 |
| Common comparisons | 108 | 20 |
| Position in a spoken list | 152 | 40 |
| Yes or no | 80 | 16 |
| Addition and subtraction | 158 | 28 |
| Matching people with their belongings | 240 | 48 |
| General knowledge | 178 | 46 |
| **All questions** | **1,208** | **290** |

The train split contains 291 source groups and 515 contrast pairs. Validation contains 76 groups and 122 contrast pairs. The SHA-256 digests for the complete exports are `bc8278968f655c473d18449834fd1746e142acd7fb0a1807fe05fca60d1cee66` for sessions and `b8163131a535d10944fcc555a727242b388c66ac6322172a0babe439cf616f67` for QA.

`--validation-fold` selects one of five buckets by origin before rendering. Use the same fold for every derivative of an experiment. Related arithmetic facts, alternate wordings and swapped roles stay together. Names, language patterns and numbers recur. Check fresh voices, situations and wordings separately. Score the first audible answer, whether both sides are right, unnecessary speech and overlap. Inspect the model text only after listening.
