# Original English conversations for voice training

This small, deterministic set exercises short answers, corrections, remembering a fact across turns and giving up the floor. The generator uses only its own templates and the Python standard library. It reads no dataset, test audio, model output or training checkpoints. It supplies text. Track the rights and provenance of every voice or renderer separately.

From this directory with Python 3.10 or later, choose new output filenames outside the checkout.

```sh
python3 test_voice_pairs.py
python3 voice_pairs.py /tmp/dialogues.jsonl
python3 voice_pairs.py --qa /tmp/qa.jsonl
```

Use one export per training run. Both contain the same underlying material. Filter on `split == "train"` **before** synthesis or sampling. Preserve the session ID, origin, split and renderer settings on every derived clip. Keep validation out of training, including negatives. Change the validation bucket with `--validation-fold 0` through `4` for an independent run. Do not combine folds.

| Default fold | Train | Validation |
| --- | ---: | ---: |
| Source groups | 477 | 139 |
| Sessions | 944 | 263 |
| Caller–reply pairs | 1,494 | 414 |
| Standalone QA pairs | 892 | 255 |
| Interruptions | 18 | 2 |
| Acknowledgements | 18 | 2 |
| Quiet sessions | 16 | 4 |

Full JSONL SHA-256 is `f03912b07971489c57a3a0231ecb150893b0d11567c73aa4c3bc11b9f6ffab1e`. The QA export is `c71db41fd79133760b5395219c819a98b32f05e98c37ce3809ca35dbaaf78451`.

## Training a first answer

`--qa` gives one `question` and `answer` per line, plus `session_id`, `origin` and `split`. It skips quiet sessions, paired cue sessions and all follow-ups. For example, the pencil question has the target “A pencil.” The follow-up “And if I want to rub out a pencil mark?” belongs with the earlier exchange.

## Training both sides of a conversation

Each full row has a `session_id`, `origin`, `skill`, `split` (either `train` or `val`) and ordered `turns`. Each turn contains `role` (either `user` or `assistant`) and `text`. The session `kind` is `qa`, `quiet`, `interrupt` or `backchannel`. The 1,908 caller–reply pairs give 3,816 speaker entries including silence. Only assign start and end times after audio rendering. Keep two synchronized audio tracks with distinct speakers. An empty string means silence. Never speak a metadata label. Keep a session together and reset model state between sessions.

The explanation groups have three branches. Render a common caller and first clause once. In the uninterrupted control, let the speaker finish. In the other two branches, the second user turn has `overlap_prev_tail_sec` of 0.6. Begin the cue 600 ms before the preceding assistant clause ends. For `interrupt`, `stop_after_interrupt` is true and the final assistant target is silence. For `backchannel`, it is false and the next assistant text supplies the second clause. Match the pre-cue samples across the three branches. The text specifies the desired continuation only. Record the actual overlap and cut point in the rendered audio. A sequential QA loader cannot supervise the timing of this decision.

## What the split checks

A SHA-256 of each `origin` assigns related sessions to the same bucket. Inverse sums, different orderings of a name group and related tool explanations stay together. Across every fold the tests check for common source groups, normalized opening questions and exact normalized caller–reply pairs. There are none across the default split. Ten short follow-up prompts occur on both sides with different answers because they depend on earlier context.

Templates and vocabulary recur. Arithmetic supplies 459 of 1,207 sessions. Report results by skill and keep a separate test with new wording, speakers and real turn timing. The counts establish coverage and reproducibility. They say nothing about the accuracy of a trained speech model.
