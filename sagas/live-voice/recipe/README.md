# Live-voice conversion recipe

Track 3 (`nod_d1b28abd40`). The question: how do you turn a small open text LLM into an 80 ms full-duplex speech model and keep most of its reasoning? Familiar-1 reports 87–90% retention at 4B–27B before its final turn-length step, and a 9B whose replies ran to the time limit 77% of the time before it.

The [ablation plan](ablation-plan.md) defines the training comparison.

## Text targets for duplex rows

Install the Python `tokenizers` package and use the local `tokenizer.json` for the text checkpoint being converted. Supply the original conversation JSON and every corresponding shard JSON from `data/shards.ts`.

```sh
python3 text_targets.py open-yap/conv_ID.json tokenizer.json shards/conv_ID_*.json > targets.jsonl
```

Each output line matches a shard by `conv` and `first_frame`. The two arrays in `text_targets` follow the audio channels `a` and `b`, with a token ID or `null` on each 80 ms row. Use the channel chosen as the assistant for text supervision. Tokenization uses each timed word independently with one leading space after the first word and skips filler and non-word events. A word starts at its onset row or the next available row, so simultaneous words and multi-token words stay in order across shard boundaries. The script rejects incomplete shard sets and token sequences that cannot fit in the available rows.

## Train on one shard

Install PyTorch and Transformers. For LoRA, also install PEFT. Prepare a local Qwen3 checkpoint and a PyTorch tensor file with the same `conv` and `first_frame` as one target shard. Store Mimi codec IDs as `codes` with shape `[rows, 2, 8]` and dtype `int64`. Continuous and hybrid runs also need `features` with shape `[rows, 2, feature_dim]`. Each feature row must be available by the end of its audio frame. The audio channel order is `a`, `b`.

```sh
python3 train_duplex.py /models/Qwen3-4B shard.pt targets.jsonl heads.pt \
  --assistant b --mode hybrid --steps 100 --discrete-steps 50 \
  --lora-rank 64 --replay replay-ids.json --device cuda --dtype bfloat16
```

The trainer uses current user audio and the previous assistant audio and text row. It predicts one token or a blank plus eight codec IDs per row. Each codec head is teacher-forced only on earlier codebooks in that row. The three input modes are `discrete`, `continuous`, and `hybrid`. Hybrid can train the discrete path first, then add the continuous projector. Windows reset context and cycle through the shard in order. With LoRA enabled, an optional JSON array of text token IDs supplies a text-only replay batch each step. The trainer weights the duplex and replay losses by their supervised row counts.

The output contains the trainable weights and run settings. Use the same base checkpoint to reconstruct a run. Codec feature extraction, dataset-wide scheduling and spoken retention evaluation are separate steps.

Related tracks: data from Track 4 (`sagas/live-voice/data/`), scoring from Track 5 (`sagas/live-voice/eval/`).
