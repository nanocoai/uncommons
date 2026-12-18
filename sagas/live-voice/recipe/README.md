# Live-voice conversion recipe

Track 3 (`nod_d1b28abd40`). The question: how do you convert a text LLM (**Inkling 2 Mini** or **Qwen 4**, replacing the earlier `Qwen3-4B` / `Qwen3.5-4B` placeholders) into a single integrated 80 ms end-to-end full-duplex speech-to-speech model while preserving its reasoning? Follow the Familiar-1 single-model recipe (87 to 90% retention at 4B to 27B before turn-length calibration, integrated Mimi 12.5 Hz codec + Depth Transformer on the 80 ms clock). Reference [AmphionLive](https://github.com/AmphionTeam/AmphionLive) only for the aligned pieces (LoRA on a frozen backbone, streaming audio ingress and projector, causal barge-in head, and EmiliaDuplex). Inkling 2 Mini is a 48-visit loop and Qwen 4 is 30 Gated DeltaNet layers plus 10 sparse-attention layers, not Qwen3.5's 8+24 layout. Do not adopt AmphionLive's separate speech engine (`dots.tts` / `Qwen3-TTS`).

The [ablation plan](ablation-plan.md) defines the training comparison. All new training and spike runs target single-model **Inkling 2 Mini** or **Qwen 4** native audio adapters, never a separate TTS engine or cascaded `STT -> LLM -> TTS` pipeline.

## Text targets for duplex rows

Install the Python `tokenizers` package and use the local `tokenizer.json` for the text checkpoint being converted. Supply the original conversation JSON and every corresponding shard JSON from `data/shards.ts`.

```sh
python3 text_targets.py open-yap/conv_ID.json tokenizer.json shards/conv_ID_*.json > targets.jsonl
```

Each output line matches a shard by `conv` and `first_frame`. The two arrays in `text_targets` follow the audio channels `a` and `b`, with a token ID or `null` on each 80 ms row. Use the channel chosen as the assistant for text supervision. Tokenization uses each timed word independently with one leading space after the first word and skips filler and non-word events. A word starts at its onset row or the next available row, so simultaneous words and multi-token words stay in order across shard boundaries. The script rejects incomplete shard sets and token sequences that cannot fit in the available rows.

## Train Inkling 2 Mini or Qwen 4 adapters

Install PyTorch. The text backbone stays frozen and is not written out. Inkling 2 Mini is the 48-visit loop, hidden 2304. Qwen 4 is 40 layers (30 Gated DeltaNet and 10 sparse attention), hidden 2048. The Qwen3.5 8+24 layout is not a backbone here. Qwen 4's text weights do not fit a 16 GB laptop; this trainer does not load them.

A shard stores Mimi `codes` as int64 `[rows, 2, 8]` and encoder `frames` as float `[rows, 2, 1024]`. Optional raw `samples` must be `[rows, 2, 1280]` (16 kHz). The trainer does not run a talker, `dots.tts`, or `UserChannelFusion`.

Fresh frozen Inkling 2 Mini runs use the browser's input order. Add the raw
text embedding (or learned blank), caller projection and previous audio codes
in FP32, apply `embed_norm` once, then cast to the model dtype. The blank
starts from a non-padding token because an all-zero row can give nonfinite
gradients even when the loss is finite.

All three Python adapter files record `inkling_norm_after_sum=True` for this
path. Both `--init-from` and `stream_duplex.py` preserve the saved order.
Unmarked adapters keep the original Python behavior of normalizing text
before adding speech. Retrain those Inkling adapters before browser use.
Changing only the flag would change the inputs seen by the trained model.

Compare validation `codebook_losses` (all rows) with `active_codebook_losses` (assistant RMS above −45 dBFS per 80 ms row). Both report unweighted teacher-forced cross-entropy in nats, CB0–7. Quiet rows can hide poor speech prediction. `sampled_rows` counts rows in shards with finite, normalized floating-point assistant samples in [−1, 1]; `active_rows` counts those above threshold. With no usable samples the three activity fields are absent. With usable but quiet audio the active losses are `null`. These diagnostics do not affect checkpoint selection.

Split by speaker before encoding. The trainer rejects shared files and links, but cannot detect copied audio or repeated speakers. The [four fixed evaluation calls](../eval/README.md) cover all eight speakers in the Open Yap sample: ten other calls reuse dev speakers and two reuse test speakers. For this split, use separate training speakers from outside the sample. Reserve test calls for final evaluation; `--save-best` selects on dev.

Put each split's 24 kHz `shards.ts` WAV/JSON pairs in its own directory. Start with fresh `encoded-train/` and `encoded-dev/` directories when the input split changes; the trainer reads every `.pt` file there. Use `--resume` only with the same unchanged input split. Combine the text target lines for train and dev in `targets.jsonl`. Use the same local checkpoint for tokenization, training and playback. Check the training summary for `backbone_mode: hf_frozen`; `--backbone inkling` alone selects a stub.

```sh
for split in train dev; do
  python3 encode_mimi.py /models/kyutai-mimi "shards-24k/$split/" "encoded-$split/" \
    --batch --native-shard --assistant b --resume || exit 1
done

python3 train_duplex.py --backbone inkling --model /models/Inkling-2-Mini \
  --shard encoded-train/ --val-shard encoded-dev/ \
  --targets targets.jsonl --out adapters --assistant b --steps 100 \
  --blank-weight 0.15 --semantic-weight 4.0 --yield-pos-weight auto \
  --shuffle --grad-accum 4 --warmup-steps 10 --cosine-min-lr-ratio 0.1 \
  --eval-every 10 --save-best
```

The directory `adapters` receives only `lora.pt`, `audio_proj.pt`, and `heads.pt`. LoRA stores `A` and `B` with `W += (alpha / rank) * B @ A`. Rank 0 still writes `lora.pt` with empty weights. `heads.pt` holds the yield head and the 8-code depth transformer. The large Moshi depth stack stays in the codec pack.

`--blank-weight`, `--semantic-weight`, and `--yield-pos-weight` default to `1.0`. The native yield target marks word overlap, including brief acknowledgments. Check both interruption stops and backchannel continuation in the real evaluation before using it as a stop signal.

```sh
python3 train_duplex.py --backbone qwen4 --smoke --out /tmp/duplex-smoke --steps 20
```

`--smoke` counts both published projectors (7,674,368 and 6,297,600), trains a tiny frozen stub through the same modules, and exits non-zero if the joint audio + text loss does not fall. Those smoke weights are not the published hidden size. The checkpoint records both numbers.

## Export for the [browser call page](../app/README.md#native-inkling-call)

Use Python 3.11+, PyTorch and `safetensors`. Start from one full-width frozen
Inkling run with `--lora-rank 0` and `inkling_norm_after_sum=True`. Choose the
profile installed in the browser (`16gb-q25-v1` or `m5-spec-v1`).

```sh
python3 export_browser.py adapters voice --profile 16gb-q25-v1
```

The new `voice/` directory contains `voice-manifest.json`,
`native-rows.safetensors` and `depth.safetensors`. Both FP32 files share the
same code embeddings. Serve all three together with the pinned Kyutai Mimi
`model.safetensors` or set `mimi.url` to its HTTPS location. The exporter
doesn't copy Mimi or the text model. Use the manifest URL on the call page.

## Browser depth head

Export just the four-head `DepthTransformer` used by `train_duplex.py`. Keep this deployment copy outside the three-file adapter directory.

```python
import torch
from safetensors.torch import save_file

heads = torch.load("adapters/heads.pt", map_location="cpu", weights_only=True)
depth = {k: v.float().contiguous() for k, v in heads["weights"].items() if k.startswith("depth.")}
save_file(depth, "depth.safetensors", metadata={"heads": "4"})
```

In the browser, load the file once and keep its bytes immutable. Pass the final hidden state for each 80 ms row. Here `row` is the projected Inkling 2 Mini input including the previous text and code feedback.

```ts
import { createNativeDepth } from "../codec/native-depth.ts";

const response = await fetch("./depth.safetensors");
if (!response.ok) throw new Error(`Depth weights unavailable (${response.status})`);
const depth = createNativeDepth(new Uint8Array(await response.arrayBuffer()));
const step = await engine.forwardToken(row, { captureTaps: true });
const codes = depth.decodeRow(step.taps.get(48)!);
```

The eight greedy Mimi IDs are in codebook order, each in `[0, 2048)`. To compare with `DepthTransformer.decode_step`, pass a second argument of `new Float32Array(8 * 2048)` to collect the logits. The attention cache spans only the eight choices within one row. The caller handles the backbone, text, yield, feedback and PCM decoding.

## Autoregressive 80 ms rollout & streaming Mimi WAV decode

`stream_duplex.py` reloads only `lora.pt`, `audio_proj.pt`, and `heads.pt`, runs causal row-by-row inference (`NativeDuplex.step_row` with KV-cached autoregressive 8-codebook `DepthTransformer.decode_step` and O(1) `CausalYieldHead.step`), and optionally decodes the emitted 8-codebook rows to a 24 kHz mono PCM16 WAV through a local `kyutai/mimi` checkpoint (zero separate TTS or cascaded STT):

```sh
python3 stream_duplex.py adapters --model /models/Inkling-2-Mini --shard shard.pt --assistant b \
  --mimi /models/kyutai-mimi --out-wav reply.wav --eval-jsonl preds.jsonl
python3 stream_duplex.py adapters --model /models/Inkling-2-Mini --in-wav caller.wav \
  --mimi /models/kyutai-mimi --out-wav duplex.wav --stereo-out \
  --eval-jsonl caller-preds.jsonl --conv conv_id --eval-side a
```

Pass `--model /models/<checkpoint>` on a training/inference host to step a real frozen Hugging Face causal backbone with KV cache instead of the CPU smoke stub (`--dtype auto|float32|bfloat16|float16`, defaulting to `auto` to match the adapter's recorded dtype or checkpoint native dtype). `--in-wav` streams any 16 kHz or 24 kHz mono/stereo caller WAV causally row-by-row through `StreamingMimiEncoder -> NativeDuplex -> StreamingMimiDecoder` (`--stereo-out` writes `(ch0=caller, ch1=assistant)` at 24 kHz), and `--eval-jsonl` emits `eval/real-eval.ts score`-compatible causal `eot` (`1 - P(blank)`) and `int` (`yield_prob`) scores. By default (`--mimi-chunk-rows 0`), `--shard` decodes the rolled-out codes in one continuous causal `MimiModel.decode()` pass; `--mimi-chunk-rows >= 1` and `--in-wav` use click-free streaming decode.

The previous Qwen3 command is unchanged for the old shard format:

```sh
python3 train_duplex.py /models/Qwen3-4B shard.pt targets.jsonl heads.pt \
  --assistant b --mode hybrid --steps 100 --discrete-steps 50 \
  --lora-rank 64 --replay replay-ids.json --device cuda --dtype bfloat16
```

That older path predicts one token or a blank plus eight codec IDs per row. Hybrid can train the discrete path first, then add a continuous projector. With LoRA enabled, an optional JSON array of text token IDs supplies a text-only replay batch each step.

Related tracks: data from Track 4 (`sagas/live-voice/data/`), scoring from Track 5 (`sagas/live-voice/eval/`).
