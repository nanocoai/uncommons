# Native Inkling reference capture

Capture logits and the four target feature taps from a local Inkling checkpoint. The adapter calls the full forward graph in the pinned [MIT MLX implementation](https://github.com/Quorafind/inkling2-mlx/tree/495e4a92576fd9740e77d6b3eefb5e60092e086d), including the real hidden 2304/query 3072 layout, loop controllers and trained NVFP4/MXFP8 experts.

The checked reference environment is Python 3.12, MLX 0.32.4 and mlx-vlm 0.8.0. Use a separate environment from `training/export/`. Keep the upstream checkout, weights and captures in ignored storage:

```sh
NATIVE_ROOT="$PWD/node_modules/.native-reference"
mkdir -p "$NATIVE_ROOT"
git clone https://github.com/Quorafind/inkling2-mlx "$NATIVE_ROOT/runtime"
git -C "$NATIVE_ROOT/runtime" checkout 495e4a92576fd9740e77d6b3eefb5e60092e086d
python3 -m venv "$NATIVE_ROOT/env"
"$NATIVE_ROOT/env/bin/pip" install -r "$NATIVE_ROOT/runtime/requirements.txt"
```

For the published model, use `thinkingmachines/Inkling-2-Mini` revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. The local checkpoint directory needs `config.json`, `hf_quant_config.json` and `model-00001-of-00001.safetensors`. The weight file is 19,526,019,168 bytes with SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`. A tokenizer and `mtp.safetensors` are not needed for this target-only adapter.

Supply a JSON array of token IDs belonging to the checkpoint. Tokenization and chat formatting happen before capture; the adapter does not infer a chat template.

```sh
"$NATIVE_ROOT/env/bin/python" training/native/capture.py \
  --runtime-dir "$NATIVE_ROOT/runtime" --checkpoint-dir "$NATIVE_ROOT/model" \
  --tokens "$NATIVE_ROOT/prompt-token-ids.json" --steps 16 \
  --out "$NATIVE_ROOT/capture" --description "Published Inkling, independent coding prompt"
```

The default is Metal, the upstream unfused reference operations, original stored floating precision, original trained expert quantization, three passes as defined by the checkpoint, unquantized KV, and taps 5,23,41,48. `--dtype float32 --device cpu` selects an explicit CPU numerical reference; it does not provide a GPU throughput measurement. `--dense-bits 4|6|8` requests additional lossy attention/head quantization in the upstream runtime; 16 preserves those stored matrices. `--tap-visits` overrides the four execution indices for other model sizes, and `--prefill-chunk` bounds prompt chunks (default 256).

`--kernel-mode optimized` explicitly enables the upstream custom fusions. Those are not strict float32 references: its pinned message-gate kernels hardcode BF16 intermediates, even with `--dtype float32`. MLX can also use reduced-precision float32 matrix operations on this hardware, as its [precision documentation](https://ml-explore.github.io/mlx/build/html/usage/precision.html) explains. On the independent miniature, optimized Metal float32 kept all eleven greedy IDs but reached 1.91% relative logit error. The default `reference` mode disables custom fusions and the separately gated band-attention path, sets `MLX_ENABLE_TF32=0` before importing MLX, and retains native tensor operations and quantized matrix primitives. Run the CLI in a fresh Python process for each capture: the precision policy and upstream switches are process-wide. Receipts record the mode and TF32 setting; do not compare timings across modes as if their numerical work were identical.

`capture.safetensors` contains:

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `features` | `[N,4*hidden]` float32 | Concatenated target taps at each committed prefix |
| `labels` | `[N,8]` uint32 | Next eight greedy target tokens from each prefix |
| `logits` | `[N,unpadded_vocab]` float32 | Reference logits at the same prefixes |
| `input_tokens` | `[N]` uint32 | Last input token at each prefix |
| `greedy_tokens` | `[N+7]` uint32 | Full continuation used to build horizon labels |

Capture generates seven extra tokens to fill the final label windows. It uses a fixed-length greedy reference stream and continues through EOS. This is a numerical fixture, not a natural conversation transcript. Split/filter conversations explicitly before using captures for training or language-quality evaluation.

`receipt.json` binds every model weight file, config and optional quantization config, runtime Python source, adapter source, input-token file and capture checksum. It records device, precision, dense quantization, loop count, tap indices, versions, allocation peak and timings. Timings include forward computation, feature/logit/cache synchronization and argmax readback, and exclude model loading, file hashing and serialization. The first call can include compilation; MLX peak allocation is not process RSS. Output is created atomically and existing destinations are refused.

For `training/dspark/train_mtp.py`, choose train and evaluation captures from separate conversations and combine their `features`/`labels` into the documented four-array NPZ. This adapter supplies target data; it does not train the published DSpark model, measure speculative acceptance, implement browser rollback, or establish a coding-quality score.

Before adapter development, the pinned runtime was checked against an independent Transformers miniature with unequal hidden/query dimensions, nonzero message controllers, and a sequence longer than its sliding window. Four FP32/CPU graph/cache/vision checks had worst relative logit error 1.84e-5 and exact argmaxes. BF16/Metal diverged on that stressed random fixture; those results were informational, not a parity pass. Always preserve precision/backend provenance when comparing captures. No weights, captures or test suites are committed.

The explicit reference mode was also checked on Metal against independent logits and layer-input/final-norm hooks: relative errors were 5.84e-6 for logits and 3.44e-6 for all four taps, with all eleven greedy IDs identical. A separate head-dimension-128, 17-token regression catches the legacy custom band-attention dispatch; the corrected reference matches independent logits/taps within 2.84e-5/1.11e-5, with identical greedy IDs. A real run loaded the complete checksum-verified published checkpoint and captured 16 positions from a 32-token owned coding prompt, producing `[16,9216]` features, `[16,200058]` logits and `[16,8]` labels. Its peak MLX allocation was 18.924 GiB. On a shared host, the reference capture's median decode call was 770.8 ms over 19 samples after three initial calls; this includes taps, full logits and synchronization. It is an observed reference-capture cost, not an optimized decode, browser-throughput or coding-quality result.
