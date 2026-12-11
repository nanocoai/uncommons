# Native MTP training and speculative trace evaluation

Train a small eight-horizon MTP head on frozen target features, serialize it, and replay its proposals against captured greedy target tokens for K=2…8. This is an experimental data/training interface. It does not load Inkling weights or implement the bundled three-layer DSpark architecture, causal attention, or KV rollback.

The head runs natively in MLX; the trace evaluator uses Python's standard library. Neither runs a browser. A browser throughput projection is emitted only when an explicit Chrome calibration is supplied. Actual native capture timings and supplied browser costs remain separate in the receipt.

## Train on target features

Use native Apple Silicon Python and an isolated environment:

```sh
python3 -m venv /tmp/mtp-env
/tmp/mtp-env/bin/pip install -r training/dspark/requirements.txt
/tmp/mtp-env/bin/python training/dspark/train_mtp.py \
  --data /tmp/features.npz --vocab-size 128 --steps 200 --out /tmp/mtp-run
```

The NPZ contains four arrays, written with `mlx.core.savez`:

| Array | Shape | Meaning |
| --- | --- | --- |
| `train_features` | `[N,D]`, float32/float16/bfloat16 | Frozen target features at a committed prefix, before predicting the next token |
| `train_labels` | `[N,8]`, integer | The next eight greedy target tokens from that prefix |
| `eval_features` | `[M,D]`, same feature width | Features from held-out conversations or trajectories |
| `eval_labels` | `[M,8]`, integer | Held-out next-eight-token labels |

Split conversations before extracting overlapping windows; random windows from one conversation can leak between train and evaluation. No evaluation labels enter training or normalization. This small full-batch experiment keeps the supplied tensors resident; use small captures. It is not a streaming or distributed trainer.

The model normalizes features with training statistics, applies one tanh hidden layer, and predicts eight vocabulary distributions. Outputs are `drafter.safetensors`, `eval_predictions.json`, and `receipt.json`. The receipt records data/checkpoint SHA-256, dimensions, seed, MLX version/device, held-out loss and per-horizon accuracy. Draft latency measures one native head, argmax, and host readback, using twelve samples after three warmups; it excludes target feature extraction and verification. GPU runs require Metal; `--device cpu` explicitly selects CPU.

Reload without retraining:

```python
import sys
sys.path.insert(0, "training/dspark")
import mlx.core as mx
from train_mtp import predict

weights = mx.load("/tmp/mtp-run/drafter.safetensors")
features = mx.load("/tmp/features.npz")["eval_features"]
logits = predict(weights, features, horizons=8, vocab=128)
mx.eval(logits)
```

## Replay acceptance and costs

```sh
python3 training/dspark/benchmark.py \
  --trace /tmp/trace.json --out /tmp/acceptance.json
# Optional, with independently captured Chrome timings for every K:
python3 training/dspark/benchmark.py --trace /tmp/trace.json \
  --browser-costs /tmp/chrome-costs.json --out /tmp/projection.json
```

Trace schema:

```json
{
  "version": 1,
  "source": {
    "kind": "captured",
    "timing_backend": "none",
    "description": "Identify target/draft revisions, prompt capture, device and method"
  },
  "target_tokens": [17, 2, 9],
  "drafts": [[17, 2, 9, 1, 1, 1, 1, 1], [2, 9, 1, 1, 1, 1, 1, 1], [9, 1, 1, 1, 1, 1, 1, 1]]
}
```

`drafts[p]` is the head's prediction at committed position `p`; the file must contain a row for every target position, even positions skipped by an accepted block. Use `kind: "synthetic"` for synthetic fixtures. Tokens are unsigned 32-bit integer IDs. Traces do not contain raw prompts or credentials.

Optional `timings` contains `baseline_ms`, `draft_ms`, optional `commit_ms` arrays of length N, and `verify_ms` mapping **every** string K (`"2"` through `"8"`) to an N-length array. Each entry measures work at that committed position, including the capture's synchronization overhead. Set `timing_backend` to `native_mlx` or `chrome_webgpu` accordingly. Baseline and verify times must be positive; all costs must be finite and nonnegative. Without timings, replayed throughput and verification latency are `null`.

Only the matching proposal prefix is accepted. The first mismatch emits the reference correction; an all-accepted block emits its reference bonus. Sequence tails are truncated to the captured token count. Receipts report accepted and committed tokens/step, conditional acceptance, proposal utilization, empirical prefix survival, mean verification cost, and replayed throughput/speedup. Reference-replay agreement verifies this algorithm against the supplied trace; it is not live-model logit parity or a KV-cache correctness test.

The browser calibration object requires:

- `source: {"kind": "chrome_webgpu", "description": "Capture provenance, device, model/shapes and timing method"}`.
- Positive `baseline_token_ms`.
- `by_k` entries for every K=2…8, each containing finite nonnegative `draft_ms`, `verify_ms`, and `commit_ms`; `verify_ms` must be positive.

Projected browser tok/s is observed committed tokens/step divided by the supplied full block cost. It uses measured prefix yield, without assuming independent acceptance or raising low acceptance rates. The evaluator does not verify that caller-supplied timings came from Chrome; preserve their capture provenance and match the model, tensor shapes, and drafter before interpreting a projection. Input file hashes bind each CLI receipt to its exact trace/calibration.

## Verification and remaining integration

The private server Vault verifier exercises actual Metal training, checkpoint reload, held-out predictions, all K=2…8, immediate/partial/full acceptance, tail truncation, CLI receipts and invalid inputs. Its eight-state synthetic fixture demonstrates the pipeline, not Inkling quality or speed. No model weights, captures, or test suites are committed here.

Real Inkling feature capture, bundled DSpark-compatible training, target verification/cache rollback, and matched Chrome K=2…8 calibration remain integration work. There is no claimed browser tok/s or coding-quality result from the native toy fixture.

MLX usage follows its [installation documentation](https://ml-explore.github.io/mlx/build/html/install.html), [functional training example](https://ml-explore.github.io/mlx/build/html/examples/linear_regression.html), and [optimizer documentation](https://github.com/ml-explore/mlx/blob/main/docs/src/python/optimizers.rst). The intended target is [Thinking Machines' published Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini); this experimental head is a separate artifact.
