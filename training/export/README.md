# Native Q4G64 scaffold export

Export named Looped-MoE scaffold tensors with MLX affine 4-bit quantization, then produce CPU golden logits and a token-sequence perplexity comparison. This targets the small reference graph in `inference/runtime/q4-layout.ts`. It does not convert a Hugging Face Inkling checkpoint or establish production Inkling quality.

Use Python with MLX (verified on Apple Silicon/Metal) and Bun, from the repository root:

```sh
python3 -m pip install -r training/export/requirements.txt
python3 training/export/export_q4.py \
  --checkpoint checkpoint.safetensors --config config.json --out export \
  --chunk-bytes 8388608 --include-fp32-reference
bun training/export/golden.ts --export export --tokens tokens.json --out export/golden.json
```

Both commands refuse existing output destinations. Export failures remove their staging directory. `--buffer-segment-bytes` overrides the config's GPU bank size; `--url` sets the loader URL (default `weights.bin`). The optional FP32 diagnostic files can be much larger than the Q4 weights; omit `--include-fp32-reference` when only packing weights and generating parity goldens.

`config.json` uses `Q4LoopedMoeConfig`: `vocabSize`, `hiddenSize`, `numHeads`, `numKvHeads`, `headDim`, `physicalLayers`, `loopCount`, `numExperts`, `topK`, `expertIntermediateSize`, `maxSeqLen`, `ropeTheta`, `rmsNormEps`, `gateSoftcap`, `upSoftcap`, `logitSoftcap`, `bufferSegmentBytes`. The verified fixture has 24 physical layers, 3 middle passes (48 visits), hidden/intermediate width 64, 4 experts/top2 and 64-token context. Current scaffold limits include at most 32 experts/top8, context 512, and widths divisible by 64. Production Inkling's full controller, depth-mixing and attention semantics remain outside this format.

The checkpoint must be a named MLX-loadable `.safetensors` or `.npz` mapping. All required tensors must be finite floating values. With `h=hiddenSize`, `v=vocabSize`, `b=loopCount`, `e=numExperts`, `i=expertIntermediateSize`, and `kv=numKvHeads*headDim`:

| Name | Shape / order |
| --- | --- |
| `embed`, `finalNorm`, `bankGain` | `[v,h]`, `[h]`, `[b-1,h]` (retained FP32) |
| `layers.N.attnNorm`, `layers.N.ffnNorm` | `[b,h]` (retained FP32) |
| `layers.N.convW`, `layers.N.router` | `[b,4,h]`, `[e,h]` (retained FP32) |
| `layers.N.qkv`, `layers.N.wo` | `[h+2*kv,h]` in `[Q;K;V]` order, `[h,h]` |
| `layers.N.expertGateUp` | `[e*2*i,h]`, each expert's `[Gate;Up]` together |
| `layers.N.expertDown`, `lmHead` | `[e*h,i]`, `[v,h]` |

Matrix leading dimensions may be stacked if their product matches the expected row count. GPU matrices use group 64, eight unsigned nibbles per little-endian `u32` (lowest nibble first), and one `u32` per group containing low-f16 scale/high-f16 bias. Reconstruction is `scale*q+bias`.

Outputs are `weights.bin`, `manifest.json`, `shard.json` (ordered SHA-256 cache chunks), and `receipt.json` (source/output hashes, accounting, MLX device/version and export duration). Tensor slices are 256-byte aligned and stay inside one logical GPU bank. A single tensor array larger than the selected bank is rejected; the exporter does not split arbitrary matrices across banks. One flat weight file can span several GPUBuffer banks. Chunk sizes must be four-byte aligned and at most 32MiB.

`--include-fp32-reference` also writes original matrix bytes and a hash-bound `reference-fp32.json` overlay. The Q4 receipt's whole-file compression ratio includes FP32 metadata and alignment padding, and excludes these optional diagnostic files. The matrix-only ratio includes Q4 scale/bias metadata (64/9 = approximately 7.11x versus FP32).

For example, `tokens.json` contains token IDs already belonging to this scaffold's vocabulary:

```json
{"prompt":[7,41,12,3],"evaluation":[[7,41,12,3,21,6,9],[2,4,8,16,32,1,0]]}
```

`golden.json` binds the source, shard, manifest and input-token hashes, and contains each teacher-forced prompt step's logits, argmax and four DSpark feature taps. Omit `evaluation` to generate only parity goldens. Evaluation requires the optional FP32 overlay, resets recurrent state between sequences, predicts each next supplied token, and reports mean NLL, perplexity delta, argmax agreement and maximum logit change. Both precisions use the same CPU graph; only matrix values differ. These are supplied token-sequence statistics for a small scaffold, not natural-language or coding quality scores. Goldens are deterministic and contain no performance timestamps.

Weights, generated fixtures and verification suites stay outside the public repository. Native byte/layout, CLI corruption/determinism and real Chrome OPFS/GPU parity are exercised through the private Verification Vault.
