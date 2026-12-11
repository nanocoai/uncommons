# Separate LM-head format

Task `nod_82cfe5bc5b`, Track A. This enables the actual hybrid required by Track B `2b.11`: Q3A attention projections with a Q4 LM head. Previously, `denseFormat: "q3a"` also selected a Q3A head.

```ts
const engine = await InklingRealEngine.fromUrl(device, urls, {
  denseFormat: "q3a",
  lmHeadFormat: "q4",
  moeFormat: "q25", // or "mixed" for the balanced expert profile
  kvFormat: "kv35_hadamard",
});
```

`lmHeadFormat` accepts BF16, Q8, Q6, Q4, Q3A and Q3S. Omission or `undefined` resolves to `denseFormat`; the resolved value is available as `engine.lmHeadFormat`. The override changes only unembed quantization. It also supports a quantized head with BF16 attention, or a retained BF16 head with quantized attention.

Both factories validate the formats before allocating GPU buffers. The URL factory also validates before fetching. Source-bank placement and release use each tensor's selected precision: a BF16 head stays resident, while a quantized head's BF16 source can be released even when attention remains BF16.

## Verification

The private verifier was built before implementation. The actual public-factory baseline reproduced ignored overrides and an invalid override reaching allocation. After implementation, all 16 CPU admission/pipeline cases pass, including omitted/undefined defaults, every supported precision, and invalid URL options with zero allocations or fetches. All 12,799 mock buffers are destroyed. These CPU tests do not execute GPU arithmetic.

Real Chrome 158.0.8127.108 on M5 Max / Metal 3 passes 15 compact GPU cases:

- BF16, Q8, Q6, Q4, Q3A and Q3S defaults; independent head overrides; BF16 attention/Q4 head; Q3A attention/BF16 head.
- Actual Q3A-attention/Q4-head integration with KV35 and both All-Q25 and Balanced experts, with 48-visit KV dispatch coverage.
- CPU matvec and softcap against the actual GPU-quantized head weights and GPU final hidden vector: maximum logit error `1.490116e-6` across three inputs per case.
- Exact compact unpadded head payloads, reset replay and prefill plus continuation.
- An actual omitted LM-head dispatch produces 250 logit mismatches.

All 23,831 GPU buffers are destroyed, with zero GPU or browser errors. Four real HTTP 206 loading pairs preserve logits exactly with source release enabled or disabled:

| Attention / head | Retained buffers (bytes) | Released buffers (bytes) |
| --- | ---: | ---: |
| Q3A / Q4 | 16,635,056 | 10,060,976 |
| Q3A / BF16 | 16,617,008 | 10,108,464 |
| BF16 / Q4 | 15,160,984 | 15,095,448 |
| BF16 / BF16 | 15,142,936 | 15,142,936 |

The compact fixture projects 250 rows, exercising the same two-row Q4 tail as the published 200,058-row head. At published dimensions, the Q4 head's logical packed payload is 259,275,168 bytes (200,058 × 2,304 × 4.5/8). This is tensor payload accounting, not a measured full-model resident footprint.

Pinned OS/Web/Cloudflare TypeScript, a strict standalone inference check with integrity-verified `@webgpu/types` 0.1.74, Boards build, the security scan and full desktop/mobile Chrome E2E pass. Verification scripts stay in the private Vault: `vts_5315845601` (actual factory) and `vts_f2afad1b1f` (GPU and HTTP loading).

The forty fixed real-checkpoint captures and executable quality scoring remain in `nod_2153b6d2f4`. This receipt does not establish combined quality, physical 16 GB fit or throughput.
