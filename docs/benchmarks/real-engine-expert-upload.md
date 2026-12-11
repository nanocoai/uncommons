# Bounded native expert uploads

`InklingRealEngine.fromUrl` loads native NVFP4/MXFP8 experts through bounded staging when `moeFormat` is Q3, Q25 or mixed and `releaseQuantizedSources` is enabled. `expertUploadBatchSize` defaults to 8. Setting it to the model's expert count restores whole-tensor loading for comparisons. Invalid sizes fail before fetching or allocating GPU buffers. `fromBuffer` validates the option but keeps its existing resident-source conversion path.

The pure loader planner partitions each source tensor into contiguous whole-expert ranges. The existing Q3/Q25 shaders process local batches with unchanged quantization arithmetic. NVFP4 outer coefficients are copied from their global expert positions into batch staging. Packed output scratch is copied into the final tensors, allowing odd row counts without assuming 256-byte-aligned per-expert storage bindings. Each batch finishes before scratch is destroyed and staging is reused.

For the published model, whole-tensor source staging allocates 721,944,576 bytes. Eight-expert source staging needs 45,121,536 bytes plus the small coefficient buffer. The largest weight and scale buffers come from different native formats, so their maxima must be calculated independently. Quantized output scratch and uniforms add to the loading peak; source staging alone is not the complete memory budget.

Private verification covers 160 planner cases and 12 invalid inputs, 18 public-factory guards, and 96 GPU whole/batch packed-output comparisons with 10 fault controls. Actual compact HTTP 206 integration compares whole loading with batches of 1, 3 and 8 across Q25 and Balanced profiles. Every layer's packed weights/scales, logits and greedy tokens match exactly. Skipping one actual middle batch changes 33,634 bytes despite a complete input-byte counter; an interrupted native transfer releases all resources. All 14,890 integration buffers were destroyed, with zero GPU or Chrome errors.

Vault references: `vts_0879dba59d` (planner), `vts_6c25b27f9a` (GPU primitive), `vts_8b98953d5a` (factory), `vts_d25bf81f91` (actual loader integration), `vts_039cbd938c` (published checkpoint benchmark). Published loading-peak and throughput results are recorded separately on task `nod_04d66d7780`; physical 16 GB hardware remains untested.

## Published Balanced receipt

A same-candidate comparison on M5 Max / Chrome 158, with CPU embedding, Q3A attention, a Q4 head, Balanced experts and KV35 at 32,768 allocated cache positions:

| Native upload batch | Resident GPU buffers | Loading peak | Decode peak | Load time | Coding median | Tool median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 experts | 9.196 GiB | 9.869 GiB | 9.197 GiB | 12.52 s | 48.48 tok/s | 48.53 tok/s |
| 8 experts | 9.196 GiB | **9.246 GiB** | 9.197 GiB | 23.10 s | 48.74 tok/s | 48.66 tok/s |

The 69-token coding and 522-token tool-request prompts each generated 128 tokens in four serial samples. Both loads produced exactly the same 16 teacher-forced logit vectors (200,058 values each) and greedy sequences. All 10,580 buffers were destroyed; GPU, browser console and page errors were zero. The complete checkpoint SHA-256 was verified, and all 28 candidate source modules were hashed.

The smaller batch passes the 9.5 GiB allocated-buffer loading target while retaining the decode rate. It adds HTTP requests, copies and completion waits, so the observed load took longer. This is one fixed-order comparison, not evidence of a decoder speedup or a stable load-time ratio. The host embedding table adds 0.863 GiB; OS/driver memory, physical 16 GB hardware and task-quality scoring remain untested.

## Published All Q25 receipt and fetch cost

The same candidate also passed the All Q25 profile with identical teacher-forced logits and greedy sequences:

| Native upload batch | Resident GPU buffers | Loading peak | Load time | Coding median | Tool median |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 experts | 8.722 GiB | 9.394 GiB | 11.01 s | 46.08 tok/s | 48.24 tok/s |
| 8 experts | 8.722 GiB | **8.771 GiB** | 15.47 s | 48.62 tok/s | 48.96 tok/s |

Instrumented native-tensor range fetch calls increased from 96 to 1,536; all model-range fetch calls made by `fromUrl` increased from 333 to 1,773. These count fetch invocations, not network wire traffic or cache misses. Both loads consumed the same source bytes. The eight-expert arm's minimum decode rate was 45.91 tok/s, and median coding/tool time to first token was 1,283.70 / 9,800.25 ms. All 10,288 buffers were destroyed with zero GPU or Chrome errors.

Both published comparisons used the same candidate engine SHA-256, `03b80b66bfe535c18778355a4c7e0f24f3623ce03fd2f4ca8e0a5482faef07be`, based on commit `6b0138c`. The complete receipt includes hashes for the new planner and the other 27 imported source files. The Balanced request count was not instrumented in its earlier run; the All Q25 counter records the shared native upload path directly.
