# CPU embedding in the real engine

`InklingRealEngine.fromUrl(..., { embedPlacement: "cpu" })` and `fromBuffer` keep the published BF16 embedding table in host memory. The default is `"gpu"`. The engine uses the existing CPU indexed lookup and direct FP32 uploader, then runs the existing GPU embedding RMS normalization. Dense, expert and KV formats remain independent options.

The CPU mode excludes `model.llm.embed.weight` from GPU bank planning before allocation. `fromBuffer` copies only that tensor so the engine cannot retain the full checkpoint through a subarray. `fromUrl` fetches it into one tensor-sized host allocation using bounded, validated HTTP 206 requests. The table is 926,318,592 bytes (883.40625 MiB) on the published checkpoint. Bank padding can also change when the tensor is removed; compare actual buffer totals rather than subtracting table bytes from a profile estimate.

`embedPlacement` reports the resolved placement. `cpuEmbeddingHostBytes` reports the retained table bytes, excluding the adapter's `hiddenSize * 6` bytes of row scratch. `residentGpuBufferBytes` continues to sum actual owned GPU buffers; direct FP32 embedding adds no GPU staging buffer. Transient token readback buffers are outside that resident total.

CPU mode must receive the next token ID on the CPU. `generate` and `decodeStream` therefore use serial decode even if `pipelined: true` is requested. Tokens and continuation remain the same as serial GPU embedding; stops have no additional queued feedback step. This changes throughput and can change cache advancement relative to a pipelined stop. The default GPU mode retains its existing pipeline behavior.

Verification and published-checkpoint performance receipts are recorded on task `nod_6828f90cfe`. Compact numerical parity alone does not establish a 9.5 GiB working set, 40 tok/s, or physical 16 GB-machine compatibility.

## Published checkpoint measurements

Measured on M5 Max with Chrome 158.0.8127.108 at commit `971bcd9`, using Q3A attention, a Q4 LM head, KV35 and CPU embedding. The full checkpoint SHA-256 was verified locally. Both profiles allocate 32,768 cache positions; the measured prompts contain 69 coding tokens and 522 tool-request tokens. Each sample generates 128 tokens with EOS disabled. Four samples per prompt request alternating pipeline settings; CPU embedding always executes serially.

| Expert profile | Resident GPU buffers | Decode peak | Loading peak | Coding median | Tool median |
| --- | ---: | ---: | ---: | ---: | ---: |
| All Q25 | 8.722 GiB | 8.723 GiB | 9.394 GiB | 48.17 tok/s | 47.39 tok/s |
| Balanced Q3/Q25 | 9.196 GiB | 9.197 GiB | **9.869 GiB** | 48.25 tok/s | 47.53 tok/s |

Both retain an additional 0.863 GiB host embedding table. Minimum decode rates across the eight samples were 40.33 tok/s for All Q25 and 45.55 tok/s for Balanced. Median time to first token was 1,266.60 / 10,044.95 ms for All Q25's coding/tool prompts and 1,327.15 / 9,936.65 ms for Balanced.

Each profile matched the GPU embedding control exactly on 16 teacher-forced steps across all 200,058 logits and on both 128-token greedy sequences. All 8,750 / 8,786 buffers were destroyed, with zero GPU or Chrome errors. Receipts: `art_5a18c84b77` (All Q25), `art_d267ae85dc` (Balanced); private benchmark: `vts_2cac08061f`.

All Q25 passes the 9.5 GiB allocated-buffer peak and 40 tok/s targets in these runs. Balanced exceeds the loading target because the loader also holds 688.5 MiB of native expert staging; task `nod_04d66d7780` addresses that peak. These figures count allocated GPU buffers, excluding OS/driver allocations. They do not establish physical 16 GB-machine compatibility, long-prompt throughput, or coding/tool task quality. GPU and CPU placements loaded in a fixed order, so the samples do not establish a paired placement speedup.
