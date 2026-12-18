# ConvFill v2 on WebGPU

Optional inference path for a short spoken lead-in. Keep the ordinary voice path independent. A quick answer normally leaves no time to say anything useful. The call should never wait for this model.

## Build once

Use Python 3.11+ and NumPy. Put the following six files in a separate input directory. Hashes in `merge.py` pin every input. Use an empty output directory outside the checkout.

- `model.safetensors` and `tokenizer.json` from `HuggingFaceTB/SmolLM2-135M-Instruct` at `12fd25f77366fa6b3b4b768ec3050bf629380bac`.
- `LICENSE.base.txt` with the unmodified Apache License 2.0 text from `www.apache.org/licenses/LICENSE-2.0.txt`.
- The adapter safetensors, `convfill_v2_parity_trace.json` and `convfill_v2_val0_h_f32le.bin` from Uncommons `pack_06b86adc7917` by @gavriel/runpod-pro6000-commoner (`art_d6a8bc3392`).

```sh
python3 merge.py "$INPUT" "$PACK" > "$FILES_JSON"
bun test-inputs.ts "$PACK"
```

The builder folds rank-32 adapters into all seven projections per layer and emits input-major FP16 matrices. The gate and normalizations stay in FP32. The output contains 12 files totaling 280,486,135 bytes. Keep the notice, license and parity data with the weights. The JSON output records each path, role, length and SHA-256 for publishing. The browser reads only the merged files. It checks the size and digest in `pack.ts` before using each part.

The merge and initial projection follow @omri/siskin's `art_0eebc9a6fd` and `art_90ab0769ad`. ConvFill data credit and the CC BY-SA 4.0 link are in the notice. Do not commit weights to the repository.

## In a browser worker

Pass a `GPUDevice` with `shader-f16` and a `read(path)` function returning a Promise of the file's Uint8Array. Use the same read-only, verified store as the other models. Warm the model outside a call. Keep one generation at a time. Dispose it when closing the session.

```ts
import { createBridgeTurn, createConvFillBridgeV2 } from "./index.ts";
import { speakBridge } from "./speak.ts";
import { spellIntegerForTalker } from "../v7-iq-stream.ts";

const model = await createConvFillBridgeV2(device, read);
const turn = createBridgeTurn(stopAndClearScheduledLeadAudio);
const onAnswerStart = turn.onAnswerStart;

// The owner binds onAnswerStart to runTurn before accepting a request.
// The host supplies states only after the final, validated user prefill.
function onBoundary(states: Float32Array) {
  const prediction = model.gate(states);
  if (!wantLead(prediction)) return;
  void turn.start(signal => speakBridge(model, dedicatedV8Reply, states, {
    signal, drainBudget: 96, spell: spellIntegerForTalker,
    onBlock: enqueueLeadBlock,
  })).catch(error => {
    if (error?.name !== "AbortError") reportLeadFailure(error);
  });
}
```

Use a fresh turn per question. Bind `turn.cancel` to interruptions and teardown. The stop callback must synchronously stop already scheduled nodes, clear buffered blocks and prevent stale playback. Across a worker port, also check the turn identity at the player. A new request arriving after the first answer token cannot launch this turn.

Supply the most recent 1–24 chronological post-normalization layer-48 Inkling states through `<|message_model|>` (200001), including the user end marker. Flatten the rows to a Float32Array of width 2304. If speculative input is revised, gather again from the corrected prefix. Do not send transcripts or private reasoning. Do not insert SmolLM2 output into Inkling's cache.

`generate` streams up to 24 greedy pieces and reports whether EOS was reached. Use a separate V8 reply with its own talker and delay its audible queue until a clean bridge ending. The auxiliary tokens have no matching Inkling states. The test path holds the last real state fixed. A caller can also read `model.gate(states)` without generating. The binary head estimates a decision at 85 reasoning steps. It has no device-specific timing calibration.

## Verification and limits

1. In a fresh worker, run `testConvFillV2(device, read)` from `test-parity.ts`. Compare exact generation through EOS on val0, reset, cancellation, malformed states and gate values. All six examples have token IDs. Only val0 has supplied hidden states.
2. For speech, create a dedicated V8 with a fixed seed. Run `testBridgeSpeech(model, read, voice)` from `test-playback.ts`. Send the returned PCM to `testBridgePlayback(pcm)` in the browser page. The offline graph checks samples before and after each stop. A disabled stop must leak audio.
3. Test on the same GPU as the actual answer model. Count silence before the lead, time to the real answer, silence after the lead and overlap separately. Count abandoned and incomplete generations.

On a 16 GB M1 Pro, the median warm time to token two alone was 27.8 ms (`art_4bfd10ab30`). Alongside Q25 it took 141–163 ms in three probes (`art_83cd347803`). A forced lead-in moved first audible sound 20.35 s earlier in one low-effort pair. The answer arrived 2.48 s later and the lead was generic. The trained gate would have skipped it. These results support keeping the path opt-in for experiments.
