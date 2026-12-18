# Browser duplex audio bench

> **2026-12-11 Scope Clarification:** Keep only the 80 ms AudioWorklet PCM transport (`duplex-worklet.ts`), AEC checks, and turn-taking diagnostics (`duplex-controller.ts`) as host plumbing for the upcoming native speech-to-speech spike. The cascaded `speech-io.ts` (`Web Speech STT -> text LLM -> browser speechSynthesis TTS`) stand-in has been retired from Playground and is NOT a target milestone for Live Voice.

Run `bun run sagas/live-voice/app/serve.ts` and open
`http://localhost:4196`, or run `commons-host open-preview 4196` in Uncommons.

## Native Inkling call

Open `./call.html` in a secure Chrome preview with hardware WebGPU, subgroups,
shader-f16 and the read-only Uncommons checkpoint bridge. The host needs a
complete Inkling 2 Mini pack for the chosen profile. A standalone Bun server
serves the page but has no host checkpoint bridge. A Playground iframe also
needs microphone permission from its parent.

Enter a trusted manifest URL, pass it in `?manifest=` (URL-encoded), or place
`voice-manifest.json` beside this page. The server exposes that one optional
JSON file. Serve weights separately over HTTPS with CORS enabled for the
preview origin. File URLs resolve relative to the final manifest URL.

| JSON field | Value |
| --- | --- |
| `profile` | `16gb-q25-v1` or `m5-spec-v1` |
| `mimi` | File descriptor for Kyutai Mimi `model.safetensors` |
| `rows` | File descriptor for `native-rows.safetensors` |
| `depth` | File descriptor for `depth.safetensors` from the same training run |
| `yieldThreshold` | Optional probability in [0, 1]. Omit to disable automatic yielding. |

Each descriptor has a string `url`, integer `bytes` (up to 512 MiB) and lowercase
hex `sha256`. Mimi is pinned by the codec to 384,649,828 bytes and
`bac7e85083dcded655d24eaadde7e6eea34c0da1b35fa2d284e641bd2b942a5e`.
Both FP32 adapters must include the same `depth.embed.weight`.

Use headphones. **Start Live Voice Call** checks the local pack, loads the
three files without credentials and warms one silent row before requesting
the microphone. Verified files persist by digest in this origin's
`inkling-voice` OPFS directory when space permits. The worker resets the
stream before capture. Audio stays in the browser. **End Call** releases
the microphone and the worker. A capture overrun or exhausted context
(2,048 rows, about 164 seconds) also ends the call.

Meters show the latest input and reply RMS levels from −60 to 0 dBFS.
A barge-in counts a model yield after a reply above −45 dBFS. Row p50/p95
cover the latest 120 worker round trips, excluding capture queue and playback.
These diagnostics cannot establish first audible reply time or speech quality.

## Local model integration

The bench serves `./native-audio.js` for a caller with a loaded native stream.
Use a fresh 24 kHz context so Web Audio converts the source to 1,920 samples
per row. For example, with a recorded `AudioBuffer` and a user gesture,

```js
import { connectNativeAudio } from "./native-audio.js";

const context = new AudioContext({ sampleRate: 24000 });
await context.resume();
const source = context.createBufferSource();
source.buffer = recording;
const call = await connectNativeAudio(context, stream, {
  maxQueuedRows: 1,
  onError: error => console.error(error),
});
source.connect(call.node).connect(context.destination);
source.start();
// On hangup, disconnect the source, await call.close(), then close the context.
```

The bridge resets the stream, then calls `await stream.step(pcm, yieldThreshold)`
in order. It expects `{ row, audio, yielded }` with zero-based row numbers and
1,920 finite Float32 samples. A yield must return silence and reset reply state
inside the model. The worklet clears old playback and queues that silent row
in one command. Omit `yieldThreshold` to leave the model's decisions unchanged.

Choose 0, 1 or 2 waiting rows beyond the running step. A capture gap, overrun,
invalid result or rejected playback stops the call and reports an error. Await
`call.close()` before reusing the stream, even after an error. Listen for
`played`, `flushed` and stall-recovery `dropped` events with
`call.node.port.addEventListener("message", ...)`. The existing buttons still
use their original backends.

On `flushed`, `dropped` includes a partially rendered row. Only in that case
does `partial` give its `row` and the number of `samples` already written to
the output at the context sample rate. A completed row has a `played` event
instead. Count silence and crossfades as rendered samples. A `dropped` event
can leave a gap in the sequence. These events cannot confirm which words
reached the listener.

## Bench controls

- **Run native duplex (80 ms audio-in → audio-out)** streams each 80 ms
  AudioWorklet capture frame causally resampled to 24 kHz (1,920 PCM16 samples)
  through `POST /native-duplex/step` into a loopback `stream_duplex.py --serve`
  server (`NativeDuplex` + click-free 1-row `StreamingMimiEncoder`/`StreamingMimiDecoder`),
  plays the decoded 24 kHz Mimi waveform directly back into `duplex-worklet.ts`,
  and flushes playback on `CausalYieldHead` barge-in with zero Web Speech STT or
  browser `speechSynthesis` TTS. For [frozen HF adapters](../recipe/README.md),
  start the worker with the same checkpoint used for training, then start the
  bench with the proxy enabled in a second terminal:

  ```sh
  python3 sagas/live-voice/recipe/stream_duplex.py adapters \
    --model /models/Inkling-2-Mini --mimi /models/kyutai-mimi --serve --port 4197
  bun run sagas/live-voice/app/serve.ts 4196 --native-url http://127.0.0.1:4197
  ```

  Check `/native-duplex/status` on the bench for `"backbone_mode": "hf_frozen"`
  and `"mimi_loaded": true`. Without `--model`, a small adapter can report
  `"ready": true` while running the stub.

- **Run 60-second loopback** sends a generated tone through the capture worklet,
  the loopback backend, and the playback queue. The speaker output is muted.
  Pass requires 750 consecutive 80 ms frames captured and played in order with
  zero rejected frames. The bench reports peak main-thread message delivery
  jitter and peak time from capture end to playback end on the audio clock.
- **Check microphone AEC** requires microphone permission. Speak into the mic
  and check for both `AEC setting true` and `Mic signal detected`. This checks
  the browser's capture setting and input signal. Measuring echo suppression
  requires a separate acoustic playback test.
- **Run live duplex (Local Inkling)** runs the causal 80 ms `DuplexController`
  (`duplex-controller.ts`) on live mic capture, connects turns to an
  OpenAI-compatible SSE endpoint. The blank Backend field uses the preview server,
  which forwards to `http://inkling.local/v1/chat/completions` from the guest. The
  bench shows reply text and plays a tone during the speaking state. It applies
  a turn-length token cap. On barge-in, it aborts the request and flushes the
  AudioWorklet, then starts a new request after the interruption ends.
  Short backchannels can pass without interrupting playback.
- **Hear & speak (on-device)** is an opt-in checkbox for live duplex. Your words
  become the user message, recognized by Chrome's Web Speech API with
  `processLocally` so no audio leaves the machine, and the reply is read aloud by
  a local `speechSynthesis` voice instead of the tone. Turns end when the voice
  finishes. If on-device recognition or a local voice is missing, it stops with
  the reason and never falls back to cloud recognition. Use headphones, because
  the spoken reply isn't echo-cancelled. It's a stand-in until our own speech
  model exists, and it needs microphone access in the preview.

The worklet emits mono Float32 PCM at the AudioContext's native sample rate with
a row number and capture end sample index. A backend can consume each capture
row and enqueue one PCM frame of the same size with a trace label, or post
`{ type: "flush" }` to drop queued frames immediately on barge-in. The worklet
plays queued rows in order and reports overflow instead of overwriting audio.
If at least one full row stays queued for a whole second (left over from a
main-thread stall, not reply jitter), it drops the oldest unstarted row and
reports `dropped`, so the speaker catches back up. Loopback counts a drop as a fault.
An adapter for a 24 kHz codec needs resampling at the backend boundary.

The bench supports local PCM loopback, microphone AEC check, and the causal
`DuplexController` + Local Inkling SSE adapter in `bench.ts`.
