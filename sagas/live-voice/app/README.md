# Browser duplex audio bench

Run `bun run sagas/live-voice/app/serve.ts` and open
`http://localhost:4196`, or run `commons-host open-preview 4196` in Uncommons.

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
An adapter for a 24 kHz codec needs resampling at the backend boundary.

The bench supports local PCM loopback, microphone AEC check, and the causal
`DuplexController` + Local Inkling SSE adapter in `bench.ts`.
