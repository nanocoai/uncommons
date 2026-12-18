import { DuplexController, type DuplexStepResult } from "./duplex-controller.ts";
import { createOnDeviceSpeech, type SpeechIO } from "./speech-io.ts";

type Capture = { type: "capture"; row: number; endSample: number; pcm: Float32Array };
type WorkletEvent =
  | Capture
  | { type: "played"; row: number; endSample: number }
  | { type: "flushed"; row: number; dropped: number }
  | { type: "rejected"; row: number }
  | { type: "dropped"; row: number };
type Trace = string;
type Backend = {
  receive(frame: Capture, playback: (pcm: Float32Array, trace: Trace) => void): void;
  close?: () => void;
};

type Mode = "loopback" | "mic" | "duplex" | "native";

const nativeBtn = typeof document !== "undefined" ? document.querySelector<HTMLButtonElement>("#native") : null;
const loop = typeof document !== "undefined" ? document.querySelector<HTMLButtonElement>("#loop") : null;
const mic = typeof document !== "undefined" ? document.querySelector<HTMLButtonElement>("#mic") : null;
const duplex = typeof document !== "undefined" ? document.querySelector<HTMLButtonElement>("#duplex") : null;
const stop = typeof document !== "undefined" ? document.querySelector<HTMLButtonElement>("#stop") : null;
const endpointInput = typeof document !== "undefined" ? document.querySelector<HTMLInputElement>("#endpoint") : null;
const budgetSelect = typeof document !== "undefined" ? document.querySelector<HTMLSelectElement>("#budget") : null;
const speechBox = typeof document !== "undefined" ? document.querySelector<HTMLInputElement>("#speech") : null;
const status = typeof document !== "undefined" ? document.querySelector<HTMLParagraphElement>("#status") : null;
const replyBox = typeof document !== "undefined" ? document.querySelector<HTMLPreElement>("#reply") : null;
const trace = typeof document !== "undefined" ? document.querySelector<HTMLPreElement>("#trace") : null;

let close: (() => void) | undefined;

const NATIVE_MIMI_RATE = 24000;
const NATIVE_MIMI_SAMPLES = 1920;

/** Strictly causal within-row linear resampler between AudioContext rate and 24 kHz Mimi grid. */
export function resampleLinear(input: Float32Array, outLen: number): Float32Array {
  if (input.length === outLen) return input.slice();
  const out = new Float32Array(outLen);
  if (input.length === 0 || outLen === 0) return out;
  const ratio = input.length / outLen;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.min(input.length - 1, Math.floor(pos));
    const i1 = Math.min(input.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = input[i0]! * (1 - frac) + input[i1]! * frac;
  }
  return out;
}

export function float32ToPcm16Base64(pcm: Float32Array): string {
  const bytes = new Uint8Array(pcm.length * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < pcm.length; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]!));
    view.setInt16(i * 2, Math.round(s * 32767), true);
  }
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]!);
  return btoa(bin);
}

export function pcm16Base64ToFloat32(b64: string, expectedSamples: number): Float32Array {
  const bin = atob(b64);
  if (bin.length !== expectedSamples * 2) {
    throw new Error(`Expected ${expectedSamples * 2} PCM16 bytes, got ${bin.length}`);
  }
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const out = new Float32Array(expectedSamples);
  for (let i = 0; i < expectedSamples; i++) out[i] = view.getInt16(i * 2, true) / 32768;
  return out;
}

type NativeStepResponse = {
  ok: boolean;
  row?: number;
  text_token?: number;
  audio_codes?: number[];
  yield_prob?: number;
  yielded?: boolean;
  mimi_decoded?: boolean;
  out_rms?: number;
  step_ms?: number;
  pcm16_b64?: string;
  error?: string;
};

/** Native 80 ms audio-in -> audio-out bridge (zero Web Speech STT, zero browser speechSynthesis TTS). */
function createNativeDuplexBackend(
  rate: number,
  frameSamples: number,
  workletPort: MessagePort,
  onMeta: (summary: string, detailText: string) => void,
): Backend {
  const controller = new DuplexController({ sampleRate: rate });
  const abortController = new AbortController();
  let inFlight = false;
  let playbackEpoch = 0;
  let stepped = 0;
  let skipped = 0;
  let yieldedCount = 0;
  let lastStepMs = 0;
  let lastYieldProb = 0;
  let lastRms = 0;
  let lastCodes = "";
  let lastError = "";
  let closed = false;

  return {
    receive(frame, playback) {
      if (closed) return;
      const ctrlStep = controller.step(frame.pcm);
      if (ctrlStep.flushPlayback) {
        playbackEpoch++;
        workletPort.postMessage({ type: "flush", row: frame.row });
      }
      if (inFlight) {
        skipped++;
        onMeta(
          `native=busy · stepped=${stepped} · skipped=${skipped} · yielded=${yieldedCount} · last=${lastStepMs.toFixed(1)} ms`,
          `Native 80 ms audio-in -> audio-out (zero STT/TTS)\nlast codes=[${lastCodes}] · yield_prob=${lastYieldProb.toFixed(3)} · out_rms=${lastRms.toFixed(4)}${lastError ? `\nerror=${lastError}` : ""}`,
        );
        return;
      }
      inFlight = true;
      const requestEpoch = playbackEpoch;
      const pcm24k = resampleLinear(frame.pcm, NATIVE_MIMI_SAMPLES);
      const pcm16_b64 = float32ToPcm16Base64(pcm24k);
      void fetch("./native-duplex/step", {
        method: "POST",
        headers: { "content-type": "application/json" },
        signal: abortController.signal,
        body: JSON.stringify({ pcm16_b64, reset_on_yield: true }),
      })
        .then(async (res) => {
          const data = (await res.json()) as NativeStepResponse;
          // A local barge-in invalidates replies that were already in flight.
          if (closed || requestEpoch !== playbackEpoch) return;
          if (!res.ok || !data.ok || !data.pcm16_b64) {
            throw new Error(data.error ?? `Missing native audio (HTTP ${res.status})`);
          }
          const out24k = pcm16Base64ToFloat32(data.pcm16_b64, NATIVE_MIMI_SAMPLES);
          stepped++;
          lastStepMs = data.step_ms ?? 0;
          lastYieldProb = data.yield_prob ?? 0;
          lastRms = data.out_rms ?? 0;
          lastCodes = (data.audio_codes ?? []).join(",");
          lastError = "";
          if (data.yielded) {
            yieldedCount++;
            workletPort.postMessage({ type: "flush", row: frame.row });
          }
          const outNative = resampleLinear(out24k, frameSamples);
          const tag = data.yielded
            ? `NATIVE_YIELD (p=${lastYieldProb.toFixed(2)}, ${lastStepMs.toFixed(1)} ms)`
            : `NATIVE_ROW #${data.row ?? stepped} (mimi=${data.mimi_decoded ? "on" : "off"}, rms=${lastRms.toFixed(4)}, ${lastStepMs.toFixed(1)} ms)`;
          onMeta(
            `native=ok · stepped=${stepped} · skipped=${skipped} · yielded=${yieldedCount} · row=${lastStepMs.toFixed(1)} ms · mimi=${data.mimi_decoded ? "on" : "off"}`,
            `Native 80 ms audio-in -> audio-out (zero STT/TTS · ${NATIVE_MIMI_RATE} Hz Mimi)\nmodel_row=${data.row ?? 0} · text_id=${data.text_token ?? -1} · yield_prob=${lastYieldProb.toFixed(3)} · out_rms=${lastRms.toFixed(4)}\ncodes=[${lastCodes}]`,
          );
          playback(outNative, tag);
        })
        .catch((err) => {
          if (closed || abortController.signal.aborted) return;
          lastError = err instanceof Error ? err.message : String(err);
          onMeta(`native=err · ${lastError}`, `Native bridge error: ${lastError}`);
        })
        .finally(() => {
          inFlight = false;
        });
    },
    close() {
      closed = true;
      abortController.abort();
    },
  };
}

/** Calibrated spoken token cap: ~3.2 spoken words/s (~4.5 tokens/s) under the turn-length ceiling. */
export function calibratedMaxTokensForTurnMs(maxTurnMs: number): number {
  if (!Number.isFinite(maxTurnMs) || maxTurnMs <= 0) return 256;
  return Math.max(16, Math.min(256, Math.round((maxTurnMs / 1000) * 4.5)));
}

/** Stream one text turn from an OpenAI-compatible SSE endpoint and abort on barge-in. */
async function streamLocalInklingTurn(
  endpoint: string,
  turnIndex: number,
  maxTurnMs: number,
  userText: string,
  signal: AbortSignal,
  onFirstToken: (ttftMs: number) => void,
  onDelta: (text: string) => void,
  onDone: (reason: string) => void,
): Promise<void> {
  const t0 = performance.now();
  let gotFirst = false;
  const maxTokens = calibratedMaxTokensForTurnMs(maxTurnMs);
  const sysPrompt =
    maxTurnMs > 0
      ? `You are a concise full-duplex voice assistant. Reply in 1-2 short spoken sentences (under ${Math.round(maxTurnMs / 1000)} seconds) with no markdown.`
      : "You are a live full-duplex voice assistant. Reply in clear spoken prose with no markdown.";
  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "content-type": "application/json" },
      signal,
      body: JSON.stringify({
        model: "inkling-2-mini",
        stream: true,
        max_tokens: maxTokens,
        temperature: 0.4,
        messages: [
          { role: "system", content: sysPrompt },
          { role: "user", content: userText || `Live voice turn #${turnIndex}: user finished speaking; give a brief spoken acknowledgement and answer.` },
        ],
      }),
    });
    if (!res.ok || !res.body) {
      onDone(`http ${res.status}`);
      return;
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      for (;;) {
        const nl = buf.indexOf("\n");
        if (nl < 0) break;
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") {
          onDone("done");
          return;
        }
        try {
          const parsed = JSON.parse(payload) as { choices?: Array<{ delta?: { content?: string } }> };
          const delta = parsed.choices?.[0]?.delta?.content;
          if (delta) {
            if (!gotFirst) {
              gotFirst = true;
              onFirstToken(performance.now() - t0);
            }
            onDelta(delta);
          }
        } catch {
          // ignore partial/comment SSE frames
        }
      }
    }
    onDone("eof");
  } catch (err) {
    if (signal.aborted) {
      onDone("aborted");
      return;
    }
    onDone(`offline (${err instanceof Error ? err.message : String(err)})`);
  }
}

function createDuplexBackend(
  rate: number,
  frameSamples: number,
  workletPort: MessagePort,
  endpoint: string,
  maxTurnMs: number,
  onMeta: (summary: string, replyText: string) => void,
  speech?: SpeechIO,
): Backend {
  const controller = new DuplexController({ sampleRate: rate, maxTurnMs });
  let phase = 0;
  let turnIndex = 0;
  let turnAbort: AbortController | undefined;
  let lastTtftMs: number | null = null;
  let backendNote = "ready";
  let replyText = "";
  let heardText = "";
  let totalStepMs = 0;
  let steps = 0;

  const cancelTurn = (reason: string) => {
    speech?.cancel();
    if (turnAbort) {
      turnAbort.abort();
      turnAbort = undefined;
      backendNote = reason;
    }
  };

  return {
    receive(frame, playback) {
      const t0 = performance.now();
      const step: DuplexStepResult = controller.step(frame.pcm);
      totalStepMs += performance.now() - t0;
      steps++;

      if (step.flushPlayback) {
        workletPort.postMessage({ type: "flush", row: frame.row });
        cancelTurn(step.event === "YIELD" ? "yielded (barge-in)" : "turn-cap reached");
      }

      if (step.event === "TURN_START") {
        cancelTurn("new-turn");
        turnIndex++;
        replyText = "";
        heardText = speech?.takeUtterance() ?? "";
        lastTtftMs = null;
        backendNote = "streaming";
        const ac = new AbortController();
        turnAbort = ac;
        void streamLocalInklingTurn(
          endpoint,
          turnIndex,
          maxTurnMs,
          heardText,
          ac.signal,
          (ttftMs) => {
            lastTtftMs = ttftMs;
          },
          (delta) => {
            replyText += delta;
            speech?.feed(delta);
          },
          (reason) => {
            if (turnAbort === ac) {
              turnAbort = undefined;
              backendNote = reason;
              // With a spoken reply, the turn ends when the voice finishes, not when the text does.
              const turn = turnIndex;
              if (speech) speech.finish(() => { if (turn === turnIndex) controller.finishSystemTurn(); });
              else controller.finishSystemTurn();
            }
          },
        );
      }

      const out = new Float32Array(frameSamples);
      if (step.shouldSpeak && !speech) {
        // Calibrated low-volume voice carrier (-20 dBFS, softens during WIND_DOWN) keeping the 80 ms worklet clock live.
        const amp = step.windingDown ? 0.06 : 0.14;
        const f0 = step.windingDown ? 165 : 185;
        for (let i = 0; i < frameSamples; i++) {
          phase += (2 * Math.PI * f0) / rate;
          out[i] = amp * (0.7 * Math.sin(phase) + 0.3 * Math.sin(2 * phase));
        }
      }

      const avgMs = totalStepMs / steps;
      const ttftLabel = lastTtftMs === null ? "n/a" : `${lastTtftMs.toFixed(0)} ms`;
      onMeta(
        `state=${step.state} · row=${avgMs.toFixed(2)} ms · ttft=${ttftLabel} · llm=${backendNote}`,
        speech ? `You said: ${heardText || "(nothing recognized)"}\n\n${replyText}` : replyText,
      );
      playback(out, `${step.event} (rms=${step.features.rmsDb.toFixed(1)} dB, ev=${step.bargeEvidence.toFixed(1)})`);
    },
    close() {
      cancelTurn("stopped");
    },
  };
}

async function start(mode: Mode) {
  if (!loop || !mic || !duplex || !stop || !status || !trace) return;
  if (nativeBtn) nativeBtn.disabled = true;
  loop.disabled = mic.disabled = duplex.disabled = true;
  status.textContent = "Starting audio";
  trace.textContent = "";
  if (replyBox) replyBox.textContent = "";
  let context: AudioContext | undefined;
  let stream: MediaStream | undefined;
  let workletPort: MessagePort | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let activeBackend: Backend | undefined;
  let speech: SpeechIO | undefined;
  close = () => {
    clearTimeout(timer);
    speech?.close();
    speech = undefined;
    activeBackend?.close?.();
    activeBackend = undefined;
    if (workletPort) {
      workletPort.onmessage = null;
      workletPort.close();
    }
    stream?.getTracks().forEach((track) => track.stop());
    if (context) void context.close();
    if (nativeBtn) nativeBtn.disabled = false;
    loop.disabled = mic.disabled = duplex.disabled = false;
    stop.disabled = true;
    close = undefined;
  };
  try {
    if (mode === "native") {
      const stRes = await fetch("./native-duplex/status", { cache: "no-store" });
      const st = (await stRes.json()) as { configured?: boolean; ready?: boolean; error?: string; backbone?: string; backbone_mode?: string; mimi_loaded?: boolean };
      if (!st.configured) {
        throw new Error("Native duplex server not configured. Start serve.ts with --native-url http://127.0.0.1:4197.");
      }
      if (st.error) throw new Error(`Native duplex worker error: ${st.error}`);
      if (!st.ready) throw new Error("Native worker is still loading. Try again when ready.");
      if (!st.mimi_loaded) throw new Error("Native audio requires Mimi. Start the worker with --mimi <mimi-dir>.");
      status.textContent = `Native worker ready (${st.backbone ?? "duplex"}, ${st.backbone_mode ?? "mode unknown"}, mimi=true); resetting session`;
      const resetRes = await fetch("./native-duplex/reset", { method: "POST" });
      if (!resetRes.ok) throw new Error(`Native duplex reset failed: HTTP ${resetRes.status}`);
    }
    if (mode === "duplex" && speechBox?.checked) {
      speech = await createOnDeviceSpeech((note) => { status.textContent = note; });
      status.textContent = speech.note;
    }
    context = new AudioContext();
    await Promise.race([
      context.resume(),
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error("Audio did not start. Press a run button in the preview.")), 5000);
      }),
    ]);
    clearTimeout(timer);
    await context.audioWorklet.addModule("./duplex-worklet.js");
    const worklet = new AudioWorkletNode(context, "voice-duplex", {
      channelCount: 1,
      channelCountMode: "explicit",
      outputChannelCount: [1],
    });
    workletPort = worklet.port;
    const output = context.createGain();
    output.gain.value = mode === "duplex" || mode === "native" ? 0.5 : 0;
    const rate = context.sampleRate;
    const frameSamples = Math.round(rate * 0.08);
    let captured = 0;
    let played = 0;
    let flushed = 0;
    let gaps = 0;
    let rejected = 0;
    let dropped = 0;
    const droppedRows: number[] = [];
    // Underrun silence, per sedge's art_ee5ba5ab9f rule: the gap between one played row's end and the next row's start,
    // within a flush epoch. Priming before the first row and drain after the last are not counted.
    let lastPlayedEnd: number | undefined;
    let underrunSamples = 0;
    let lastEnd: number | undefined;
    let maxTransitMs = 0;
    let previousArrival: number | undefined;
    let maxDeliveryJitterMs = 0;
    let duplexMeta = "";
    const recent: string[] = [];

    const endpoint = endpointInput?.value.trim() || "./inkling";
    const maxTurnMs = Number(budgetSelect?.value ?? "12") * 1000;
    activeBackend =
      mode === "native"
        ? createNativeDuplexBackend(rate, frameSamples, worklet.port, (meta, detailText) => {
            duplexMeta = meta;
            if (replyBox) replyBox.textContent = detailText;
          })
        : mode === "duplex"
          ? createDuplexBackend(rate, frameSamples, worklet.port, endpoint, maxTurnMs, (meta, replyText) => {
              duplexMeta = meta;
              if (replyBox) replyBox.textContent = replyText;
            }, speech)
          : { receive: (frame, playback) => playback(frame.pcm, frame.row ? "loopback" : "ONSET") };

    let settings = "";
    let hasSignal = false;
    if (mode === "mic" || mode === "duplex" || mode === "native") {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: { exact: true } } });
      settings = "AEC setting " + String(stream.getAudioTracks()[0]?.getSettings().echoCancellation);
      context.createMediaStreamSource(stream).connect(worklet);
    } else {
      const tone = context.createOscillator();
      tone.connect(worklet);
      tone.start();
    }

    worklet.port.onmessage = ({ data }: MessageEvent<WorkletEvent>) => {
      if (data.type === "capture") {
        if (mode === "loopback" && captured === 750) return;
        const now = performance.now();
        if (previousArrival !== undefined) {
          maxDeliveryJitterMs = Math.max(maxDeliveryJitterMs, Math.abs(now - previousArrival - 80));
        }
        previousArrival = now;
        if (data.row !== captured || (lastEnd !== undefined && data.endSample - lastEnd !== frameSamples)) gaps++;
        lastEnd = data.endSample;
        captured++;
        if (mode === "mic") {
          hasSignal ||= data.pcm.some((sample) => Math.abs(sample) > 0.001);
        } else {
          const endSample = data.endSample;
          activeBackend?.receive(data, (pcm, event) => {
            worklet.port.postMessage({ row: data.row, pcm }, [pcm.buffer]);
            recent.push(`Row ${data.row}  ${event}  capture sample ${endSample}`);
            if (recent.length > 10) recent.shift();
          });
        }
      } else if (data.type === "played") {
        if (mode === "loopback" && data.row !== played) gaps++;
        played++;
        const startSample = data.endSample - frameSamples;
        // Overlapping rows can't come from this worklet; report n/a rather than clamp to zero.
        if (lastPlayedEnd !== undefined) underrunSamples += startSample >= lastPlayedEnd ? startSample - lastPlayedEnd : NaN;
        lastPlayedEnd = data.endSample;
        // Output completion includes one frame of playback.
        maxTransitMs = Math.max(maxTransitMs, ((data.endSample - lastEnd! + (captured - played) * frameSamples) * 1000) / rate);
      } else if (data.type === "flushed") {
        flushed += data.dropped;
        lastPlayedEnd = undefined;
      } else if (data.type === "dropped") {
        // Stall recovery skipped a late row. Loopback requires every row, so it still fails below.
        dropped++;
        if (mode === "loopback") droppedRows.push(data.row);
      } else {
        rejected++;
      }
      trace.textContent = recent.join("\n");
      if (mode === "mic") {
        status.textContent = `${settings} · ${captured} frames · Mic signal ${hasSignal ? "detected" : "pending"}`;
      } else if (mode === "duplex" || mode === "native") {
        status.textContent = `${settings} · ${captured} rows · played ${played} · flushed ${flushed}${dropped ? ` · dropped ${dropped}` : ""} · ${duplexMeta}`;
      } else {
        const rows = dropped ? ` (row${dropped > 1 ? "s" : ""} ${droppedRows.join(", ")})` : "";
        const underrun = Number.isNaN(underrunSamples) ? "n/a" : `${((underrunSamples * 1000) / rate).toFixed(1)} ms`;
        status.textContent = `${captured}/750 captured · ${played} played · ${gaps} gaps · ${rejected} rejected${dropped ? ` · ${dropped} dropped${rows}` : ""} · underrun ${underrun}`;
      }
      if (mode === "loopback" && (gaps || rejected || dropped)) {
        status.textContent += " · FAIL";
        close?.();
      } else if (mode === "loopback" && played === 750) {
        status.textContent += ` · ${rate} Hz · Max delivery jitter ${maxDeliveryJitterMs.toFixed(1)} ms · Max capture-to-play end ${maxTransitMs.toFixed(1)} ms · PASS`;
        recent.push("YIELD");
        trace.textContent = recent.join("\n");
        close?.();
      }
    };
    worklet.connect(output).connect(context.destination);
    stop.disabled = false;
    if (mode === "loopback") {
      timer = setTimeout(() => {
        status.textContent += " · FAIL (timed out)";
        close?.();
      }, 75_000);
    }
  } catch (error) {
    status.textContent = String(error);
    close?.();
  }
}

if (nativeBtn) nativeBtn.onclick = () => void start("native");
if (loop) loop.onclick = () => void start("loopback");
if (mic) mic.onclick = () => void start("mic");
if (duplex) duplex.onclick = () => void start("duplex");
if (stop && status) {
  stop.onclick = () => {
    status.textContent += " · Stopped";
    close?.();
  };
}
