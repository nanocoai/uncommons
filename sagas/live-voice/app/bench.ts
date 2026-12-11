import { DuplexController, type DuplexStepResult } from "./duplex-controller.ts";
import { createOnDeviceSpeech, type SpeechIO } from "./speech-io.ts";

type Capture = { type: "capture"; row: number; endSample: number; pcm: Float32Array };
type WorkletEvent =
  | Capture
  | { type: "played"; row: number; endSample: number }
  | { type: "flushed"; row: number; dropped: number }
  | { type: "rejected"; row: number };
type Trace = string;
type Backend = {
  receive(frame: Capture, playback: (pcm: Float32Array, trace: Trace) => void): void;
  close?: () => void;
};

type Mode = "loopback" | "mic" | "duplex";

const loop = document.querySelector<HTMLButtonElement>("#loop")!;
const mic = document.querySelector<HTMLButtonElement>("#mic")!;
const duplex = document.querySelector<HTMLButtonElement>("#duplex")!;
const stop = document.querySelector<HTMLButtonElement>("#stop")!;
const endpointInput = document.querySelector<HTMLInputElement>("#endpoint");
const budgetSelect = document.querySelector<HTMLSelectElement>("#budget");
const speechBox = document.querySelector<HTMLInputElement>("#speech");
const status = document.querySelector<HTMLParagraphElement>("#status")!;
const replyBox = document.querySelector<HTMLPreElement>("#reply");
const trace = document.querySelector<HTMLPreElement>("#trace")!;

let close: (() => void) | undefined;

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
    loop.disabled = mic.disabled = duplex.disabled = false;
    stop.disabled = true;
    close = undefined;
  };
  try {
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
    output.gain.value = mode === "duplex" ? 0.25 : 0;
    const rate = context.sampleRate;
    const frameSamples = Math.round(rate * 0.08);
    let captured = 0;
    let played = 0;
    let flushed = 0;
    let gaps = 0;
    let rejected = 0;
    let lastEnd: number | undefined;
    let maxTransitMs = 0;
    let previousArrival: number | undefined;
    let maxDeliveryJitterMs = 0;
    let duplexMeta = "";
    const recent: string[] = [];

    const endpoint = endpointInput?.value.trim() || "./inkling";
    const maxTurnMs = Number(budgetSelect?.value ?? "12") * 1000;
    activeBackend =
      mode === "duplex"
        ? createDuplexBackend(rate, frameSamples, worklet.port, endpoint, maxTurnMs, (meta, replyText) => {
            duplexMeta = meta;
            if (replyBox) replyBox.textContent = replyText;
          }, speech)
        : { receive: (frame, playback) => playback(frame.pcm, frame.row ? "loopback" : "ONSET") };

    let settings = "";
    let hasSignal = false;
    if (mode === "mic" || mode === "duplex") {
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
        // Output completion includes one frame of playback.
        maxTransitMs = Math.max(maxTransitMs, ((data.endSample - lastEnd! + (captured - played) * frameSamples) * 1000) / rate);
      } else if (data.type === "flushed") {
        flushed += data.dropped;
      } else {
        rejected++;
      }
      trace.textContent = recent.join("\n");
      if (mode === "mic") {
        status.textContent = `${settings} · ${captured} frames · Mic signal ${hasSignal ? "detected" : "pending"}`;
      } else if (mode === "duplex") {
        status.textContent = `${settings} · ${captured} rows · flushed ${flushed} · ${duplexMeta}`;
      } else {
        status.textContent = `${captured}/750 captured · ${played} played · ${gaps} gaps · ${rejected} rejected`;
      }
      if (mode === "loopback" && played === 750) {
        status.textContent += ` · ${rate} Hz · Max delivery jitter ${maxDeliveryJitterMs.toFixed(1)} ms · Max capture-to-play end ${maxTransitMs.toFixed(1)} ms · ${gaps || rejected ? "FAIL" : "PASS"}`;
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

loop.onclick = () => void start("loopback");
mic.onclick = () => void start("mic");
duplex.onclick = () => void start("duplex");
stop.onclick = () => {
  status.textContent += " · Stopped";
  close?.();
};
