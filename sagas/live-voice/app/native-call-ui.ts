// SPDX-License-Identifier: MIT
import { connectNativeAudio } from "./native-audio.ts";

const byId = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const button = byId<HTMLButtonElement>("toggle"), manifest = byId<HTMLInputElement>("manifest");
const input = byId<HTMLMeterElement>("input-level"), output = byId<HTMLMeterElement>("output-level");
const progress = byId<HTMLProgressElement>("progress"), status = byId("status"), mode = byId("mode");
const cacheNote = byId("cache").textContent;
manifest.value = new URLSearchParams(location.search).get("manifest") || manifest.value;
type Row = { row: number; audio: Float32Array; yielded: boolean };
type Ready = { threshold?: number; cached: boolean };
let endCall: (() => void) | undefined;

function db(pcm: Float32Array) {
  let power = 0;
  for (const x of pcm) power += x * x;
  return 10 * Math.log10(Math.max(1e-6, power / pcm.length));
}

function displayRows() {
  const times: number[] = [];
  let speaking = false, interruptions = 0;
  for (const id of ["rows", "interruptions"]) byId(id).textContent = "0";
  for (const id of ["p50", "p95"]) byId(id).textContent = "—";
  byId("clock").textContent = "00:00";
  return (mic: number, reply: Row, elapsed: number) => {
    const level = db(reply.audio);
    input.value = 1 + mic / 60;
    output.value = 1 + level / 60;
    document.getElementById("wave")!.style.transform = `scaleY(${0.5 + 0.65 * Math.max(input.value, output.value)})`;
    if (reply.yielded && speaking) byId("interruptions").textContent = String(++interruptions);
    speaking = level > -45;
    mode.textContent = reply.yielded ? "Yielding" : speaking ? "Speaking" : "Listening";
    times.push(elapsed);
    if (times.length > 120) times.shift();
    const sorted = [...times].sort((a, b) => a - b);
    for (const p of [50, 95]) byId("p" + p).textContent = sorted[Math.ceil(sorted.length * p / 100) - 1]!.toFixed(1);
    byId("rows").textContent = String(reply.row + 1);
    const seconds = Math.floor((reply.row + 1) * 0.08);
    byId("clock").textContent = [Math.floor(seconds / 60), seconds % 60].map(n => String(n).padStart(2, "0")).join(":");
  };
}

async function start() {
  const update = displayRows();
  let context: AudioContext | undefined, worker: Worker | undefined, mic: MediaStream | undefined;
  let bridge: Awaited<ReturnType<typeof connectNativeAudio>> | undefined;
  let closing = false;
  let pending: { resolve: (value: unknown) => void; reject: (error: Error) => void } | undefined;
  function request<T>(message: object): Promise<T> {
    return new Promise((resolve, reject) => {
      if (closing || !worker || pending) throw new Error("Audio session closed or busy.");
      pending = { resolve: value => resolve(value as T), reject };
      worker.postMessage(message);
    });
  }
  const hangup = () => void stop();
  async function stop(error?: unknown) {
    if (closing) return;
    closing = true;
    button.disabled = true;
    window.removeEventListener("pagehide", hangup);
    mic?.getTracks().forEach(t => t.stop());
    pending?.reject(new Error("Call ended."));
    pending = undefined;
    const closingAudio = Promise.allSettled([bridge?.close(), context?.close()]);
    if (worker) {
      // Allow the model to release its buffers, but don't wait on a stalled GPU.
      const current = worker;
      await new Promise<void>(resolve => {
        const timer = setTimeout(resolve, 750);
        current.onmessage = ({ data }) => {
          if (data.type === "closed") { clearTimeout(timer); resolve(); }
        };
        current.postMessage({ type: "close" });
      });
      current.terminate();
    }
    await closingAudio;
    input.value = output.value = progress.value = 0;
    document.getElementById("wave")!.style.transform = "";
    mode.textContent = "Microphone off";
    status.textContent = error ? (error instanceof Error ? error.message : String(error)) : "Call ended. The next call starts with fresh audio history.";
    document.body.dataset.state = error ? "error" : "idle";
    button.textContent = "Start Live Voice Call";
    button.disabled = manifest.disabled = false;
    endCall = undefined;
  }
  try {
    endCall = hangup;
    window.addEventListener("pagehide", hangup);
    document.body.dataset.state = "loading";
    manifest.disabled = true;
    button.textContent = "Cancel";
    byId("cache").textContent = cacheNote;
    status.textContent = "Starting local audio…";
    if (!isSecureContext || !navigator.mediaDevices?.getUserMedia)
      throw new Error("Open the call in a secure browser tab with microphone access.");
    if (!manifest.value.trim()) throw new Error("Enter the voice manifest URL.");
    const url = new URL(manifest.value.trim(), document.baseURI).href;
    context = new AudioContext({ sampleRate: 24000 });
    await context.resume();
    if (closing) return;
    worker = new Worker(new URL("./native-call-worker.js", import.meta.url), { type: "module" });
    worker.onerror = event => void stop(new Error(event.message || "Voice worker failed to load."));
    worker.onmessage = ({ data }) => {
      if (closing) return;
      if (data.type === "error") return void stop(new Error(data.message));
      if (data.type === "progress") {
        status.textContent = data.label;
        progress.value = data.fraction;
        return;
      }
      pending?.resolve(data);
      pending = undefined;
    };
    const ready = await request<Ready>({ type: "start", url });
    if (closing) return;
    byId("cache").textContent = ready.cached ? "Voice files verified and saved on this device." : "Files verified. Local storage is unavailable or full.";
    status.textContent = "Allow the microphone to join the call.";
    mic = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true } });
    // Permission prompts can outlive a cancellation or a subsequent call.
    if (closing) return mic.getTracks().forEach(t => t.stop());
    const track = mic.getAudioTracks()[0];
    if (!track || track.readyState !== "live") throw new Error("Microphone unavailable.");
    track.onended = () => void stop(new Error("Microphone disconnected."));
    const call = await connectNativeAudio(context, {
      reset: () => request<void>({ type: "reset" }),
      async step(pcm, threshold) {
        const level = db(pcm), start = performance.now();
        const reply = await request<Row>({ type: "step", pcm, threshold });
        if (!closing) update(level, reply, performance.now() - start);
        return reply;
      },
    }, { yieldThreshold: ready.threshold, maxQueuedRows: 2, onError: stop });
    if (closing) return void call.close();
    bridge = call;
    context.createMediaStreamSource(mic).connect(call.node).connect(context.destination);
    document.body.dataset.state = "live";
    mode.textContent = "Listening";
    button.textContent = "End Call";
    status.textContent = ready.threshold === undefined ? "Call connected. Automatic yielding is off." : "Call connected. You can interrupt a reply.";
  } catch (error) { await stop(error); }
}
button.onclick = () => endCall ? endCall() : void start();
