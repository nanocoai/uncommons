// SPDX-License-Identifier: MIT
import { DEFAULT_CHECKPOINT_BRIDGE_BASE, openReadOnlyHostCheckpointStorage } from "../../../inference/loader/checkpoint-bridge-client.ts";
import { ensureInklingPack } from "../../../inference/loader/inkling-opfs-store.ts";
import { decodeBf16ToF32, parseSafetensorsBuffer } from "../../../inference/loader/safetensors.ts";
import { InklingRealEngine } from "../../../inference/runtime/inkling-real-engine.ts";
import { createNativeDepth } from "../codec/native-depth.ts";
import { createNativeRows, createNativeStream } from "../codec/native-rows.ts";
import { createStreamingMimi } from "../codec/streaming-mimi.ts";
import { voiceAssets } from "./voice-assets.ts";

// Each call owns one worker. Never mirror the host's multi-GB pack into a JS array.
async function openPack(profile: string) {
  const modelId = "inkling-2-mini";
  const host = await openReadOnlyHostCheckpointStorage(profile, { modelId, requireComplete: true });
  const raw = await host?.storage.readManifest?.();
  if (!host || !raw) throw new Error(`Install the complete Inkling 2 Mini ${profile} pack in the host first.`);
  const base = `${DEFAULT_CHECKPOINT_BRIDGE_BASE}/${modelId}/${profile}/`;
  const pack = await ensureInklingPack({
    sources: [{ base }], storage: host.storage, retries: 0,
    fetch: async url => {
      if (String(url) !== base + "manifest.json") throw new Error("Missing local Inkling object.");
      return new Response(raw.slice());
    },
  });
  if (pack.manifest.modelId !== modelId || pack.manifest.profile !== profile ||
      !pack.progress.cached || pack.progress.networkBytes !== 0) throw new Error("Missing or mismatched local Inkling pack.");
  const embedding = (pack.manifest.tensors as { name: string; encoding: string; globalOffset: number }[] | undefined)
    ?.find(t => t.name === "model.llm.embed.weight");
  if (embedding?.encoding !== "raw_bf16" || !pack.readTensorSlice) throw new Error("Missing BF16 text embeddings.");
  const embed = async (id: number) => {
    if (!Number.isInteger(id) || id < 0 || id >= 200058) throw new RangeError("Invalid text token.");
    return decodeBf16ToF32(await pack.readTensorSlice!(embedding.globalOffset + id * 4608, 4608));
  };
  return { pack, embed };
}

function feedback(bytes: Uint8Array) {
  const t = parseSafetensorsBuffer(bytes).tensors.get("depth.embed.weight");
  if (!t) throw new Error("Missing shared code embeddings.");
  return bytes.subarray(t.fileOffset, t.fileOffset + t.byteLength);
}

let device: GPUDevice | undefined;
let engine: InklingRealEngine | undefined;
let codec: Awaited<ReturnType<typeof createStreamingMimi>> | undefined;
let stream: ReturnType<typeof createNativeStream> | undefined;
const progress = (label: string, fraction: number) => postMessage({ type: "progress", label, fraction });
const fail = (error: unknown) => postMessage({ type: "error", message: error instanceof Error ? error.message : String(error) });

async function start(url: string) {
  progress("Reading voice manifest", 0);
  const files = await voiceAssets(url, progress);
  progress("Opening local Inkling pack", 0);
  const { pack, embed } = await openPack(files.profile);
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info.isFallbackAdapter) throw new Error("Hardware WebGPU is unavailable.");
  if (!adapter.features.has("subgroups") || !adapter.features.has("shader-f16"))
    throw new Error("This call needs WebGPU subgroups and shader-f16.");
  const limits = ["maxStorageBufferBindingSize", "maxBufferSize", "maxStorageBuffersPerShaderStage",
    "maxComputeWorkgroupStorageSize", "maxComputeInvocationsPerWorkgroup", "maxComputeWorkgroupSizeX"] as const;
  device = await adapter.requestDevice({
    requiredFeatures: ["subgroups", "shader-f16"],
    requiredLimits: Object.fromEntries(limits.map(k => [k, adapter.limits[k]])),
  });
  device.addEventListener("uncapturederror", event => fail(event.error.message));
  void device.lost.then(info => { if (info.reason !== "destroyed") fail("GPU connection lost. Restart the call."); });
  const r = await files.read("rows"), d = await files.read("depth");
  const rows = createNativeRows(r), depth = createNativeDepth(d);
  const left = feedback(r), right = feedback(d);
  if (depth.hidden !== 2304 || left.length !== right.length || left.some((x, i) => x !== right[i]))
    throw new Error("Choose matching Inkling row and depth adapters.");
  codec = await createStreamingMimi(device, (await files.read("mimi")).buffer);
  progress("Loading Inkling onto the GPU", 1);
  engine = await InklingRealEngine.fromPack(device, pack, {
    initialGlobalPositions: 512, autoBackgroundFill: false, pagedCpuEmbed: true,
    ...(files.profile === "16gb-q25-v1" ? { maxExpertGpuBytes: 5.5 * 1024 ** 3, boundedExpertPolicy: "loop-weighted" } : {}),
  });
  stream = createNativeStream(rows, codec, engine, depth, embed);
  progress("Warming up the audio loop", 1);
  await stream.step(new Float32Array(1920));
  // connectNativeAudio resets the model before the first capture.
  postMessage({ type: "ready", threshold: files.yieldThreshold, cached: files.cached() });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "close") {
      codec?.destroy();
      engine?.destroy();
      device?.destroy();
      postMessage({ type: "closed" });
    } else if (data.type === "start") await start(data.url);
    else if (!stream) throw new Error("Voice stream is not ready.");
    else if (data.type === "reset") {
      stream.reset();
      postMessage({ type: "reset" });
    } else if (data.type === "step") {
      if (engine && engine.currentPosition >= engine.maxGlobalPositions)
        throw new Error("Call reached Inkling’s context limit. Start a new call to continue.");
      const { audio, row, yielded } = await stream.step(data.pcm, data.threshold);
      postMessage({ type: "row", audio, row, yielded }, { transfer: [audio.buffer] });
    }
  } catch (error) { fail(error); }
};
