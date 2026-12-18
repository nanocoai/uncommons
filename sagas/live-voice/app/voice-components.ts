// SPDX-License-Identifier: MIT
import {
  openCheckpointPackOpfs,
  syncCheckpointPackToOpfs,
} from "../../../inference/loader/checkpoint-pack-opfs.ts";
import { sha256Hex } from "../../../inference/loader/inkling-opfs-store.ts";

type Component = {
  id: string;
  manifest: string;
  file: string;
  parts: number;
  sha: string;
};

const mimi = {
  id: "pack_34cfd537786b",
  manifest: "1a0b4b1bf8a1152f7906921821ac08686e75728b617b5987c99e44e873aedfc5",
  file: "model.safetensors",
  parts: 7,
  sha: "bac7e85083dcded655d24eaadde7e6eea34c0da1b35fa2d284e641bd2b942a5e",
};
const speaker = {
  id: "pack_e0289b68859f",
  manifest: "3ef08d8dce98098f88e68e99a929a982e0804732aacbbf31a5ed9148c1726d70",
  file: "char_talker_fp16.safetensors",
  parts: 2,
  sha: "bea14468429562d32061f7522be94c43c394fce21bea35f50ff7c27ac9167c6a",
};
const listener = {
  id: "pack_a0ef93ef7af6",
  manifest: "6b2853361a4baa7ad55d0a57b688aa7d454062b98019373e800802bcc4407437",
  file: "frontend.safetensors",
  parts: 1,
  sha: "3ecff89abb13c29c6daae23915c3fbcc539fefaeccd6b57acc561b33ec92a305",
};

export type VoiceLoadOptions = {
  signal?: AbortSignal;
  onProgress?: (component: "mimi" | "listener" | "speaker", fraction: number) => void;
};

/** Each entry is pinned twice. The canonical digest covers the published contract.
 * The final digest covers exactly the assembled bytes handed to the runtime, even on a warm open. */
async function read(component: Component, signal?: AbortSignal) {
  const pack = await openCheckpointPackOpfs(component.id);
  if (pack.manifestSha256 !== component.manifest) throw Error("Unexpected voice checkpoint");
  const parts = Array.from({ length: component.parts }, (_, index) => {
    const path =
      component.parts === 1 ? component.file : `${component.file}.part${String(index).padStart(3, "0")}`;
    const file = pack.getFileMeta(path);
    if (!file || file.path !== path) throw Error("Incomplete voice checkpoint");
    return file;
  });
  const data = new Uint8Array(parts.reduce((n, part) => n + part.bytes, 0));
  let offset = 0;
  for (const part of parts) {
    signal?.throwIfAborted();
    const bytes = await pack.readFileBytes(part.path);
    if (bytes.length !== part.bytes) throw Error("Truncated voice checkpoint");
    data.set(bytes, offset);
    offset += part.bytes;
  }
  if ((await sha256Hex(data)) !== component.sha) throw Error("Invalid voice checkpoint digest");
  signal?.throwIfAborted();
  return data;
}

/** Explicit load only. A complete cache works offline. Repair missing or corrupt objects once. */
export async function loadVoiceComponent(
  key: "mimi" | "listener" | "speaker",
  { signal, onProgress }: VoiceLoadOptions = {},
) {
  const component = { mimi, listener, speaker }[key];
  signal?.throwIfAborted();
  onProgress?.(key, 0);
  let data: Uint8Array<ArrayBuffer>;
  try {
    data = await read(component, signal);
  } catch {
    signal?.throwIfAborted();
    await syncCheckpointPackToOpfs(component.id, {
      signal,
      expectedManifestSha256: component.manifest,
      verifyCachedDigests: true,
      fallbackMirrorOrigin: location.origin,
      fetchImpl: (url, options) =>
        fetch(url, { ...options, credentials: "omit", referrerPolicy: "no-referrer", redirect: "error" }),
      onProgress: ({ skippedBytes, downloadedBytes, totalBytes }) =>
        onProgress?.(key, (skippedBytes + downloadedBytes) / totalBytes),
    });
    data = await read(component, signal);
  }
  onProgress?.(key, 1);
  return data;
}
