// SPDX-License-Identifier: MIT
import { sha256Hex } from "../../../inference/loader/inkling-opfs-store.ts";

type Asset = { url: string; bytes: number; sha256: string };
type Manifest = {
  profile: "16gb-q25-v1" | "m5-spec-v1";
  yieldThreshold?: number;
  mimi: Asset;
  rows: Asset;
  depth: Asset;
};

function resolve(path: string, base: string) {
  const url = new URL(path, base);
  if (!path.trim() || url.username || url.password ||
      !(url.protocol === "https:" || (url.protocol === "http:" && url.origin === location.origin))) {
    throw new Error("Choose an HTTPS manifest and model files, or serve them locally.");
  }
  return url.href;
}

async function download(url: string, limit: number, progress?: (bytes: number) => void) {
  const response = await fetch(url, { credentials: "omit", cache: "no-store", referrerPolicy: "no-referrer" });
  if (!response.ok || !response.body) {
    if (!progress) throw new Error(`Voice manifest unavailable (HTTP ${response.status}). Enter the manifest URL and retry.`);
    throw new Error(`Voice file request failed (HTTP ${response.status}).`);
  }
  const reader = response.body.getReader();
  const data = new Uint8Array(limit);
  let offset = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return { data: data.subarray(0, offset), url: response.url };
    if (offset + value.length > limit) {
      await reader.cancel();
      throw new Error("Voice file exceeds its byte limit.");
    }
    data.set(value, offset);
    offset += value.length;
    progress?.(offset);
  }
}

/** Cache only complete, verified objects. A failed or cancelled fetch leaves no partial hit. */
export async function voiceAssets(path: string, report: (label: string, fraction: number) => void) {
  const manifest = await download(resolve(path, location.href), 65536);
  let plan: Manifest;
  try { plan = JSON.parse(new TextDecoder().decode(manifest.data)); }
  catch { throw new Error("The voice manifest must be a JSON file."); }
  if (!["16gb-q25-v1", "m5-spec-v1"].includes(plan?.profile)) throw new Error("Unknown Inkling profile.");
  const { yieldThreshold } = plan;
  if (yieldThreshold !== undefined && !(Number.isFinite(yieldThreshold) && yieldThreshold >= 0 && yieldThreshold <= 1))
    throw new Error("Invalid yield threshold.");
  let total = 0;
  for (const file of [plan.mimi, plan.rows, plan.depth]) {
    if (typeof file?.url !== "string" || !Number.isSafeInteger(file.bytes) || file.bytes < 1 ||
        file.bytes > 512 * 1024 ** 2 || typeof file.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(file.sha256))
      throw new Error("Each voice file needs a URL, byte count and SHA-256 digest.");
    file.url = resolve(file.url, manifest.url);
    total += file.bytes;
  }
  const dir = await navigator.storage?.getDirectory?.()
    .then(root => root.getDirectoryHandle("inkling-voice", { create: true })).catch(() => null);
  let loaded = 0;
  let cacheAvailable = !!dir;
  async function read(key: "mimi" | "rows" | "depth") {
    const { sha256, bytes, url } = plan[key];
    report("Checking " + key, loaded / total);
    const file = await dir?.getFileHandle(sha256).then(h => h.getFile()).catch(() => null);
    const raw = file?.size === bytes ? await file.arrayBuffer().catch(() => null) : null;
    if (raw) {
      const local = new Uint8Array(raw);
      if (await sha256Hex(local) === sha256) {
        loaded += bytes;
        report("Cached " + key, loaded / total);
        return local;
      }
    }
    let last = -1;
    const { data } = await download(url, bytes, n => {
      const percent = Math.floor(n * 100 / bytes);
      if (percent !== last) report(`Downloading ${key} · ${percent}%`, (loaded + n) / total);
      last = percent;
    });
    if (data.length !== bytes || await sha256Hex(data) !== sha256) throw new Error(`Invalid ${key} weights. Check the manifest.`);
    if (dir) {
      let writer: FileSystemWritableFileStream | undefined;
      try {
        writer = await (await dir.getFileHandle(sha256, { create: true })).createWritable();
        await writer.write(data);
        await writer.close();
      } catch {
        await writer?.abort().catch(() => {});
        cacheAvailable = false;
      }
    }
    loaded += bytes;
    return data;
  }
  return { profile: plan.profile, yieldThreshold, read, cached: () => cacheAvailable };
}
