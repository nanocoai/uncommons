// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Uncommons contributors
import { openMimiV18Gpu } from "./mimi-gpu.ts";

function check(value: boolean, message: string) {
  if (!value) throw new Error(message);
}

async function rejects(fn: () => Promise<unknown>, pattern: RegExp) {
  try {
    await fn();
  } catch (e) {
    if (pattern.test(String(e))) return;
    throw e;
  }
  throw new Error("Expected rejection");
}

/**
 * Run in a secure browser worker with the raw preview manifest and binary,
 * plus a continuous unnormalized latent trace and its reference TS PCM.
 * Use at least 33 frames to cover wrap of the codec's 512-position ring.
 */
export async function testMimiV18Gpu(
  device: GPUDevice, manifest: Uint8Array, binary: Uint8Array,
  latents: Float32Array, reference: Float32Array,
) {
  const open = (m = manifest, b = binary) => openMimiV18Gpu(device, m, b);
  const frames = latents.length / 32;
  check(Number.isInteger(frames) && frames > 32 && reference.length === frames * 1920, "Short trace");
  const broken = (x: Uint8Array) => {
    const copy = new Uint8Array(x);
    copy[0] = copy[0]! ^ 1;
    return copy;
  };
  await rejects(() => open(broken(manifest)), /checkpoint/);
  await rejects(() => open(manifest, broken(binary)), /checkpoint/);
  const codec = await open();
  const read = (i: number) => codec.decodeFrame(latents.subarray(i * 32, (i + 1) * 32));
  const times = [];
  let power = 0, error = 0;
  try {
    await rejects(() => codec.decodeFrame(new Float32Array(31)), /32 finite/);
    await rejects(() => codec.decodeFrame(new Float32Array(32).fill(NaN)), /32 finite/);
    const seen = [];
    for (let i = 0; i < frames; i++) {
      const start = performance.now();
      const pcm = await read(i);
      times.push(performance.now() - start);
      check(pcm.length === 1920, "Frame size changed");
      seen.push(pcm);
      for (let j = 0; j < pcm.length; j++) {
        const x = reference[i * 1920 + j]!;
        power += x * x;
        error += (pcm[j]! - x) ** 2;
      }
    }
    check(Number.isFinite(power) && power > 0 && error < power * 1e-8, "PCM SNR below 80 dB");
    codec.reset();
    for (let i = 0; i < 3; i++) await read(i);
    const late = rejects(() => read(3), /AbortError/);
    const busy = rejects(() => read(3), /unavailable/);
    codec.reset();
    await Promise.all([late, busy]);
    for (let i = 0; i < seen.length; i++) {
      const saved = seen[i]!, replay = await read(i);
      check(saved.every((x, j) => Object.is(x, replay[j])), "Reset changed samples");
    }
  } finally {
    codec.close();
    codec.close();
  }
  await rejects(() => read(0), /unavailable/);
  return { times, power, error, bytes: codec.bytes };
}
