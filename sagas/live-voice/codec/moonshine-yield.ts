// SPDX-License-Identifier: MIT
// Causal 80 ms decisions. No device, media, network or playback access.
import { parseSafetensorsBuffer } from "../../../inference/loader/safetensors.ts";
import { f16BitsToFloat } from "../../../inference/webgpu/inkling-prefill.ts";

const digest = "f0f8a30770005ebf9da6f09d356af2aab651f74dac352f601bcaf6d559d0a6ae";
const frame = 320; // 20 ms at 16 kHz
const width = 40;
const minPower = Math.log1p(1e8 * 10 ** (-50 / 10));

async function verify(x: Uint8Array, sha256: string) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", x.slice()));
  if (Array.from(hash, v => v.toString(16).padStart(2, "0")).join("") !== sha256)
    throw Error("Unexpected Moonshine yield weights");
}

function reader(bytes: Uint8Array) {
  const { tensors } = parseSafetensorsBuffer(bytes);
  return (key: string, shape: number[], dtype = "F16") => {
    const t = tensors.get(key);
    if (!t || t.dtype !== dtype || t.shape.join() !== shape.join()) throw Error("Missing or invalid " + key);
    return new Uint8Array(bytes.subarray(t.fileOffset, t.fileOffset + t.byteLength));
  };
}

function half(x: Uint8Array) {
  return Float32Array.from(new Uint16Array(x.buffer, x.byteOffset, x.length / 2), f16BitsToFloat);
}

// Read only the first Moonshine projection. Each 5 ms embedding uses the same
// normalization and activation as the listener, without its 3-packet lookahead.
function frontend(proj: Float32Array, gain: number) {
  const inv = new Float32Array(128);
  for (let k = 0; k < inv.length; k++) {
    let n = 0;
    for (let i = 0; i < 80; i++) n += proj[k * 80 + i]! ** 2;
    inv[k] = 1 / Math.sqrt(n);
  }
  const centered = new Float32Array(frame);
  const x = new Float32Array(80);
  return (pcm: Float32Array, offset: number, out: Float32Array) => {
    out.fill(0);
    let sum = 0, low = Infinity, high = 0, slope = 0;
    for (let j = 0; j < frame; j += 80) {
      let mean = 0, power = 0;
      for (let i = 0; i < 80; i++) mean += pcm[offset + j + i]!;
      mean /= 80;
      for (let i = 0; i < 80; i++) {
        const a = pcm[offset + j + i]! - mean;
        centered[j + i] = a;
        power += a * a;
      }
      power /= 80;
      sum += power;
      const level = Math.log1p(1e8 * power);
      low = Math.min(low, level);
      high = Math.max(high, level);
      if (j === 0) slope = -level;
      if (j === 240) slope += level;
      const scale = gain / Math.sqrt(power + 1e-6);
      for (let i = 0; i < 80; i++) x[i] = Math.asinh(centered[j + i]! * scale);
      for (let k = 0; k < 128; k++) {
        let v = 0;
        for (let i = 0; i < 80; i++) v += x[i]! * proj[k * 80 + i]!;
        out[k >> 2]! += Math.abs(v * inv[k]! / (1 + Math.exp(-v)));
      }
    }
    const p = sum / 4;
    for (let i = 0; i < 32; i++) out[i] = Math.log1p(2.5 * out[i]!);
    out[32] = Math.log1p(1e8 * p);
    out[33] = high - low;
    out[34] = slope;
    let abs = 0;
    for (const v of centered) abs += Math.abs(v);
    out[35] = abs / (frame * Math.sqrt(p + 1e-8));
    for (const [k, lag] of [1, 4, 16, 40].entries()) {
      let corr = 0;
      for (let i = lag; i < frame; i++) corr += centered[i]! * centered[i - lag]!;
      out[36 + k] = corr / ((frame - lag) * (p + 1e-8));
    }
    centered.fill(0);
    x.fill(0);
  };
}

// Summarize the last 80, preceding 160 and preceding 400 ms at the latest voiced bin.
function shiftScore(h: Float32Array, w: Float32Array) {
  let peak = 0, value = w[39]!;
  for (let i = 32; i < h.length; i += width) peak = Math.max(peak, h[i]!);
  for (let t = 0; t < 32; t++) {
    const a = t * width;
    const k = t >= 28 ? 0 : t >= 20 ? 13 : 26;
    let mean = 0, part = 0;
    for (let i = 0; i < 32; i++) mean += h[a + i]! / 32;
    let j = 0;
    for (const end of [3, 9, 19, 32]) {
      const start = j;
      let s = 0;
      for (; j < end; j++) s += h[a + j]!;
      part += w[k + (end === 3 ? 0 : end === 9 ? 1 : end === 19 ? 2 : 3)]! * (s / (end - start) - mean);
    }
    for (let i = 0; i < 7; i++) part += w[k + 4 + i]! * h[a + 33 + i]!;
    const drop = Math.min(3.45, peak - h[a + 32]!);
    part += w[k + 11]! * drop + (drop < 2.3 ? w[k + 12]! : 0);
    value += part / (t >= 28 ? 4 : t >= 20 ? 8 : 20);
  }
  return 1 / (1 + Math.exp(-value));
}

function classifier(read: ReturnType<typeof reader>) {
  const offset = half(read("mean", [width]));
  const scale = half(read("scale", [width]));
  const buffers: Float32Array[] = [];
  function layer(key: string, n: number, m: number, steps: number, stride: number) {
    const w = half(read(key + ".weight", [m, n]));
    const b = half(read(key + ".bias", [m]));
    const out = new Float32Array(steps * m);
    buffers.push(out);
    return (x: Float32Array) => {
      for (let t = 0; t < steps; t++) {
        for (let j = 0; j < m; j++) {
          let v = b[j]!;
          for (let i = 0; i < n; i++) v += x[t * stride + i]! * w[j * n + i]!;
          out[t * m + j] = m === 4 ? v : Math.max(0, v);
        }
      }
      return out;
    };
  }
  const first = layer("l.0", 160, 48, 15, 80);
  const next = layer("m.0", 144, 64, 7, 96);
  const hidden = layer("n.0", 448, 80, 1, 0);
  const output = layer("n.3", 80, 4, 1, 0);
  const x = new Float32Array(32 * width);
  return (h: Float32Array) => {
    for (let a = 0; a < x.length; a += width) {
      let mean = 0;
      for (let i = 0; i < 32; i++) mean += h[a + i]! / 32;
      for (let i = 0; i < width; i++)
        x[a + i] = (h[a + i]! - (i < 32 ? 0.8 * mean : 0) - offset[i]!) * scale[i]!;
    }
    const logits = output(hidden(next(first(x))));
    const max = Math.max(...logits);
    let sum = 0, command = 0;
    for (let i = 0; i < 4; i++) {
      const w = Math.exp(logits[i]! - max);
      if (i < 2) command += w; // stop or no
      sum += w;
    }
    x.fill(0);
    for (const a of buffers) a.fill(0);
    return command / sum;
  };
}

/**
 * Pass the existing pack_25c39e4de85e encoder bytes and the FP16 head. Call step once per
 * completed 1,280-sample 16 kHz row. Keep this observational until the acceptance gates pass.
 * Reset between unrelated streams. Neither input buffer is retained by the detector.
 */
export async function createMoonshineYieldHead(encoder: Uint8Array, weights: Uint8Array) {
  if (encoder.length !== 102568620 || weights.length !== 108104) throw Error("Wrong Moonshine yield weight length");
  const head = new Uint8Array(weights);
  const enc = reader(encoder);
  const logK = enc("embedder.comp.log_k", [], "F32");
  const matrix = enc("embedder.linear.weight", [620, 80]);
  // Check only the two borrowed tensors, avoiding a 98 MiB encoder copy or a second model load.
  await Promise.all([
    verify(head, digest),
    verify(logK, "4b426324767bcafcbdfc2ba479adb96a61e80cacad9255c942e53162e8cb1f97"),
    verify(matrix, "cc9e050f160e0148473b221318f2eefbd61a00776caf10b3eb957645b9fdc405"),
  ]);
  const read = reader(head);
  const ids = new Int32Array(read("channels", [128], "I32").buffer);
  const proj = new Float32Array(128 * 80);
  const full = half(matrix);
  ids.forEach((v, i) => proj.set(full.subarray(v * 80, v * 80 + 80), i * 80));
  const encode = frontend(proj, Math.exp(new DataView(logK.buffer).getFloat32(0, true)));
  const predict = classifier(read);
  const prosody = half(read("prosody", [40]));
  const h = new Float32Array(32 * width);
  let noise = -55, voiced = 0, silence = 0, shift = 0, last = 0, previous = 0, high = false;
  function reset() {
    h.fill(0);
    noise = -55;
    voiced = silence = shift = previous = last = 0;
    high = false;
  }
  function step(pcm: Float32Array) {
    if (pcm.length !== frame * 4) throw new RangeError("Expected one 80 ms row at 16 kHz");
    const floor = Math.max(-45, noise + 12);
    let lastVoice = -1, power = 0, active = 0;
    for (let t = 0; t < 4; t++) {
      let p = 0;
      for (let i = t * frame; i < (t + 1) * frame; i++) {
        const v = pcm[i]!;
        if (!Number.isFinite(v) || Math.abs(v) > 1) throw new RangeError("Expected normalized finite PCM");
        p += v * v;
      }
      power += p;
      if (10 * Math.log10(p / frame + 1e-12) > floor) {
        lastVoice = t;
        active++;
      }
    }
    for (let t = 0; t < 4; t++) {
      h.copyWithin(0, width);
      encode(pcm, t * frame, h.subarray(h.length - width));
      if (t === lastVoice) shift = shiftScore(h, prosody);
    }
    const command = predict(h);
    // Require 60 ms of signal over the last 480 ms, using centered power.
    let support = 0;
    for (let i = h.length - 24 * width + 32; i < h.length; i += width)
      if (h[i]! > minPower) support++;
    const score = support < 3 ? 0 : Math.min(previous, last, command);
    const above = score >= 0.675;
    const interrupt = above && !high;
    high = above;
    previous = last;
    last = command;
    let endOfTurn = false;
    if (active) {
      voiced += active;
      silence = 0;
    } else {
      const db = Math.max(-80, Math.min(-38, 10 * Math.log10(power / pcm.length + 1e-12)));
      if (db < noise) noise = 0.7 * noise + 0.3 * db;
      else if (db < noise + 6) noise = 0.92 * noise + 0.08 * db;
      if (voiced && ++silence >= Math.ceil(11 - 7.5 * shift)) {
        endOfTurn = voiced >= 3;
        silence = voiced = 0;
      }
    }
    return { command, score, interrupt, shift, active, endOfTurn };
  }
  return { step, reset };
}
