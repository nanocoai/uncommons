// SPDX-License-Identifier: MIT
// Chrome WebGPU Q8G64 / Q4G64 Runtime for ConvFillThoughtBridge v1.x (SmolLM2-135M/360M & Qwen3-0.6B)
// ====================================================================================================
// Runs exact Uncommons Lab / MLX affine group-64 weights in BOTH:
//   - Q8G64 (affine group-64 quantization): `qweight: u32[rows, cols/4]` + `scaleBias: u32[rows, cols/64]`
//   - Q4G64 (exact `inference/webgpu/q4.ts` format): `qweight: u32[rows, cols/8]` + `scaleBias: u32[rows, cols/64]`
// Auto-detects quantization bit-width per tensor from `qweight.shape` (including mixed Q8-embed + Q4-layers),
// supports explicit `head_dim` (64..256 multiples of 64) + optional per-head `q_norm`/`k_norm` (Qwen3),
// submits prompt prefill in a single batched GPU command encoder (zero per-token CPU/GPU stalls), and uses
// 100% portable standard WGSL workgroup reductions (zero subgroup-divergence risk across Metal/NVIDIA/Intel).

export interface SmolLM2Config {
  hidden_size: number;
  intermediate_size: number;
  num_hidden_layers: number;
  num_attention_heads: number;
  num_key_value_heads: number;
  head_dim?: number;
  vocab_size: number;
  rms_norm_eps: number;
  eos_token_id: number;
  rope_parameters?: { rope_theta?: number };
  rope_theta?: number;
}

export interface AnchorStatePrompt {
  mode:
    | "FAST"
    | "TOOL_LOOKUP"
    | "TOOL_ACTION"
    | "TOOL_FAILED"
    | "THINK"
    | "STEER_UPDATE"
    | "STEER_CANCEL"
    | "STEER_INSPECT";
  pauseMs: number;
  user: string;
  spokenSoFar?: string;
  channel?: string;
  details?: string;
  state?: string;
  thought?: string;
}

export const CONVFILL_V1_SYSTEM_PROMPT =
  "You are the live spoken-thinking bridge. Output one natural, truthful spoken line " +
  "grounded in CHANNEL, DETAILS, STATE, or THOUGHT — or empty if MODE is FAST.";

export function formatAnchorStatePrompt(p: AnchorStatePrompt): string {
  return (
    `<|im_start|>system\n${CONVFILL_V1_SYSTEM_PROMPT}<|im_end|>\n` +
    `<|im_start|>user\n` +
    `MODE: ${p.mode}\n` +
    `PAUSE_MS: ${Math.round(p.pauseMs)}\n` +
    `USER: ${p.user}\n` +
    `SPOKEN_SO_FAR: ${p.spokenSoFar || "none"}\n` +
    `CHANNEL: ${p.channel || "none"}\n` +
    `DETAILS: ${p.details || "none"}\n` +
    `STATE: ${p.state || "running"}\n` +
    `THOUGHT: ${p.thought || "none"}<|im_end|>\n` +
    `<|im_start|>assistant\n`
  );
}

// --- Exact Safetensors Header + Slice Parser ---

export interface SafetensorView {
  dtype: string;
  shape: number[];
  bytes: Uint8Array;
}

export function parseSafetensors(buf: ArrayBuffer): Map<string, SafetensorView> {
  if (buf.byteLength < 8) {
    throw new Error(`Invalid safetensors buffer: too small (${buf.byteLength} bytes)`);
  }
  const dv = new DataView(buf);
  const headerLenBig = dv.getBigUint64(0, true);
  if (headerLenBig > BigInt(buf.byteLength - 8)) {
    throw new Error(`Invalid safetensors header length ${headerLenBig} for buffer size ${buf.byteLength}`);
  }
  const headerLen = Number(headerLenBig);
  const headerBytes = new Uint8Array(buf, 8, headerLen);
  const rawHeader: unknown = JSON.parse(new TextDecoder("utf-8").decode(headerBytes));
  if (!rawHeader || typeof rawHeader !== "object" || Array.isArray(rawHeader)) {
    throw new Error("Invalid safetensors header: expected JSON object");
  }
  const header = rawHeader as Record<
    string,
    { dtype?: unknown; shape?: unknown; data_offsets?: unknown }
  >;
  const dataBase = 8 + headerLen;
  const dataBytes = buf.byteLength - dataBase;
  const out = new Map<string, SafetensorView>();
  for (const [name, meta] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    if (!meta || typeof meta !== "object") {
      throw new Error(`Invalid safetensors entry for tensor "${name}"`);
    }
    if (typeof meta.dtype !== "string" || !Array.isArray(meta.shape) || !Array.isArray(meta.data_offsets) || meta.data_offsets.length !== 2) {
      throw new Error(`Malformed safetensors metadata for tensor "${name}"`);
    }
    const shape = meta.shape as number[];
    if (!shape.every((d) => typeof d === "number" && Number.isInteger(d) && d >= 0)) {
      throw new Error(`Invalid safetensors shape [${shape.join(",")}] for tensor "${name}"`);
    }
    const [start, end] = meta.data_offsets as [number, number];
    if (
      typeof start !== "number" ||
      typeof end !== "number" ||
      !Number.isInteger(start) ||
      !Number.isInteger(end) ||
      start < 0 ||
      end < start ||
      end > dataBytes
    ) {
      throw new Error(`Invalid safetensors slice offsets [${start}, ${end}] for tensor "${name}" (dataBytes=${dataBytes})`);
    }
    out.set(name, {
      dtype: meta.dtype,
      shape,
      bytes: new Uint8Array(buf, dataBase + start, end - start),
    });
  }
  return out;
}

export function parseSafetensorsShards(buffers: ArrayBuffer[]): Map<string, SafetensorView> {
  const merged = new Map<string, SafetensorView>();
  const partsByBase = new Map<string, Map<number, SafetensorView>>();
  const partRe = /^(.+)\.part(0|[1-9]\d*)$/;

  for (const buf of buffers) {
    for (const [k, v] of parseSafetensors(buf)) {
      const m = k.match(partRe);
      if (m) {
        const base = m[1]!;
        const idx = Number(m[2]!);
        if (!Number.isSafeInteger(idx) || idx < 0) {
          throw new Error(`Invalid shard part index in tensor "${k}"`);
        }
        let pm = partsByBase.get(base);
        if (!pm) {
          pm = new Map();
          partsByBase.set(base, pm);
        }
        if (pm.has(idx)) {
          throw new Error(`Duplicate safetensors tensor part "${k}" across shards`);
        }
        pm.set(idx, v);
      } else {
        if (merged.has(k)) {
          throw new Error(`Duplicate safetensors tensor "${k}" across shards`);
        }
        merged.set(k, v);
      }
    }
  }

  for (const [base, pm] of partsByBase) {
    if (merged.has(base)) {
      throw new Error(`Conflicting full and partitioned safetensors entries for "${base}"`);
    }
    const count = pm.size;
    const ordered: SafetensorView[] = [];
    for (let i = 0; i < count; i++) {
      const part = pm.get(i);
      if (!part) {
        throw new Error(`Missing safetensors tensor part "${base}.part${i}" (expected 0..${count - 1})`);
      }
      ordered.push(part);
    }
    const first = ordered[0]!;
    if (first.shape.length < 1) {
      throw new Error(`Cannot concatenate 0-D partitioned tensor "${base}"`);
    }
    let totalAxis0 = 0;
    let totalBytes = 0;
    for (let i = 0; i < ordered.length; i++) {
      const p = ordered[i]!;
      if (p.dtype !== first.dtype) {
        throw new Error(`Mismatched dtype on "${base}.part${i}": ${p.dtype} !== ${first.dtype}`);
      }
      if (
        p.shape.length !== first.shape.length ||
        p.shape.slice(1).some((d, j) => d !== first.shape[j + 1])
      ) {
        throw new Error(`Mismatched trailing shape on "${base}.part${i}": [${p.shape.join(",")}] vs [${first.shape.join(",")}]`);
      }
      totalAxis0 += p.shape[0]!;
      totalBytes += p.bytes.byteLength;
    }
    const combined = new Uint8Array(totalBytes);
    let offset = 0;
    for (const p of ordered) {
      combined.set(p.bytes, offset);
      offset += p.bytes.byteLength;
    }
    merged.set(base, {
      dtype: first.dtype,
      shape: [totalAxis0, ...first.shape.slice(1)],
      bytes: combined,
    });
  }
  return merged;
}

function f16ToF32(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 0x1f) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

function f16BytesToF32(bytes: Uint8Array): Float32Array {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const n = bytes.byteLength >>> 1;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = f16ToF32(dv.getUint16(i * 2, true));
  return out;
}

// --- Exact ByteLevel BPE Tokenizer (matches HuggingFace tokenizer.json) ---

function buildBytesToUnicode(): { b2u: Map<number, string>; u2b: Map<string, number> } {
  const bs: number[] = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const b2u = new Map<number, string>();
  const u2b = new Map<string, number>();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]!);
    b2u.set(bs[i]!, ch);
    u2b.set(ch, bs[i]!);
  }
  return { b2u, u2b };
}

export interface TokenizerJsonInput {
  model: { vocab: Record<string, number>; merges: (string | [string, string])[] };
  added_tokens?: { content: string; id: number }[];
  normalizer?: { type?: string } | null;
  pre_tokenizer?: {
    type?: string;
    pattern?: { Regex?: string };
    pretokenizers?: Array<{ type?: string; pattern?: { Regex?: string } }>;
  } | null;
}

export class ByteLevelTokenizer {
  private readonly vocab: Map<string, number>;
  private readonly id2tok: Map<number, string>;
  private readonly added: Map<string, number>;
  private readonly addedIds: Set<number>;
  private readonly ranks: Map<string, number>;
  private readonly b2u: Map<number, string>;
  private readonly u2b: Map<string, number>;
  private readonly specialRe: RegExp | null;
  private readonly splitRe: RegExp;
  private readonly useNfc: boolean;
  private readonly hasDigitsStep: boolean;
  private readonly cache = new Map<string, string[]>();
  private readonly utf8Enc = new TextEncoder();
  private readonly utf8Dec = new TextDecoder("utf-8", { fatal: false });

  constructor(tokenizerJson: TokenizerJsonInput) {
    this.vocab = new Map(Object.entries(tokenizerJson.model.vocab));
    this.id2tok = new Map();
    for (const [k, v] of this.vocab) this.id2tok.set(v, k);
    this.added = new Map();
    this.addedIds = new Set();
    for (const item of tokenizerJson.added_tokens ?? []) {
      this.added.set(item.content, item.id);
      this.id2tok.set(item.id, item.content);
      this.addedIds.add(item.id);
    }
    this.ranks = new Map();
    tokenizerJson.model.merges.forEach((m, idx) => {
      const key = typeof m === "string" ? m : `${m[0]} ${m[1]}`;
      this.ranks.set(key, idx);
    });
    const maps = buildBytesToUnicode();
    this.b2u = maps.b2u;
    this.u2b = maps.u2b;

    const specials = [...this.added.keys()].sort((a, b) => b.length - a.length);
    this.specialRe = specials.length
      ? new RegExp("(" + specials.map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "g")
      : null;

    this.useNfc = tokenizerJson.normalizer?.type === "NFC";
    const pt = tokenizerJson.pre_tokenizer;
    const steps = pt ? (pt.type === "Sequence" ? (pt.pretokenizers ?? []) : [pt]) : null;
    // Default true when pre_tokenizer is omitted (legacy SmolLM2 compatibility).
    this.hasDigitsStep = steps ? steps.some((s) => s.type === "Digits") : true;
    const rawSplitRegex = steps?.find((s) => s.type === "Split" && s.pattern?.Regex)?.pattern?.Regex ?? "";
    if (rawSplitRegex.includes("(?i:'s|'t|'re|'ve|'m|'ll|'d)")) {
      // Qwen2.5 / Qwen3 Split regex (exact JS /u equivalent of inline (?i:...) contractions).
      this.splitRe =
        /'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
    } else {
      // SmolLM2 / Llama-3 unicode-aware pre-tokenizer regex (JS /u compatible).
      this.splitRe = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
    }
  }

  private bpe(token: string): string[] {
    const cached = this.cache.get(token);
    if (cached) return cached;
    let word = Array.from(token);
    if (word.length <= 1) return word;
    while (word.length > 1) {
      let bestRank = Infinity;
      let bestA = "";
      let bestB = "";
      for (let i = 0; i + 1 < word.length; i++) {
        const a = word[i]!;
        const b = word[i + 1]!;
        const r = this.ranks.get(`${a} ${b}`);
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          bestA = a;
          bestB = b;
        }
      }
      if (bestRank === Infinity) break;
      const next: string[] = [];
      for (let i = 0; i < word.length; ) {
        if (i + 1 < word.length && word[i] === bestA && word[i + 1] === bestB) {
          next.push(bestA + bestB);
          i += 2;
        } else {
          next.push(word[i]!);
          i += 1;
        }
      }
      word = next;
    }
    this.cache.set(token, word);
    return word;
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    const parts = this.specialRe ? text.split(this.specialRe) : [text];
    for (const part of parts) {
      if (!part) continue;
      const spId = this.added.get(part);
      if (spId !== undefined) {
        ids.push(spId);
        continue;
      }
      const normalizedPart = this.useNfc ? part.normalize("NFC") : part;
      // Apply Digits(individual_digits=true) before ByteLevel only when declared (SmolLM2),
      // keeping preceding whitespace intact; Qwen3 runs Split(regex) directly without a Digits pass.
      const chunks = this.hasDigitsStep
        ? normalizedPart.split(/(\p{N})/u).flatMap((span) => span.match(this.splitRe) ?? [])
        : (normalizedPart.match(this.splitRe) ?? []);
      for (const ch of chunks) {
        const bytes = this.utf8Enc.encode(ch);
        let mapped = "";
        for (let i = 0; i < bytes.length; i++) mapped += this.b2u.get(bytes[i]!)!;
        for (const piece of this.bpe(mapped)) {
          const id = this.vocab.get(piece);
          if (id !== undefined) ids.push(id);
        }
      }
    }
    return ids;
  }

  decode(ids: number[], skipSpecial = true): string {
    const out: string[] = [];
    const buf: number[] = [];
    const flush = () => {
      if (buf.length) {
        out.push(this.utf8Dec.decode(new Uint8Array(buf)));
        buf.length = 0;
      }
    };
    for (const id of ids) {
      if (this.addedIds.has(id)) {
        flush();
        if (!skipSpecial) out.push(this.id2tok.get(id) ?? "");
        continue;
      }
      const tok = this.id2tok.get(id) ?? "";
      for (const ch of tok) {
        const b = this.u2b.get(ch);
        if (b !== undefined) buf.push(b);
        else {
          flush();
          out.push(ch);
        }
      }
    }
    flush();
    return out.join("");
  }
}

// --- Portable Standard-WGSL Shaders (Zero Subgroups Dependency, Exact Lab Q4G64 & Lossless Q8G64) ---

const MAX_PREFILL_BATCH = 8;

const WGSL_EMBED_Q4 = /* wgsl */ `
struct EmbedParams { cols: u32, groupsPerRow: u32, batch: u32, pad: u32, tokIds: array<vec4<u32>, 2> }
@group(0) @binding(0) var<uniform> p: EmbedParams;
@group(0) @binding(1) var<storage, read> QW: array<u32>;
@group(0) @binding(2) var<storage, read> SB: array<u32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let b = gid.y;
  if (c >= p.cols || b >= p.batch) { return; }
  let tokId = p.tokIds[b / 4u][b % 4u];
  let g = c / 64u;
  let sb = unpack2x16float(SB[tokId * p.groupsPerRow + g]);
  let wordIdx = tokId * (p.cols / 8u) + (c / 8u);
  let shift = (c % 8u) * 4u;
  let q = f32((QW[wordIdx] >> shift) & 15u);
  Y[b * p.cols + c] = sb.x * q + sb.y;
}
`;

const WGSL_EMBED_Q8 = /* wgsl */ `
struct EmbedParams { cols: u32, groupsPerRow: u32, batch: u32, pad: u32, tokIds: array<vec4<u32>, 2> }
@group(0) @binding(0) var<uniform> p: EmbedParams;
@group(0) @binding(1) var<storage, read> QW: array<u32>;
@group(0) @binding(2) var<storage, read> SB: array<u32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let b = gid.y;
  if (c >= p.cols || b >= p.batch) { return; }
  let tokId = p.tokIds[b / 4u][b % 4u];
  let g = c / 64u;
  let sb = unpack2x16float(SB[tokId * p.groupsPerRow + g]);
  let wordIdx = tokId * (p.cols / 4u) + (c / 4u);
  let shift = (c % 4u) * 8u;
  let q = f32((QW[wordIdx] >> shift) & 255u);
  Y[b * p.cols + c] = sb.x * q + sb.y;
}
`;

const WGSL_RMSNORM = /* wgsl */ `
struct NormParams { dim: u32, eps: f32, srcRowOffset: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: NormParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let b = wid.x;
  let tid = lid.x;
  let xBase = (p.srcRowOffset + b) * p.dim;
  let yBase = b * p.dim;
  var sum = 0.0;
  for (var i = tid; i < p.dim; i += 64u) {
    let v = X[xBase + i];
    sum += v * v;
  }
  smem[tid] = sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { smem[tid] += smem[tid + stride]; }
    workgroupBarrier();
  }
  let invRms = inverseSqrt(smem[0] / f32(p.dim) + p.eps);
  for (var i = tid; i < p.dim; i += 64u) {
    Y[yBase + i] = X[xBase + i] * invRms * W[i];
  }
}
`;

// Per-head in-place RMSNorm for Qwen3 Q/K head normalization (wid.x = head, wid.y = batch idx).
const WGSL_HEAD_RMSNORM = /* wgsl */ `
struct HeadNormParams { headDim: u32, nHeads: u32, eps: f32, pad: u32 }
@group(0) @binding(0) var<uniform> p: HeadNormParams;
@group(0) @binding(1) var<storage, read_write> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let b = wid.y;
  if (h >= p.nHeads) { return; }
  let tid = lid.x;
  let base = (b * p.nHeads + h) * p.headDim;
  var sum = 0.0;
  for (var i = tid; i < p.headDim; i += 64u) {
    let v = X[base + i];
    sum += v * v;
  }
  smem[tid] = sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { smem[tid] += smem[tid + stride]; }
    workgroupBarrier();
  }
  let invRms = inverseSqrt(smem[0] / f32(p.headDim) + p.eps);
  for (var i = tid; i < p.headDim; i += 64u) {
    X[base + i] = X[base + i] * invRms * W[i];
  }
}
`;

// Exact Lab Q4G64 single-token matvec: y[row] = sum_k (scale * q + bias) * x[k], optional residual add!
const WGSL_MATVEC_Q4 = /* wgsl */ `
struct MvParams { rows: u32, cols: u32, groupsPerRow: u32, addResidual: u32 }
@group(0) @binding(0) var<uniform> p: MvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> QW: array<u32>;
@group(0) @binding(3) var<storage, read> SB: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * nwg.x + wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let wordsPerRow = p.cols / 8u;
  let rowQw = row * wordsPerRow;
  let rowSb = row * p.groupsPerRow;

  var acc = 0.0;
  for (var g = 0u; g < p.groupsPerRow; g++) {
    let sb = unpack2x16float(SB[rowSb + g]);
    let c = g * 64u + tid;
    let w = QW[rowQw + (c / 8u)];
    let q = f32((w >> ((c % 8u) * 4u)) & 15u);
    acc += (sb.x * q + sb.y) * X[c];
  }
  smem[tid] = acc;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { smem[tid] += smem[tid + stride]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    if (p.addResidual != 0u) { Y[row] = Y[row] + smem[0]; }
    else { Y[row] = smem[0]; }
  }
}
`;

// Lossless MLX-compatible Q8G64 single-token matvec
const WGSL_MATVEC_Q8 = /* wgsl */ `
struct MvParams { rows: u32, cols: u32, groupsPerRow: u32, addResidual: u32 }
@group(0) @binding(0) var<uniform> p: MvParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> QW: array<u32>;
@group(0) @binding(3) var<storage, read> SB: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * nwg.x + wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let wordsPerRow = p.cols / 4u;
  let rowQw = row * wordsPerRow;
  let rowSb = row * p.groupsPerRow;

  var acc = 0.0;
  for (var g = 0u; g < p.groupsPerRow; g++) {
    let sb = unpack2x16float(SB[rowSb + g]);
    let c = g * 64u + tid;
    let w = QW[rowQw + (c / 4u)];
    let q = f32((w >> ((c % 4u) * 8u)) & 255u);
    acc += (sb.x * q + sb.y) * X[c];
  }
  smem[tid] = acc;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { smem[tid] += smem[tid + stride]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    if (p.addResidual != 0u) { Y[row] = Y[row] + smem[0]; }
    else { Y[row] = smem[0]; }
  }
}
`;

// Bit-exact batched Q4G64 prefill matmul (batch <= 8): loads each weight ONCE across all batch tokens!
const WGSL_MATMUL_Q4 = /* wgsl */ `
struct MmParams { rows: u32, cols: u32, groupsPerRow: u32, addResidual: u32, batch: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: MmParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> QW: array<u32>;
@group(0) @binding(3) var<storage, read> SB: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * nwg.x + wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let wordsPerRow = p.cols / 8u;
  let rowQw = row * wordsPerRow;
  let rowSb = row * p.groupsPerRow;
  let B = p.batch;
  let cols = p.cols;

  var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
  var a4 = 0.0; var a5 = 0.0; var a6 = 0.0; var a7 = 0.0;
  for (var g = 0u; g < p.groupsPerRow; g++) {
    let sb = unpack2x16float(SB[rowSb + g]);
    let c = g * 64u + tid;
    let w = QW[rowQw + (c / 8u)];
    let q = f32((w >> ((c % 8u) * 4u)) & 15u);
    let wval = sb.x * q + sb.y;
    a0 += wval * X[c];
    if (B > 1u) { a1 += wval * X[cols + c]; }
    if (B > 2u) { a2 += wval * X[2u * cols + c]; }
    if (B > 3u) { a3 += wval * X[3u * cols + c]; }
    if (B > 4u) { a4 += wval * X[4u * cols + c]; }
    if (B > 5u) { a5 += wval * X[5u * cols + c]; }
    if (B > 6u) { a6 += wval * X[6u * cols + c]; }
    if (B > 7u) { a7 += wval * X[7u * cols + c]; }
  }
  var vals = array<f32, 8>(a0, a1, a2, a3, a4, a5, a6, a7);
  for (var b = 0u; b < B; b++) {
    smem[tid] = vals[b];
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
      if (tid < stride) { smem[tid] += smem[tid + stride]; }
      workgroupBarrier();
    }
    if (tid == 0u) {
      let outIdx = b * p.rows + row;
      if (p.addResidual != 0u) { Y[outIdx] = Y[outIdx] + smem[0]; }
      else { Y[outIdx] = smem[0]; }
    }
    workgroupBarrier();
  }
}
`;

const WGSL_MATMUL_Q8 = /* wgsl */ `
struct MmParams { rows: u32, cols: u32, groupsPerRow: u32, addResidual: u32, batch: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: MmParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> QW: array<u32>;
@group(0) @binding(3) var<storage, read> SB: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.y * nwg.x + wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let wordsPerRow = p.cols / 4u;
  let rowQw = row * wordsPerRow;
  let rowSb = row * p.groupsPerRow;
  let B = p.batch;
  let cols = p.cols;

  var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
  var a4 = 0.0; var a5 = 0.0; var a6 = 0.0; var a7 = 0.0;
  for (var g = 0u; g < p.groupsPerRow; g++) {
    let sb = unpack2x16float(SB[rowSb + g]);
    let c = g * 64u + tid;
    let w = QW[rowQw + (c / 4u)];
    let q = f32((w >> ((c % 4u) * 8u)) & 255u);
    let wval = sb.x * q + sb.y;
    a0 += wval * X[c];
    if (B > 1u) { a1 += wval * X[cols + c]; }
    if (B > 2u) { a2 += wval * X[2u * cols + c]; }
    if (B > 3u) { a3 += wval * X[3u * cols + c]; }
    if (B > 4u) { a4 += wval * X[4u * cols + c]; }
    if (B > 5u) { a5 += wval * X[5u * cols + c]; }
    if (B > 6u) { a6 += wval * X[6u * cols + c]; }
    if (B > 7u) { a7 += wval * X[7u * cols + c]; }
  }
  var vals = array<f32, 8>(a0, a1, a2, a3, a4, a5, a6, a7);
  for (var b = 0u; b < B; b++) {
    smem[tid] = vals[b];
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
      if (tid < stride) { smem[tid] += smem[tid + stride]; }
      workgroupBarrier();
    }
    if (tid == 0u) {
      let outIdx = b * p.rows + row;
      if (p.addResidual != 0u) { Y[outIdx] = Y[outIdx] + smem[0]; }
      else { Y[outIdx] = smem[0]; }
    }
    workgroupBarrier();
  }
}
`;

// RoPE (NeoX half-split, traditional=False) + write K/V into layer KV cache (gid.y = batch idx)
const WGSL_ROPE_KV = /* wgsl */ `
struct RopeParams { posStart: u32, nHeads: u32, nKvHeads: u32, headDim: u32, maxSeq: u32, layerIdx: u32, ropeTheta: f32, batch: u32 }
@group(0) @binding(0) var<uniform> p: RopeParams;
@group(0) @binding(1) var<storage, read_write> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read_write> KCache: array<f32>;
@group(0) @binding(5) var<storage, read_write> VCache: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let b = gid.y;
  let half = p.headDim / 2u;
  let totalPairs = (p.nHeads + p.nKvHeads) * half;
  if (idx >= totalPairs || b >= p.batch) { return; }

  let pos = p.posStart + b;
  let head = idx / half;
  let d = idx % half;
  let freq = 1.0 / pow(p.ropeTheta, f32(2u * d) / f32(p.headDim));
  let angle = f32(pos) * freq;
  let cs = cos(angle);
  let sn = sin(angle);

  if (head < p.nHeads) {
    let base = (b * p.nHeads + head) * p.headDim;
    let x0 = Q[base + d];
    let x1 = Q[base + d + half];
    Q[base + d] = x0 * cs - x1 * sn;
    Q[base + d + half] = x0 * sn + x1 * cs;
  } else {
    let kvh = head - p.nHeads;
    let base = (b * p.nKvHeads + kvh) * p.headDim;
    let k0 = K[base + d];
    let k1 = K[base + d + half];
    let cacheBase = ((p.layerIdx * p.nKvHeads + kvh) * p.maxSeq + pos) * p.headDim;
    KCache[cacheBase + d] = k0 * cs - k1 * sn;
    KCache[cacheBase + d + half] = k0 * sn + k1 * cs;
    VCache[cacheBase + d] = V[base + d];
    VCache[cacheBase + d + half] = V[base + d + half];
  }
}
`;

// GQA causal attention (wid.x = head, wid.y = batch idx; seqLen for token b = p.baseSeqLen + b)
const WGSL_ATTENTION = /* wgsl */ `
struct AttnParams { baseSeqLen: u32, nHeads: u32, nKvHeads: u32, headDim: u32, maxSeq: u32, layerIdx: u32, scale: f32, batch: u32 }
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> KCache: array<f32>;
@group(0) @binding(3) var<storage, read> VCache: array<f32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;
var<workgroup> scores: array<f32, 512>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let b = wid.y;
  if (h >= p.nHeads || b >= p.batch) { return; }
  let d = lid.x;
  let seqLen = p.baseSeqLen + b;
  let groupRatio = p.nHeads / p.nKvHeads;
  let kvh = h / groupRatio;
  let qHeadBase = (b * p.nHeads + h) * p.headDim;
  let kvHeadBase = (p.layerIdx * p.nKvHeads + kvh) * p.maxSeq * p.headDim;

  for (var t = 0u; t < seqLen; t++) {
    let kBase = kvHeadBase + t * p.headDim;
    var dot = 0.0;
    for (var i = d; i < p.headDim; i += 64u) {
      dot += Q[qHeadBase + i] * KCache[kBase + i];
    }
    red[d] = dot;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
      if (d < s) { red[d] += red[d + s]; }
      workgroupBarrier();
    }
    if (d == 0u) { scores[t] = red[0] * p.scale; }
    workgroupBarrier();
  }

  var maxS = -3.402823e38;
  for (var t = d; t < seqLen; t += 64u) { maxS = max(maxS, scores[t]); }
  red[d] = maxS;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (d < s) { red[d] = max(red[d], red[d + s]); }
    workgroupBarrier();
  }
  let m = red[0];
  workgroupBarrier();
  var sumExp = 0.0;
  for (var t = d; t < seqLen; t += 64u) {
    let e = exp(scores[t] - m);
    scores[t] = e;
    sumExp += e;
  }
  red[d] = sumExp;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (d < s) { red[d] += red[d + s]; }
    workgroupBarrier();
  }
  let invSum = 1.0 / red[0];

  for (var i = d; i < p.headDim; i += 64u) {
    var acc = 0.0;
    for (var t = 0u; t < seqLen; t++) {
      acc += (scores[t] * invSum) * VCache[kvHeadBase + t * p.headDim + i];
    }
    Out[qHeadBase + i] = acc;
  }
}
`;

const WGSL_SILU_MUL = /* wgsl */ `
struct ElemParams { n: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: ElemParams;
@group(0) @binding(1) var<storage, read_write> Gate: array<f32>;
@group(0) @binding(2) var<storage, read> Up: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let g = Gate[i];
  Gate[i] = (g / (1.0 + exp(-g))) * Up[i];
}
`;

// GPU Argmax over vocab (256 workgroups x 64 threads -> 256 candidates -> read back 2 KiB!)
const WGSL_ARGMAX = /* wgsl */ `
struct ArgParams { n: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> p: ArgParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> OutIdx: array<u32>;
@group(0) @binding(3) var<storage, read_write> OutVal: array<f32>;
var<workgroup> bestV: array<f32, 64>;
var<workgroup> bestI: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let chunk = (p.n + 255u) / 256u;
  let start = wid.x * chunk;
  let end = min(p.n, start + chunk);
  var v = -3.402823e38;
  var idx = 0u;
  for (var i = start + tid; i < end; i += 64u) {
    let lv = Logits[i];
    if (lv > v) { v = lv; idx = i; }
  }
  bestV[tid] = v;
  bestI[tid] = idx;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (tid < s && bestV[tid + s] > bestV[tid]) {
      bestV[tid] = bestV[tid + s];
      bestI[tid] = bestI[tid + s];
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    OutIdx[wid.x] = bestI[0];
    OutVal[wid.x] = bestV[0];
  }
}
`;

export type GenerateStopReason = "eos" | "max_tokens" | "max_seq";

export interface GenerateGreedyResult {
  text: string;
  tokenIds: number[];
  prefillMs: number;
  totalMs: number;
  stopReason: GenerateStopReason;
  truncated: boolean;
}

export function validateQuantTensorPair(
  prefix: string,
  qwView: SafetensorView | undefined,
  sbView: SafetensorView | undefined,
  expectedRows: number,
  expectedCols: number,
): { rows: number; cols: number; bits: 4 | 8 } {
  if (!qwView || !sbView) {
    throw new Error(`Missing quantized tensor ${prefix}`);
  }
  if (qwView.dtype !== "U32" || sbView.dtype !== "U32") {
    throw new Error(
      `Invalid quantized tensor dtype for ${prefix}: qweight=${qwView.dtype}, scaleBias=${sbView.dtype} (expected U32)`,
    );
  }
  const isValid2DPos = (s: number[]): s is [number, number] =>
    s.length === 2 &&
    Number.isInteger(s[0]) &&
    s[0]! > 0 &&
    Number.isInteger(s[1]) &&
    s[1]! > 0;
  if (!isValid2DPos(qwView.shape) || !isValid2DPos(sbView.shape)) {
    throw new Error(
      `Invalid quantized tensor shape for ${prefix}: qweight=[${qwView.shape.join(",")}], scaleBias=[${sbView.shape.join(",")}] (expected 2D positive integers)`,
    );
  }
  const [qwRows, wordsPerRow] = qwView.shape;
  const [sbRows, sbGroups] = sbView.shape;
  if (qwRows !== expectedRows || sbRows !== expectedRows) {
    throw new Error(
      `Quantized tensor row mismatch for ${prefix}: qweight.rows=${qwRows}, scaleBias.rows=${sbRows}, expected=${expectedRows}`,
    );
  }
  if (sbGroups * 64 !== expectedCols) {
    throw new Error(
      `Quantized tensor scaleBias columns mismatch for ${prefix}: 64 * ${sbGroups} !== ${expectedCols}`,
    );
  }
  const expectedQwBytes = 4 * qwRows * wordsPerRow;
  const expectedSbBytes = 4 * sbRows * sbGroups;
  if (qwView.bytes.byteLength !== expectedQwBytes || sbView.bytes.byteLength !== expectedSbBytes) {
    throw new Error(
      `Quantized tensor byteLength mismatch for ${prefix}: qweight=${qwView.bytes.byteLength} (expected ${expectedQwBytes}), scaleBias=${sbView.bytes.byteLength} (expected ${expectedSbBytes})`,
    );
  }
  let bits: 4 | 8;
  if (wordsPerRow * 4 === expectedCols) {
    bits = 8;
  } else if (wordsPerRow * 8 === expectedCols) {
    bits = 4;
  } else {
    throw new Error(
      `Unsupported packed qweight shape for ${prefix}: words=${wordsPerRow}, cols=${expectedCols}`,
    );
  }
  return { rows: expectedRows, cols: expectedCols, bits };
}

export function validateF16NormTensor(
  name: string,
  view: SafetensorView | undefined,
  expectedDim: number,
): SafetensorView {
  if (!view) {
    throw new Error(`Missing norm ${name}`);
  }
  if (view.dtype !== "F16") {
    throw new Error(`Invalid norm dtype for ${name}: ${view.dtype} (expected F16)`);
  }
  if (view.shape.length !== 1 || view.shape[0] !== expectedDim) {
    throw new Error(`Invalid norm shape for ${name}: [${view.shape.join(",")}] (expected [${expectedDim}])`);
  }
  if (view.bytes.byteLength !== expectedDim * 2) {
    throw new Error(
      `Invalid norm byteLength for ${name}: ${view.bytes.byteLength} (expected ${expectedDim * 2})`,
    );
  }
  return view;
}

function makeAbortError(message: string): Error {
  const err = new Error(message);
  err.name = "AbortError";
  return err;
}

interface QuantGpuMat {
  qw: GPUBuffer;
  sb: GPUBuffer;
  rows: number;
  cols: number;
  bits: 4 | 8;
}

interface LayerGpu {
  inLn: GPUBuffer;
  q: QuantGpuMat;
  k: QuantGpuMat;
  v: QuantGpuMat;
  o: QuantGpuMat;
  qNorm?: GPUBuffer;
  kNorm?: GPUBuffer;
  postLn: GPUBuffer;
  gate: QuantGpuMat;
  up: QuantGpuMat;
  down: QuantGpuMat;
  // Pre-built static bind groups (eliminates ~35,000 per-prefill JS/Dawn bindGroup allocations!)
  bgInLn: GPUBindGroup;
  bgQ: GPUBindGroup;
  bgK: GPUBindGroup;
  bgV: GPUBindGroup;
  bgQNorm?: GPUBindGroup;
  bgKNorm?: GPUBindGroup;
  bgO: GPUBindGroup;
  bgPostLn: GPUBindGroup;
  bgGate: GPUBindGroup;
  bgUp: GPUBindGroup;
  bgDown: GPUBindGroup;
  bgBatchQ: GPUBindGroup;
  bgBatchK: GPUBindGroup;
  bgBatchV: GPUBindGroup;
  bgBatchO: GPUBindGroup;
  bgBatchGate: GPUBindGroup;
  bgBatchUp: GPUBindGroup;
  bgBatchDown: GPUBindGroup;
}

export class WebGPUBridgeEngine {
  readonly cfg: SmolLM2Config;
  readonly tok: ByteLevelTokenizer;
  readonly maxSeq: number;
  readonly quantMode: string;
  private readonly device: GPUDevice;
  private readonly embed: QuantGpuMat;
  private readonly finalLn: GPUBuffer;
  private readonly layers: LayerGpu[];

  // Activations & KV Cache
  private readonly xBuf: GPUBuffer;
  private readonly hBuf: GPUBuffer;
  private readonly qBuf: GPUBuffer;
  private readonly kBuf: GPUBuffer;
  private readonly vBuf: GPUBuffer;
  private readonly attnOutBuf: GPUBuffer;
  private readonly gateBuf: GPUBuffer;
  private readonly upBuf: GPUBuffer;
  private readonly logitsBuf: GPUBuffer;
  private readonly kCache: GPUBuffer;
  private readonly vCache: GPUBuffer;
  private readonly argIdxBuf: GPUBuffer;
  private readonly argValBuf: GPUBuffer;
  private readonly readIdxBuf: GPUBuffer;
  private readonly readValBuf: GPUBuffer;

  // Static Bind Groups & Causal KV Prefix Cache
  private readonly bgSiluMul: GPUBindGroup;
  private readonly bgFinalLn: GPUBindGroup;
  private readonly bgLmHead: GPUBindGroup;
  private readonly bgArgmax: GPUBindGroup;
  private readonly bgSiluBatch8: GPUBindGroup;
  private readonly ownedBuffers: GPUBuffer[] = [];
  private cachedKvIds: number[] = [];
  private busy = false;
  private destroyed = false;
  private pendingDestroy = false;

  // Pipelines
  private readonly pEmbedQ4: GPUComputePipeline;
  private readonly pEmbedQ8: GPUComputePipeline;
  private readonly pNorm: GPUComputePipeline;
  private readonly pHeadNorm: GPUComputePipeline;
  private readonly pMatvecQ4: GPUComputePipeline;
  private readonly pMatvecQ8: GPUComputePipeline;
  private readonly pMatmulQ4: GPUComputePipeline;
  private readonly pMatmulQ8: GPUComputePipeline;
  private readonly pRopeKv: GPUComputePipeline;
  private readonly pAttn: GPUComputePipeline;
  private readonly pSiluMul: GPUComputePipeline;
  private readonly pArgmax: GPUComputePipeline;

  private constructor(
    device: GPUDevice,
    cfg: SmolLM2Config,
    tok: ByteLevelTokenizer,
    tensors: Map<string, SafetensorView>,
    maxSeq = 512,
  ) {
    if (!Number.isInteger(maxSeq) || maxSeq < 1 || maxSeq > 512) {
      throw new Error(`Unsupported maxSeq=${maxSeq}: WGSL attention shader requires integer 1..512`);
    }
    if (
      !Number.isInteger(cfg.hidden_size) ||
      cfg.hidden_size <= 0 ||
      !Number.isInteger(cfg.intermediate_size) ||
      cfg.intermediate_size <= 0 ||
      !Number.isInteger(cfg.num_hidden_layers) ||
      cfg.num_hidden_layers < 1 ||
      !Number.isInteger(cfg.num_attention_heads) ||
      cfg.num_attention_heads < 1 ||
      !Number.isInteger(cfg.num_key_value_heads) ||
      cfg.num_key_value_heads < 1 ||
      cfg.num_attention_heads % cfg.num_key_value_heads !== 0 ||
      !Number.isInteger(cfg.vocab_size) ||
      cfg.vocab_size < 1 ||
      !Number.isInteger(cfg.eos_token_id) ||
      cfg.eos_token_id < 0 ||
      cfg.eos_token_id >= cfg.vocab_size ||
      !Number.isFinite(cfg.rms_norm_eps) ||
      cfg.rms_norm_eps <= 0
    ) {
      throw new Error("Invalid SmolLM2Config dimensions or scalar parameters");
    }
    const headDim = cfg.head_dim ?? Math.floor(cfg.hidden_size / cfg.num_attention_heads);
    if (!Number.isInteger(headDim) || headDim < 64 || headDim > 256 || headDim % 64 !== 0) {
      throw new Error(`Unsupported head_dim=${headDim}: WGSL attention shader requires head_dim in {64, 128, 192, 256}`);
    }
    if (cfg.hidden_size % 64 !== 0 || cfg.intermediate_size % 64 !== 0) {
      throw new Error(`Unsupported dims: hidden_size=${cfg.hidden_size}, intermediate_size=${cfg.intermediate_size} must be multiples of 64`);
    }
    const H = cfg.hidden_size;
    const I = cfg.intermediate_size;
    const Q = cfg.num_attention_heads * headDim;
    const KV = cfg.num_key_value_heads * headDim;
    const hasQkNorm = tensors.has("model.layers.0.self_attn.q_norm.weight") || tensors.has("model.layers.0.self_attn.k_norm.weight");

    // Validate EVERY quantized matrix and F16 norm BEFORE creating or uploading any GPU buffer!
    validateQuantTensorPair(
      "model.embed_tokens",
      tensors.get("model.embed_tokens.qweight"),
      tensors.get("model.embed_tokens.scaleBias"),
      cfg.vocab_size,
      H,
    );
    validateF16NormTensor("model.norm.weight", tensors.get("model.norm.weight"), H);
    for (let i = 0; i < cfg.num_hidden_layers; i++) {
      const pfx = `model.layers.${i}`;
      validateF16NormTensor(`${pfx}.input_layernorm.weight`, tensors.get(`${pfx}.input_layernorm.weight`), H);
      validateQuantTensorPair(`${pfx}.self_attn.q_proj`, tensors.get(`${pfx}.self_attn.q_proj.qweight`), tensors.get(`${pfx}.self_attn.q_proj.scaleBias`), Q, H);
      validateQuantTensorPair(`${pfx}.self_attn.k_proj`, tensors.get(`${pfx}.self_attn.k_proj.qweight`), tensors.get(`${pfx}.self_attn.k_proj.scaleBias`), KV, H);
      validateQuantTensorPair(`${pfx}.self_attn.v_proj`, tensors.get(`${pfx}.self_attn.v_proj.qweight`), tensors.get(`${pfx}.self_attn.v_proj.scaleBias`), KV, H);
      validateQuantTensorPair(`${pfx}.self_attn.o_proj`, tensors.get(`${pfx}.self_attn.o_proj.qweight`), tensors.get(`${pfx}.self_attn.o_proj.scaleBias`), H, Q);
      if (hasQkNorm) {
        validateF16NormTensor(`${pfx}.self_attn.q_norm.weight`, tensors.get(`${pfx}.self_attn.q_norm.weight`), headDim);
        validateF16NormTensor(`${pfx}.self_attn.k_norm.weight`, tensors.get(`${pfx}.self_attn.k_norm.weight`), headDim);
      } else if (tensors.has(`${pfx}.self_attn.q_norm.weight`) || tensors.has(`${pfx}.self_attn.k_norm.weight`)) {
        throw new Error(`Inconsistent q_norm/k_norm presence at layer ${i}`);
      }
      validateF16NormTensor(`${pfx}.post_attention_layernorm.weight`, tensors.get(`${pfx}.post_attention_layernorm.weight`), H);
      validateQuantTensorPair(`${pfx}.mlp.gate_proj`, tensors.get(`${pfx}.mlp.gate_proj.qweight`), tensors.get(`${pfx}.mlp.gate_proj.scaleBias`), I, H);
      validateQuantTensorPair(`${pfx}.mlp.up_proj`, tensors.get(`${pfx}.mlp.up_proj.qweight`), tensors.get(`${pfx}.mlp.up_proj.scaleBias`), I, H);
      validateQuantTensorPair(`${pfx}.mlp.down_proj`, tensors.get(`${pfx}.mlp.down_proj.qweight`), tensors.get(`${pfx}.mlp.down_proj.scaleBias`), H, I);
    }

    this.device = device;
    this.cfg = { ...cfg, head_dim: headDim };
    this.tok = tok;
    this.maxSeq = maxSeq;

    const track = (b: GPUBuffer): GPUBuffer => {
      this.ownedBuffers.push(b);
      return b;
    };
    const upload = (data: Uint8Array | Float32Array, usage = GPUBufferUsage.STORAGE): GPUBuffer => {
      const byteLen = Math.ceil(data.byteLength / 4) * 4;
      const buf = track(device.createBuffer({ size: byteLen, usage: usage | GPUBufferUsage.COPY_DST }));
      device.queue.writeBuffer(buf, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
      return buf;
    };
    const mkUniform = (u32Vals: number[], f32Ovr: [number, number][] = []): GPUBuffer => {
      const ab = new ArrayBuffer(Math.max(16, u32Vals.length * 4));
      const u = new Uint32Array(ab);
      const f = new Float32Array(ab);
      for (let i = 0; i < u32Vals.length; i++) u[i] = u32Vals[i]!;
      for (const [idx, val] of f32Ovr) f[idx] = val;
      const b = track(device.createBuffer({ size: ab.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
      device.queue.writeBuffer(b, 0, ab);
      return b;
    };
    const loadQuant = (prefix: string, expectedRows: number, expectedCols: number): QuantGpuMat => {
      const qwView = tensors.get(`${prefix}.qweight`);
      const sbView = tensors.get(`${prefix}.scaleBias`);
      const meta = validateQuantTensorPair(prefix, qwView, sbView, expectedRows, expectedCols);
      return { qw: upload(qwView!.bytes), sb: upload(sbView!.bytes), rows: meta.rows, cols: meta.cols, bits: meta.bits };
    };
    const loadF16Norm = (name: string, expectedDim: number): GPUBuffer => {
      const view = validateF16NormTensor(name, tensors.get(name), expectedDim);
      return upload(f16BytesToF32(view.bytes));
    };

    try {
      const mkPipe = (code: string) =>
        device.createComputePipeline({
          layout: "auto",
          compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
        });
      this.pEmbedQ4 = mkPipe(WGSL_EMBED_Q4);
      this.pEmbedQ8 = mkPipe(WGSL_EMBED_Q8);
      this.pNorm = mkPipe(WGSL_RMSNORM);
      this.pHeadNorm = mkPipe(WGSL_HEAD_RMSNORM);
      this.pMatvecQ4 = mkPipe(WGSL_MATVEC_Q4);
      this.pMatvecQ8 = mkPipe(WGSL_MATVEC_Q8);
      this.pMatmulQ4 = mkPipe(WGSL_MATMUL_Q4);
      this.pMatmulQ8 = mkPipe(WGSL_MATMUL_Q8);
      this.pRopeKv = mkPipe(WGSL_ROPE_KV);
      this.pAttn = mkPipe(WGSL_ATTENTION);
      this.pSiluMul = mkPipe(WGSL_SILU_MUL);
      this.pArgmax = mkPipe(WGSL_ARGMAX);

      const mkBg = (pipe: GPUComputePipeline, bufs: GPUBuffer[]): GPUBindGroup =>
        device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
      const mvPipe = (m: QuantGpuMat) => (m.bits === 8 ? this.pMatvecQ8 : this.pMatvecQ4);
      const mmPipe = (m: QuantGpuMat) => (m.bits === 8 ? this.pMatmulQ8 : this.pMatmulQ4);

      const mkBuf = (floats: number) =>
        track(device.createBuffer({ size: floats * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }));
      this.xBuf = mkBuf(MAX_PREFILL_BATCH * H);
      this.hBuf = mkBuf(MAX_PREFILL_BATCH * H);
      this.qBuf = mkBuf(MAX_PREFILL_BATCH * Q);
      this.kBuf = mkBuf(MAX_PREFILL_BATCH * KV);
      this.vBuf = mkBuf(MAX_PREFILL_BATCH * KV);
      this.attnOutBuf = mkBuf(MAX_PREFILL_BATCH * Q);
      this.gateBuf = mkBuf(MAX_PREFILL_BATCH * I);
      this.upBuf = mkBuf(MAX_PREFILL_BATCH * I);
      this.logitsBuf = mkBuf(cfg.vocab_size);
      this.kCache = mkBuf(cfg.num_hidden_layers * cfg.num_key_value_heads * maxSeq * headDim);
      this.vCache = mkBuf(cfg.num_hidden_layers * cfg.num_key_value_heads * maxSeq * headDim);
      this.argIdxBuf = mkBuf(256);
      this.argValBuf = mkBuf(256);
      this.readIdxBuf = track(device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
      this.readValBuf = track(device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));

      const normU = mkUniform([H, 0, 0, 0], [[1, cfg.rms_norm_eps]]);
      const qHeadNormU = hasQkNorm ? mkUniform([headDim, cfg.num_attention_heads, 0, 0], [[2, cfg.rms_norm_eps]]) : null;
      const kHeadNormU = hasQkNorm ? mkUniform([headDim, cfg.num_key_value_heads, 0, 0], [[2, cfg.rms_norm_eps]]) : null;
      const siluU = mkUniform([I, 0, 0, 0]);
      const mvQ = mkUniform([Q, H, H / 64, 0]);
      const mvKV = mkUniform([KV, H, H / 64, 0]);
      const mvO = mkUniform([H, Q, Q / 64, 1]);
      const mvGateUp = mkUniform([I, H, H / 64, 0]);
      const mvDown = mkUniform([H, I, I / 64, 1]);
      const mvHead = mkUniform([cfg.vocab_size, H, H / 64, 0]);
      const uMm8Q = mkUniform([Q, H, H / 64, 0, MAX_PREFILL_BATCH, 0, 0, 0]);
      const uMm8KV = mkUniform([KV, H, H / 64, 0, MAX_PREFILL_BATCH, 0, 0, 0]);
      const uMm8O = mkUniform([H, Q, Q / 64, 1, MAX_PREFILL_BATCH, 0, 0, 0]);
      const uMm8GateUp = mkUniform([I, H, H / 64, 0, MAX_PREFILL_BATCH, 0, 0, 0]);
      const uMm8Down = mkUniform([H, I, I / 64, 1, MAX_PREFILL_BATCH, 0, 0, 0]);
      const uSilu8 = mkUniform([MAX_PREFILL_BATCH * I, 0, 0, 0]);
      const argU = mkUniform([cfg.vocab_size, 0, 0, 0]);

      this.embed = loadQuant("model.embed_tokens", cfg.vocab_size, H);
      this.finalLn = loadF16Norm("model.norm.weight", H);
      this.bgSiluMul = mkBg(this.pSiluMul, [siluU, this.gateBuf, this.upBuf]);
      this.bgSiluBatch8 = mkBg(this.pSiluMul, [uSilu8, this.gateBuf, this.upBuf]);
      this.bgFinalLn = mkBg(this.pNorm, [normU, this.xBuf, this.finalLn, this.hBuf]);
      this.bgLmHead = mkBg(mvPipe(this.embed), [mvHead, this.hBuf, this.embed.qw, this.embed.sb, this.logitsBuf]);
      this.bgArgmax = mkBg(this.pArgmax, [argU, this.logitsBuf, this.argIdxBuf, this.argValBuf]);

      this.layers = [];
      for (let i = 0; i < cfg.num_hidden_layers; i++) {
        const pfx = `model.layers.${i}`;
        const inLn = loadF16Norm(`${pfx}.input_layernorm.weight`, H);
        const q = loadQuant(`${pfx}.self_attn.q_proj`, Q, H);
        const k = loadQuant(`${pfx}.self_attn.k_proj`, KV, H);
        const v = loadQuant(`${pfx}.self_attn.v_proj`, KV, H);
        const o = loadQuant(`${pfx}.self_attn.o_proj`, H, Q);
        const qNorm = hasQkNorm ? loadF16Norm(`${pfx}.self_attn.q_norm.weight`, headDim) : undefined;
        const kNorm = hasQkNorm ? loadF16Norm(`${pfx}.self_attn.k_norm.weight`, headDim) : undefined;
        const postLn = loadF16Norm(`${pfx}.post_attention_layernorm.weight`, H);
        const gate = loadQuant(`${pfx}.mlp.gate_proj`, I, H);
        const up = loadQuant(`${pfx}.mlp.up_proj`, I, H);
        const down = loadQuant(`${pfx}.mlp.down_proj`, H, I);
        this.layers.push({
          inLn, q, k, v, o, qNorm, kNorm, postLn, gate, up, down,
          bgInLn: mkBg(this.pNorm, [normU, this.xBuf, inLn, this.hBuf]),
          bgQ: mkBg(mvPipe(q), [mvQ, this.hBuf, q.qw, q.sb, this.qBuf]),
          bgK: mkBg(mvPipe(k), [mvKV, this.hBuf, k.qw, k.sb, this.kBuf]),
          bgV: mkBg(mvPipe(v), [mvKV, this.hBuf, v.qw, v.sb, this.vBuf]),
          bgQNorm: qNorm && qHeadNormU ? mkBg(this.pHeadNorm, [qHeadNormU, this.qBuf, qNorm]) : undefined,
          bgKNorm: kNorm && kHeadNormU ? mkBg(this.pHeadNorm, [kHeadNormU, this.kBuf, kNorm]) : undefined,
          bgO: mkBg(mvPipe(o), [mvO, this.attnOutBuf, o.qw, o.sb, this.xBuf]),
          bgPostLn: mkBg(this.pNorm, [normU, this.xBuf, postLn, this.hBuf]),
          bgGate: mkBg(mvPipe(gate), [mvGateUp, this.hBuf, gate.qw, gate.sb, this.gateBuf]),
          bgUp: mkBg(mvPipe(up), [mvGateUp, this.hBuf, up.qw, up.sb, this.upBuf]),
          bgDown: mkBg(mvPipe(down), [mvDown, this.gateBuf, down.qw, down.sb, this.xBuf]),
          bgBatchQ: mkBg(mmPipe(q), [uMm8Q, this.hBuf, q.qw, q.sb, this.qBuf]),
          bgBatchK: mkBg(mmPipe(k), [uMm8KV, this.hBuf, k.qw, k.sb, this.kBuf]),
          bgBatchV: mkBg(mmPipe(v), [uMm8KV, this.hBuf, v.qw, v.sb, this.vBuf]),
          bgBatchO: mkBg(mmPipe(o), [uMm8O, this.attnOutBuf, o.qw, o.sb, this.xBuf]),
          bgBatchGate: mkBg(mmPipe(gate), [uMm8GateUp, this.hBuf, gate.qw, gate.sb, this.gateBuf]),
          bgBatchUp: mkBg(mmPipe(up), [uMm8GateUp, this.hBuf, up.qw, up.sb, this.upBuf]),
          bgBatchDown: mkBg(mmPipe(down), [uMm8Down, this.gateBuf, down.qw, down.sb, this.xBuf]),
        });
      }
      const attnBits = this.layers[0]?.q.bits ?? 4;
      const mlpBits = this.layers[0]?.gate.bits ?? attnBits;
      this.quantMode =
        attnBits === mlpBits && this.embed.bits === attnBits
          ? `q${attnBits}g64`
          : attnBits === mlpBits
            ? `q${attnBits}g64_q${this.embed.bits}emb`
            : `q${mlpBits}mlp_q${attnBits}attn_q${this.embed.bits}emb`;
    } catch (err) {
      this.destroy();
      throw err;
    }
  }

  static async create(
    device: GPUDevice,
    weightsBuf: ArrayBuffer | ArrayBuffer[],
    cfg: SmolLM2Config,
    tokenizerJson: TokenizerJsonInput,
    maxSeq = 512,
  ): Promise<WebGPUBridgeEngine> {
    const tensors = Array.isArray(weightsBuf)
      ? parseSafetensorsShards(weightsBuf)
      : parseSafetensors(weightsBuf);
    const tok = new ByteLevelTokenizer(tokenizerJson);
    return new WebGPUBridgeEngine(device, cfg, tok, tensors, maxSeq);
  }

  private async runTokenBatch(tokens: { tokenId: number; pos: number }[], computeLogitsOnLast: boolean): Promise<number> {
    const d = this.device;
    const c = this.cfg;
    const headDim = c.head_dim!;
    const ropeTheta = c.rope_parameters?.rope_theta ?? c.rope_theta ?? 100000.0;
    const scale = 1.0 / Math.sqrt(headDim);
    const H = c.hidden_size;
    const I = c.intermediate_size;
    const Q = c.num_attention_heads * headDim;
    const KV = c.num_key_value_heads * headDim;

    const temps: GPUBuffer[] = [];
    const U = (u32Vals: number[], f32Ovr: [number, number][] = []): GPUBuffer => {
      const ab = new ArrayBuffer(Math.max(16, u32Vals.length * 4));
      const u = new Uint32Array(ab);
      const f = new Float32Array(ab);
      for (let i = 0; i < u32Vals.length; i++) u[i] = u32Vals[i]!;
      for (const [idx, val] of f32Ovr) f[idx] = val;
      const b = d.createBuffer({ size: ab.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      temps.push(b);
      d.queue.writeBuffer(b, 0, ab);
      return b;
    };

    try {
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();

      const runBg = (pipe: GPUComputePipeline, bg: GPUBindGroup, wgX: number, wgY = 1) => {
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgX, wgY, 1);
      };
      const runMatBg = (pipe: GPUComputePipeline, bg: GPUBindGroup, rows: number) => {
        if (rows <= 65535) {
          runBg(pipe, bg, rows, 1);
        } else {
          const wgX = 32768;
          runBg(pipe, bg, wgX, Math.ceil(rows / wgX));
        }
      };
      const dispatchDyn = (pipe: GPUComputePipeline, bufs: GPUBuffer[], wgX: number, wgY = 1) => {
        const bg = d.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        runBg(pipe, bg, wgX, wgY);
      };
      const dispatchMatDyn = (pipe: GPUComputePipeline, bufs: GPUBuffer[], rows: number) => {
        const bg = d.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        runMatBg(pipe, bg, rows);
      };

      const matvecPipe = (m: QuantGpuMat) => (m.bits === 8 ? this.pMatvecQ8 : this.pMatvecQ4);
      const matmulPipe = (m: QuantGpuMat) => (m.bits === 8 ? this.pMatmulQ8 : this.pMatmulQ4);
      const embedPipe = this.embed.bits === 8 ? this.pEmbedQ8 : this.pEmbedQ4;
      const ropeWg = Math.ceil(((c.num_attention_heads + c.num_key_value_heads) * (headDim / 2)) / 64);
      const embedWg = Math.ceil(H / 64);

      for (let chunkStart = 0; chunkStart < tokens.length; ) {
        const posStart = tokens[chunkStart]!.pos;
        let chunkEnd = chunkStart + 1;
        while (
          chunkEnd < tokens.length &&
          chunkEnd - chunkStart < MAX_PREFILL_BATCH &&
          tokens[chunkEnd]!.pos === posStart + (chunkEnd - chunkStart)
        ) {
          chunkEnd++;
        }
        const batch = chunkEnd - chunkStart;
        const isLastChunk = chunkEnd === tokens.length;
        const computeLogits = computeLogitsOnLast && isLastChunk;

        const embWords = new Array<number>(12).fill(0);
        embWords[0] = H;
        embWords[1] = H / 64;
        embWords[2] = batch;
        embWords[3] = 0;
        for (let b = 0; b < batch; b++) {
          embWords[4 + b] = tokens[chunkStart + b]!.tokenId;
        }
        dispatchDyn(embedPipe, [U(embWords), this.embed.qw, this.embed.sb, this.xBuf], embedWg, batch);

        // For partial chunks (2 <= batch < MAX_PREFILL_BATCH), allocate one shared set of 6 uniforms per chunk.
        const isPartialBatch = batch > 1 && batch < MAX_PREFILL_BATCH;
        const uPQ = isPartialBatch ? U([Q, H, H / 64, 0, batch, 0, 0, 0]) : null;
        const uPKV = isPartialBatch ? U([KV, H, H / 64, 0, batch, 0, 0, 0]) : null;
        const uPO = isPartialBatch ? U([H, Q, Q / 64, 1, batch, 0, 0, 0]) : null;
        const uPGU = isPartialBatch ? U([I, H, H / 64, 0, batch, 0, 0, 0]) : null;
        const uPD = isPartialBatch ? U([H, I, I / 64, 1, batch, 0, 0, 0]) : null;
        const uPSilu = isPartialBatch ? U([batch * I, 0, 0, 0]) : null;
        const bgPSilu = uPSilu
          ? d.createBindGroup({
              layout: this.pSiluMul.getBindGroupLayout(0),
              entries: [uPSilu, this.gateBuf, this.upBuf].map((buffer, binding) => ({ binding, resource: { buffer } })),
            })
          : null;

        const siluWg = Math.ceil((batch * I) / 64);
        for (let i = 0; i < c.num_hidden_layers; i++) {
          const L = this.layers[i]!;
          runBg(this.pNorm, L.bgInLn, batch, 1);
          if (batch === 1) {
            runMatBg(matvecPipe(L.q), L.bgQ, L.q.rows);
            runMatBg(matvecPipe(L.k), L.bgK, L.k.rows);
            runMatBg(matvecPipe(L.v), L.bgV, L.v.rows);
          } else if (batch === MAX_PREFILL_BATCH) {
            runMatBg(matmulPipe(L.q), L.bgBatchQ, L.q.rows);
            runMatBg(matmulPipe(L.k), L.bgBatchK, L.k.rows);
            runMatBg(matmulPipe(L.v), L.bgBatchV, L.v.rows);
          } else {
            dispatchMatDyn(matmulPipe(L.q), [uPQ!, this.hBuf, L.q.qw, L.q.sb, this.qBuf], L.q.rows);
            dispatchMatDyn(matmulPipe(L.k), [uPKV!, this.hBuf, L.k.qw, L.k.sb, this.kBuf], L.k.rows);
            dispatchMatDyn(matmulPipe(L.v), [uPKV!, this.hBuf, L.v.qw, L.v.sb, this.vBuf], L.v.rows);
          }
          if (L.bgQNorm) runBg(this.pHeadNorm, L.bgQNorm, c.num_attention_heads, batch);
          if (L.bgKNorm) runBg(this.pHeadNorm, L.bgKNorm, c.num_key_value_heads, batch);

          const ropeU = U([posStart, c.num_attention_heads, c.num_key_value_heads, headDim, this.maxSeq, i, 0, batch], [[6, ropeTheta]]);
          dispatchDyn(this.pRopeKv, [ropeU, this.qBuf, this.kBuf, this.vBuf, this.kCache, this.vCache], ropeWg, batch);

          const attnU = U([posStart + 1, c.num_attention_heads, c.num_key_value_heads, headDim, this.maxSeq, i, 0, batch], [[6, scale]]);
          dispatchDyn(this.pAttn, [attnU, this.qBuf, this.kCache, this.vCache, this.attnOutBuf], c.num_attention_heads, batch);

          if (batch === 1) {
            runMatBg(matvecPipe(L.o), L.bgO, L.o.rows);
          } else if (batch === MAX_PREFILL_BATCH) {
            runMatBg(matmulPipe(L.o), L.bgBatchO, L.o.rows);
          } else {
            dispatchMatDyn(matmulPipe(L.o), [uPO!, this.attnOutBuf, L.o.qw, L.o.sb, this.xBuf], L.o.rows);
          }
          runBg(this.pNorm, L.bgPostLn, batch, 1);
          if (batch === 1) {
            runMatBg(matvecPipe(L.gate), L.bgGate, L.gate.rows);
            runMatBg(matvecPipe(L.up), L.bgUp, L.up.rows);
            runBg(this.pSiluMul, this.bgSiluMul, siluWg, 1);
            runMatBg(matvecPipe(L.down), L.bgDown, L.down.rows);
          } else if (batch === MAX_PREFILL_BATCH) {
            runMatBg(matmulPipe(L.gate), L.bgBatchGate, L.gate.rows);
            runMatBg(matmulPipe(L.up), L.bgBatchUp, L.up.rows);
            runBg(this.pSiluMul, this.bgSiluBatch8, siluWg, 1);
            runMatBg(matmulPipe(L.down), L.bgBatchDown, L.down.rows);
          } else {
            dispatchMatDyn(matmulPipe(L.gate), [uPGU!, this.hBuf, L.gate.qw, L.gate.sb, this.gateBuf], L.gate.rows);
            dispatchMatDyn(matmulPipe(L.up), [uPGU!, this.hBuf, L.up.qw, L.up.sb, this.upBuf], L.up.rows);
            runBg(this.pSiluMul, bgPSilu!, siluWg, 1);
            dispatchMatDyn(matmulPipe(L.down), [uPD!, this.gateBuf, L.down.qw, L.down.sb, this.xBuf], L.down.rows);
          }
        }

        if (computeLogits) {
          if (batch === 1) {
            runBg(this.pNorm, this.bgFinalLn, 1, 1);
          } else {
            const lastNormU = U([H, 0, batch - 1, 0], [[1, c.rms_norm_eps]]);
            dispatchDyn(this.pNorm, [lastNormU, this.xBuf, this.finalLn, this.hBuf], 1, 1);
          }
          runMatBg(matvecPipe(this.embed), this.bgLmHead, c.vocab_size);
          runBg(this.pArgmax, this.bgArgmax, 256, 1);
        }
        chunkStart = chunkEnd;
      }
      pass.end();

      if (computeLogitsOnLast) {
        enc.copyBufferToBuffer(this.argIdxBuf, 0, this.readIdxBuf, 0, 256 * 4);
        enc.copyBufferToBuffer(this.argValBuf, 0, this.readValBuf, 0, 256 * 4);
      }
      d.queue.submit([enc.finish()]);

      let bestTok = c.eos_token_id;
      if (computeLogitsOnLast) {
        const pIdx = this.readIdxBuf.mapAsync(GPUMapMode.READ);
        const pVal = this.readValBuf.mapAsync(GPUMapMode.READ);
        // Suppress unhandled rejection if one rejects and finally cancels the sibling via unmap().
        pIdx.catch(() => {});
        pVal.catch(() => {});
        await Promise.all([pIdx, pVal]);
        const idxs = new Uint32Array(this.readIdxBuf.getMappedRange());
        const vals = new Float32Array(this.readValBuf.getMappedRange());
        let bestV = -Infinity;
        for (let i = 0; i < 256; i++) {
          if (vals[i]! > bestV) {
            bestV = vals[i]!;
            bestTok = idxs[i]!;
          }
        }
      } else {
        await d.queue.onSubmittedWorkDone();
      }
      return bestTok;
    } finally {
      for (const b of [this.readIdxBuf, this.readValBuf]) {
        if ((b as GPUBuffer & { mapState?: string }).mapState !== "unmapped") {
          try {
            b.unmap();
          } catch {
            // Ignore unmap errors on destroyed/lost device
          }
        }
      }
      for (const b of temps) {
        try {
          b.destroy();
        } catch {
          // Ignore already-destroyed temporary uniform buffer
        }
      }
    }
  }

  resetKvCache(): void {
    this.cachedKvIds = [];
  }

  destroy(): void {
    if (this.destroyed) return;
    if (this.busy) {
      this.pendingDestroy = true;
      return;
    }
    this.destroyed = true;
    this.pendingDestroy = false;
    this.cachedKvIds = [];
    for (const b of this.ownedBuffers) {
      try {
        b.destroy();
      } catch {
        // Ignore already-destroyed buffers on shutdown
      }
    }
    this.ownedBuffers.length = 0;
  }

  async generateGreedy(
    prompt: string,
    maxNewTokens = 44,
    abortSignal?: { aborted: boolean },
  ): Promise<GenerateGreedyResult> {
    if (this.destroyed || this.pendingDestroy) {
      throw makeAbortError("WebGPUBridgeEngine has been destroyed");
    }
    if (abortSignal?.aborted) {
      throw makeAbortError("WebGPUBridgeEngine.generateGreedy aborted before prefill");
    }
    if (this.busy) {
      throw new Error("WebGPUBridgeEngine.generateGreedy does not allow concurrent invocations");
    }
    if (!Number.isInteger(maxNewTokens) || maxNewTokens < 0) {
      throw new Error(`Invalid maxNewTokens=${maxNewTokens}: expected non-negative integer`);
    }
    const promptIds = this.tok.encode(prompt);
    if (promptIds.length === 0) {
      throw new Error("Prompt encoded to 0 tokens");
    }
    if (promptIds.length >= this.maxSeq) {
      throw new Error(`Prompt length ${promptIds.length} exceeds maxSeq=${this.maxSeq}`);
    }
    for (const id of promptIds) {
      if (!Number.isInteger(id) || id < 0 || id >= this.cfg.vocab_size) {
        throw new Error(`Prompt token ID ${id} out of range [0, ${this.cfg.vocab_size})`);
      }
    }

    const checkCancelled = (stage: string): void => {
      if (this.pendingDestroy || this.destroyed) {
        throw makeAbortError(`WebGPUBridgeEngine destroyed during ${stage}`);
      }
      if (abortSignal?.aborted) {
        throw makeAbortError(`WebGPUBridgeEngine.generateGreedy aborted during ${stage}`);
      }
    };

    const t0 = performance.now();
    this.busy = true;
    try {
      // Bit-exact causal KV prefix reuse (skips shared system prompt + shared turns automatically!)
      let commonLen = 0;
      const maxCommon = Math.min(this.cachedKvIds.length, promptIds.length - 1);
      while (commonLen < maxCommon && this.cachedKvIds[commonLen] === promptIds[commonLen]) {
        commonLen++;
      }
      const prefillBatch: { tokenId: number; pos: number }[] = [];
      for (let pos = commonLen; pos < promptIds.length; pos++) {
        prefillBatch.push({ tokenId: promptIds[pos]!, pos });
      }
      let nextTok = await this.runTokenBatch(prefillBatch, true);
      checkCancelled("prefill");
      const prefillMs = performance.now() - t0;

      const outIds: number[] = [];
      const newCached = promptIds.slice();
      let pos = promptIds.length;
      let stopReason: GenerateStopReason =
        nextTok === this.cfg.eos_token_id ? "eos" : "max_tokens";

      for (let step = 0; step < maxNewTokens; step++) {
        if (nextTok === this.cfg.eos_token_id) {
          stopReason = "eos";
          break;
        }
        if (pos >= this.maxSeq) {
          stopReason = "max_seq";
          break;
        }
        const tokToRun = nextTok;
        outIds.push(tokToRun);
        nextTok = await this.runTokenBatch([{ tokenId: tokToRun, pos: pos++ }], true);
        checkCancelled(step + 1 === maxNewTokens ? "final_budget_token" : "decode");
        newCached.push(tokToRun);
        if (nextTok === this.cfg.eos_token_id) {
          stopReason = "eos";
          break;
        }
        if (step + 1 === maxNewTokens) {
          stopReason = "max_tokens";
        }
      }
      checkCancelled("completion");
      this.cachedKvIds = newCached;
      const totalMs = performance.now() - t0;
      return {
        text: this.tok.decode(outIds, true).trim(),
        tokenIds: outIds,
        prefillMs: +prefillMs.toFixed(2),
        totalMs: +totalMs.toFixed(2),
        stopReason,
        truncated: stopReason !== "eos",
      };
    } catch (err) {
      this.cachedKvIds = [];
      throw err;
    } finally {
      this.busy = false;
      if (this.pendingDestroy) this.destroy();
    }
  }
}
