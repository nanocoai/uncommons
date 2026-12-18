// SPDX-License-Identifier: Apache-2.0
// Adapted from blixt/phonon (Copyright 2026 Blixt, rev 36e7e5ef).
// Uncommons changes: codec kernels only, one unnormalized Mimi v18 frame at a time.
// WGSL for the WebGPU backend (mimi-gpu.ts): one kernel per op of graph.ts. The weights are one blob
// read as plain u32 words: vectors and small matrices are f16 pairs, the large matrices int8 with
// one f16 scale per Q8_GROUP weights (checkpoint.ts), so no shader needs 16-bit types. The codec
// key and value cache is f32. Each generator returns the shader for one
// configuration, so loops and branches on its constants fold away. Every kernel touches all of
// its bindings (`_ = &x;`) and declares them all, because mimi-gpu.ts builds each pipeline's layout
// from those declarations.
import { Q8_GROUP, STATE, type Act, type Cache, type ConvShape, type Gate, type Residual } from "./graph.ts";
export { STATE };
/** Each kernel's uniform fields, in order: its WGSL struct and the values mimi-gpu.ts writes. */
export const UNIFORMS = {
  layernorm: ["go", "bo"],
  rows: ["rows", "pos0"],
  upsample: ["T", "wo", "wso"],
  shiftRows: ["T"],
  gemm: ["M", "yo", "ro", "rows", "wo", "bo", "wso"],
  gemmReduce: ["rows", "yo", "ro", "stride", "bo"],
} as const;
export type Fields = readonly string[];
/** The WGSL struct `P` of `fields`, u32 unless `types` says, padded to whole vec4s. */
function struct(fields: Fields, types: Record<string, string> = {}): string {
  const pad = Array.from({ length: (4 - (fields.length % 4)) % 4 }, (_, i) => `p${i}`);
  return `struct P { ${[...fields, ...pad].map((f) => `${f}: ${types[f] ?? "u32"}`).join(", ")} }`;
}
export interface GemmOptions {
  K: number;
  N: number;
  act?: Act;
  bias?: boolean;
  res?: Residual;
  load?: "linear" | "conv" | "convT";
  conv?: ConvShape | null;
  splits?: number;
  /** int8 weights, else f16. */
  q8: boolean;
  gate: Gate;
}
const { frame: FRAME, end: END, chunk: CHUNK } = STATE;
const GATES: Record<Gate, string> = {
  none: "",
  step: `if (st[${END}] != 0u && st[${FRAME}] >= st[${END}]) { return; }`,
  chunk: `if (st[${END}] != 0u && st[${CHUNK}] / 16u >= st[${END}]) { return; }`,
  text: "",
};

/** The blob's f16 values: one by half index, or four from a half index that is a multiple of 4. */
const BLOB = `
fn hf(i: u32) -> f32 { let f = unpack2x16float(wv[i >> 3u][(i >> 1u) & 3u]); return select(f.x, f.y, (i & 1u) == 1u); }
fn h4(i: u32) -> vec4<f32> { let q = wv[i >> 3u]; return select(vec4<f32>(unpack2x16float(q.x), unpack2x16float(q.y)), vec4<f32>(unpack2x16float(q.z), unpack2x16float(q.w)), (i & 4u) != 0u); }`;
/** Element e of an int8 tensor at word `o` with scales at half `so`. */
const int8At = (o: string, so: string, e: string) =>
  `(f32(unpack4xI8(wv[(${o}) / 4u + (${e}) / 16u][((${e}) / 4u) % 4u])[(${e}) % 4u]) * hf(${so} + (${e}) / ${Q8_GROUP}u))`;

const ACT = `
fn gelu(v: f32) -> f32 {
  // erf via Abramowitz-Stegun 7.1.26 is too coarse; use a high-precision rational erf.
  let z = v * 0.70710678118654752;
  let a = abs(z);
  let t = 1.0 / (1.0 + 0.5 * a);
  let r = t * exp(-a * a - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  let erfz = select(r - 1.0, 1.0 - r, z >= 0.0);
  return 0.5 * v * (1.0 + erfz);
}
fn silu(v: f32) -> f32 { return v / (1.0 + exp(-v)); }`;

function actCall(act: Act, v: string): string {
  if (act === "gelu") return `gelu(${v})`;
  if (act === "silu") return `silu(${v})`;
  return v;
}

/** The epilogue's residual, for output index `o` and residual index `ri`. */
function residual(res: Residual, ri: string): string {
  return {
    none: "",
    add: `v = r[${ri}] + v;`,
    add_y: "v = y[o] + v;",
    gate: `v = r[${ri}] + gv[p.go + n] * v;`,
    gate_y: "v = y[o] + gv[p.go + n] * v;",
    vec: "v = v + hf(p.vo + n);",
  }[res];
}

/** LayerNorm over 512 channels per row (one workgroup each), with its affine weights. */
export function layernorm({ eps, gate }: { eps: string; gate: Gate }): string {
  return `
${struct(UNIFORMS.layernorm)}
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> wv: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> p: P;
@group(0) @binding(4) var<storage, read> st: array<u32>;
var<workgroup> red: array<f32, 128>;
${BLOB}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  _ = &x; _ = &y; _ = &wv; _ = &st;
  ${GATES[gate]}
  let base = wid.x * 512u;
  var v: array<f32, 4>;
  var s = 0.0;
  for (var i = 0u; i < 4u; i++) { v[i] = x[base + li + i * 128u]; s += v[i]; }
  red[li] = s; workgroupBarrier();
  for (var k = 64u; k > 0u; k >>= 1u) { if (li < k) { red[li] += red[li + k]; } workgroupBarrier(); }
  let mean = red[0] / 512.0;
  workgroupBarrier();
  var q = 0.0;
  for (var i = 0u; i < 4u; i++) { let d = v[i] - mean; q += d * d; }
  red[li] = q; workgroupBarrier();
  for (var k = 64u; k > 0u; k >>= 1u) { if (li < k) { red[li] += red[li + k]; } workgroupBarrier(); }
  let inv = inverseSqrt(red[0] / 512.0 + ${eps});
  for (var i = 0u; i < 4u; i++) {
    let c = li + i * 128u;
    y[base + c] = (v[i] - mean) * inv * hf(p.go + c) + hf(p.bo + c);
  }
}`;
}

/** The parts of a transformer kernel its cache decides. */
function cacheParts(cache: Cache) {
  const codec = cache.kind === "codec";
  return {
    kv16: !codec,
    /** Row 0's position past `pos0`. */
    at: codec ? `st[${CHUNK}]` : "0u",
    gate: GATES[codec ? "chunk" : "none"],
    slot: (e: string) => (codec ? `((${e}) % ${cache.ring}u)` : `(${e})`),
    window: codec ? cache.window : 0,
  };
}

/** RoPE on q and k of `rows` rows, writing q to qb and k, v to the cache at their positions
 *  (row m at pos0 + m, past the cache's own position). */
export function ropeKV({ theta, cache }: { theta: string; cache: Cache }): string {
  const { kv16, at, gate, slot: slotOf } = cacheParts(cache);
  const slot = slotOf("pos");
  // Each thread rotates two adjacent dims, so an f16 cache gets whole words.
  const store = kv16
    ? `let kw = (${slot} * 512u + h * 64u) / 2u + t;
  kc[kw] = pack2x16float(vec2<f32>(rot(base + 512u, d0, c0, s0), rot(base + 512u, d1, c1, s1)));
  vc[kw] = pack2x16float(vec2<f32>(qkv[base + 1024u + d0], qkv[base + 1024u + d1]));`
    : `let kb = ${slot} * 512u + h * 64u;
  kc[kb + d0] = rot(base + 512u, d0, c0, s0); kc[kb + d1] = rot(base + 512u, d1, c1, s1);
  vc[kb + d0] = qkv[base + 1024u + d0]; vc[kb + d1] = qkv[base + 1024u + d1];`;
  return `
${struct(UNIFORMS.rows)}
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> qb: array<f32>;
@group(0) @binding(2) var<storage, read_write> kc: array<${kv16 ? "u32" : "f32"}>;
@group(0) @binding(3) var<storage, read_write> vc: array<${kv16 ? "u32" : "f32"}>;
@group(0) @binding(4) var<storage, read> st: array<u32>;
@group(0) @binding(5) var<uniform> p: P;
fn rot(base: u32, d: u32, c: f32, s: f32) -> f32 {
  if (d < 32u) { return qkv[base + d] * c - qkv[base + d + 32u] * s; }
  return qkv[base + d] * c + qkv[base + d - 32u] * s;
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  _ = &qkv; _ = &qb; _ = &kc; _ = &vc; _ = &st;
  ${gate}
  let t = gid.x % 32u;
  let h = (gid.x / 32u) % 8u;
  let m = gid.x / 256u;
  if (m >= p.rows) { return; }
  let pos = p.pos0 + ${at} + m;
  let base = m * 1536u + h * 64u;
  let d0 = 2u * t; let d1 = d0 + 1u;
  let a0 = f32(pos) * pow(${theta}, -f32(d0 % 32u) / 32.0);
  let a1 = f32(pos) * pow(${theta}, -f32(d1 % 32u) / 32.0);
  let c0 = cos(a0); let s0 = sin(a0); let c1 = cos(a1); let s1 = sin(a1);
  qb[m * 512u + h * 64u + d0] = rot(base, d0, c0, s0);
  qb[m * 512u + h * 64u + d1] = rot(base, d1, c1, s1);
  ${store}
}`;
}

/** Causal (optionally windowed) attention for many query rows, flash style: a workgroup takes
 *  16 query rows of one head and walks the keys in tiles of 16 through shared memory with an
 *  online softmax, so each key is read once per 16 rows. Thread (r, c): row r, key c for the
 *  scores and dims 4c..4c+3 for the output. */
export function attention({ cache }: { cache: Cache }): string {
  const { kv16, at, gate, slot, window } = cacheParts(cache);
  const kT = kv16 ? "vec2<u32>" : "vec4<f32>";
  const rd = (b: string, i: string) => (kv16 ? `kv(${b}[${i}])` : `${b}[${i}]`);
  return `
${struct(UNIFORMS.rows)}
@group(0) @binding(0) var<storage, read> qb: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> kc: array<${kT}>;
@group(0) @binding(2) var<storage, read> vc: array<${kT}>;
@group(0) @binding(3) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> st: array<u32>;
@group(0) @binding(5) var<uniform> p: P;
var<workgroup> qs: array<array<vec4<f32>, 16>, 16>;
var<workgroup> ks: array<array<vec4<f32>, 16>, 16>;
var<workgroup> vs: array<array<vec4<f32>, 16>, 16>;
var<workgroup> sc: array<array<f32, 17>, 16>;
fn kv(u: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(u.x), unpack2x16float(u.y)); }
fn lo(pos: u32) -> u32 { return ${window ? `select(0u, pos + 1u - ${window}u, pos + 1u > ${window}u)` : "0u"}; }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  _ = &qb; _ = &kc; _ = &vc; _ = &o; _ = &st;
  ${gate}
  let h = wid.y; let m0 = wid.x * 16u;
  let r = li / 16u; let c = li % 16u;
  let m = m0 + r;
  let last = min(m0 + 15u, p.rows - 1u);
  let base = p.pos0 + ${at};
  let pos = base + m;
  let rowOk = m < p.rows;
  let mylo = lo(pos);
  qs[r][c] = select(vec4<f32>(0.0), qb[m * 128u + h * 16u + c] * 0.125, rowOk);
  var mx = -1e30; var l = 0.0; var acc = vec4<f32>(0.0);
  let k0 = lo(base + m0); let k1 = base + last + 1u;   // keys [k0, k1) cover the 16 rows
  for (var t = k0; t < k1; t += 16u) {
    workgroupBarrier();
    let kp = t + r;   // this thread loads key t + r, dims 4c..4c+3
    if (kp < k1) {
      let s = ${slot("kp")} * 128u + h * 16u + c;
      ks[r][c] = ${rd("kc", "s")}; vs[r][c] = ${rd("vc", "s")};
    } else { ks[r][c] = vec4<f32>(0.0); vs[r][c] = vec4<f32>(0.0); }
    workgroupBarrier();
    var d = 0.0;
    for (var e = 0u; e < 16u; e++) { d += dot(qs[r][e], ks[c][e]); }
    let kc2 = t + c;
    sc[r][c] = select(-1e30, d, rowOk && kc2 <= pos && kc2 >= mylo && kc2 < k1);
    workgroupBarrier();
    var tm = mx;
    for (var j = 0u; j < 16u; j++) { tm = max(tm, sc[r][j]); }
    let scale = exp(mx - tm);
    l *= scale; acc *= scale;
    for (var j = 0u; j < 16u; j++) {
      let s = sc[r][j];
      let pj = select(0.0, exp(s - tm), s > -1e29);
      l += pj; acc += pj * vs[j][c];
    }
    mx = tm;
  }
  if (rowOk) { o[m * 128u + h * 16u + c] = acc / l; }
}`;
}

/** Codec input: run the folded latent_proj + depthwise upsample (int8),
 *  for the chunk starting at the state's codec position (200 Hz). */
export function upsample(): string {
  return `
${struct(UNIFORMS.upsample)}
@group(0) @binding(0) var<storage, read> lats: array<f32>;
@group(0) @binding(1) var<storage, read> wv: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@group(0) @binding(4) var<storage, read> st: array<u32>;
${BLOB}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  _ = &lats; _ = &wv; _ = &y; _ = &st;
  ${GATES.chunk}
  let c = gid.x % 512u; let tl = gid.x / 512u;
  if (tl >= p.T) { return; }
  let t = st[${CHUNK}] + tl; let ph = t % 16u; let q = t / 16u;
  var acc = 0.0;
  for (var j = 0u; j < 2u; j++) {
    if (q < j) { continue; }
    let src = (q - j) & 1u;
    for (var i = 0u; i < 32u; i++) {
      let v = lats[src * 32u + i];
      acc += ${int8At("p.wo", "p.wso", "((c * 16u + ph) * 2u + j) * 32u + i")} * v;
    }
  }
  y[tl * 512u + c] = acc;
}`;
}

/** Moves every stage's left context to its front in one dispatch. Stages are independent;
 *  each source starts after its destination, so no invocation can overwrite another's input. */
export function shiftRows(stages: { ctx: number; rate: number; ch: number }[]): string {
  let offset = 0;
  const copies = stages.map(({ ctx, rate, ch }, i) => {
    const start = offset;
    offset += ctx * ch;
    return `if (gid.x < ${offset}u) {
    let j = gid.x - ${start}u;
    b${i}[j] = b${i}[p.T * ${rate * ch}u + j];
    return;
  }`;
  });
  return `
${struct(UNIFORMS.shiftRows)}
${stages.map((_, i) => `@group(0) @binding(${i}) var<storage, read_write> b${i}: array<f32>;`).join("\n")}
@group(0) @binding(${stages.length}) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${stages.map((_, i) => `_ = &b${i};`).join(" ")}
  ${copies.join("\n  ")}
}`;
}

/** GEMM: 64x64 tiles, K in steps of 32, optional split-K. With splits > 1 it writes raw
 *  partial sums, and gemmReduce finishes them. A convolution reads its input stage from row 0,
 *  where its (k - 1) * dil rows of left context begin; a transposed one has one row of context
 *  and runs one GEMM per output phase. Each thread loads one 16-byte word of weights per K step
 *  (8 f16, or 16 int8 for half the threads). */
export function gemm({
  K,
  N,
  act = "none",
  bias = false,
  res = "none",
  load = "linear",
  conv = null,
  splits = 1,
  q8,
  gate,
}: GemmOptions): string {
  const isT = load === "convT";
  const shape: Required<ConvShape> = { cin: 0, k: 1, dil: 1, elu: false, stride: 1, ...conv };
  const stride = isT ? shape.stride : 1;
  const cin = shape.cin;
  const elu4 = (v: string) => `select(exp(${v}) - vec4<f32>(1.0), ${v}, ${v} > vec4<f32>(0.0))`;
  const row =
    load === "linear"
      ? `m * ${K}u + k`
      : load === "conv"
        ? `(m + (k / ${cin}u) * ${shape.dil}u) * ${cin}u + k % ${cin}u`
        : `(m + 1u - k / ${cin}u) * ${cin}u + k % ${cin}u`;
  const aLoad = `fn loadA(m: u32, k: u32) -> vec4<f32> {
  if (m >= p.M) { return vec4<f32>(0.0); }
  let v = x[(${row}) / 4u];
  return ${shape.elu && load !== "linear" ? elu4("v") : "v"};
}`;
  const Ks = Math.ceil(K / splits / 32) * 32;
  const wrow = isT ? stride * K : K;
  // Tiles in shared memory, k-major: As[row][k/4] and Bs[n][k/4] as vec4 along k (16 KB, the
  // portable limit). Each thread stores the whole vec4s it loaded.
  const bLoad = q8
    ? `
    if (li < 128u) {
      let row = li / 2u; let kq = (li % 2u) * 16u;
      let n = tn + row;
      var q = vec4<u32>(0u); var sc = 0.0;
      if (n < ${N}u) {
        let col = wbase + kt + kq;
        q = wv[p.wo / 4u + (n * ${wrow}u + col) / 16u];
        sc = hf(p.wso + n * ${wrow / Q8_GROUP}u + col / ${Q8_GROUP}u);
      }
      let k4 = kq / 4u;
      Bs[row][k4] = vec4<f32>(unpack4xI8(q.x)) * sc; Bs[row][k4 + 1u] = vec4<f32>(unpack4xI8(q.y)) * sc;
      Bs[row][k4 + 2u] = vec4<f32>(unpack4xI8(q.z)) * sc; Bs[row][k4 + 3u] = vec4<f32>(unpack4xI8(q.w)) * sc;
    }`
    : `
    {
      let row = li / 4u; let kq = (li % 4u) * 8u;
      let n = tn + row;
      var q = vec4<u32>(0u);
      if (n < ${N}u) { q = wv[(p.wo * 2u + n * ${wrow}u + wbase + kt + kq) / 8u]; }
      Bs[row][kq / 4u] = vec4<f32>(unpack2x16float(q.x), unpack2x16float(q.y));
      Bs[row][kq / 4u + 1u] = vec4<f32>(unpack2x16float(q.z), unpack2x16float(q.w));
    }`;
  const epilogue =
    splits > 1
      ? `y[(sp * p.rows + orow) * ${N}u + n] = v;`
      : `${bias ? "v += hf(p.bo + n);" : ""}
      v = ${actCall(act, "v")};
      let o = p.yo + orow * ${N}u + n;
      ${residual(res, `p.ro + orow * ${N}u + n`)}
      y[o] = v;`;
  return `
${struct(UNIFORMS.gemm)}
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> wv: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> r: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<storage, read> st: array<u32>;
var<workgroup> As: array<array<vec4<f32>, 8>, 64>;
var<workgroup> Bs: array<array<vec4<f32>, 8>, 64>;
${BLOB}
${ACT}
${aLoad}
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  _ = &x; _ = &wv; _ = &y; _ = &r; _ = &st;
  ${GATES[gate]}
  let tm = wid.y * 64u;
  let tn = wid.x * 64u;
  let ph = wid.z / ${splits}u;
  let sp = wid.z % ${splits}u;
  let wbase = ${isT ? `ph * ${2 * cin}u` : "0u"};
  let li = lid.y * 16u + lid.x;
  let k0 = sp * ${Ks}u;
  let k1 = min(${K}u, k0 + ${Ks}u);
  var acc: array<vec4<f32>, 4>;
  for (var kt = k0; kt < k1; kt += 32u) {
    for (var e = 0u; e < 2u; e++) {
      let idx = li + e * 256u;        // 512 vec4 = 64 rows x 8 vec4 (32 k)
      let row = idx / 8u; let k4 = idx % 8u;
      As[row][k4] = loadA(tm + row, kt + k4 * 4u);
    }
    ${bLoad}
    workgroupBarrier();
    for (var k4 = 0u; k4 < 8u; k4++) {
      let a0 = As[lid.y * 4u][k4]; let a1 = As[lid.y * 4u + 1u][k4]; let a2 = As[lid.y * 4u + 2u][k4]; let a3 = As[lid.y * 4u + 3u][k4];
      let b0 = Bs[lid.x * 4u][k4]; let b1 = Bs[lid.x * 4u + 1u][k4]; let b2 = Bs[lid.x * 4u + 2u][k4]; let b3 = Bs[lid.x * 4u + 3u][k4];
      acc[0] += vec4<f32>(dot(a0, b0), dot(a0, b1), dot(a0, b2), dot(a0, b3));
      acc[1] += vec4<f32>(dot(a1, b0), dot(a1, b1), dot(a1, b2), dot(a1, b3));
      acc[2] += vec4<f32>(dot(a2, b0), dot(a2, b1), dot(a2, b2), dot(a2, b3));
      acc[3] += vec4<f32>(dot(a3, b0), dot(a3, b1), dot(a3, b2), dot(a3, b3));
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let m = tm + lid.y * 4u + i;
    if (m >= p.M) { continue; }
    let orow = ${isT ? `(m * ${stride}u + ph)` : "m"};
    for (var j = 0u; j < 4u; j++) {
      let n = tn + lid.x * 4u + j;
      if (n >= ${N}u) { continue; }
      var v = acc[i][j];
      ${epilogue}
    }
  }
}`;
}

/** Finishes a split-K GEMM: sums the partials, then bias, activation and residual. */
export function gemmReduce({
  N,
  splits,
  act = "none",
  bias = false,
  res = "none",
  gate,
}: {
  N: number;
  splits: number;
  act?: Act;
  bias?: boolean;
  res?: Residual;
  gate: Gate;
}): string {
  return `
${struct(UNIFORMS.gemmReduce)}
@group(0) @binding(0) var<storage, read> part: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> wv: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> r: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<storage, read> st: array<u32>;
${BLOB}
${ACT}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  _ = &part; _ = &y; _ = &wv; _ = &r; _ = &st;
  ${GATES[gate]}
  let i = gid.x;
  if (i >= p.rows * ${N}u) { return; }
  let n = i % ${N}u; let row = i / ${N}u;
  var v = 0.0;
  for (var s = 0u; s < ${splits}u; s++) { v += part[(s * p.stride + row) * ${N}u + n]; }
  ${bias ? "v += hf(p.bo + n);" : ""}
  v = ${actCall(act, "v")};
  let o = p.yo + i;
  ${residual(res, "p.ro + i")}
  y[o] = v;
}`;
}
