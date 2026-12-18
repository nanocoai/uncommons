// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Track A, slice 1: time one 80 ms duplex row in real browser WebGPU at the real shapes, with random weights
// (no download). The default Inkling 2 Mini row runs its 48-visit looped MoE schedule; model=qwen4 runs
// Qwen4-35B-A3B's 30 Gated-DeltaNet + 10 sparse-attention MoE layers, and model=qwen35 keeps the old control.
// Every row also runs 8 Moshi-layout depth steps, Mimi encode/decode, and the code/audio readback.
// Matvecs reuse the lab's Q4G64 kernels (inference/webgpu/kernels.ts). The simple norms, conv, delta rule and
// attention kernels retain the real memory traffic; the default MoE path times 8 separate experts.
// Shapes and exact active-weight accounting come from weights.json (see count-weights.ts).
// Page params: ?model=inkling|qwen4|qwen35&rows=120&warmup=20&ctx=4750&parts=all|backbone|depth|mimi&smallconv=1&profile=0&pace=0
// fuse=0 restores the separate x-block-sum dispatches before each Q4 matvec (A/B baseline for the fused norm/attention sums).
// grouped=1 runs the same selected experts together using the Q4G64 gate/up and down kernels.
// warm=16 sends a tiny ALU-only job every 16 ms between paced rows (warmiters sets its length). With pace=80 on M5 Max, idle gaps
// double GPU time per row and any job every <=16 ms removes that (README).
// profile=1 adds a per-dispatch GPU time table (one timestamped pass per dispatch, so totals exceed the row's).
import { buildMimi } from "./mimi-ops.ts";
import W from "./weights.json";
import { createDecodePipeline, createXSumPipeline, dims, subgroupsUsable, workgroupsFor, type MatVecVariant } from "../../../inference/webgpu/kernels.ts";
import { bf16MatvecParams, bf16MatvecWorkgroups, createBf16DensePipelines } from "../../../inference/webgpu/bf16-dense.ts";

const P = new URLSearchParams(location.search);
const ROWS = Number(P.get("rows") ?? 120), WARMUP = Number(P.get("warmup") ?? 20);
const CTX = Number(P.get("ctx") ?? 4750); // KV positions at the last row of a 5-minute call: 1,000 prompt + 3,750 rows
const PARTS = P.get("parts") ?? "all";
const PACE = Number(P.get("pace") ?? 0); // >0: start rows on a fixed cadence (80 = real time) instead of back to back
const WARM = Number(P.get("warm") ?? 0), WARM_ITERS = Number(P.get("warmiters") ?? 4096);
const SMALL_CONV = P.get("smallconv") !== "0", PROFILE = P.get("profile") === "1", FUSE = P.get("fuse") !== "0";
const MODEL = P.get("model") ?? "inkling";
const repo = MODEL === "inkling" ? "thinkingmachines/Inkling-2-Mini" : MODEL === "qwen4" ? "Qwen/Qwen4-35B-A3B" : MODEL === "qwen35" ? "Qwen/Qwen3.5-4B" : "";
const B = W.backbones.find((b) => b.repo === repo)!;
if (!B) throw new Error(`unknown model=${MODEL}; expected inkling, qwen4, or qwen35`);
const out = document.getElementById("out")!;
const log = (s: string) => { out.textContent += s + "\n"; };

const H = B.hidden, INTER = B.moe_intermediate_size, VOCAB = B.vocab;
const QH = B.num_attention_heads, KVH = B.kv_heads, HD = B.head_dim;
const NQ = QH * HD, NKV = KVH * HD, NR = QH * B.d_rel;
const INKLING = MODEL === "inkling", QWEN4 = MODEL === "qwen4";
const GROUPED = P.get("grouped") === "1" && B.num_experts_per_tok > 1 && (PARTS === "all" || PARTS === "backbone");
const LOCAL = new Set(B.local_layer_ids);
const SCHEDULE = INKLING
  ? [...Array.from({ length: B.loop_start }, (_, i) => i), ...Array.from({ length: B.loop_passes }, () => Array.from({ length: B.loop_end - B.loop_start }, (_, i) => B.loop_start + i)).flat(), ...Array.from({ length: B.physical_layers - B.loop_end }, (_, i) => B.loop_end + i)]
  : Array.from({ length: B.physical_layers }, (_, i) => i);
const isFull = (l: number) => B.linear_attention_layers === 0 || l % 4 === 3;
const LIN_PROJ = 8192 + 4096 + 32 + 32; // both hybrid Qwen configs fuse qkv + z + a + b into this shape
const LIN_VH = 32, LIN_D = 128;
const FULL_PROJ = INKLING ? NQ + 2 * NKV : QH * HD * 2 + 2 * KVH * HD;
const MAX_PART_CHUNKS = Math.ceil(Math.max(...SCHEDULE.map((l) => Math.min(CTX, LOCAL.has(l) ? B.sliding_window_size : B.full_attention_context_cap || CTX))) / 256);
// Moshi depformer (moshiko): dim 1024, 6 layers, 8 steps, 16 heads, gating 2 × 2816, 2048-entry codebooks
const DD = 1024, DL = 6, STEPS = 8, DFF = 2816, CB = 2048, DHEADS = 16;

const CHUNK = 256; // attention positions per workgroup

const WGSL: Record<string, string> = {
	fill: /* wgsl */ `@group(0) @binding(0) var<storage, read_write> B: array<u32>;
struct U { n: u32, seed: u32, sb: u32, _p: u32 } @group(0) @binding(1) var<uniform> u: U;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
	let i = g.x + g.y * nw.x * 256u; if (i >= u.n) { return; }
	var h = (i ^ u.seed) * 2654435761u; h ^= h >> 15u; h *= 2246822519u; h ^= h >> 13u;
	if (u.sb == 1u) { B[i] = pack2x16float(vec2<f32>(0.002 + f32(h & 255u) * 1e-5, -0.016)); } else { B[i] = h; }
}`,
	// y = x * rsqrt(mean(x²)); one workgroup
	rmsnorm: /* wgsl */ `@group(0) @binding(0) var<storage, read> X: array<f32>; @group(0) @binding(1) var<storage, read_write> Y: array<f32>;
struct U { n: u32, _a: u32, _b: u32, _c: u32 } @group(0) @binding(2) var<uniform> u: U;
var<workgroup> s: array<f32, 256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) t: u32) {
	var a = 0.0; for (var i = t; i < u.n; i += 256u) { a += X[i] * X[i]; } s[t] = a; workgroupBarrier();
	for (var k = 128u; k > 0u; k >>= 1u) { if (t < k) { s[t] += s[t + k]; } workgroupBarrier(); }
	let r = inverseSqrt(s[0] / f32(u.n) + 1e-6); for (var i = t; i < u.n; i += 256u) { Y[i] = X[i] * r; }
}`,
	// rmsnorm that also writes the per-32 block sums of Y, so the next Q4 matvec needs no separate xsum dispatch
	rmsnormx: /* wgsl */ `@group(0) @binding(0) var<storage, read> X: array<f32>; @group(0) @binding(1) var<storage, read_write> Y: array<f32>;
struct U { n: u32, _a: u32, _b: u32, _c: u32 } @group(0) @binding(2) var<uniform> u: U; @group(0) @binding(3) var<storage, read_write> XS: array<f32>;
var<workgroup> s: array<f32, 256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) t: u32) {
	var a = 0.0; for (var i = t; i < u.n; i += 256u) { a += X[i] * X[i]; } s[t] = a; workgroupBarrier();
	for (var k = 128u; k > 0u; k >>= 1u) { if (t < k) { s[t] += s[t + k]; } workgroupBarrier(); }
	let r = inverseSqrt(s[0] / f32(u.n) + 1e-6); for (var i = t; i < u.n; i += 256u) { Y[i] = X[i] * r; }
	for (var b = t; b < u.n / 32u; b += 256u) { var bs = 0.0; for (var i = 0u; i < 32u; i++) { bs += X[b * 32u + i] * r; } XS[b] = bs; }
}`,
	// 4-tap causal depthwise conv + SiLU over q/k/v channels, shifting the per-layer history
	conv: /* wgsl */ `@group(0) @binding(0) var<storage, read> X: array<f32>; @group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
struct U { channels: u32, _a: u32, _b: u32, _c: u32 } @group(0) @binding(3) var<uniform> u: U;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let c = g.x; if (c >= u.channels) { return; }
	let h0 = S[c * 3u]; let h1 = S[c * 3u + 1u]; let h2 = S[c * 3u + 2u]; let x = X[c];
	let v = 0.1 * h0 + 0.2 * h1 + 0.3 * h2 + 0.4 * x; S[c * 3u] = h1; S[c * 3u + 1u] = h2; S[c * 3u + 2u] = x;
	Y[c] = v / (1.0 + exp(-v));
}`,
	// Gated delta rule, one thread per (value head, value column): S ← αS + β k (v − α Sᵀk)ᵀ, o = Sᵀq. S is f32 128×128 per head.
	delta: /* wgsl */ `@group(0) @binding(0) var<storage, read> Q: array<f32>; @group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>; @group(0) @binding(3) var<storage, read_write> O: array<f32>;
var<workgroup> rq: array<f32, 128>; var<workgroup> rk: array<f32, 128>;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) j: u32) {
	let h = w.x; let kh = h / 2u; let base = h * 16384u;
	let alpha = 1.0 / (1.0 + exp(-P[12288u + h])); let beta = 1.0 / (1.0 + exp(-P[12320u + h]));
	let qo = kh * 128u; let ko = 2048u + kh * 128u; let v = Q[4096u + h * 128u + j];
	// L2-normalize q and k per head, as GatedDeltaNet does (q also × 1/√128); without it S overflows after ~13 rows
	let qj = Q[qo + j]; let kj = Q[ko + j]; rq[j] = qj * qj; rk[j] = kj * kj; workgroupBarrier();
	for (var m = 64u; m > 0u; m >>= 1u) { if (j < m) { rq[j] += rq[j + m]; rk[j] += rk[j + m]; } workgroupBarrier(); }
	let iq = inverseSqrt(rq[0] + 1e-6) * 0.08838835; let ik = inverseSqrt(rk[0] + 1e-6);
	var sk = 0.0; for (var i = 0u; i < 128u; i++) { sk += S[base + i * 128u + j] * Q[ko + i]; }
	let d = beta * (v - alpha * sk * ik); var o = 0.0;
	for (var i = 0u; i < 128u; i++) { let s = alpha * S[base + i * 128u + j] + Q[ko + i] * ik * d; S[base + i * 128u + j] = s; o += s * Q[qo + i]; }
	o *= iq;
	O[h * 128u + j] = o;
}`,
	// per-head RMS norm of o gated by SiLU(z); z is in the projection at offset 8192
	gnorm: /* wgsl */ `@group(0) @binding(0) var<storage, read> O: array<f32>; @group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
var<workgroup> s: array<f32, 128>;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) j: u32) {
	let i = w.x * 128u + j; let o = O[i]; s[j] = o * o; workgroupBarrier();
	for (var k = 64u; k > 0u; k >>= 1u) { if (j < k) { s[j] += s[j + k]; } workgroupBarrier(); }
	let z = P[8192u + i]; Y[i] = o * inverseSqrt(s[0] / 128.0 + 1e-6) * z / (1.0 + exp(-z));
}`,
	// Attention prep: rotate Qwen q/k, then append k and v (f16) to the cache at pos.
	kvwrite: /* wgsl */ `@group(0) @binding(0) var<storage, read_write> P: array<f32>; @group(0) @binding(1) var<storage, read_write> K: array<u32>;
@group(0) @binding(2) var<storage, read_write> V: array<u32>;
struct U { pos: u32, ctx: u32, qh: u32, kvh: u32, hd: u32, rope_pairs: u32, gate_step: u32, gate_offset: u32 } @group(0) @binding(3) var<uniform> u: U;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let i = g.x; let pairs = u.hd / 2u;
	if (i >= (u.qh + u.kvh) * pairs) { return; }
	let head = i / pairs; let p = i % pairs;
	let off = select(u.qh * u.gate_step + (head - u.qh) * u.hd, head * u.gate_step, head < u.qh) + p * 2u;
	let rotate = p < u.rope_pairs;
	let ang = f32(u.pos) * pow(10000.0, -f32(p % 32u) / 32.0); let c = select(1.0, cos(ang), rotate); let s = select(0.0, sin(ang), rotate);
	let a = P[off]; let b = P[off + 1u]; let ra = a * c - b * s; let rb = a * s + b * c; P[off] = ra; P[off + 1u] = rb;
	if (head >= u.qh) {
		let kh = head - u.qh; let slot = (u.pos * u.kvh + kh) * pairs + p; let voff = u.qh * u.gate_step + u.kvh * u.hd + kh * u.hd + p * 2u;
		K[slot] = pack2x16float(vec2<f32>(ra, rb));
		V[slot] = pack2x16float(vec2<f32>(P[voff], P[voff + 1u]));
	}
}`,
	// split-K decode attention: workgroup per (query head, 256-position chunk); thread t scores position t, then owns dim t
	attn: /* wgsl */ `@group(0) @binding(0) var<storage, read> P: array<f32>; @group(0) @binding(1) var<storage, read> K: array<u32>;
@group(0) @binding(2) var<storage, read> V: array<u32>; @group(0) @binding(3) var<storage, read_write> Part: array<f32>;
struct U { pos: u32, ctx: u32, qh: u32, kvh: u32, hd: u32, rope_pairs: u32, gate_step: u32, gate_offset: u32 } @group(0) @binding(4) var<uniform> u: U;
var<workgroup> sc: array<f32, 256>; var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) {
	let qh = w.x; let ch = w.y; let kh = qh / (u.qh / u.kvh); let p = ch * 256u + t; let n = u.ctx; let pairs = u.hd / 2u;
	var s = -1e30;
	if (p < n) { var a = 0.0; for (var i = 0u; i < pairs; i++) { let k = unpack2x16float(K[(p * u.kvh + kh) * pairs + i]);
		a += k.x * P[qh * u.gate_step + i * 2u] + k.y * P[qh * u.gate_step + i * 2u + 1u]; } s = a * inverseSqrt(f32(u.hd)); }
	red[t] = s; workgroupBarrier();
	for (var k = 128u; k > 0u; k >>= 1u) { if (t < k) { red[t] = max(red[t], red[t + k]); } workgroupBarrier(); }
	let m = red[0]; workgroupBarrier(); let e = select(0.0, exp(s - m), p < n); sc[t] = e; red[t] = e; workgroupBarrier();
	for (var k = 128u; k > 0u; k >>= 1u) { if (t < k) { red[t] += red[t + k]; } workgroupBarrier(); }
	if (t < u.hd) {
		var acc = 0.0; let last = min(256u, n - min(n, ch * 256u));
		for (var j = 0u; j < last; j++) { let v = unpack2x16float(V[((ch * 256u + j) * u.kvh + kh) * pairs + t / 2u]); acc += sc[j] * select(v.x, v.y, (t & 1u) == 1u); }
		let base = (qh * gridChunks(n) + ch) * (u.hd + 2u); Part[base + 2u + t] = acc;
	}
	if (t == 0u) { let base = (qh * gridChunks(n) + ch) * (u.hd + 2u); Part[base] = m; Part[base + 1u] = red[0]; }
}
fn gridChunks(n: u32) -> u32 { return (n + 255u) / 256u; }`,
	// merge chunk partials per head and apply the sigmoid output gate
	combine: /* wgsl */ `@group(0) @binding(0) var<storage, read> Part: array<f32>; @group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
struct U { pos: u32, ctx: u32, qh: u32, kvh: u32, hd: u32, rope_pairs: u32, gate_step: u32, gate_offset: u32 } @group(0) @binding(3) var<uniform> u: U;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) {
	if (t >= u.hd) { return; }
	let qh = w.x; let nc = (u.ctx + 255u) / 256u; var m = -1e30;
	for (var c = 0u; c < nc; c++) { m = max(m, Part[(qh * nc + c) * (u.hd + 2u)]); }
	var l = 0.0; var a = 0.0;
	for (var c = 0u; c < nc; c++) { let b = (qh * nc + c) * (u.hd + 2u); let f = exp(Part[b] - m); l += Part[b + 1u] * f; a += Part[b + 2u + t] * f; }
	let g = G[qh * u.gate_step + u.gate_offset + t]; Y[qh * u.hd + t] = a / max(l, 1e-30) / (1.0 + exp(-g));
}`,
	// Qwen 4 Engram: 16 selected 128-wide f16 rows, already fetched from OPFS for this token.
	lookup: /* wgsl */ `@group(0) @binding(0) var<storage, read> T: array<u32>; @group(0) @binding(1) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	if (g.x >= 2048u) { return; } let v = unpack2x16float(T[g.x / 2u]); Y[g.x] = select(v.x, v.y, (g.x & 1u) == 1u);
}`,
	// argmax over n logits; writes the index to Out[slot]
	argmax: /* wgsl */ `@group(0) @binding(0) var<storage, read> X: array<f32>; @group(0) @binding(1) var<storage, read_write> Out: array<u32>;
struct U { n: u32, slot: u32, _b: u32, _c: u32 } @group(0) @binding(2) var<uniform> u: U;
var<workgroup> bv: array<f32, 256>; var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) t: u32) {
	var v = -3.4e38; var idx = 0u; for (var i = t; i < u.n; i += 256u) { if (X[i] > v) { v = X[i]; idx = i; } }
	bv[t] = v; bi[t] = idx; workgroupBarrier();
	for (var k = 128u; k > 0u; k >>= 1u) { if (t < k && bv[t + k] > bv[t]) { bv[t] = bv[t + k]; bi[t] = bi[t + k]; } workgroupBarrier(); }
	if (t == 0u) { Out[u.slot] = bi[0]; }
}`,
	// depth step input: y += embedding[previous token or code] (f32 table, CB × 1024)
	embed: /* wgsl */ `@group(0) @binding(0) var<storage, read> E: array<f32>; @group(0) @binding(1) var<storage, read> Ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
struct U { slot: u32, _a: u32, _b: u32, _c: u32 } @group(0) @binding(3) var<uniform> u: U;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let id = Ids[u.slot] % 2048u; Y[g.x] += E[id * 1024u + g.x];
}`,
	// depth self-attention over the steps so far (16 heads × 64): append k, v at step, attend over 0..step
	dattn: /* wgsl */ `@group(0) @binding(0) var<storage, read> P: array<f32>; @group(0) @binding(1) var<storage, read_write> C: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
struct U { step: u32, _a: u32, _b: u32, _c: u32 } @group(0) @binding(3) var<uniform> u: U; @group(0) @binding(4) var<storage, read_write> XS: array<f32>;
var<workgroup> sc: array<f32, 8>; var<workgroup> ys: array<f32, 64>;
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) {
	let h = w.x; let d = h * 64u + t; C[u.step * 2048u + d] = P[1024u + d]; C[u.step * 2048u + 1024u + d] = P[2048u + d];
	storageBarrier(); workgroupBarrier();
	if (t <= u.step) { var a = 0.0; for (var i = 0u; i < 64u; i++) { a += P[h * 64u + i] * C[t * 2048u + h * 64u + i]; } sc[t] = a * 0.125; }
	workgroupBarrier();
	var m = -1e30; for (var j = 0u; j <= u.step; j++) { m = max(m, sc[j]); }
	var l = 0.0; var acc = 0.0; for (var j = 0u; j <= u.step; j++) { let e = exp(sc[j] - m); l += e; acc += e * C[j * 2048u + 1024u + d]; }
	let y = acc / l; Y[d] = y; ys[t] = y; workgroupBarrier();
	for (var k = 16u; k > 0u; k >>= 1u) { if ((t & 31u) < k) { ys[t] += ys[t + k]; } workgroupBarrier(); }
	if ((t & 31u) == 0u) { XS[h * 2u + t / 32u] = ys[t]; }
}`,
};
// fuse=0 control: the same depth attention without the block-sum reduction (and without the XS binding)
WGSL.dattn0 = WGSL.dattn.replace(" @group(0) @binding(4) var<storage, read_write> XS: array<f32>;", "").replace(/ ys\[t\] = y; workgroupBarrier\(\);[\s\S]*\}`?$/, "\n}");

type Bind = GPUBuffer | GPUBufferBinding;
type Op = { pipe: GPUComputePipeline; group: GPUBindGroup; x: number; y?: number; tag?: string };

async function main() {
	if (!navigator.gpu) throw new Error("WebGPU is not available");
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter");
	const features = (["subgroups", "timestamp-query"] as GPUFeatureName[]).filter((f) => adapter.features.has(f));
	const device = await adapter.requestDevice({ requiredFeatures: features,
		requiredLimits: { maxBufferSize: adapter.limits.maxBufferSize, maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize } });
	let gpuErrors = 0;
	device.addEventListener("uncapturederror", (e) => { gpuErrors++; log(`GPU ERROR: ${(e as GPUUncapturedErrorEvent).error.message}`); });
	const sub = subgroupsUsable(device, adapter.info);
	const v: MatVecVariant = { load: "vec4", rowsPerLane: 2, reduce: sub ? "subgroup" : "workgroup" }; // 2.2a's best Apple variant
	log(`model: ${B.repo} · adapter: ${adapter.info.vendor} ${adapter.info.architecture} · subgroups=${sub} · parts=${PARTS} · ctx=${CTX}`);

	const pipes: Record<string, GPUComputePipeline> = {};
	for (const [k, code] of Object.entries(WGSL)) pipes[k] = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
	const mv = createDecodePipeline(device, v, "matvec"), mvAdd = createDecodePipeline(device, v, "matvecAdd");
	const bf16 = createBf16DensePipelines(device, sub);
	const gateUp = createDecodePipeline(device, v, "expertGateUp"), xsumPipe = createXSumPipeline(device);

	const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
	let weightBytes = 0, bf16WeightBytes = 0, seed = 1;
	const buf = (bytes: number) => device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: S });
	const uni = (...vals: number[]) => { const n = Math.ceil(Math.max(1, vals.length) / 4) * 4, a = new Uint32Array(n); a.set(vals);
		const b = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, a); return b; };
	const group = (pipe: GPUComputePipeline, bs: Bind[], at?: number[]) => device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
		entries: bs.map((b, i) => ({ binding: at ? at[i]! : i, resource: "buffer" in b && !(b instanceof GPUBuffer) ? b : { buffer: b as GPUBuffer } })) });
	const fill = (b: Bind, words: number, sb: boolean) => {
		const wgs = Math.ceil(words / 256), x = Math.min(wgs, 65535), y = Math.ceil(wgs / x);
		const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
		pass.setPipeline(pipes.fill!); pass.setBindGroup(0, group(pipes.fill!, [b, uni(words, seed++ * 7919, sb ? 1 : 0)])); pass.dispatchWorkgroups(x, y); pass.end();
		device.queue.submit([enc.finish()]);
	};
	type Mat = { w: GPUBuffer; sb: GPUBuffer; rows: number; cols: number; dims: GPUBuffer };
	const alloc = (rows: number, cols: number, topk = 0): Mat => {
		const n = rows * cols * (topk || 1);
		weightBytes += (n * 4.5) / 8;
		return { w: buf(n / 2), sb: buf(n / 16), rows, cols, dims: uni(...dims(rows, cols, topk)) };
	};
	const init = (m: Mat, i = 0) => {
		const n = m.rows * m.cols;
		fill({ buffer: m.w, offset: i * n / 2, size: n / 2 }, n / 8, false);
		fill({ buffer: m.sb, offset: i * n / 16, size: n / 16 }, n / 64, true);
		return m;
	};
	const mat = (rows: number, cols: number) => init(alloc(rows, cols));
	type BfMat = { w: GPUBuffer; params: GPUBuffer; rows: number };
	const bfMat = (rows: number, cols: number): BfMat => {
		const w = buf(rows * cols * 2); fill(w, (rows * cols) / 2, true); bf16WeightBytes += rows * cols * 2;
		const p = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
		device.queue.writeBuffer(p, 0, bf16MatvecParams(rows, cols));
		return { w, params: p, rows };
	};

	const ops: Op[] = [];
	const xsums = new Map<GPUBuffer, GPUBuffer>();
	const fresh = new Set<GPUBuffer>(); // buffers whose block sums were written by the op that produced them
	const xsumBuf = (x: GPUBuffer, n: number) => { let s = xsums.get(x); if (!s) { s = buf((n / 32) * 4); xsums.set(x, s); } return s; };
	const xsumOf = (x: GPUBuffer, n: number) => { const s = xsumBuf(x, n); if (fresh.has(x)) return s; ops.push({ pipe: xsumPipe, group: group(xsumPipe, [x, s]), x: Math.ceil(n / 32 / 64), tag: "xsum" }); return s; };
	const k = GROUPED ? B.num_experts_per_tok : 1;
	const experts = buf(4 * k);
	device.queue.writeBuffer(experts, 0, Uint32Array.from({ length: k }, (_, i) => i));
	const matvec = (m: Mat, x: GPUBuffer, y: Bind, add = false) => {
		const s = xsumOf(x, m.cols), p = add ? mvAdd : mv;
		ops.push({ pipe: p, group: group(p, [m.w, m.sb, x, s, y, m.dims]), x: workgroupsFor(m.rows, v), tag: `q4 matvec ${m.rows}×${m.cols}` });
	};
	const bfMatvec = (m: BfMat, x: GPUBuffer, y: GPUBuffer, add = false) => {
		const p = add ? bf16.matvecAdd : bf16.matvec;
		ops.push({ pipe: p, group: group(p, [m.params, m.w, x, y]), x: bf16MatvecWorkgroups(m.rows), tag: `bf16 controller ${m.rows}` });
	};
	const swiglu = (g: Mat, u: Mat, x: GPUBuffer, y: GPUBuffer, count = 1) => {
		const s = xsumOf(x, g.cols), d = uni(...dims(g.rows, g.cols, count));
		ops.push({ pipe: gateUp, group: group(gateUp, [g.w, g.sb, x, s, y, d, experts, u.w, u.sb], [0, 1, 2, 3, 4, 5, 6, 8, 9]), x: workgroupsFor(count * g.rows, v), tag: `q4 gate+up ${count * g.rows}×${g.cols}` });
	};
	const op = (name: string, bs: Bind[], x: number, y = 1) => ops.push({ pipe: pipes[name]!, group: group(pipes[name]!, bs), x, y, tag: name });
	const norm = (x: GPUBuffer, y: GPUBuffer, nU: GPUBuffer, n: number) => {
		if (!FUSE) return void op("rmsnorm", [x, y, nU], 1);
		op("rmsnormx", [x, y, nU, xsumBuf(y, n)], 1); fresh.add(y);
	};
	const dattn = (p: GPUBuffer, c: GPUBuffer, y: GPUBuffer, step: GPUBuffer) => {
		if (!FUSE) { op("dattn0", [p, c, y, step], DHEADS); fresh.delete(y); return; }
		op("dattn", [p, c, y, step, xsumBuf(y, DD)], DHEADS); fresh.add(y);
	};

	const resid = buf(H * 4), xn = buf(H * 4), hidden = buf(k * INTER * 4), ids = buf(64);
	const attnParams = (ctx: number) => uni(ctx - 1, ctx, QH, KVH, HD, INKLING ? 0 : 32, INKLING ? HD : 2 * HD, INKLING ? 0 : HD);
	const useMimi = PARTS === "all" || PARTS === "mimi";
	const mimi = useMimi ? buildMimi({ device, buf, uni, fill, push: (pipe, bs, x, y, tag) => ops.push({ pipe, group: group(pipe, bs as Bind[]), x, y, tag }) }, { smallConv: SMALL_CONV }) : undefined;
	mimi?.encode();
	if (PARTS === "all" || PARTS === "backbone") {
		const down = GROUPED ? createDecodePipeline(device, v, "expertDown") : undefined;
		const gates = buf(k * 4);
		// The separate path adds all selected experts with unit weight.
		device.queue.writeBuffer(gates, 0, new Float32Array(k).fill(1));
		const proj = buf(Math.max(LIN_PROJ, FULL_PROJ) * 4), qkv = buf(8192 * 4), o = buf(NQ * 4), o2 = buf(NQ * 4), gate = buf(NQ * 4);
		const part = buf(QH * MAX_PART_CHUNKS * (HD + 2) * 4), nH = uni(H);
		const aux = buf(Math.max(NR, B.n_routed_experts, 640, B.hc_lowrank) * 4), relIn = buf(1024 * 4);
		const hcIn = buf(Math.max(16, B.hc_count * H * 4)), hcSmall = buf(Math.max(16, B.hc_lowrank * 4)), hcOut = buf(Math.max(16, B.hc_count * H * 4));
		const ctrlIn = buf(2 * H * 4), ctrlSmall = buf(Math.max(16, B.gate_rank * 4));
		const lookupTable = buf(2048 * 2), lookupOut = buf(2048 * 4), pleOut = buf(QWEN4 ? 10250 * 4 : 16); fill(lookupTable, 1024, true);
		const hyper = () => {
			if (!QWEN4) return;
			matvec(mat(B.hc_lowrank, B.hc_count * H), hcIn, hcSmall);
			matvec(mat(B.hc_count * H, B.hc_lowrank), hcSmall, hcOut);
			matvec(mat(B.hc_count, B.hc_count * H), hcIn, hcSmall);
		};
		const controllers = () => {
			for (let role = 0; role < 4; role++) {
				bfMatvec(bfMat(B.gate_rank, 2 * H), ctrlIn, ctrlSmall);
				bfMatvec(bfMat(H, B.gate_rank), ctrlSmall, resid, true);
				bfMatvec(bfMat(H, B.gate_rank), ctrlSmall, resid, true);
			}
		};
		for (let visit = 0; visit < SCHEDULE.length; visit++) {
			const l = SCHEDULE[visit]!, full = isFull(l), sliding = LOCAL.has(l);
			norm(resid, xn, nH, H);
			hyper();
			if (INKLING && l >= B.loop_start && l < B.loop_end && visit >= B.loop_start + (B.loop_end - B.loop_start) && visit < B.loop_end + (B.loop_passes - 1) * (B.loop_end - B.loop_start)) controllers();
			if (full) {
				if (INKLING) {
					matvec(mat(NQ, H), xn, { buffer: proj, offset: 0, size: NQ * 4 });
					matvec(mat(NKV, H), xn, { buffer: proj, offset: NQ * 4, size: NKV * 4 });
					matvec(mat(NKV, H), xn, { buffer: proj, offset: (NQ + NKV) * 4, size: NKV * 4 });
					matvec(mat(NQ, H), xn, gate);
					matvec(mat(QH, H), xn, aux);
					matvec(mat(NR, H), xn, aux);
					matvec(mat(B.d_rel, 1024), relIn, aux);
					if (!sliding) {
						matvec(mat(KVH * 4, H), xn, aux);
						matvec(mat(KVH * 4, H), xn, aux);
					}
				} else {
					matvec(mat(FULL_PROJ, H), xn, proj);
					if (QWEN4) matvec(mat(B.indexer_heads * B.indexer_head_dim + 128, H), xn, aux);
				}
				const ctx = Math.min(CTX, sliding ? B.sliding_window_size : B.full_attention_context_cap || CTX);
				const pos = attnParams(ctx), kvWords = ctx * KVH * (HD / 2), K = buf(kvWords * 4), V = buf(kvWords * 4);
				fill(K, kvWords, true); fill(V, kvWords, true); // filled cache: every selected position is attended at the last row
				const nChunks = Math.ceil(ctx / CHUNK), gateBind = INKLING ? gate : { buffer: proj };
				op("kvwrite", [proj, K, V, pos], Math.ceil(((QH + KVH) * (HD / 2)) / 128));
				op("attn", [proj, K, V, part, pos], QH, nChunks);
				op("combine", [part, gateBind, o, pos], QH);
			} else {
				matvec(mat(LIN_PROJ, H), xn, proj);
				const conv = buf(8192 * 3 * 4), state = buf(LIN_VH * LIN_D * LIN_D * 4);
				fill(state, LIN_VH * LIN_D * LIN_D, true);
				op("conv", [proj, conv, qkv, uni(8192)], 32);
				op("delta", [qkv, proj, state, o], LIN_VH);
				op("gnorm", [o, proj, o2], LIN_VH);
			}
			matvec(mat(H, full ? NQ : 4096), full ? o : o2, resid, true);
			norm(resid, xn, nH, H);
			hyper();
			if (B.n_routed_experts) {
				matvec(mat(B.n_routed_experts, H), xn, aux);
				if (down) {
					const g = alloc(INTER, H, k), u = alloc(INTER, H, k), d = alloc(H, INTER, k);
					// Preserve per-expert fill seeds and the rest of the model's RNG stream.
					for (let e = 0; e < k; e++) { init(g, e); init(u, e); init(d, e); }
					swiglu(g, u, xn, hidden, k);
					const sums = xsumOf(hidden, k * INTER);
					ops.push({ pipe: down, group: group(down, [d.w, d.sb, hidden, sums, resid, d.dims, experts, gates]), x: workgroupsFor(H, v), tag: "q4 expert down" });
				} else {
					for (let e = 0; e < B.num_experts_per_tok; e++) {
						swiglu(mat(INTER, H), mat(INTER, H), xn, hidden);
						matvec(mat(H, INTER), hidden, resid, true);
					}
				}
				if (B.shared_expert_intermediate_size) {
					swiglu(mat(B.shared_expert_intermediate_size, H), mat(B.shared_expert_intermediate_size, H), xn, hidden);
					matvec(mat(H, B.shared_expert_intermediate_size), hidden, resid, true);
				}
			} else {
				swiglu(mat(INTER, H), mat(INTER, H), xn, hidden);
				matvec(mat(H, INTER), hidden, resid, true);
			}
			if (QWEN4 && l === 1) {
				matvec(mat(10250, H), xn, pleOut); // seven PLE projections, grouped at their exact total parameter count
				op("lookup", [lookupTable, lookupOut], 8);
			}
		}
		norm(resid, xn, nH, H);
		const logits = buf(VOCAB * 4);
		matvec(mat(VOCAB, H), xn, logits);
		op("argmax", [logits, ids, uni(VOCAB, 0)], 1);
	}
	const depthWeightStart = weightBytes;
	if (PARTS === "all" || PARTS === "depth") {
		const dx = buf(DD * 4), dn = buf(DD * 4), dp = buf(3072 * 4), dy = buf(DD * 4), dh = buf(DFF * 4), cl = buf(CB * 4);
		const nD = uni(DD), emb = buf(CB * DD * 4); fill(emb, CB * DD, true);
		const caches = Array.from({ length: DL }, () => buf(STEPS * 2048 * 4));
		for (let s = 0; s < STEPS; s++) {
			matvec(mat(DD, H), xn, dx); // depformer_in: backbone hidden → 1024
			op("embed", [emb, ids, dx, uni(s)], DD / 256); // previous text token / codebook
			const step = uni(s);
			for (let l = 0; l < DL; l++) {
				norm(dx, dn, nD, DD);
				matvec(mat(3072, DD), dn, dp);
				dattn(dp, caches[l]!, dy, step);
				matvec(mat(DD, DD), dy, dx, true);
				norm(dx, dn, nD, DD);
				swiglu(mat(DFF, DD), mat(DFF, DD), dn, dh);
				matvec(mat(DD, DFF), dh, dx, true);
			}
			norm(dx, dn, nD, DD);
			matvec(mat(CB, DD), dn, cl);
			op("argmax", [cl, ids, uni(CB, s + 1)], 1);
		}
	}
	if (mimi) { mimi.decode(ids); mimi.shift(); }
	const depthWeightBytes = weightBytes - depthWeightStart, mimiBytes = mimi ? mimi.params() * 2 : 0;
	const lookupBytes = QWEN4 ? B.lookup_read_params * 2 : 0;
	const publishedBackboneBytes = ((B.active_dense_params - B.active_controller_params + B.lm_head_params + B.active_expert_params) * 4.5) / 8 + B.active_controller_params * 2 + lookupBytes;
	const publishedDepthBytes = ((W.depth.layers_params + W.depth.out_heads_params + W.depth.steps * H * W.depth.depformer_dim) * 4.5) / 8;
	const publishedStateBytes = B.linear_attention_layers * B.linear_v_heads * B.linear_k_dim * B.linear_v_dim * 4 * 2;
	const publishedKvBytes = SCHEDULE.filter(isFull).reduce((n, l) => n + Math.min(CTX, LOCAL.has(l) ? B.sliding_window_size : B.full_attention_context_cap || CTX), 0) * KVH * HD * 2 * 2;
	const adapterWeightBytes = publishedDepthBytes + W.depth.lookup_params_excluded * 2 + W.codec.total_params * 2;
	const publishedRowBytes = publishedBackboneBytes + publishedDepthBytes + (W.codec.encoder_params + W.codec.decoder_params) * 2 + publishedStateBytes + publishedKvBytes;
	await device.queue.onSubmittedWorkDone();
	log(`${ops.length} dispatches per row · ${(weightBytes / 1e9).toFixed(2)} GB Q4 matvec weights + ${(bf16WeightBytes / 1e6).toFixed(0)} MB BF16 controllers + ${(mimiBytes / 1e6).toFixed(0)} MB f16 Mimi weights read per row`);

	const ts = device.features.has("timestamp-query");
	const qs = ts ? device.createQuerySet({ type: "timestamp", count: 2 }) : undefined;
	const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
	const read = device.createBuffer({ size: 128 + 1920 * 4 + 512 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const wall: number[] = [], gpu: number[] = [], encodeMs: number[] = [];
	let check: { ids: number[]; mimi_codes: number[]; latent_abs_sum: number; audio_abs_sum: number } | undefined;
	const x0 = new Float32Array(H).map((_, i) => Math.sin(i * 0.37) * 0.02); // stands in for the row's input embedding
	const mic = new Float32Array(1920).map((_, i) => Math.sin(i * 0.0523) * 0.1); // 80 ms of 200 Hz tone at 24 kHz
	// Keep-warm job: 64 workgroups of FMA chains, no memory traffic beyond one store, so it holds clocks up without stealing bandwidth.
	const warmBuf = device.createBuffer({ size: 64 * 64 * 4, usage: GPUBufferUsage.STORAGE });
	const warmPipe = device.createComputePipeline({ layout: "auto", compute: { entryPoint: "main", module: device.createShaderModule({ code: `
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
	var a = f32(g.x) * 1e-3; var b = 1.0001;
	for (var i = 0u; i < ${WARM_ITERS}u; i++) { a = fma(a, b, 1e-7); b = fma(b, 0.99999, 1e-6); }
	o[g.x] = a + b;
}` }) } });
	const warmGroup = device.createBindGroup({ layout: warmPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: warmBuf } }] });
	const warmQs = ts ? device.createQuerySet({ type: "timestamp", count: 2 }) : undefined;
	const warmJob = (timed = false) => {
		const e = device.createCommandEncoder();
		const p = e.beginComputePass(timed && warmQs ? { timestampWrites: { querySet: warmQs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
		p.setPipeline(warmPipe); p.setBindGroup(0, warmGroup); p.dispatchWorkgroups(64); p.end();
		if (timed && warmQs) e.resolveQuerySet(warmQs, 0, 2, resolve, 0);
		device.queue.submit([e.finish()]);
	};
	let warmJobMs: number | null = null, warmSubmits = 0;
	if (WARM > 0 && warmQs) { // one warm job's GPU time, so its duty cycle (and so its power cost) can be estimated
		const tq: number[] = [];
		for (let i = 0; i < 20; i++) {
			warmJob(true);
			const e = device.createCommandEncoder(); e.copyBufferToBuffer(resolve, 0, read, 48, 16); device.queue.submit([e.finish()]);
			await read.mapAsync(GPUMapMode.READ); const t = new BigUint64Array(read.getMappedRange(), 48, 2); tq.push(Number(t[1]! - t[0]!) / 1e6); read.unmap();
		}
		warmJobMs = tq.sort((x, y) => x - y)[10]!;
	}
	let slot = performance.now();
	for (let r = 0; r < WARMUP + ROWS; r++) {
		if (PACE > 0) {
			slot += PACE;
			if (WARM > 0) { // fill the gap with warm jobs, stopping one interval before the row starts
				while (slot - performance.now() > WARM) { warmJob(); if (r >= WARMUP) warmSubmits++; await new Promise((res) => setTimeout(res, WARM)); }
			}
			const wait = slot - performance.now(); if (wait > 0) await new Promise((res) => setTimeout(res, wait));
		}
		const t0 = performance.now();
		device.queue.writeBuffer(resid, 0, x0);
		mimi?.writeAudio(mic);
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
		for (const o of ops) { pass.setPipeline(o.pipe); pass.setBindGroup(0, o.group); pass.dispatchWorkgroups(o.x, o.y ?? 1); }
		pass.end();
		if (qs) enc.resolveQuerySet(qs, 0, 2, resolve, 0);
		enc.copyBufferToBuffer(ids, 0, read, 0, 48);
		if (qs) enc.copyBufferToBuffer(resolve, 0, read, 48, 16);
		if (mimi) { enc.copyBufferToBuffer(mimi.audioOut, 0, read, 128, 1920 * 4); enc.copyBufferToBuffer(mimi.codes, 0, read, 64, 32); enc.copyBufferToBuffer(mimi.lat, 0, read, 128 + 1920 * 4, 512 * 4); } // audio → AudioWorklet
		const cb = enc.finish(); const t1 = performance.now();
		device.queue.submit([cb]);
		await read.mapAsync(GPUMapMode.READ); // the codes must reach the CPU each row (Mimi decode + next-row input)
		const t2 = performance.now();
		const m = read.getMappedRange(); const t = new BigUint64Array(m, 48, 2); const g = Number(t[1]! - t[0]!) / 1e6;
		if (r === WARMUP + ROWS - 1) { // output receipt: same weights and input give the same codes, so kernel changes can be checked
			const a = new Float32Array(m, 128, 1920); let s = 0; for (const x of a) s += Math.abs(x);
			let z = 0; for (const x of new Float32Array(m, 128 + 1920 * 4, 512)) z += Math.abs(x);
			check = { ids: [...new Uint32Array(m, 0, 9)], mimi_codes: [...new Uint32Array(m, 64, 8)], latent_abs_sum: Number(z.toPrecision(6)), audio_abs_sum: Number(s.toPrecision(6)) };
		}
		read.unmap();
		if (r >= WARMUP) { wall.push(t2 - t0); encodeMs.push(t1 - t0); if (qs && g > 0) gpu.push(g); }
	}
	const q = (a: number[], p: number) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))] ?? NaN; };
	const r2 = (x: number) => Math.round(x * 100) / 100;
	const result = {
		model: B.repo, model_id: MODEL, logical_layer_visits: SCHEDULE.length, parts: PARTS, fuse: FUSE, pace_ms: PACE, warm_ms: WARM, warm_iters: WARM ? WARM_ITERS : undefined, warm_job_gpu_ms: warmJobMs ?? undefined,
		warm_gpu_duty: WARM > 0 && PACE > 0 && warmJobMs !== null ? Number(((warmSubmits * warmJobMs) / (ROWS * PACE)).toPrecision(3)) : undefined, ctx: CTX, rows: ROWS, adapter: `${adapter.info.vendor}/${adapter.info.architecture}`, subgroups: sub, userAgent: navigator.userAgent,
		grouped: GROUPED, dispatches: ops.length, weight_gb: r2(weightBytes / 1e9), q4_matvec_weight_bytes: weightBytes, backbone_q4_matvec_weight_bytes: weightBytes - depthWeightBytes, depth_q4_matvec_weight_bytes: depthWeightBytes,
		mimi_weight_mb: Math.round(mimiBytes / 1e6), published_backbone_bytes: publishedBackboneBytes, published_row_bytes: publishedRowBytes, bf16_controller_weight_bytes: bf16WeightBytes, adapter_weight_bytes: adapterWeightBytes, adapter_weight_mb: r2(adapterWeightBytes / 1e6), gpu_errors: gpuErrors,
		row_ms_p50: r2(q(wall, 0.5)), row_ms_p75: r2(q(wall, 0.75)), row_ms_p90: r2(q(wall, 0.9)), row_ms_p95: r2(q(wall, 0.95)), row_ms_max: r2(q(wall, 1)), encode_ms_p50: r2(q(encodeMs, 0.5)),
		gpu_ms_p50: gpu.length ? r2(q(gpu, 0.5)) : null, gpu_ms_p95: gpu.length ? r2(q(gpu, 0.95)) : null, late_rows_over_60ms: wall.filter((x) => x > 60).length, late_rows_over_75ms: wall.filter((x) => x > 75).length, row_ms_trace: wall, // every measured row, in order, for ../eval/step-jitter.ts
		weight_gbs_at_p50: r2((weightBytes + bf16WeightBytes + lookupBytes + mimiBytes) / 1e9 / (q(wall, 0.5) / 1e3)), small_conv: SMALL_CONV, check,
		profile: PROFILE && qs ? await profile(device, ops) : undefined,
	};
	log(JSON.stringify(result, null, 1));
	done(result);
}
// GPU µs per tag (median of 10 rows), one timestamped pass per dispatch; top 20 by total
async function profile(device: GPUDevice, ops: Op[]) {
	const n = ops.length, qs = device.createQuerySet({ type: "timestamp", count: 2 * n });
	const res = device.createBuffer({ size: 16 * n, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
	const rd = device.createBuffer({ size: 16 * n, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const per: number[][] = ops.map(() => []);
	for (let r = 0; r < 10; r++) {
		const enc = device.createCommandEncoder();
		ops.forEach((o, i) => { const p = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
			p.setPipeline(o.pipe); p.setBindGroup(0, o.group); p.dispatchWorkgroups(o.x, o.y ?? 1); p.end(); });
		enc.resolveQuerySet(qs, 0, 2 * n, res, 0); enc.copyBufferToBuffer(res, 0, rd, 0, 16 * n);
		device.queue.submit([enc.finish()]); await rd.mapAsync(GPUMapMode.READ);
		const t = new BigUint64Array(rd.getMappedRange()); for (let i = 0; i < n; i++) per[i]!.push(Number(t[2 * i + 1]! - t[2 * i]!) / 1e3); rd.unmap();
	}
	const by = new Map<string, { us: number; n: number }>();
	ops.forEach((o, i) => { const k = o.tag ?? (o.pipe.label || "op"), m = [...per[i]!].sort((a, b) => a - b)[5]!, e = by.get(k) ?? { us: 0, n: 0 }; e.us += m; e.n++; by.set(k, e); });
	const rows = [...by].sort((a, b) => b[1].us - a[1].us);
	return { total_us: Math.round(rows.reduce((a, [, e]) => a + e.us, 0)), top: rows.slice(0, 20).map(([k, e]) => `${k} ×${e.n}: ${Math.round(e.us)} µs`) };
}
// window.benchResult for a same-origin tab; the postMessage is how commons-host webgpu-run (cross-origin iframe) sees the end
const done = (result: object) => {
	(window as any).benchResult = (window as any).__BENCH_RESULT__ = result;
	// Chrome's GPU window has no referrer. Still send to the exact embedding origin.
	const host = document.referrer ? new URL(document.referrer).origin : location.ancestorOrigins?.[0];
	if (parent !== window && host && host !== "null") parent.postMessage({ type: "commons:bench-result", done: true, result, text: out.textContent?.slice(-6000), title: document.title }, host);
};
main().catch((e) => { log(`ERROR: ${e?.stack ?? e}`); done({ error: String(e) }); });
