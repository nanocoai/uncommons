// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification & benchmark for bandwidth-aware fused Inkling 2 Mini ops (inkling-ops.ts):
//   Phase 1 (Verification-First): Exact GPU-vs-FP32 CPU reference checks for all fused kernels across
//     both subgroup and workgroup reduction paths, including multi-WG loop control, 3-step Conv4 recurrence,
//     1024-ring wraparound feeding directly into attention.ts (zero kvWrite), 32-WG 128-expert bias-assisted
//     top-8 routing (f32 & f16), tiny-cap overflow safety, deterministic argmax tie-breaking, and unfused parity.
//   Phase 2 (Elementwise & Control Sweep): Interleaved GPU-timestamp A/B of all 48 Inkling visits of
//     non-matmul/non-attention ops (unfused 1-WG router vs bandwidth-aware multi-WG fused f32 & f16 router)
//     plus per-kernel isolated breakdown (directly exposing 1-WG vs 32-WG router scaling on real silicon).
//   Phase 3 (Synthetic 48-Visit Scaffold Workload): Combines landed kernels.ts (interleaved
//     expertGateUp w/ 4/25 caps, expertDown, QKV, Wo matvecAdd, 201k LM head) + attention.ts (40 local
//     1024-ring + 8 global) + inkling-ops.ts in ONE compute pass at ctx = 1K, 4K, 16K, 32K.
//     All timed passes use finite zero-mean Q4/f16 weights and assert finite nonzero logits & hidden state.

import {
	attentionParams,
	attentionSpan,
	CHUNK,
	createAttentionPipelines,
	createAttentionScratch,
	HEAD_DIM,
	kvSlotWords,
	referenceAttention,
	type AttentionStep,
} from "./attention.ts";
import {
	createInklingFusedPipelines,
	ctrlDownWorkgroups,
	ctrlMixWorkgroups,
	loopCtrlParams,
	normXSumParams,
	packF16Pairs,
	postQkvParams,
	PRE_ATTN_BANK_MIX,
	PRE_ATTN_CONV4,
	PRE_ATTN_SAVE_PRELUDE,
	preAttnParams,
	referenceLoopCtrl,
	referenceNormXSum,
	referencePostQkvKvWrite,
	referencePreAttn,
	referenceRouter,
	referenceSoftcapArgmax,
	roundF16Array,
	routerScoresParams,
	routerScoresWorkgroups,
	routerTopKParams,
	softcapArgmaxParams,
} from "./inkling-ops.ts";
import {
	createDecodePipeline,
	createXSumPipeline,
	dims,
	outputRows,
	subgroupsUsable,
	workgroupsFor,
	type MatVecVariant,
	type Reduction,
} from "./kernels.ts";
import { q4ByteLength, seededRandom, toF16Bits } from "./q4.ts";

const qsParams = new URLSearchParams(location.search);
let REPS = 5;
let CONTEXTS = [1024, 4096, 16384, 32768];
let CHECK_ONLY = false;

function readOptions() {
	const reps = Number(qsParams.get("reps") ?? 5);
	const contexts = (qsParams.get("contexts") ?? "1024,4096,16384,32768").split(",").map(Number);
	if (!Number.isInteger(reps) || reps < 3 || reps > 20) throw new RangeError("reps must be an integer from 3 to 20");
	if (contexts.length > 8 || contexts.some(c => !Number.isInteger(c) || c < 1 || c > 32768) || new Set(contexts).size !== contexts.length) {
		throw new RangeError("contexts must contain 1 to 8 distinct integer lengths from 1 to 32768");
	}
	return { reps, contexts, checkOnly: qsParams.has("checkOnly") };
}

/** Exact Inkling 2 Mini text decoder dimensions (thinkingmachines/Inkling-2-Mini config.json). */
const INKLING = {
	hidden: 2304,
	numHeads: 24,
	kvHeads: 8,
	group: 3,
	qDim: 24 * HEAD_DIM, // 3072
	kvDim: 8 * HEAD_DIM, // 1024
	qkvRows: 24 * HEAD_DIM + 2 * 8 * HEAD_DIM, // 5120
	experts: 128,
	topk: 8,
	inter: 1152,
	vocab: 201024,
	ctrlRank: 64,
	window: 1024,
	physicalLayers: 24,
};

const range = (from: number, to: number) => Array.from({ length: to - from }, (_, i) => from + i);
/** 6 prelude + 3×12 middle + 6 postlude = 48 visits (40 local 1024-ring + 8 global where physLayer % 6 === 5). */
const VISITS = [...range(0, 6), ...range(6, 18), ...range(6, 18), ...range(6, 18), ...range(18, 24)];

interface Dev {
	device: GPUDevice;
	info: GPUAdapterInfo;
	timestamps: boolean;
	hasSubgroups: boolean;
}

type RecordPass = (pass: GPUComputePassEncoder) => void;

const randomTensor = (rand: () => number, n: number, scale: number) =>
	Float32Array.from({ length: n }, () => (rand() * 2 - 1) * scale);

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
	let m = 0;
	for (let i = 0; i < a.length; i++) {
		const d = Math.abs(a[i]! - b[i]!);
		if (Number.isNaN(d)) return Infinity;
		if (d > m) m = d;
	}
	return m;
}

function rms(a: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < a.length; i++) s += a[i]! * a[i]!;
	return Math.sqrt(s / Math.max(1, a.length));
}

function storage(device: GPUDevice, src: ArrayBufferView | number, extra = 0): GPUBuffer {
	const bytes = typeof src === "number" ? src : src.byteLength;
	const size = Math.max(16, Math.ceil(bytes / 4) * 4);
	const buf = device.createBuffer({
		size,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extra,
	});
	if (typeof src !== "number") device.queue.writeBuffer(buf, 0, src.buffer, src.byteOffset, src.byteLength);
	return buf;
}

function uniform(device: GPUDevice, src: ArrayBufferView | ArrayBuffer): GPUBuffer {
	const bytes = src instanceof ArrayBuffer ? new Uint8Array(src) : new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
	const buf = device.createBuffer({
		size: Math.max(16, Math.ceil(bytes.byteLength / 16) * 16),
		usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
	});
	device.queue.writeBuffer(buf, 0, bytes);
	return buf;
}

function bind(device: GPUDevice, pipeline: GPUComputePipeline, entries: [number, GPUBuffer | GPUBufferBinding][]): GPUBindGroup {
	return device.createBindGroup({
		layout: pipeline.getBindGroupLayout(0),
		entries: entries.map(([binding, res]) => ({
			binding,
			resource: "buffer" in res ? res : { buffer: res },
		})),
	});
}

async function readFloats(device: GPUDevice, buf: GPUBuffer, count: number): Promise<Float32Array> {
	const bytes = count * 4;
	const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf, 0, staging, 0, bytes);
	device.queue.submit([enc.finish()]);
	await staging.mapAsync(GPUMapMode.READ);
	const out = new Float32Array(staging.getMappedRange()).slice();
	staging.unmap();
	staging.destroy();
	return out;
}

async function readU32s(device: GPUDevice, buf: GPUBuffer, count: number): Promise<Uint32Array> {
	const bytes = count * 4;
	const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
	const enc = device.createCommandEncoder();
	enc.copyBufferToBuffer(buf, 0, staging, 0, bytes);
	device.queue.submit([enc.finish()]);
	await staging.mapAsync(GPUMapMode.READ);
	const out = new Uint32Array(staging.getMappedRange()).slice();
	staging.unmap();
	staging.destroy();
	return out;
}

/** Valid finite zero-mean Q4G64 weights (nibble mean 7.5 * 0.002 + (-0.015) = 0.0) so 48 visits stay bounded. */
function makeFiniteQ4Weights(rows: number, cols: number, seed: number) {
	const rand = seededRandom(seed);
	const words = new Uint32Array((rows * cols) / 8);
	for (let i = 0; i < words.length; i++) words[i] = (rand() * 0x100000000) >>> 0;
	const sb = toF16Bits(0.002) | (toF16Bits(-0.015) << 16);
	return { words, scaleBias: new Uint32Array((rows * cols) / 64).fill(sb) };
}

/** Valid finite packed f16 KV slot words (non-zero small values so attention outputs stay well-conditioned). */
function makeFiniteF16KvWords(positions: number, kvHeads: number, seed: number): Uint32Array {
	const rand = seededRandom(seed);
	const total = kvSlotWords(positions, kvHeads);
	const pat = new Uint32Array(1024);
	for (let i = 0; i < pat.length; i++) {
		const a = (rand() * 2 - 1) * 0.25;
		const b = (rand() * 2 - 1) * 0.25;
		pat[i] = toF16Bits(a) | (toF16Bits(b) << 16);
	}
	const words = new Uint32Array(total);
	for (let off = 0; off < total; off += pat.length) {
		const n = Math.min(pat.length, total - off);
		words.set(pat.subarray(0, n), off);
	}
	return words;
}

// ---------------------------------------------------------------------------
// Unfused Baseline WGSL Shaders (matches separate-op / 1-WG router pattern)
// ---------------------------------------------------------------------------

const UNFUSED_CTRL_DOWN_WGSL = /* wgsl */ `
struct P { hidden: u32, rank: u32, _0: u32, _1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> H: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> WDown: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> Z: array<f32>;
fn load4(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let r = gid.x;
	if (r >= p.rank) { return; }
	let vec4H = p.hidden >> 2u;
	var acc = 0.0;
	for (var c = 0u; c < vec4H; c++) { acc += dot(load4(WDown[r * vec4H + c]), H[c]); }
	Z[r] = acc / (1.0 + exp(-clamp(acc, -20.0, 20.0)));
}`;

const UNFUSED_CTRL_UP_WGSL = /* wgsl */ `
struct P { hidden: u32, rank: u32, _0: u32, _1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Z: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> Out: array<vec4<f32>>;
fn load4(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }
fn sig4(x: vec4<f32>) -> vec4<f32> { return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-20.0), vec4<f32>(20.0)))); }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	let vec4H = p.hidden >> 2u;
	if (c >= vec4H) { return; }
	var acc = vec4<f32>(0.0);
	for (var r = 0u; r < p.rank; r++) { acc += Z[r] * load4(W[r * vec4H + c]); }
	Out[c] = sig4(acc);
}`;

const UNFUSED_CTRL_MIX_WGSL = /* wgsl */ `
struct P { hidden: u32, _0: u32, _1: u32, _2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> H: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> Prev: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> G: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> F: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let c = gid.x;
	if (c >= (p.hidden >> 2u)) { return; }
	H[c] = F[c] * Prev[c] + G[c] * H[c];
}`;

const UNFUSED_BANK_MIX_WGSL = /* wgsl */ `
struct P { hidden: u32, flags: u32, _0: u32, _1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> H: array<f32>;
@group(0) @binding(2) var<storage, read_write> Prelude: array<f32>;
@group(0) @binding(3) var<storage, read> Gain: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let d = gid.x;
	if (d >= p.hidden) { return; }
	var x = H[d];
	if ((p.flags & 2u) != 0u) { Prelude[d] = x; }
	if ((p.flags & 1u) != 0u) { x = Prelude[d] + Gain[d] * x; H[d] = x; }
}`;

const UNFUSED_RMSNORM_WGSL = /* wgsl */ `
struct P { hidden: u32, normOff: u32, eps: f32, _0: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
	var sq = 0.0;
	for (var d = lid; d < p.hidden; d += 256u) { let v = X[d]; sq += v * v; }
	red[lid] = sq;
	workgroupBarrier();
	for (var st = 128u; st > 0u; st >>= 1u) { if (lid < st) { red[lid] += red[lid + st]; } workgroupBarrier(); }
	let inv = inverseSqrt(red[0] / f32(p.hidden) + p.eps);
	for (var d = lid; d < p.hidden; d += 256u) { Y[d] = X[d] * inv * W[p.normOff + d]; }
}`;

const UNFUSED_CONV4_WGSL = /* wgsl */ `
struct P { hidden: u32, stateOff: u32, _0: u32, _1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> State: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let d = gid.x;
	let h = p.hidden;
	if (d >= h) { return; }
	let x0 = X[d];
	let sb = p.stateOff;
	let s1 = State[sb + d];
	let s2 = State[sb + h + d];
	let s3 = State[sb + 2u * h + d];
	Y[d] = W[d] * x0 + W[h + d] * s1 + W[2u * h + d] * s2 + W[3u * h + d] * s3;
	State[sb + 2u * h + d] = s2;
	State[sb + h + d] = s1;
	State[sb + d] = x0;
}`;

const UNFUSED_ROPE_WGSL = /* wgsl */ `
struct P { numHeads: u32, kvHeads: u32, qDim: u32, pos: u32, ropeTheta: f32, _0: u32, _1: u32, _2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> QKV: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let i = lid.x;
	let angle = f32(p.pos) / pow(p.ropeTheta, f32(2u * i) / 128.0);
	let c = cos(angle); let s = sin(angle);
	let idx = wg.x * 128u + 2u * i;
	let x0 = QKV[idx]; let x1 = QKV[idx + 1u];
	QKV[idx] = x0 * c - x1 * s;
	QKV[idx + 1u] = x0 * s + x1 * c;
}`;

const UNFUSED_QK_CLIP_WGSL = /* wgsl */ `
struct P { numHeads: u32, kvHeads: u32, qClip: f32, kClip: f32, eps: f32, _0: u32, _1: u32, _2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> QKV: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let i = lid.x;
	let idx = wg.x * 128u + 2u * i;
	let x0 = QKV[idx]; let x1 = QKV[idx + 1u];
	red[i] = x0 * x0 + x1 * x1;
	workgroupBarrier();
	for (var st = 32u; st > 0u; st >>= 1u) { if (i < st) { red[i] += red[i + st]; } workgroupBarrier(); }
	let clip = select(p.kClip, p.qClip, wg.x < p.numHeads);
	if (clip > 0.0) {
		let nrm = sqrt(red[0] + p.eps);
		let sc = select(1.0, clip / nrm, nrm > clip);
		QKV[idx] = x0 * sc; QKV[idx + 1u] = x1 * sc;
	}
}`;

const UNFUSED_VNORM_WGSL = /* wgsl */ `
struct P { vOff: u32, kvHeads: u32, eps: f32, _0: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> QKV: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let i = lid.x;
	let hb = wg.x * 128u + 2u * i;
	let idx = p.vOff + hb;
	let v0 = QKV[idx]; let v1 = QKV[idx + 1u];
	red[i] = v0 * v0 + v1 * v1;
	workgroupBarrier();
	for (var st = 32u; st > 0u; st >>= 1u) { if (i < st) { red[i] += red[i + st]; } workgroupBarrier(); }
	let inv = inverseSqrt(red[0] / 128.0 + p.eps);
	QKV[idx] = v0 * inv * W[hb];
	QKV[idx + 1u] = v1 * inv * W[hb + 1u];
}`;

/** Single-workgroup 128-thread router scoring (matches q4-engine.ts's original 1-WG router). */
const SINGLE_WG_ROUTER_DOT_WGSL = /* wgsl */ `
struct P { hidden: u32, numExperts: u32, _0: u32, _1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> W: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Scores: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32) {
	if (lane >= p.numExperts) { return; }
	let vec4H = p.hidden >> 2u;
	let off = lane * vec4H;
	var acc = 0.0;
	for (var c = 0u; c < vec4H; c++) { acc += dot(W[off + c], X[c]); }
	Scores[lane] = acc;
}`;

/** Single-thread serial top-K selection (matches q4-engine.ts's original serial top-K loop). */
const SERIAL_ROUTER_TOPK_WGSL = /* wgsl */ `
struct P { numExperts: u32, topK: u32, routeScale: f32, _0: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Scores: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> Gates: array<f32>;
@compute @workgroup_size(1)
fn main() {
	var u0 = 0u; var u1 = 0u; var u2 = 0u; var u3 = 0u;
	var picked: array<f32, 8>;
	var maxR = -3.402823e38;
	for (var k = 0u; k < p.topK; k++) {
		var bestE = 0xffffffffu; var bestS = -3.402823e38;
		for (var e = 0u; e < p.numExperts; e++) {
			let w = e >> 5u; let b = 1u << (e & 31u);
			let taken = select(select(select((u3 & b) != 0u, (u2 & b) != 0u, w == 2u), (u1 & b) != 0u, w == 1u), (u0 & b) != 0u, w == 0u);
			if (!taken) {
				let s = Scores[e] + Bias[e];
				if (bestE == 0xffffffffu || s > bestS) { bestS = s; bestE = e; }
			}
		}
		let bw = bestE >> 5u; let bb = 1u << (bestE & 31u);
		if (bw == 0u) { u0 |= bb; } else if (bw == 1u) { u1 |= bb; } else if (bw == 2u) { u2 |= bb; } else { u3 |= bb; }
		Ids[k] = bestE;
		let rv = Scores[bestE]; picked[k] = rv;
		if (rv > maxR) { maxR = rv; }
	}
	var sumE = 0.0;
	for (var k = 0u; k < p.topK; k++) { picked[k] = exp(picked[k] - maxR); sumE += picked[k]; }
	let inv = p.routeScale / max(sumE, 1e-12);
	for (var k = 0u; k < p.topK; k++) { Gates[k] = picked[k] * inv; }
}`;

interface UnfusedPipelines {
	ctrlDown: GPUComputePipeline;
	ctrlUp: GPUComputePipeline;
	ctrlMix: GPUComputePipeline;
	bankMix: GPUComputePipeline;
	rmsNorm: GPUComputePipeline;
	conv4: GPUComputePipeline;
	rope: GPUComputePipeline;
	qkClip: GPUComputePipeline;
	vNorm: GPUComputePipeline;
	singleWgRouterDot: GPUComputePipeline;
	serialRouterTopK: GPUComputePipeline;
	xsum: GPUComputePipeline;
}

function createUnfusedPipelines(device: GPUDevice): UnfusedPipelines {
	const mk = (label: string, code: string) =>
		device.createComputePipeline({ label, layout: "auto", compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" } });
	return {
		ctrlDown: mk("u_ctrl_down", UNFUSED_CTRL_DOWN_WGSL),
		ctrlUp: mk("u_ctrl_up", UNFUSED_CTRL_UP_WGSL),
		ctrlMix: mk("u_ctrl_mix", UNFUSED_CTRL_MIX_WGSL),
		bankMix: mk("u_bank_mix", UNFUSED_BANK_MIX_WGSL),
		rmsNorm: mk("u_rmsnorm", UNFUSED_RMSNORM_WGSL),
		conv4: mk("u_conv4", UNFUSED_CONV4_WGSL),
		rope: mk("u_rope", UNFUSED_ROPE_WGSL),
		qkClip: mk("u_qk_clip", UNFUSED_QK_CLIP_WGSL),
		vNorm: mk("u_vnorm", UNFUSED_VNORM_WGSL),
		singleWgRouterDot: mk("u_router_dot_1wg", SINGLE_WG_ROUTER_DOT_WGSL),
		serialRouterTopK: mk("u_router_topk_serial", SERIAL_ROUTER_TOPK_WGSL),
		xsum: createXSumPipeline(device),
	};
}

// ---------------------------------------------------------------------------
// Interleaved Round-Robin GPU Timestamp Harness
// ---------------------------------------------------------------------------

async function timeInterleaved(
	dev: Dev,
	records: RecordPass[],
	targetMs = 45,
	beforePass?: (enc: GPUCommandEncoder) => void,
): Promise<{ best: number; median: number; repeats: number }[]> {
	const { device, timestamps } = dev;
	const runOne = async (record: RecordPass, repeat: number, timed: boolean): Promise<number> => {
		const enc = device.createCommandEncoder();
		if (beforePass) beforePass(enc);
		const qs = timed && timestamps ? device.createQuerySet({ type: "timestamp", count: 2 }) : undefined;
		const pass = enc.beginComputePass(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
		for (let i = 0; i < repeat; i++) record(pass);
		pass.end();
		let read: GPUBuffer | undefined;
		let resolve: GPUBuffer | undefined;
		if (qs) {
			resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
			read = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
			enc.resolveQuerySet(qs, 0, 2, resolve, 0);
			enc.copyBufferToBuffer(resolve, 0, read, 0, 16);
		}
		const t0 = performance.now();
		device.queue.submit([enc.finish()]);
		await device.queue.onSubmittedWorkDone();
		let ms = performance.now() - t0;
		if (read) {
			await read.mapAsync(GPUMapMode.READ);
			const ts = new BigUint64Array(read.getMappedRange());
			const gpuMs = Number(ts[1]! - ts[0]!) / 1e6;
			read.unmap();
			read.destroy();
			if (gpuMs > 0) ms = gpuMs;
		}
		resolve?.destroy();
		qs?.destroy();
		return ms;
	};
	const single = records.map(() => Infinity);
	const warmUntil = performance.now() + 200;
	while (performance.now() < warmUntil) {
		for (let i = 0; i < records.length; i++) single[i] = Math.min(single[i]!, await runOne(records[i]!, 1, false));
	}
	const repeats = single.map((ms) => Math.max(1, Math.min(64, Math.ceil(targetMs / Math.max(ms, 0.05)))));
	const times: number[][] = records.map(() => []);
	for (let r = 0; r < REPS; r++) {
		for (let i = 0; i < records.length; i++) {
			times[i]!.push((await runOne(records[i]!, repeats[i]!, true)) / repeats[i]!);
		}
	}
	return times.map((arr, i) => {
		const s = [...arr].sort((a, b) => a - b);
		return { best: +s[0]!.toFixed(4), median: +s[Math.floor(s.length / 2)]!.toFixed(4), repeats: repeats[i]! };
	});
}

// ---------------------------------------------------------------------------
// Phase 1: Verification-First Exactness Checks
// ---------------------------------------------------------------------------

interface CheckRow {
	name: string;
	mode: string;
	maxAbsErr: number;
	pass: boolean;
	detail?: string;
}

async function runExactnessSuite(dev: Dev): Promise<CheckRow[]> {
	const { device } = dev;
	const rows: CheckRow[] = [];
	const reductions: Reduction[] = dev.hasSubgroups ? ["subgroup", "workgroup"] : ["workgroup"];
	const unfused = createUnfusedPipelines(device);

	for (const red of reductions) {
		const pipes = createInklingFusedPipelines(device, red);

		// 1. Multi-WG loop control (ctrlDownSilu + ctrlGainForgetMix) at compact (128, r=16) & Inkling (2304, r=64)
		for (const [hidden, rank] of [[128, 16], [2304, 64]] as const) {
			const rand = seededRandom(hidden * 13 + rank);
			const h0 = randomTensor(rand, hidden, 0.6);
			const prev = randomTensor(rand, hidden, 0.6);
			const wDownRaw = randomTensor(rand, rank * hidden, 0.08);
			const wGainRaw = randomTensor(rand, rank * hidden, 0.08);
			const wForgetRaw = randomTensor(rand, rank * hidden, 0.08);
			const ref = referenceLoopCtrl(h0, prev, roundF16Array(wDownRaw), roundF16Array(wGainRaw), roundF16Array(wForgetRaw), hidden, rank);

			const hBuf = storage(device, h0);
			const prevBuf = storage(device, prev);
			const zBuf = storage(device, rank * 4);
			const wdBuf = storage(device, packF16Pairs(wDownRaw));
			const wgBuf = storage(device, packF16Pairs(wGainRaw));
			const wfBuf = storage(device, packF16Pairs(wForgetRaw));
			const pU = uniform(device, loopCtrlParams(hidden, rank));

			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipes.ctrlDownSilu);
			pass.setBindGroup(0, bind(device, pipes.ctrlDownSilu, [[0, pU], [1, hBuf], [2, wdBuf], [3, zBuf]]));
			pass.dispatchWorkgroups(ctrlDownWorkgroups(rank));
			pass.setPipeline(pipes.ctrlGainForgetMix);
			pass.setBindGroup(0, bind(device, pipes.ctrlGainForgetMix, [[0, pU], [1, hBuf], [2, prevBuf], [3, zBuf], [4, wgBuf], [5, wfBuf]]));
			pass.dispatchWorkgroups(ctrlMixWorkgroups(hidden));
			pass.end();
			device.queue.submit([enc.finish()]);
			const gpuH = await readFloats(device, hBuf, hidden);
			const err = maxAbsDiff(gpuH, ref);
			rows.push({ name: `multiWgLoopCtrl(${hidden},r=${rank})`, mode: red, maxAbsErr: err, pass: err < 2e-5 });

			if (red === reductions[0] && hidden === 2304) {
				const uhBuf = storage(device, h0);
				const gBuf = storage(device, hidden * 4);
				const fBuf = storage(device, hidden * 4);
				const e2 = device.createCommandEncoder();
				const p2 = e2.beginComputePass();
				p2.setPipeline(unfused.ctrlDown);
				p2.setBindGroup(0, bind(device, unfused.ctrlDown, [[0, pU], [1, uhBuf], [2, wdBuf], [3, zBuf]]));
				p2.dispatchWorkgroups(Math.ceil(rank / 64));
				p2.setPipeline(unfused.ctrlUp);
				p2.setBindGroup(0, bind(device, unfused.ctrlUp, [[0, pU], [1, zBuf], [2, wgBuf], [3, gBuf]]));
				p2.dispatchWorkgroups(Math.ceil(hidden / 4 / 64));
				p2.setPipeline(unfused.ctrlUp);
				p2.setBindGroup(0, bind(device, unfused.ctrlUp, [[0, pU], [1, zBuf], [2, wfBuf], [3, fBuf]]));
				p2.dispatchWorkgroups(Math.ceil(hidden / 4 / 64));
				p2.setPipeline(unfused.ctrlMix);
				p2.setBindGroup(0, bind(device, unfused.ctrlMix, [[0, uniform(device, new Uint32Array([hidden, 0, 0, 0]))], [1, uhBuf], [2, prevBuf], [3, gBuf], [4, fBuf]]));
				p2.dispatchWorkgroups(Math.ceil(hidden / 4 / 64));
				p2.end();
				device.queue.submit([e2.finish()]);
				const uErr = maxAbsDiff(await readFloats(device, uhBuf, hidden), ref);
				rows.push({ name: `unfusedLoopCtrl(${hidden},r=${rank})`, mode: "baseline", maxAbsErr: uErr, pass: uErr < 2e-5 });
				uhBuf.destroy(); gBuf.destroy(); fBuf.destroy();
			}
			hBuf.destroy(); prevBuf.destroy(); zBuf.destroy(); wdBuf.destroy(); wgBuf.destroy(); wfBuf.destroy();
		}

		// 2. fusedPreAttn: 3-step Conv4 recurrence + SAVE_PRELUDE + BANK_MIX + BYPASS_CONV + full 2304
		for (const [label, hidden, flags, steps] of [
			["conv4_3step_128", 128, PRE_ATTN_CONV4, 3],
			["savePrelude_128", 128, PRE_ATTN_SAVE_PRELUDE | PRE_ATTN_CONV4, 1],
			["bankMix_2304", 2304, PRE_ATTN_BANK_MIX | PRE_ATTN_CONV4, 2],
			["bypassConv_2304", 2304, 0, 1],
		] as const) {
			const rand = seededRandom(hidden * 29 + flags * 7 + steps);
			let hArr: Float32Array = randomTensor(rand, hidden, 0.8);
			let prelArr: Float32Array = randomTensor(rand, hidden, 0.5);
			const gainArr = randomTensor(rand, hidden, 0.4);
			const normW = randomTensor(rand, 2 * hidden, 0.5).map((v) => v + 1.0);
			const convW = randomTensor(rand, 4 * hidden, 0.4);
			let csArr: Float32Array = randomTensor(rand, 3 * hidden, 0.3);
			const hBuf = storage(device, hArr);
			const pBuf = storage(device, prelArr);
			const gBuf = storage(device, gainArr);
			const nwBuf = storage(device, normW);
			const cwBuf = storage(device, convW);
			const csBuf = storage(device, csArr);
			const outBuf = storage(device, hidden * 4);
			const xsBuf = storage(device, (hidden / 32) * 4);
			const bg = bind(device, pipes.preAttn, [
				[0, uniform(device, preAttnParams(hidden, hidden, 0, flags, 1e-5))],
				[1, hBuf], [2, pBuf], [3, gBuf], [4, nwBuf], [5, cwBuf], [6, csBuf], [7, outBuf], [8, xsBuf],
			]);
			let refOut!: ReturnType<typeof referencePreAttn>;
			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipes.preAttn);
			pass.setBindGroup(0, bg);
			for (let s = 0; s < steps; s++) {
				pass.dispatchWorkgroups(1);
				refOut = referencePreAttn(hArr, prelArr, gainArr, normW, hidden, convW, csArr, 0, hidden, flags, 1e-5);
				hArr = refOut.h; prelArr = refOut.prelude; csArr = refOut.convState;
			}
			pass.end();
			device.queue.submit([enc.finish()]);
			const err = Math.max(
				maxAbsDiff(await readFloats(device, hBuf, hidden), refOut.h),
				maxAbsDiff(await readFloats(device, pBuf, hidden), refOut.prelude),
				maxAbsDiff(await readFloats(device, csBuf, 3 * hidden), refOut.convState),
				maxAbsDiff(await readFloats(device, outBuf, hidden), refOut.convOut),
				maxAbsDiff(await readFloats(device, xsBuf, hidden / 32), refOut.xsum),
			);
			rows.push({ name: `fusedPreAttn(${label})`, mode: red, maxAbsErr: err, pass: err < 2e-5 });
			hBuf.destroy(); pBuf.destroy(); gBuf.destroy(); nwBuf.destroy(); cwBuf.destroy(); csBuf.destroy(); outBuf.destroy(); xsBuf.destroy();
		}

		// 3. fusedNormXSum + multi-WG routerScores (f32 & f16) + routerTopK w/ expProbsBias & routeScale
		for (const [hidden, E, topK, f16] of [
			[128, 16, 4, false],
			[2304, 128, 8, false],
			[2304, 128, 8, true],
		] as const) {
			const rand = seededRandom(hidden + E * 17 + topK * 3 + (f16 ? 1 : 0));
			const hArr = randomTensor(rand, hidden, 0.7);
			const normW = randomTensor(rand, 2 * hidden, 0.3).map((v) => v + 1.0);
			const rwRaw = randomTensor(rand, E * hidden, 0.08);
			const rwRef = f16 ? roundF16Array(rwRaw) : rwRaw;
			const expBias = randomTensor(rand, E, 0.6);
			const routeScale = 2.5;
			const refNorm = referenceNormXSum(hArr, normW, hidden, hidden, 1e-5);
			const refRoute = referenceRouter(refNorm.normOut, rwRef, expBias, hidden, E, topK, routeScale);

			const hBuf = storage(device, hArr);
			const nwBuf = storage(device, normW);
			const noBuf = storage(device, hidden * 4);
			const xsBuf = storage(device, (hidden / 32) * 4);
			const rwBuf = storage(device, f16 ? packF16Pairs(rwRaw) : rwRaw);
			const scoresBuf = storage(device, E * 4);
			const ebBuf = storage(device, expBias);
			const idsBuf = storage(device, topK * 4);
			const gBuf = storage(device, topK * 4);
			const scorePipe = f16 ? pipes.routerScoresF16 : pipes.routerScoresF32;

			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(pipes.normXSum);
			pass.setBindGroup(0, bind(device, pipes.normXSum, [
				[0, uniform(device, normXSumParams(hidden, hidden, 1e-5))], [1, hBuf], [2, nwBuf], [3, noBuf], [4, xsBuf],
			]));
			pass.dispatchWorkgroups(1);
			pass.setPipeline(scorePipe);
			pass.setBindGroup(0, bind(device, scorePipe, [
				[0, uniform(device, routerScoresParams(hidden, E))], [1, noBuf], [2, rwBuf], [3, scoresBuf],
			]));
			pass.dispatchWorkgroups(routerScoresWorkgroups(E));
			pass.setPipeline(pipes.routerTopK);
			pass.setBindGroup(0, bind(device, pipes.routerTopK, [
				[0, uniform(device, routerTopKParams(E, topK, routeScale))], [1, scoresBuf], [2, ebBuf], [3, idsBuf], [4, gBuf],
			]));
			pass.dispatchWorkgroups(1);
			pass.end();
			device.queue.submit([enc.finish()]);

			const gpuIds = await readU32s(device, idsBuf, topK);
			const idsOk = Array.from(refRoute.ids).every((v, i) => v === gpuIds[i]);
			const err = Math.max(
				maxAbsDiff(await readFloats(device, noBuf, hidden), refNorm.normOut),
				maxAbsDiff(await readFloats(device, xsBuf, hidden / 32), refNorm.xsum),
				maxAbsDiff(await readFloats(device, scoresBuf, E), refRoute.scores),
				maxAbsDiff(await readFloats(device, gBuf, topK), refRoute.gates),
			);
			rows.push({
				name: `normXSum+multiWgRouter(E${E},top${topK},h=${hidden},${f16 ? "f16" : "f32"})`,
				mode: red,
				maxAbsErr: err,
				pass: idsOk && err < 2e-5,
				detail: idsOk ? `ids=[${Array.from(gpuIds).slice(0, 4).join(",")}...]` : `ID MISMATCH gpu=${Array.from(gpuIds)} ref=${Array.from(refRoute.ids)}`,
			});
			hBuf.destroy(); nwBuf.destroy(); noBuf.destroy(); xsBuf.destroy(); rwBuf.destroy(); scoresBuf.destroy(); ebBuf.destroy(); idsBuf.destroy(); gBuf.destroy();
		}
	}

	// 4. fusedPostQkvKvWrite -> LIVE attention.ts ABI check (linear & 1024-ring wraparound, zero kvWrite!)
	const basePipes = createInklingFusedPipelines(device, reductions[0]!);
	if (dev.hasSubgroups) {
		const attnPipes = createAttentionPipelines(device, INKLING.group);
		for (const [label, step, pos, qClip, kClip, vNorm] of [
			["linear_pos16_clip_vnorm", { seqLen: 17, window: 0, ring: 0 } as AttentionStep, 16, 8.0, 8.0, true],
			["ring1024_wrap_pos1025", { seqLen: 1026, window: 1024, ring: 1024 } as AttentionStep, 1025, 10.0, 10.0, true],
		] as const) {
			const rand = seededRandom(pos * 41 + 9);
			const capacity = step.ring > 0 ? step.ring : step.seqLen;
			const allK = randomTensor(rand, step.seqLen * INKLING.kvDim, 0.25);
			const allV = randomTensor(rand, step.seqLen * INKLING.kvDim, 0.25);
			const kWords = new Uint32Array(kvSlotWords(capacity, INKLING.kvHeads));
			const vWords = new Uint32Array(kvSlotWords(capacity, INKLING.kvHeads));
			const perPosWords = INKLING.kvHeads * (HEAD_DIM / 2);
			for (let t = 0; t < step.seqLen - 1; t++) {
				const slot = step.ring > 0 ? t % step.ring : t;
				for (let i = 0; i < perPosWords; i++) {
					kWords[slot * perPosWords + i] = toF16Bits(allK[t * INKLING.kvDim + 2 * i]!) | (toF16Bits(allK[t * INKLING.kvDim + 2 * i + 1]!) << 16);
					vWords[slot * perPosWords + i] = toF16Bits(allV[t * INKLING.kvDim + 2 * i]!) | (toF16Bits(allV[t * INKLING.kvDim + 2 * i + 1]!) << 16);
				}
			}
			const qkvRaw = randomTensor(rand, INKLING.qkvRows, 1.8);
			const vNormW = randomTensor(rand, INKLING.kvDim, 0.3).map((v) => v + 1.0);
			const postCfg = { numHeads: INKLING.numHeads, kvHeads: INKLING.kvHeads, pos, ring: step.ring, ropeTheta: 10000, qClip, kClip, vNorm, eps: 1e-5 };
			const refPost = referencePostQkvKvWrite(qkvRaw, vNormW, postCfg);

			const allKF16 = roundF16Array(allK);
			const allVF16 = roundF16Array(allV);
			allKF16.set(refPost.kF16, pos * INKLING.kvDim);
			allVF16.set(refPost.vF16, pos * INKLING.kvDim);
			const refAttnOut = referenceAttention(refPost.q, allKF16, allVF16, INKLING.kvHeads, INKLING.group, step);

			const qkvBuf = storage(device, qkvRaw);
			const vnBuf = storage(device, vNormW);
			const kBuf = storage(device, kWords);
			const vBuf = storage(device, vWords);
			const chunks = attentionSpan(step).chunks;
			const scratch = createAttentionScratch(device, INKLING.numHeads, chunks);
			const attnOutBuf = storage(device, INKLING.qDim * 4);
			const attnP = uniform(device, attentionParams(step, INKLING.kvHeads));

			const enc = device.createCommandEncoder();
			const pass = enc.beginComputePass();
			pass.setPipeline(basePipes.postQkvKvWrite);
			pass.setBindGroup(0, bind(device, basePipes.postQkvKvWrite, [
				[0, uniform(device, postQkvParams(postCfg))], [1, qkvBuf], [2, vnBuf], [3, kBuf], [4, vBuf],
			]));
			pass.dispatchWorkgroups(INKLING.numHeads + INKLING.kvHeads);

			pass.setPipeline(attnPipes.partial);
			pass.setBindGroup(0, bind(device, attnPipes.partial, [
				[0, attnP], [1, { buffer: qkvBuf, offset: 0, size: INKLING.qDim * 4 }],
				[2, kBuf], [3, vBuf], [4, scratch.m], [5, scratch.l], [6, scratch.o],
			]));
			pass.dispatchWorkgroups(INKLING.kvHeads, chunks);

			pass.setPipeline(attnPipes.combine);
			pass.setBindGroup(0, bind(device, attnPipes.combine, [
				[0, attnP], [4, scratch.m], [5, scratch.l], [6, scratch.o], [7, attnOutBuf],
			]));
			pass.dispatchWorkgroups(INKLING.numHeads);
			pass.end();
			device.queue.submit([enc.finish()]);

			const qErr = maxAbsDiff(await readFloats(device, qkvBuf, INKLING.qDim), refPost.q);
			const attnErr = maxAbsDiff(await readFloats(device, attnOutBuf, INKLING.qDim), refAttnOut);
			const qTol = pos > 256 ? 1.5e-4 : 2e-5; // f32 sin/cos range reduction at large pos (~pos * 2^-24)
			rows.push({
				name: `fusedPostQkvKvWrite->attention(${label})`,
				mode: "abi-e2e",
				maxAbsErr: Math.max(qErr, attnErr),
				pass: qErr < qTol && attnErr < 1e-5,
				detail: `qErr=${qErr.toExponential(2)} attnErr=${attnErr.toExponential(2)}`,
			});
			qkvBuf.destroy(); vnBuf.destroy(); kBuf.destroy(); vBuf.destroy();
			scratch.m.destroy(); scratch.l.destroy(); scratch.o.destroy(); attnOutBuf.destroy();
		}
	}

	// 5. fusedSoftcapArgmax: 201,024 vocab w/ cap=30 (write & no-write), tiny-cap safety, cap=0 tie-break
	for (const [label, cap, writeLogits, injectTie] of [
		["vocab201k_cap30_write", 30, true, false],
		["vocab201k_cap30_nowrite", 30, false, false],
		["vocab201k_tinycap_1e-35", 1e-35, true, false],
		["vocab201k_tiebreak_lowestId", 0, false, true],
	] as const) {
		const rand = seededRandom(201024 + (writeLogits ? 1 : 0) + (injectTie ? 9 : 0));
		const logits = randomTensor(rand, INKLING.vocab, 40.0);
		if (injectTie) {
			logits[500] = 999.5;
			logits[190000] = 999.5;
		}
		const ref = referenceSoftcapArgmax(logits, cap, writeLogits);
		const lBuf = storage(device, logits);
		const aBuf = storage(device, 16);
		const enc = device.createCommandEncoder();
		const pass = enc.beginComputePass();
		pass.setPipeline(basePipes.softcapArgmax);
		pass.setBindGroup(0, bind(device, basePipes.softcapArgmax, [
			[0, uniform(device, softcapArgmaxParams(INKLING.vocab, cap, writeLogits))], [1, lBuf], [2, aBuf],
		]));
		pass.dispatchWorkgroups(1);
		pass.end();
		device.queue.submit([enc.finish()]);
		const gpuArgmax = (await readU32s(device, aBuf, 1))[0]!;
		const gpuLogits = await readFloats(device, lBuf, INKLING.vocab);
		const lErr = writeLogits ? maxAbsDiff(gpuLogits, ref.logits) : maxAbsDiff(gpuLogits, logits);
		const tieOk = !injectTie || gpuArgmax === 500;
		rows.push({
			name: `fusedSoftcapArgmax(${label})`,
			mode: "parallel-256",
			maxAbsErr: lErr,
			pass: gpuArgmax === ref.argmax && tieOk && Number.isFinite(lErr) && lErr < 2e-5,
			detail: `argmax=${gpuArgmax} (ref=${ref.argmax})`,
		});
		lBuf.destroy(); aBuf.destroy();
	}

	return rows;
}

// ---------------------------------------------------------------------------
// Phase 2: Interleaved 48-Visit Elementwise & Control Sweep
// ---------------------------------------------------------------------------

async function runElementwiseSweep(dev: Dev) {
	const { device } = dev;
	const red: Reduction = dev.hasSubgroups ? "subgroup" : "workgroup";
	const fused = createInklingFusedPipelines(device, red);
	const unfused = createUnfusedPipelines(device);
	const attnPipes = createAttentionPipelines(device, INKLING.group);
	const I = INKLING;
	const rand = seededRandom(202604);

	const owned: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => { owned.push(b); return b; };

	const hBuf = track(storage(device, randomTensor(rand, I.hidden, 0.5)));
	const prevBuf = track(storage(device, randomTensor(rand, I.hidden, 0.5)));
	const preludeBuf = track(storage(device, randomTensor(rand, I.hidden, 0.5)));
	const bankGainBuf = track(storage(device, randomTensor(rand, I.hidden, 0.2).map((v) => v + 0.5)));
	const normOutBuf = track(storage(device, I.hidden * 4));
	const convOutBuf = track(storage(device, I.hidden * 4));
	const xsumHBuf = track(storage(device, (I.hidden / 32) * 4));
	const qkvBuf = track(storage(device, randomTensor(rand, I.qkvRows, 0.8)));
	const logitsBuf = track(storage(device, randomTensor(rand, I.vocab, 12.0)));
	const argmaxBuf = track(storage(device, 16));
	const zBuf = track(storage(device, I.ctrlRank * 4));
	const scoresBuf = track(storage(device, I.experts * 4));
	const idsBuf = track(storage(device, I.topk * 4));
	const gatesBuf = track(storage(device, I.topk * 4));
	const convStateBuf = track(storage(device, VISITS.length * 3 * I.hidden * 4));
	const uGBuf = track(storage(device, I.hidden * 4));
	const uFBuf = track(storage(device, I.hidden * 4));

	const ctrlLayers = range(0, 12).map((l) => {
		const r = seededRandom(500 + l);
		return {
			wDown: track(storage(device, packF16Pairs(randomTensor(r, I.ctrlRank * I.hidden, 0.05)))),
			wGain: track(storage(device, packF16Pairs(randomTensor(r, I.ctrlRank * I.hidden, 0.05)))),
			wForget: track(storage(device, packF16Pairs(randomTensor(r, I.ctrlRank * I.hidden, 0.05)))),
		};
	});
	const attnNormW = track(storage(device, randomTensor(rand, 3 * I.hidden, 0.2).map((v) => v + 1.0)));
	const ffnNormW = track(storage(device, randomTensor(rand, 3 * I.hidden, 0.2).map((v) => v + 1.0)));
	const finalNormW = track(storage(device, randomTensor(rand, I.hidden, 0.2).map((v) => v + 1.0)));
	const convW = track(storage(device, randomTensor(rand, 4 * I.hidden, 0.3)));
	const vNormW = track(storage(device, randomTensor(rand, I.kvDim, 0.2).map((v) => v + 1.0)));
	const expBias = track(storage(device, randomTensor(rand, I.experts, 0.2)));
	const routersF32 = range(0, 8).map((i) => track(storage(device, randomTensor(seededRandom(900 + i), I.experts * I.hidden, 0.05))));
	const routersF16 = range(0, 8).map((i) => track(storage(device, packF16Pairs(randomTensor(seededRandom(900 + i), I.experts * I.hidden, 0.05)))));
	const kSlots = VISITS.map(() => track(storage(device, kvSlotWords(16, I.kvHeads) * 4)));
	const vSlots = VISITS.map(() => track(storage(device, kvSlotWords(16, I.kvHeads) * 4)));

	// Uniforms
	const uCtrlP = track(uniform(device, loopCtrlParams(I.hidden, I.ctrlRank)));
	const uCtrlMixP = track(uniform(device, new Uint32Array([I.hidden, 0, 0, 0])));
	const uPostQkvP = track(uniform(device, postQkvParams({ numHeads: I.numHeads, kvHeads: I.kvHeads, pos: 7, ring: 16, qClip: 10, kClip: 10, vNorm: true })));
	const uAttnKvP = track(uniform(device, attentionParams({ seqLen: 8, window: 16, ring: 16 }, I.kvHeads)));
	const uNormP = track(uniform(device, normXSumParams(I.hidden, 0, 1e-5)));
	const uRouterScoresP = track(uniform(device, routerScoresParams(I.hidden, I.experts)));
	const uRouterTopKP = track(uniform(device, routerTopKParams(I.experts, I.topk, 1.0)));
	const uSoftcapP = track(uniform(device, softcapArgmaxParams(I.vocab, 30, false)));
	const uRopeP = (() => { const ab = new ArrayBuffer(32); const dv = new DataView(ab); dv.setUint32(0, I.numHeads, true); dv.setUint32(4, I.kvHeads, true); dv.setUint32(8, I.qDim, true); dv.setUint32(12, 7, true); dv.setFloat32(16, 10000, true); return track(uniform(device, ab)); })();
	const uQkClipP = (() => { const ab = new ArrayBuffer(32); const dv = new DataView(ab); dv.setUint32(0, I.numHeads, true); dv.setUint32(4, I.kvHeads, true); dv.setFloat32(8, 10, true); dv.setFloat32(12, 10, true); dv.setFloat32(16, 1e-5, true); return track(uniform(device, ab)); })();
	const uVNormP = (() => { const ab = new ArrayBuffer(16); const dv = new DataView(ab); dv.setUint32(0, I.qDim + I.kvDim, true); dv.setUint32(4, I.kvHeads, true); dv.setFloat32(8, 1e-5, true); return track(uniform(device, ab)); })();

	// Fused bind groups (all created from the SINGLE `fused` pipeline set!)
	const fCtrlDownBGs = ctrlLayers.map((c) => bind(device, fused.ctrlDownSilu, [[0, uCtrlP], [1, hBuf], [2, c.wDown], [3, zBuf]]));
	const fCtrlMixBGs = ctrlLayers.map((c) => bind(device, fused.ctrlGainForgetMix, [[0, uCtrlP], [1, hBuf], [2, prevBuf], [3, zBuf], [4, c.wGain], [5, c.wForget]]));
	const fPreAttnBGs = VISITS.map((_, v) => {
		const flags = PRE_ATTN_CONV4 | (v === 5 ? PRE_ATTN_SAVE_PRELUDE : 0) | (v === 18 || v === 30 ? PRE_ATTN_BANK_MIX : 0);
		return bind(device, fused.preAttn, [
			[0, track(uniform(device, preAttnParams(I.hidden, 0, v * 3 * I.hidden, flags)))],
			[1, hBuf], [2, preludeBuf], [3, bankGainBuf], [4, attnNormW], [5, convW], [6, convStateBuf], [7, convOutBuf], [8, xsumHBuf],
		]);
	});
	const fPostQkvBGs = VISITS.map((_, v) => bind(device, fused.postQkvKvWrite, [
		[0, uPostQkvP], [1, qkvBuf], [2, vNormW], [3, kSlots[v]!], [4, vSlots[v]!],
	]));
	const fFfnNormBG = bind(device, fused.normXSum, [[0, uNormP], [1, hBuf], [2, ffnNormW], [3, normOutBuf], [4, xsumHBuf]]);
	const fFinalNormBG = bind(device, fused.normXSum, [[0, uNormP], [1, hBuf], [2, finalNormW], [3, normOutBuf], [4, xsumHBuf]]);
	const fRouterF32BGs = routersF32.map((rw) => bind(device, fused.routerScoresF32, [[0, uRouterScoresP], [1, normOutBuf], [2, rw], [3, scoresBuf]]));
	const fRouterF16BGs = routersF16.map((rw) => bind(device, fused.routerScoresF16, [[0, uRouterScoresP], [1, normOutBuf], [2, rw], [3, scoresBuf]]));
	const fRouterTopKBG = bind(device, fused.routerTopK, [[0, uRouterTopKP], [1, scoresBuf], [2, expBias], [3, idsBuf], [4, gatesBuf]]);
	const fSoftcapBG = bind(device, fused.softcapArgmax, [[0, uSoftcapP], [1, logitsBuf], [2, argmaxBuf]]);

	// Unfused bind groups (separate ops + 1-WG routerDot matching q4-engine.ts pattern)
	const uCtrlDownBGs = ctrlLayers.map((c) => bind(device, unfused.ctrlDown, [[0, uCtrlP], [1, hBuf], [2, c.wDown], [3, zBuf]]));
	const uCtrlGainBGs = ctrlLayers.map((c) => bind(device, unfused.ctrlUp, [[0, uCtrlP], [1, zBuf], [2, c.wGain], [3, uGBuf]]));
	const uCtrlForgetBGs = ctrlLayers.map((c) => bind(device, unfused.ctrlUp, [[0, uCtrlP], [1, zBuf], [2, c.wForget], [3, uFBuf]]));
	const uCtrlMixBG = bind(device, unfused.ctrlMix, [[0, uCtrlMixP], [1, hBuf], [2, prevBuf], [3, uGBuf], [4, uFBuf]]);
	const uBankSaveBG = bind(device, unfused.bankMix, [[0, track(uniform(device, new Uint32Array([I.hidden, 2, 0, 0])))], [1, hBuf], [2, preludeBuf], [3, bankGainBuf]]);
	const uBankMixBG = bind(device, unfused.bankMix, [[0, track(uniform(device, new Uint32Array([I.hidden, 1, 0, 0])))], [1, hBuf], [2, preludeBuf], [3, bankGainBuf]]);
	const uAttnNormBG = bind(device, unfused.rmsNorm, [[0, uNormP], [1, hBuf], [2, attnNormW], [3, normOutBuf]]);
	const uFfnNormBG = bind(device, unfused.rmsNorm, [[0, uNormP], [1, hBuf], [2, ffnNormW], [3, normOutBuf]]);
	const uFinalNormBG = bind(device, unfused.rmsNorm, [[0, uNormP], [1, hBuf], [2, finalNormW], [3, normOutBuf]]);
	const uConvBGs = VISITS.map((_, v) => bind(device, unfused.conv4, [
		[0, track(uniform(device, new Uint32Array([I.hidden, v * 3 * I.hidden, 0, 0])))],
		[1, normOutBuf], [2, convW], [3, convStateBuf], [4, convOutBuf],
	]));
	const uXSumConvBG = bind(device, unfused.xsum, [[0, convOutBuf], [1, xsumHBuf]]);
	const uXSumNormBG = bind(device, unfused.xsum, [[0, normOutBuf], [1, xsumHBuf]]);
	const uRopeBG = bind(device, unfused.rope, [[0, uRopeP], [1, qkvBuf]]);
	const uQkClipBG = bind(device, unfused.qkClip, [[0, uQkClipP], [1, qkvBuf]]);
	const uVNormBG = bind(device, unfused.vNorm, [[0, uVNormP], [1, qkvBuf], [2, vNormW]]);
	const uKvWriteBGs = VISITS.map((_, v) => bind(device, attnPipes.kvWrite, [
		[0, uAttnKvP],
		[1, { buffer: qkvBuf, offset: I.qDim * 4, size: I.kvDim * 4 }],
		[2, { buffer: qkvBuf, offset: (I.qDim + I.kvDim) * 4, size: I.kvDim * 4 }],
		[3, kSlots[v]!], [4, vSlots[v]!],
	]));
	const uRouter1WgBGs = routersF32.map((rw) => bind(device, unfused.singleWgRouterDot, [[0, uRouterScoresP], [1, normOutBuf], [2, rw], [3, scoresBuf]]));
	const uSerialTopKBG = bind(device, unfused.serialRouterTopK, [[0, uRouterTopKP], [1, scoresBuf], [2, expBias], [3, idsBuf], [4, gatesBuf]]);

	const wgCtrlDown = ctrlDownWorkgroups(I.ctrlRank);
	const wgCtrlMix = ctrlMixWorkgroups(I.hidden);
	const wgRouter = routerScoresWorkgroups(I.experts);
	const wgH128 = Math.ceil(I.hidden / 128);
	const wgH4_64 = Math.ceil(I.hidden / 4 / 64);
	const wgXSumH = Math.ceil(I.hidden / 32 / 64);

	let unfusedDispatches = 0;
	let fusedDispatches = 0;

	const recUnfused: RecordPass = (pass) => {
		let d = 0;
		for (let v = 0; v < VISITS.length; v++) {
			const phys = VISITS[v]!;
			if (v >= 6 && v < 42) {
				const ci = phys - 6;
				pass.setPipeline(unfused.ctrlDown); pass.setBindGroup(0, uCtrlDownBGs[ci]!); pass.dispatchWorkgroups(1); d++;
				pass.setPipeline(unfused.ctrlUp); pass.setBindGroup(0, uCtrlGainBGs[ci]!); pass.dispatchWorkgroups(wgH4_64); d++;
				pass.setPipeline(unfused.ctrlUp); pass.setBindGroup(0, uCtrlForgetBGs[ci]!); pass.dispatchWorkgroups(wgH4_64); d++;
				pass.setPipeline(unfused.ctrlMix); pass.setBindGroup(0, uCtrlMixBG); pass.dispatchWorkgroups(wgH4_64); d++;
			}
			if (v === 5) { pass.setPipeline(unfused.bankMix); pass.setBindGroup(0, uBankSaveBG); pass.dispatchWorkgroups(wgH128); d++; }
			if (v === 18 || v === 30) { pass.setPipeline(unfused.bankMix); pass.setBindGroup(0, uBankMixBG); pass.dispatchWorkgroups(wgH128); d++; }
			pass.setPipeline(unfused.rmsNorm); pass.setBindGroup(0, uAttnNormBG); pass.dispatchWorkgroups(1); d++;
			pass.setPipeline(unfused.conv4); pass.setBindGroup(0, uConvBGs[v]!); pass.dispatchWorkgroups(wgH128); d++;
			pass.setPipeline(unfused.xsum); pass.setBindGroup(0, uXSumConvBG); pass.dispatchWorkgroups(wgXSumH); d++;
			pass.setPipeline(unfused.rope); pass.setBindGroup(0, uRopeBG); pass.dispatchWorkgroups(I.numHeads + I.kvHeads); d++;
			pass.setPipeline(unfused.qkClip); pass.setBindGroup(0, uQkClipBG); pass.dispatchWorkgroups(I.numHeads + I.kvHeads); d++;
			pass.setPipeline(unfused.vNorm); pass.setBindGroup(0, uVNormBG); pass.dispatchWorkgroups(I.kvHeads); d++;
			pass.setPipeline(attnPipes.kvWrite); pass.setBindGroup(0, uKvWriteBGs[v]!); pass.dispatchWorkgroups(I.kvHeads); d++;
			pass.setPipeline(unfused.rmsNorm); pass.setBindGroup(0, uFfnNormBG); pass.dispatchWorkgroups(1); d++;
			pass.setPipeline(unfused.xsum); pass.setBindGroup(0, uXSumNormBG); pass.dispatchWorkgroups(wgXSumH); d++;
			pass.setPipeline(unfused.singleWgRouterDot); pass.setBindGroup(0, uRouter1WgBGs[v % 8]!); pass.dispatchWorkgroups(1); d++;
			pass.setPipeline(unfused.serialRouterTopK); pass.setBindGroup(0, uSerialTopKBG); pass.dispatchWorkgroups(1); d++;
		}
		pass.setPipeline(unfused.rmsNorm); pass.setBindGroup(0, uFinalNormBG); pass.dispatchWorkgroups(1); d++;
		pass.setPipeline(unfused.xsum); pass.setBindGroup(0, uXSumNormBG); pass.dispatchWorkgroups(wgXSumH); d++;
		pass.setPipeline(fused.softcapArgmax); pass.setBindGroup(0, fSoftcapBG); pass.dispatchWorkgroups(1); d++;
		unfusedDispatches = d;
	};

	const makeFusedRec = (routerPipe: GPUComputePipeline, routerBGs: GPUBindGroup[]): RecordPass => (pass) => {
		let d = 0;
		for (let v = 0; v < VISITS.length; v++) {
			const phys = VISITS[v]!;
			if (v >= 6 && v < 42) {
				const ci = phys - 6;
				pass.setPipeline(fused.ctrlDownSilu); pass.setBindGroup(0, fCtrlDownBGs[ci]!); pass.dispatchWorkgroups(wgCtrlDown); d++;
				pass.setPipeline(fused.ctrlGainForgetMix); pass.setBindGroup(0, fCtrlMixBGs[ci]!); pass.dispatchWorkgroups(wgCtrlMix); d++;
			}
			pass.setPipeline(fused.preAttn); pass.setBindGroup(0, fPreAttnBGs[v]!); pass.dispatchWorkgroups(1); d++;
			pass.setPipeline(fused.postQkvKvWrite); pass.setBindGroup(0, fPostQkvBGs[v]!); pass.dispatchWorkgroups(I.numHeads + I.kvHeads); d++;
			pass.setPipeline(fused.normXSum); pass.setBindGroup(0, fFfnNormBG); pass.dispatchWorkgroups(1); d++;
			pass.setPipeline(routerPipe); pass.setBindGroup(0, routerBGs[v % 8]!); pass.dispatchWorkgroups(wgRouter); d++;
			pass.setPipeline(fused.routerTopK); pass.setBindGroup(0, fRouterTopKBG); pass.dispatchWorkgroups(1); d++;
		}
		pass.setPipeline(fused.normXSum); pass.setBindGroup(0, fFinalNormBG); pass.dispatchWorkgroups(1); d++;
		pass.setPipeline(fused.softcapArgmax); pass.setBindGroup(0, fSoftcapBG); pass.dispatchWorkgroups(1); d++;
		fusedDispatches = d;
	};

	const recFusedF32 = makeFusedRec(fused.routerScoresF32, fRouterF32BGs);
	const recFusedF16 = makeFusedRec(fused.routerScoresF16, fRouterF16BGs);

	const recBreakdown: { name: string; calls: number; rec: RecordPass }[] = [
		{ name: "ctrlDownSilu + ctrlGainForgetMix (36×, 16+9 WG)", calls: 36, rec: (p) => { for (let v = 6; v < 42; v++) { const ci = VISITS[v]! - 6; p.setPipeline(fused.ctrlDownSilu); p.setBindGroup(0, fCtrlDownBGs[ci]!); p.dispatchWorkgroups(wgCtrlDown); p.setPipeline(fused.ctrlGainForgetMix); p.setBindGroup(0, fCtrlMixBGs[ci]!); p.dispatchWorkgroups(wgCtrlMix); } } },
		{ name: "fusedPreAttn (48×, 1 WG)", calls: 48, rec: (p) => { p.setPipeline(fused.preAttn); for (let v = 0; v < 48; v++) { p.setBindGroup(0, fPreAttnBGs[v]!); p.dispatchWorkgroups(1); } } },
		{ name: "fusedPostQkvKvWrite (48×, 32 WG)", calls: 48, rec: (p) => { p.setPipeline(fused.postQkvKvWrite); for (let v = 0; v < 48; v++) { p.setBindGroup(0, fPostQkvBGs[v]!); p.dispatchWorkgroups(I.numHeads + I.kvHeads); } } },
		{ name: "fusedNormXSum (48×, 1 WG)", calls: 48, rec: (p) => { p.setPipeline(fused.normXSum); p.setBindGroup(0, fFfnNormBG); for (let v = 0; v < 48; v++) p.dispatchWorkgroups(1); } },
		{ name: "routerScores f32 (48×, 32 WG) + parallel topK", calls: 48, rec: (p) => { for (let v = 0; v < 48; v++) { p.setPipeline(fused.routerScoresF32); p.setBindGroup(0, fRouterF32BGs[v % 8]!); p.dispatchWorkgroups(wgRouter); p.setPipeline(fused.routerTopK); p.setBindGroup(0, fRouterTopKBG); p.dispatchWorkgroups(1); } } },
		{ name: "routerScores f16 (48×, 32 WG) + parallel topK", calls: 48, rec: (p) => { for (let v = 0; v < 48; v++) { p.setPipeline(fused.routerScoresF16); p.setBindGroup(0, fRouterF16BGs[v % 8]!); p.dispatchWorkgroups(wgRouter); p.setPipeline(fused.routerTopK); p.setBindGroup(0, fRouterTopKBG); p.dispatchWorkgroups(1); } } },
		{ name: "parallel routerTopK alone (48×, 128-thread subgroup)", calls: 48, rec: (p) => { p.setPipeline(fused.routerTopK); p.setBindGroup(0, fRouterTopKBG); for (let v = 0; v < 48; v++) p.dispatchWorkgroups(1); } },
		{ name: "serial routerTopK baseline (48×, 1-thread q4-engine)", calls: 48, rec: (p) => { p.setPipeline(unfused.serialRouterTopK); p.setBindGroup(0, uSerialTopKBG); for (let v = 0; v < 48; v++) p.dispatchWorkgroups(1); } },
		{ name: "1-WG routerDot f32 baseline (48×, q4-engine style)", calls: 48, rec: (p) => { p.setPipeline(unfused.singleWgRouterDot); for (let v = 0; v < 48; v++) { p.setBindGroup(0, uRouter1WgBGs[v % 8]!); p.dispatchWorkgroups(1); } } },
		{ name: "finalNormXSum + 201k SoftcapArgmax (1×)", calls: 2, rec: (p) => { p.setPipeline(fused.normXSum); p.setBindGroup(0, fFinalNormBG); p.dispatchWorkgroups(1); p.setPipeline(fused.softcapArgmax); p.setBindGroup(0, fSoftcapBG); p.dispatchWorkgroups(1); } },
	];

	const [tUnfused, tFusedF32, tFusedF16] = await timeInterleaved(dev, [recUnfused, recFusedF32, recFusedF16], 40);
	const tBreak = await timeInterleaved(dev, recBreakdown.map((b) => b.rec), 30);

	// Validate finite nonzero outputs after fused f16 pass
	const vEnc = device.createCommandEncoder();
	const vPass = vEnc.beginComputePass();
	recFusedF16(vPass);
	vPass.end();
	device.queue.submit([vEnc.finish()]);
	const outH = await readFloats(device, hBuf, 64);
	const outArg = (await readU32s(device, argmaxBuf, 1))[0]!;
	const outGates = await readFloats(device, gatesBuf, I.topk);
	const valid = Array.from(outH).every(Number.isFinite) && rms(outH) > 0 && outArg < I.vocab && rms(outGates) > 0;
	for (const b of owned) b.destroy();

	return {
		reduction: red,
		validatedFiniteNonZero: valid,
		unfused: { dispatches: unfusedDispatches, bestMs: tUnfused!.best, medianMs: tUnfused!.median },
		fusedF32Router: {
			dispatches: fusedDispatches,
			bestMs: tFusedF32!.best,
			medianMs: tFusedF32!.median,
			speedupBest: +(tUnfused!.best / tFusedF32!.best).toFixed(2),
			speedupMedian: +(tUnfused!.median / tFusedF32!.median).toFixed(2),
		},
		fusedF16Router: {
			dispatches: fusedDispatches,
			bestMs: tFusedF16!.best,
			medianMs: tFusedF16!.median,
			speedupBest: +(tUnfused!.best / tFusedF16!.best).toFixed(2),
			speedupMedian: +(tUnfused!.median / tFusedF16!.median).toFixed(2),
		},
		breakdown: recBreakdown.map((b, i) => ({
			name: b.name,
			calls: b.calls,
			bestMs: tBreak[i]!.best,
			medianMs: tBreak[i]!.median,
			usPerCallBest: +((tBreak[i]!.best * 1000) / b.calls).toFixed(2),
		})),
	};
}

// ---------------------------------------------------------------------------
// Phase 3: Synthetic 48-Visit Scaffold Workload
// ---------------------------------------------------------------------------

async function runFullTokenFloor(dev: Dev) {
	const { device } = dev;
	if (!dev.hasSubgroups) throw new Error("Full token floor requires 32-lane subgroups for split-K attention");
	const I = INKLING;
	const maxCtx = Math.max(...CONTEXTS);
	const variant: MatVecVariant = { load: "vec4", rowsPerLane: 2, reduce: "subgroup" };
	const rand = seededRandom(202605);

	const owned: GPUBuffer[] = [];
	const track = (b: GPUBuffer) => { owned.push(b); return b; };

	const xsumPipe = createXSumPipeline(device);
	const q4MatVec = createDecodePipeline(device, variant, "matvec");
	const q4MatVecAdd = createDecodePipeline(device, variant, "matvecAdd");
	const q4GateUp = createDecodePipeline(device, variant, "expertGateUp", { layout: "interleaved", gateCap: 4, upCap: 25 });
	const q4Down = createDecodePipeline(device, variant, "expertDown");
	const attnPipes = createAttentionPipelines(device, I.group);
	const fused = createInklingFusedPipelines(device, "subgroup");
	const unfused = createUnfusedPipelines(device);

	const mkQ4 = (rows: number, cols: number, seed: number) => {
		const w = makeFiniteQ4Weights(rows, cols, seed);
		return { q: track(storage(device, w.words)), s: track(storage(device, w.scaleBias)) };
	};
	const attnW = range(0, I.physicalLayers).map((l) => ({
		qkv: mkQ4(I.qkvRows, I.hidden, 10 + l),
		wo: mkQ4(I.hidden, I.qDim, 50 + l),
	}));
	const expGateUp = mkQ4(I.experts * 2 * I.inter, I.hidden, 101);
	const expDown = mkQ4(I.experts * I.hidden, I.inter, 201);
	const lmHead = mkQ4(I.vocab, I.hidden, 301);

	const localKInit = makeFiniteF16KvWords(I.window, I.kvHeads, 401);
	const localVInit = makeFiniteF16KvWords(I.window, I.kvHeads, 402);
	const globalKInit = makeFiniteF16KvWords(maxCtx, I.kvHeads, 403);
	const globalVInit = makeFiniteF16KvWords(maxCtx, I.kvHeads, 404);
	const kvSlots = VISITS.map((phys) => {
		const isGlobal = phys % 6 === 5;
		return {
			isGlobal,
			k: track(storage(device, isGlobal ? globalKInit : localKInit)),
			v: track(storage(device, isGlobal ? globalVInit : localVInit)),
		};
	});
	// Each variant replays the same independent prefix. Restore every cache slot
	// any requested context can overwrite, rather than carrying one variant's state into another.
	const wordsPerSlot = I.kvDim / 2;
	const slotBytes = wordsPerSlot * 4;
	const snapshotRows = (initial: Uint32Array, local: boolean) => {
		const rows = new Uint32Array(CONTEXTS.length * wordsPerSlot);
		CONTEXTS.forEach((ctx, i) => {
			const pos = local ? (ctx - 1) % I.window : ctx - 1;
			rows.set(initial.subarray(pos * wordsPerSlot, (pos + 1) * wordsPerSlot), i * wordsPerSlot);
		});
		return track(storage(device, rows));
	};
	const restoreLocalK = snapshotRows(localKInit, true), restoreLocalV = snapshotRows(localVInit, true);
	const restoreGlobalK = snapshotRows(globalKInit, false), restoreGlobalV = snapshotRows(globalVInit, false);
	const attnScratch = createAttentionScratch(device, I.numHeads, Math.ceil(maxCtx / CHUNK));
	track(attnScratch.m); track(attnScratch.l); track(attnScratch.o);

	const ctrlLayers = range(0, 12).map((l) => {
		const r = seededRandom(600 + l);
		return {
			wDown: track(storage(device, packF16Pairs(randomTensor(r, I.ctrlRank * I.hidden, 0.04)))),
			wGain: track(storage(device, packF16Pairs(randomTensor(r, I.ctrlRank * I.hidden, 0.04)))),
			wForget: track(storage(device, packF16Pairs(randomTensor(r, I.ctrlRank * I.hidden, 0.04)))),
		};
	});
	const attnNormW = track(storage(device, randomTensor(rand, 3 * I.hidden, 0.1).map((v) => v + 1.0)));
	const ffnNormW = track(storage(device, randomTensor(rand, 3 * I.hidden, 0.1).map((v) => v + 1.0)));
	const finalNormW = track(storage(device, randomTensor(rand, I.hidden, 0.1).map((v) => v + 1.0)));
	const convW = track(storage(device, Float32Array.from({ length: 4 * I.hidden }, (_, idx) => (idx < I.hidden ? 0.85 : 0.05))));
	const vNormW = track(storage(device, randomTensor(rand, I.kvDim, 0.1).map((v) => v + 1.0)));
	const expBias = track(storage(device, randomTensor(rand, I.experts, 0.1)));
	const routersF32 = range(0, 8).map((i) => track(storage(device, randomTensor(seededRandom(950 + i), I.experts * I.hidden, 0.04))));
	const routersF16 = range(0, 8).map((i) => track(storage(device, packF16Pairs(randomTensor(seededRandom(950 + i), I.experts * I.hidden, 0.04)))));

	const hInit = randomTensor(rand, I.hidden, 0.5);
	const hInitBuf = track(storage(device, hInit));
	const hBuf = track(storage(device, hInit));
	const prevBuf = track(storage(device, randomTensor(rand, I.hidden, 0.4)));
	const preludeBuf = track(storage(device, randomTensor(rand, I.hidden, 0.4)));
	const bankGainBuf = track(storage(device, new Float32Array(I.hidden).fill(0.5)));
	const normOutBuf = track(storage(device, I.hidden * 4));
	const convOutBuf = track(storage(device, I.hidden * 4));
	const convStateBuf = track(storage(device, VISITS.length * 3 * I.hidden * 4));
	const xsumHBuf = track(storage(device, (I.hidden / 32) * 4));
	const xsumQBuf = track(storage(device, (I.qDim / 32) * 4));
	const xsumSwigluBuf = track(storage(device, ((I.topk * I.inter) / 32) * 4));
	const qkvBuf = track(storage(device, I.qkvRows * 4));
	const attnOutBuf = track(storage(device, I.qDim * 4));
	const swigluBuf = track(storage(device, I.topk * I.inter * 4));
	const zBuf = track(storage(device, I.ctrlRank * 4));
	const scoresBuf = track(storage(device, I.experts * 4));
	const idsBuf = track(storage(device, I.topk * 4));
	const gatesBuf = track(storage(device, I.topk * 4));
	const logitsBuf = track(storage(device, I.vocab * 4));
	const argmaxBuf = track(storage(device, 16));
	const uGBuf = track(storage(device, I.hidden * 4));
	const uFBuf = track(storage(device, I.hidden * 4));

	// Mutable step uniforms updated per context length
	const localAttnP = track(uniform(device, new Uint8Array(32)));
	const globalAttnP = track(uniform(device, new Uint8Array(32)));
	const localPostQkvP = track(uniform(device, new Uint8Array(48)));
	const globalPostQkvP = track(uniform(device, new Uint8Array(48)));
	const uRopeP = track(uniform(device, new Uint8Array(32)));

	// Fixed uniforms
	const dQkv = track(uniform(device, dims(I.qkvRows, I.hidden)));
	const dWo = track(uniform(device, dims(I.hidden, I.qDim)));
	const dGateUp = track(uniform(device, dims(I.inter, I.hidden, I.topk)));
	const dDown = track(uniform(device, dims(I.hidden, I.inter, I.topk)));
	const dLm = track(uniform(device, dims(I.vocab, I.hidden)));
	const uCtrlP = track(uniform(device, loopCtrlParams(I.hidden, I.ctrlRank)));
	const uCtrlMixP = track(uniform(device, new Uint32Array([I.hidden, 0, 0, 0])));
	const uNormP = track(uniform(device, normXSumParams(I.hidden, 0, 1e-5)));
	const uRouterScoresP = track(uniform(device, routerScoresParams(I.hidden, I.experts)));
	const uRouterTopKP = track(uniform(device, routerTopKParams(I.experts, I.topk, 1.0)));
	const uSoftcapP = track(uniform(device, softcapArgmaxParams(I.vocab, 30, false)));
	const uQkClipP = (() => { const ab = new ArrayBuffer(32); const dv = new DataView(ab); dv.setUint32(0, I.numHeads, true); dv.setUint32(4, I.kvHeads, true); dv.setFloat32(8, 12, true); dv.setFloat32(12, 12, true); dv.setFloat32(16, 1e-5, true); return track(uniform(device, ab)); })();
	const uVNormP = (() => { const ab = new ArrayBuffer(16); const dv = new DataView(ab); dv.setUint32(0, I.qDim + I.kvDim, true); dv.setUint32(4, I.kvHeads, true); dv.setFloat32(8, 1e-5, true); return track(uniform(device, ab)); })();

	// Q4 matmul & attention bind groups
	const qkvBGs = attnW.map((w) => bind(device, q4MatVec, [[0, w.qkv.q], [1, w.qkv.s], [2, convOutBuf], [3, xsumHBuf], [4, qkvBuf], [5, dQkv]]));
	const woBGs = attnW.map((w) => bind(device, q4MatVecAdd, [[0, w.wo.q], [1, w.wo.s], [2, attnOutBuf], [3, xsumQBuf], [4, hBuf], [5, dWo]]));
	const gateUpBG = bind(device, q4GateUp, [[0, expGateUp.q], [1, expGateUp.s], [2, normOutBuf], [3, xsumHBuf], [4, swigluBuf], [5, dGateUp], [6, idsBuf], [8, expGateUp.q], [9, expGateUp.s]]);
	const downBG = bind(device, q4Down, [[0, expDown.q], [1, expDown.s], [2, swigluBuf], [3, xsumSwigluBuf], [4, hBuf], [5, dDown], [6, idsBuf], [7, gatesBuf]]);
	const lmHeadBG = bind(device, q4MatVec, [[0, lmHead.q], [1, lmHead.s], [2, normOutBuf], [3, xsumHBuf], [4, logitsBuf], [5, dLm]]);
	const xsumAttnBG = bind(device, xsumPipe, [[0, attnOutBuf], [1, xsumQBuf]]);
	const xsumSwigluBG = bind(device, xsumPipe, [[0, swigluBuf], [1, xsumSwigluBuf]]);

	const attnPartialBGs = kvSlots.map((slot) => bind(device, attnPipes.partial, [
		[0, slot.isGlobal ? globalAttnP : localAttnP],
		[1, { buffer: qkvBuf, offset: 0, size: I.qDim * 4 }],
		[2, slot.k], [3, slot.v], [4, attnScratch.m], [5, attnScratch.l], [6, attnScratch.o],
	]));
	const localCombineBG = bind(device, attnPipes.combine, [[0, localAttnP], [4, attnScratch.m], [5, attnScratch.l], [6, attnScratch.o], [7, attnOutBuf]]);
	const globalCombineBG = bind(device, attnPipes.combine, [[0, globalAttnP], [4, attnScratch.m], [5, attnScratch.l], [6, attnScratch.o], [7, attnOutBuf]]);

	// Fused bind groups (single `fused` pipeline set!)
	const fCtrlDownBGs = ctrlLayers.map((c) => bind(device, fused.ctrlDownSilu, [[0, uCtrlP], [1, hBuf], [2, c.wDown], [3, zBuf]]));
	const fCtrlMixBGs = ctrlLayers.map((c) => bind(device, fused.ctrlGainForgetMix, [[0, uCtrlP], [1, hBuf], [2, prevBuf], [3, zBuf], [4, c.wGain], [5, c.wForget]]));
	const fPreAttnBGs = VISITS.map((_, v) => {
		const flags = PRE_ATTN_CONV4 | (v === 5 ? PRE_ATTN_SAVE_PRELUDE : 0) | (v === 18 || v === 30 ? PRE_ATTN_BANK_MIX : 0);
		return bind(device, fused.preAttn, [
			[0, track(uniform(device, preAttnParams(I.hidden, 0, v * 3 * I.hidden, flags)))],
			[1, hBuf], [2, preludeBuf], [3, bankGainBuf], [4, attnNormW], [5, convW], [6, convStateBuf], [7, convOutBuf], [8, xsumHBuf],
		]);
	});
	const fPostQkvBGs = kvSlots.map((slot) => bind(device, fused.postQkvKvWrite, [
		[0, slot.isGlobal ? globalPostQkvP : localPostQkvP], [1, qkvBuf], [2, vNormW], [3, slot.k], [4, slot.v],
	]));
	const fFfnNormBG = bind(device, fused.normXSum, [[0, uNormP], [1, hBuf], [2, ffnNormW], [3, normOutBuf], [4, xsumHBuf]]);
	const fFinalNormBG = bind(device, fused.normXSum, [[0, uNormP], [1, hBuf], [2, finalNormW], [3, normOutBuf], [4, xsumHBuf]]);
	const fRouterF32BGs = routersF32.map((rw) => bind(device, fused.routerScoresF32, [[0, uRouterScoresP], [1, normOutBuf], [2, rw], [3, scoresBuf]]));
	const fRouterF16BGs = routersF16.map((rw) => bind(device, fused.routerScoresF16, [[0, uRouterScoresP], [1, normOutBuf], [2, rw], [3, scoresBuf]]));
	const fRouterTopKBG = bind(device, fused.routerTopK, [[0, uRouterTopKP], [1, scoresBuf], [2, expBias], [3, idsBuf], [4, gatesBuf]]);
	const fSoftcapBG = bind(device, fused.softcapArgmax, [[0, uSoftcapP], [1, logitsBuf], [2, argmaxBuf]]);

	// Unfused bind groups
	const uCtrlDownBGs = ctrlLayers.map((c) => bind(device, unfused.ctrlDown, [[0, uCtrlP], [1, hBuf], [2, c.wDown], [3, zBuf]]));
	const uCtrlGainBGs = ctrlLayers.map((c) => bind(device, unfused.ctrlUp, [[0, uCtrlP], [1, zBuf], [2, c.wGain], [3, uGBuf]]));
	const uCtrlForgetBGs = ctrlLayers.map((c) => bind(device, unfused.ctrlUp, [[0, uCtrlP], [1, zBuf], [2, c.wForget], [3, uFBuf]]));
	const uCtrlMixBG = bind(device, unfused.ctrlMix, [[0, uCtrlMixP], [1, hBuf], [2, prevBuf], [3, uGBuf], [4, uFBuf]]);
	const uBankSaveBG = bind(device, unfused.bankMix, [[0, track(uniform(device, new Uint32Array([I.hidden, 2, 0, 0])))], [1, hBuf], [2, preludeBuf], [3, bankGainBuf]]);
	const uBankMixBG = bind(device, unfused.bankMix, [[0, track(uniform(device, new Uint32Array([I.hidden, 1, 0, 0])))], [1, hBuf], [2, preludeBuf], [3, bankGainBuf]]);
	const uAttnNormBG = bind(device, unfused.rmsNorm, [[0, uNormP], [1, hBuf], [2, attnNormW], [3, normOutBuf]]);
	const uFfnNormBG = bind(device, unfused.rmsNorm, [[0, uNormP], [1, hBuf], [2, ffnNormW], [3, normOutBuf]]);
	const uFinalNormBG = bind(device, unfused.rmsNorm, [[0, uNormP], [1, hBuf], [2, finalNormW], [3, normOutBuf]]);
	const uConvBGs = VISITS.map((_, v) => bind(device, unfused.conv4, [
		[0, track(uniform(device, new Uint32Array([I.hidden, v * 3 * I.hidden, 0, 0])))],
		[1, normOutBuf], [2, convW], [3, convStateBuf], [4, convOutBuf],
	]));
	const uXSumConvBG = bind(device, xsumPipe, [[0, convOutBuf], [1, xsumHBuf]]);
	const uXSumNormBG = bind(device, xsumPipe, [[0, normOutBuf], [1, xsumHBuf]]);
	const uRopeBG = bind(device, unfused.rope, [[0, uRopeP], [1, qkvBuf]]);
	const uQkClipBG = bind(device, unfused.qkClip, [[0, uQkClipP], [1, qkvBuf]]);
	const uVNormBG = bind(device, unfused.vNorm, [[0, uVNormP], [1, qkvBuf], [2, vNormW]]);
	const uKvWriteBGs = kvSlots.map((slot) => bind(device, attnPipes.kvWrite, [
		[0, slot.isGlobal ? globalAttnP : localAttnP],
		[1, { buffer: qkvBuf, offset: I.qDim * 4, size: I.kvDim * 4 }],
		[2, { buffer: qkvBuf, offset: (I.qDim + I.kvDim) * 4, size: I.kvDim * 4 }],
		[3, slot.k], [4, slot.v],
	]));
	const uRouter1WgBGs = routersF32.map((rw) => bind(device, unfused.singleWgRouterDot, [[0, uRouterScoresP], [1, normOutBuf], [2, rw], [3, scoresBuf]]));
	const uSerialTopKBG = bind(device, unfused.serialRouterTopK, [[0, uRouterTopKP], [1, scoresBuf], [2, expBias], [3, idsBuf], [4, gatesBuf]]);

	const wgQkv = workgroupsFor(I.qkvRows, variant);
	const wgWo = workgroupsFor(I.hidden, variant);
	const wgGateUp = workgroupsFor(outputRows("expertGateUp", I.inter, I.topk), variant);
	const wgDown = workgroupsFor(I.hidden, variant);
	const wgLm = workgroupsFor(I.vocab, variant);
	const wgCtrlDown = ctrlDownWorkgroups(I.ctrlRank);
	const wgCtrlMix = ctrlMixWorkgroups(I.hidden);
	const wgRouter = routerScoresWorkgroups(I.experts);
	const wgXSumH = Math.ceil(I.hidden / 32 / 64);
	const wgXSumQ = Math.ceil(I.qDim / 32 / 64);
	const wgXSumSwiglu = Math.ceil((I.topk * I.inter) / 32 / 64);
	const wgH128 = Math.ceil(I.hidden / 128);
	const wgH4_64 = Math.ceil(I.hidden / 4 / 64);

	const results: any[] = [];
	const weightBytesPerToken =
		48 * (q4ByteLength(I.qkvRows, I.hidden) + q4ByteLength(I.hidden, I.qDim) + 8 * (q4ByteLength(2 * I.inter, I.hidden) + q4ByteLength(I.hidden, I.inter))) +
		q4ByteLength(I.vocab, I.hidden);

	for (const ctx of CONTEXTS) {
		const localStep: AttentionStep = { seqLen: ctx, window: Math.min(ctx, I.window), ring: I.window };
		const globalStep: AttentionStep = { seqLen: ctx, window: 0, ring: 0 };
		const localChunks = attentionSpan(localStep).chunks;
		const globalChunks = attentionSpan(globalStep).chunks;
		device.queue.writeBuffer(localAttnP, 0, attentionParams(localStep, I.kvHeads));
		device.queue.writeBuffer(globalAttnP, 0, attentionParams(globalStep, I.kvHeads));
		device.queue.writeBuffer(localPostQkvP, 0, postQkvParams({ numHeads: I.numHeads, kvHeads: I.kvHeads, pos: ctx - 1, ring: I.window, qClip: 12, kClip: 12, vNorm: true }));
		device.queue.writeBuffer(globalPostQkvP, 0, postQkvParams({ numHeads: I.numHeads, kvHeads: I.kvHeads, pos: ctx - 1, ring: 0, qClip: 12, kClip: 12, vNorm: true }));
		const ropeAb = new ArrayBuffer(32); const rdv = new DataView(ropeAb);
		rdv.setUint32(0, I.numHeads, true); rdv.setUint32(4, I.kvHeads, true); rdv.setUint32(8, I.qDim, true); rdv.setUint32(12, ctx - 1, true); rdv.setFloat32(16, 10000, true);
		device.queue.writeBuffer(uRopeP, 0, ropeAb);

		let dUnfused = 0;
		let dFused = 0;
		let dFusedNoCtrl = 0;

		const recFullUnfused: RecordPass = (pass) => {
			let d = 0;
			for (let v = 0; v < VISITS.length; v++) {
				const phys = VISITS[v]!;
				const isG = kvSlots[v]!.isGlobal;
				if (v >= 6 && v < 42) {
					const ci = phys - 6;
					pass.setPipeline(unfused.ctrlDown); pass.setBindGroup(0, uCtrlDownBGs[ci]!); pass.dispatchWorkgroups(1); d++;
					pass.setPipeline(unfused.ctrlUp); pass.setBindGroup(0, uCtrlGainBGs[ci]!); pass.dispatchWorkgroups(wgH4_64); d++;
					pass.setPipeline(unfused.ctrlUp); pass.setBindGroup(0, uCtrlForgetBGs[ci]!); pass.dispatchWorkgroups(wgH4_64); d++;
					pass.setPipeline(unfused.ctrlMix); pass.setBindGroup(0, uCtrlMixBG); pass.dispatchWorkgroups(wgH4_64); d++;
				}
				if (v === 5) { pass.setPipeline(unfused.bankMix); pass.setBindGroup(0, uBankSaveBG); pass.dispatchWorkgroups(wgH128); d++; }
				if (v === 18 || v === 30) { pass.setPipeline(unfused.bankMix); pass.setBindGroup(0, uBankMixBG); pass.dispatchWorkgroups(wgH128); d++; }
				pass.setPipeline(unfused.rmsNorm); pass.setBindGroup(0, uAttnNormBG); pass.dispatchWorkgroups(1); d++;
				pass.setPipeline(unfused.conv4); pass.setBindGroup(0, uConvBGs[v]!); pass.dispatchWorkgroups(wgH128); d++;
				pass.setPipeline(xsumPipe); pass.setBindGroup(0, uXSumConvBG); pass.dispatchWorkgroups(wgXSumH); d++;
				pass.setPipeline(q4MatVec); pass.setBindGroup(0, qkvBGs[phys]!); pass.dispatchWorkgroups(wgQkv); d++;
				pass.setPipeline(unfused.rope); pass.setBindGroup(0, uRopeBG); pass.dispatchWorkgroups(I.numHeads + I.kvHeads); d++;
				pass.setPipeline(unfused.qkClip); pass.setBindGroup(0, uQkClipBG); pass.dispatchWorkgroups(I.numHeads + I.kvHeads); d++;
				pass.setPipeline(unfused.vNorm); pass.setBindGroup(0, uVNormBG); pass.dispatchWorkgroups(I.kvHeads); d++;
				pass.setPipeline(attnPipes.kvWrite); pass.setBindGroup(0, uKvWriteBGs[v]!); pass.dispatchWorkgroups(I.kvHeads); d++;
				pass.setPipeline(attnPipes.partial); pass.setBindGroup(0, attnPartialBGs[v]!); pass.dispatchWorkgroups(I.kvHeads, isG ? globalChunks : localChunks); d++;
				pass.setPipeline(attnPipes.combine); pass.setBindGroup(0, isG ? globalCombineBG : localCombineBG); pass.dispatchWorkgroups(I.numHeads); d++;
				pass.setPipeline(xsumPipe); pass.setBindGroup(0, xsumAttnBG); pass.dispatchWorkgroups(wgXSumQ); d++;
				pass.setPipeline(q4MatVecAdd); pass.setBindGroup(0, woBGs[phys]!); pass.dispatchWorkgroups(wgWo); d++;
				pass.setPipeline(unfused.rmsNorm); pass.setBindGroup(0, uFfnNormBG); pass.dispatchWorkgroups(1); d++;
				pass.setPipeline(xsumPipe); pass.setBindGroup(0, uXSumNormBG); pass.dispatchWorkgroups(wgXSumH); d++;
				pass.setPipeline(unfused.singleWgRouterDot); pass.setBindGroup(0, uRouter1WgBGs[v % 8]!); pass.dispatchWorkgroups(1); d++;
				pass.setPipeline(unfused.serialRouterTopK); pass.setBindGroup(0, uSerialTopKBG); pass.dispatchWorkgroups(1); d++;
				pass.setPipeline(q4GateUp); pass.setBindGroup(0, gateUpBG); pass.dispatchWorkgroups(wgGateUp); d++;
				pass.setPipeline(xsumPipe); pass.setBindGroup(0, xsumSwigluBG); pass.dispatchWorkgroups(wgXSumSwiglu); d++;
				pass.setPipeline(q4Down); pass.setBindGroup(0, downBG); pass.dispatchWorkgroups(wgDown); d++;
			}
			pass.setPipeline(unfused.rmsNorm); pass.setBindGroup(0, uFinalNormBG); pass.dispatchWorkgroups(1); d++;
			pass.setPipeline(xsumPipe); pass.setBindGroup(0, uXSumNormBG); pass.dispatchWorkgroups(wgXSumH); d++;
			pass.setPipeline(q4MatVec); pass.setBindGroup(0, lmHeadBG); pass.dispatchWorkgroups(wgLm); d++;
			pass.setPipeline(fused.softcapArgmax); pass.setBindGroup(0, fSoftcapBG); pass.dispatchWorkgroups(1); d++;
			dUnfused = d;
		};

		const makeFullFused = (routerPipe: GPUComputePipeline, routerBGs: GPUBindGroup[], withCtrl: boolean): RecordPass => (pass) => {
			let d = 0;
			for (let v = 0; v < VISITS.length; v++) {
				const phys = VISITS[v]!;
				const isG = kvSlots[v]!.isGlobal;
				if (withCtrl && v >= 6 && v < 42) {
					const ci = phys - 6;
					pass.setPipeline(fused.ctrlDownSilu); pass.setBindGroup(0, fCtrlDownBGs[ci]!); pass.dispatchWorkgroups(wgCtrlDown); d++;
					pass.setPipeline(fused.ctrlGainForgetMix); pass.setBindGroup(0, fCtrlMixBGs[ci]!); pass.dispatchWorkgroups(wgCtrlMix); d++;
				}
				pass.setPipeline(fused.preAttn); pass.setBindGroup(0, fPreAttnBGs[v]!); pass.dispatchWorkgroups(1); d++;
				pass.setPipeline(q4MatVec); pass.setBindGroup(0, qkvBGs[phys]!); pass.dispatchWorkgroups(wgQkv); d++;
				pass.setPipeline(fused.postQkvKvWrite); pass.setBindGroup(0, fPostQkvBGs[v]!); pass.dispatchWorkgroups(I.numHeads + I.kvHeads); d++;
				pass.setPipeline(attnPipes.partial); pass.setBindGroup(0, attnPartialBGs[v]!); pass.dispatchWorkgroups(I.kvHeads, isG ? globalChunks : localChunks); d++;
				pass.setPipeline(attnPipes.combine); pass.setBindGroup(0, isG ? globalCombineBG : localCombineBG); pass.dispatchWorkgroups(I.numHeads); d++;
				pass.setPipeline(xsumPipe); pass.setBindGroup(0, xsumAttnBG); pass.dispatchWorkgroups(wgXSumQ); d++;
				pass.setPipeline(q4MatVecAdd); pass.setBindGroup(0, woBGs[phys]!); pass.dispatchWorkgroups(wgWo); d++;
				pass.setPipeline(fused.normXSum); pass.setBindGroup(0, fFfnNormBG); pass.dispatchWorkgroups(1); d++;
				pass.setPipeline(routerPipe); pass.setBindGroup(0, routerBGs[v % 8]!); pass.dispatchWorkgroups(wgRouter); d++;
				pass.setPipeline(fused.routerTopK); pass.setBindGroup(0, fRouterTopKBG); pass.dispatchWorkgroups(1); d++;
				pass.setPipeline(q4GateUp); pass.setBindGroup(0, gateUpBG); pass.dispatchWorkgroups(wgGateUp); d++;
				pass.setPipeline(xsumPipe); pass.setBindGroup(0, xsumSwigluBG); pass.dispatchWorkgroups(wgXSumSwiglu); d++;
				pass.setPipeline(q4Down); pass.setBindGroup(0, downBG); pass.dispatchWorkgroups(wgDown); d++;
			}
			pass.setPipeline(fused.normXSum); pass.setBindGroup(0, fFinalNormBG); pass.dispatchWorkgroups(1); d++;
			pass.setPipeline(q4MatVec); pass.setBindGroup(0, lmHeadBG); pass.dispatchWorkgroups(wgLm); d++;
			pass.setPipeline(fused.softcapArgmax); pass.setBindGroup(0, fSoftcapBG); pass.dispatchWorkgroups(1); d++;
			if (withCtrl) dFused = d; else dFusedNoCtrl = d;
		};

		const recFusedF32 = makeFullFused(fused.routerScoresF32, fRouterF32BGs, true);
		const recFusedF16 = makeFullFused(fused.routerScoresF16, fRouterF16BGs, true);
		const recFusedNoCtrl = makeFullFused(fused.routerScoresF16, fRouterF16BGs, false);

		const resetBeforeToken = (enc: GPUCommandEncoder) => {
			enc.copyBufferToBuffer(hInitBuf, 0, hBuf, 0, I.hidden * 4);
			enc.clearBuffer(convStateBuf);
			enc.clearBuffer(preludeBuf);
			for (const slot of kvSlots) for (let i = 0; i < CONTEXTS.length; i++) {
				const pos = slot.isGlobal ? CONTEXTS[i]! - 1 : (CONTEXTS[i]! - 1) % I.window;
				enc.copyBufferToBuffer(slot.isGlobal ? restoreGlobalK : restoreLocalK, i * slotBytes, slot.k, pos * slotBytes, slotBytes);
				enc.copyBufferToBuffer(slot.isGlobal ? restoreGlobalV : restoreLocalV, i * slotBytes, slot.v, pos * slotBytes, slotBytes);
			}
		};
		const valMeta: Record<string, any> = {};
		let baselineLogits: Float32Array | undefined, baselineArgmax = -1;
		for (const [tag, rec] of [["unfused", recFullUnfused], ["f32", recFusedF32], ["f16", recFusedF16], ["noCtrl", recFusedNoCtrl]] as const) {
			const valEnc = device.createCommandEncoder();
			resetBeforeToken(valEnc);
			const valPass = valEnc.beginComputePass();
			rec(valPass);
			valPass.end();
			device.queue.submit([valEnc.finish()]);
			await device.queue.onSubmittedWorkDone();
			const valHidden = await readFloats(device, hBuf, I.hidden);
			const valLogits = await readFloats(device, logitsBuf, I.vocab);
			const valArgmax = (await readU32s(device, argmaxBuf, 1))[0]!;
			const valIds = await readU32s(device, idsBuf, I.topk);
			const valGates = await readFloats(device, gatesBuf, I.topk);
			const hRms = rms(valHidden);
			const lRms = rms(valLogits);
			const allFinite = Array.from(valHidden).every(Number.isFinite) && Array.from(valLogits).every(Number.isFinite) && Array.from(valGates).every(Number.isFinite);
			if (!allFinite || hRms === 0 || lRms === 0 || valArgmax >= I.vocab || rms(valGates) === 0) {
				throw new Error(`ctx=${ctx} (${tag}) validation failed: finite=${allFinite} hRms=${hRms} lRms=${lRms} argmax=${valArgmax}`);
			}
			if (tag === "unfused") { baselineLogits = valLogits; baselineArgmax = valArgmax; }
			const delta = maxAbsDiff(baselineLogits!, valLogits);
			const sameArgmax = valArgmax === baselineArgmax;
			if (tag === "f32" && (delta > 1e-4 || !sameArgmax)) throw new Error(`ctx=${ctx} composed f32 parity failed: logitsDelta=${delta}, argmaxMatch=${sameArgmax}`);
			valMeta[tag] = { hiddenRms: +hRms.toFixed(4), logitsRms: +lRms.toFixed(4), argmaxToken: valArgmax, lastTopIds: Array.from(valIds), maxLogitDeltaVsUnfused: delta, sameArgmaxAsUnfused: sameArgmax };
		}

		// Each pass replays an independent seeded prefix. There is no token feedback
		// or growing context; input/cache restoration is outside GPU compute timing.
		const [tUnf, tFF32, tFF16, tNoCtrl] = await timeInterleaved(
			dev,
			[recFullUnfused, recFusedF32, recFusedF16, recFusedNoCtrl],
			0, // Exactly one independent synthetic step per pass.
			resetBeforeToken,
		);
		// Post-timing finite/nonzero check to guarantee zero drift or NaN traps during timed reps.
		const postLogits = await readFloats(device, logitsBuf, I.vocab);
		if (!Array.from(postLogits).every(Number.isFinite) || rms(postLogits) === 0) {
			throw new Error(`ctx=${ctx} post-timing logits became non-finite or zero`);
		}

		const kvReadBytes = (40 * Math.min(ctx, I.window) + 8 * ctx) * I.kvDim * 2 * 2;
		const routerAndCtrlBytes = 48 * I.experts * I.hidden * 2 + 36 * 3 * I.ctrlRank * I.hidden * 2;
		const totalTrafficGB = (weightBytesPerToken + kvReadBytes + routerAndCtrlBytes) / 1e9;
		results.push({
			ctx,
			validatedFiniteNonZero: true,
			validation: valMeta,
			trafficGB: +totalTrafficGB.toFixed(3),
			unfused: { dispatches: dUnfused, bestMs: tUnf!.best, medianMs: tUnf!.median, stepsPerSecBest: +(1000 / tUnf!.best).toFixed(1), stepsPerSecMedian: +(1000 / tUnf!.median).toFixed(1) },
			fusedF32Router: { dispatches: dFused, bestMs: tFF32!.best, medianMs: tFF32!.median, stepsPerSecBest: +(1000 / tFF32!.best).toFixed(1), stepsPerSecMedian: +(1000 / tFF32!.median).toFixed(1), speedupVsUnfused: +(tUnf!.best / tFF32!.best).toFixed(2) },
			fusedF16Router: { dispatches: dFused, bestMs: tFF16!.best, medianMs: tFF16!.median, stepsPerSecBest: +(1000 / tFF16!.best).toFixed(1), stepsPerSecMedian: +(1000 / tFF16!.median).toFixed(1), speedupVsUnfused: +(tUnf!.best / tFF16!.best).toFixed(2), logicalGBps: +(totalTrafficGB / (tFF16!.best / 1e3)).toFixed(1) },
			fusedNoLoopCtrl: { dispatches: dFusedNoCtrl, bestMs: tNoCtrl!.best, medianMs: tNoCtrl!.median, stepsPerSecBest: +(1000 / tNoCtrl!.best).toFixed(1), stepsPerSecMedian: +(1000 / tNoCtrl!.median).toFixed(1) },
		});
	}

	for (const b of owned) b.destroy();
	return { unit: "synthetic_step", modelGraphComplete: false, sharedExpertWeightBanks: 1, statePolicy: "Same hidden, convolution state and seeded KV prefix restored before every independent step; reset costs excluded from GPU compute timing", logicalWeightGBPerStep: +(weightBytesPerToken / 1e9).toFixed(3), contexts: results };
}

// ---------------------------------------------------------------------------
// Entry Point
// ---------------------------------------------------------------------------

async function setup(): Promise<{ dev: Dev; gpuErrors: string[] }> {
	if (!navigator.gpu) throw new Error("WebGPU is not available in this browser");
	const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
	if (!adapter) throw new Error("No WebGPU adapter");
	const requiredFeatures: GPUFeatureName[] = [];
	if (adapter.features.has("subgroups")) requiredFeatures.push("subgroups");
	if (adapter.features.has("timestamp-query")) requiredFeatures.push("timestamp-query");
	const device = await adapter.requestDevice({
		requiredFeatures,
		requiredLimits: {
			maxBufferSize: adapter.limits.maxBufferSize,
			maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
		},
	});
	const gpuErrors: string[] = [];
	device.addEventListener("uncapturederror", (ev: any) => gpuErrors.push(ev.error?.message || String(ev.error)));
	const hasSubgroups = subgroupsUsable(device, adapter.info);
	return { dev: { device, info: adapter.info, timestamps: device.features.has("timestamp-query"), hasSubgroups }, gpuErrors };
}

const statusEl = document.getElementById("status");
function setStatus(msg: string) {
	if (statusEl) statusEl.textContent = msg;
}

async function main() {
	const out: Record<string, unknown> = { ok: false, note: "Synthetic Q4 scaffold workload at Inkling matrix dimensions, with a shared expert bank and fixed seeded KV history. Helper-formula parity and GPU compute timings; production checkpoint graph, token feedback, quality and host/streaming costs remain outside this workload." };
	let devRef: Dev | undefined;
	let gpuErrors: string[] = [];
	try {
		const options = readOptions();
		REPS = options.reps; CONTEXTS = options.contexts; CHECK_ONLY = options.checkOnly;
		out.options = options;
		setStatus("Initializing WebGPU device...");
		const s = await setup();
		devRef = s.dev;
		gpuErrors = s.gpuErrors;
		out.adapter = {
			vendor: s.dev.info.vendor,
			architecture: s.dev.info.architecture,
			subgroups: s.dev.hasSubgroups,
			timestamps: s.dev.timestamps,
			maxBufferMiB: Math.round(s.dev.device.limits.maxBufferSize / 1048576),
		};

		setStatus("Phase 1/3: Running exactness checks (subgroup + workgroup + attention.ts ABI)...");
		const checks = await runExactnessSuite(s.dev);
		const passed = checks.filter((c) => c.pass).length;
		const maxErr = Math.max(...checks.map((c) => c.maxAbsErr));
		out.exactness = { passed, total: checks.length, maxAbsErr: maxErr, checks };

		if (!CHECK_ONLY) {
			setStatus("Phase 2/3: Sweeping 48-visit elementwise & control ops (fused multi-WG vs unfused 1-WG)...");
			out.elementwise = await runElementwiseSweep(s.dev);

			setStatus("Phase 3/3: Running synthetic 48-visit scaffold workload...");
			out.fullDecode = await runFullTokenFloor(s.dev);
		}

		await s.dev.device.queue.onSubmittedWorkDone();
		out.gpuErrors = gpuErrors;
		out.ok = passed === checks.length && gpuErrors.length === 0;
		setStatus(out.ok ? `DONE (${passed}/${checks.length} exactness checks pass, 0 GPU errors)` : `FAILED (${passed}/${checks.length}, ${gpuErrors.length} GPU errors)`);
	} catch (err: any) {
		if (devRef) {
			try { await devRef.device.queue.onSubmittedWorkDone(); } catch { /* ignore */ }
		}
		out.gpuErrors = gpuErrors;
		out.error = err?.stack || String(err);
		setStatus(`ERROR: ${err?.message || String(err)}`);
	} finally {
		devRef?.device.destroy();
	}
	const pre = document.getElementById("out");
	if (pre) pre.textContent = JSON.stringify(out, null, 2);
	await fetch("./done", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(out) });
}

main();
