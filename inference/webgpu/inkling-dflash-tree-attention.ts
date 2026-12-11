// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Ancestor-masked W <= 8 DFlash2 Tree Verification Attention + Tree-Depth Q/R & Staged K/V Prep Shaders.
//
// Completes the GPU-resident W <= 8 tree verification shader stack alongside `inkling-dflash-tree.ts`
// (nod_8958711b43, crediting siskin, alder, tarn, lark):
//   1. SPEC_TREE_PREP_QR_WGSL — L2-clip + scale + position-dependent global logScaling using each tree row's
//                               logical position `basePos + depth(k)` (NOT physical row `basePos + k`).
//   2. specTreePrepKvStagedWGSL — L2-clip K + RMSNorm V + f16/Q8 pack into ring-safe staged candidate buffers
//                                 [W, kvHeads, ...] WITHOUT mutating the committed resident KV cache.
//   3. dsparkVerifyTreeCommittedPartialWGSL — Split-K Flash-Decoding over committed history t in [start, basePos)
//                                             using `qPos = basePos + depth(row)` for sliding window and RelTable,
//                                             keeping the fast chunk path and <= 8 storage buffers via TreeMetaUniform.
//   4. dsparkVerifyTreeStagedPartialWGSL — Causal ancestor-masked candidate attention over staged rows j in [0, W)
//                                          where `(ancestorsMask(row) & (1u << j)) != 0u`, dist = depth(row) - depth(j),
//                                          writing into chunk index `commitChunks` for direct drop-in combination with
//                                          existing `dsparkVerifyCombine`.
//
// Zero-copy GPU-resident metadata binding:
//   Allocate the Meta buffer with 48 bytes (12 u32s) and `GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM`.
//   `DF2_TREE_BUILD_WGSL` / `DF2_TREE_META_WGSL` write Meta[0..8] via storage; these shaders bind the SAME
//   buffer at `@binding(9) var<uniform> treeMeta: TreeMetaUniform` (0 copies, 0 CPU readback, <= 8 storage buffers!).

import { D_REL, HEAD_DIM } from "./inkling-attention.ts";
import { type KvFormat } from "./dspark-verify.ts";
import {
	DFLASH_TREE_MAX_WIDTH,
	treeMetaAncestorsMask,
	treeMetaDepth,
} from "./inkling-dflash-tree.ts";

export const TREE_META_UNIFORM_BYTES = 48; // 3 x vec4<u32>: [meta0..3, meta4..7, completedWidth, 0, 0, 0]
const MAX_U32 = 0xffffffff;
const MAX_WG_DIM = 65535;
const LOG2E = 1.4426950408889634;
const TREE_SHARED_BLOCK = 8;

/**
 * Split-K chunk length for shared-decode f16/q8 tree committed-partial: 32 below 8K committed keys,
 * doubling up to 256 from 32K on (multiple of 8, matching KV35 shared-decode chunking).
 */
export function treeVerifySharedChunk(committedLen: number): number {
	if (!Number.isSafeInteger(committedLen) || committedLen < 1) {
		throw new RangeError(`committedLen (${committedLen}) must be a positive integer`);
	}
	let chunk = 32;
	while (chunk < 256 && committedLen >= chunk * 256) chunk *= 2;
	return chunk;
}

function assertIntRange(v: number, min: number, max: number, name: string): void {
	if (!Number.isInteger(v) || v < min || v > max) {
		throw new RangeError(`${name} (${v}) must be an integer in [${min}, ${max}]`);
	}
}

function range(n: number): number[] {
	return Array.from({ length: n }, (_, i) => i);
}

/** Pack Meta[0..8] into the 48-byte TreeMetaUniform layout (identical byte prefix to storage Meta[0..8]). */
export function packTreeMetaUniform(meta: ArrayLike<number>): ArrayBuffer {
	if (meta.length < 9) throw new RangeError(`meta must have at least 9 u32 words (got ${meta.length})`);
	const ab = new ArrayBuffer(TREE_META_UNIFORM_BYTES);
	const u32 = new Uint32Array(ab);
	for (let i = 0; i < 9; i++) u32[i] = meta[i]! >>> 0;
	return ab;
}

export interface TreePrepQrParamsInput {
	numTokens: number;
	numHeads: number;
	basePos: number;
	logScaling: boolean;
	qkClip: number;
	relClip: number;
	logAlpha: number;
	logNFloor: number;
}

export function treePrepQrParams(opts: TreePrepQrParamsInput): ArrayBuffer {
	assertIntRange(opts.numTokens, 1, DFLASH_TREE_MAX_WIDTH, "numTokens");
	assertIntRange(opts.numHeads, 1, MAX_WG_DIM, "numHeads");
	assertIntRange(opts.basePos, 0, MAX_U32 - DFLASH_TREE_MAX_WIDTH, "basePos");
	for (const [k, v] of [
		["qkClip", opts.qkClip],
		["relClip", opts.relClip],
		["logAlpha", opts.logAlpha],
		["logNFloor", opts.logNFloor],
	] as const) {
		const f = Math.fround(v);
		if (!Number.isFinite(f)) throw new RangeError(`${k} (${v}) must be finite in f32`);
	}
	if (Math.fround(opts.qkClip) < 0) throw new RangeError(`qkClip (${opts.qkClip}) must be >= 0 in f32`);
	if (Math.fround(opts.relClip) < 0) throw new RangeError(`relClip (${opts.relClip}) must be >= 0 in f32`);
	if (Math.fround(opts.logNFloor) <= 0) throw new RangeError(`logNFloor (${opts.logNFloor}) must be > 0 in f32`);
	const ab = new ArrayBuffer(32);
	const u32 = new Uint32Array(ab);
	const f32 = new Float32Array(ab);
	u32[0] = opts.numTokens;
	u32[1] = opts.numHeads;
	u32[2] = opts.basePos;
	u32[3] = opts.logScaling ? 1 : 0;
	f32[4] = opts.qkClip;
	f32[5] = opts.relClip;
	f32[6] = opts.logAlpha;
	f32[7] = opts.logNFloor;
	return ab;
}

export interface TreePrepKvStagedParamsInput {
	numTokens: number;
	kvHeads: number;
	qkClip: number;
	rmsEps: number;
}

export function treePrepKvStagedParams(opts: TreePrepKvStagedParamsInput): ArrayBuffer {
	assertIntRange(opts.numTokens, 1, DFLASH_TREE_MAX_WIDTH, "numTokens");
	assertIntRange(opts.kvHeads, 1, MAX_WG_DIM, "kvHeads");
	const clip = Math.fround(opts.qkClip);
	const eps = Math.fround(opts.rmsEps);
	if (!Number.isFinite(clip) || clip < 0) throw new RangeError(`qkClip (${opts.qkClip}) must be finite >= 0 in f32`);
	if (!Number.isFinite(eps) || eps < 0) throw new RangeError(`rmsEps (${opts.rmsEps}) must be finite >= 0 in f32`);
	const ab = new ArrayBuffer(32);
	const u32 = new Uint32Array(ab);
	const f32 = new Float32Array(ab);
	u32[0] = opts.numTokens;
	u32[1] = opts.kvHeads;
	u32[2] = 0;
	u32[3] = 0;
	f32[4] = clip;
	f32[5] = eps;
	return ab;
}

export interface TreeVerifyAttnParamsInput {
	/** Committed history length `basePos` (0..maxGlobalPositions). */
	basePos: number;
	/** Number of tree candidate rows W in 1..8. */
	numQueries: number;
	/** Sliding window size (0 = global full causal history). */
	window: number;
	/** Ring capacity for sliding committed KV (0 = non-wrapping global KV). */
	ring: number;
	/** Number of committed split-K chunks (0 when basePos == 0). Total combine chunks = commitChunks + 1. */
	commitChunks: number;
	/** Keys per committed split-K chunk (>= 1). */
	chunkSize: number;
	kvHeads: number;
	relExtent: number;
	scale: number;
	useSink?: boolean;
	useGate?: boolean;
}

export function treeVerifyAttnSpan(
	basePos: number,
	numQueries: number,
	window: number,
	chunkSize = 128,
): { start: number; commitChunks: number; totalChunks: number; chunkSize: number } {
	assertIntRange(basePos, 0, MAX_U32 - DFLASH_TREE_MAX_WIDTH, "basePos");
	assertIntRange(numQueries, 1, DFLASH_TREE_MAX_WIDTH, "numQueries");
	assertIntRange(window, 0, MAX_U32, "window");
	assertIntRange(chunkSize, 1, MAX_U32, "chunkSize");
	if (basePos === 0) return { start: 0, commitChunks: 0, totalChunks: 1, chunkSize };
	// Earliest committed key needed by ANY tree row (root has depth 0 -> qPos = basePos).
	const start = window > 0 && basePos + 1 > window ? basePos + 1 - window : 0;
	const commitLen = basePos - start;
	const commitChunks = commitLen > 0 ? Math.ceil(commitLen / chunkSize) : 0;
	if (start + commitChunks * chunkSize > MAX_U32) {
		throw new RangeError("tree attention chunk iteration exceeds u32 bounds");
	}
	return { start, commitChunks, totalChunks: commitChunks + 1, chunkSize };
}

/**
 * Pack 48-byte VerifyParams ABI-compatible with existing `dsparkVerifyCombineWGSL`:
 *   [seqLen=basePos, basePos, numQueries, start, window, ring, chunks=commitChunks+1, kvHeads, chunkSize, relExtent, flags, scale]
 */
export function treeVerifyAttnParams(opts: TreeVerifyAttnParamsInput): ArrayBuffer {
	assertIntRange(opts.basePos, 0, MAX_U32 - DFLASH_TREE_MAX_WIDTH, "basePos");
	assertIntRange(opts.numQueries, 1, DFLASH_TREE_MAX_WIDTH, "numQueries");
	assertIntRange(opts.window, 0, MAX_U32, "window");
	assertIntRange(opts.ring, 0, MAX_U32, "ring");
	assertIntRange(opts.commitChunks, 0, MAX_WG_DIM, "commitChunks");
	assertIntRange(opts.chunkSize, 1, MAX_U32, "chunkSize");
	assertIntRange(opts.kvHeads, 1, MAX_WG_DIM, "kvHeads");
	assertIntRange(opts.relExtent, 0, MAX_U32, "relExtent");
	const sc = Math.fround(opts.scale);
	if (!Number.isFinite(sc) || sc <= 0) throw new RangeError(`scale (${opts.scale}) must be finite > 0 in f32`);
	const span = treeVerifyAttnSpan(opts.basePos, opts.numQueries, opts.window, opts.chunkSize);
	if (opts.commitChunks !== span.commitChunks) {
		throw new RangeError(`commitChunks (${opts.commitChunks}) must equal expected ${span.commitChunks}`);
	}
	if (opts.ring > 0 && opts.basePos - span.start > opts.ring) {
		throw new RangeError("ring is smaller than the committed attention span");
	}
	if (opts.ring > 0 && opts.window > 0 && opts.ring < opts.window) {
		throw new RangeError(`ring (${opts.ring}) must be >= window (${opts.window})`);
	}
	const flags = (opts.useSink === false ? 0 : 1) | (opts.useGate === false ? 0 : 2);
	const ab = new ArrayBuffer(48);
	new Uint32Array(ab, 0, 11).set([
		opts.basePos,      // seqLen (committed key count)
		opts.basePos,      // basePos
		opts.numQueries,   // numQueries (W in 1..8)
		span.start,        // start committed key index
		opts.window,       // window (0 = global)
		opts.ring,         // ring (0 = global)
		span.totalChunks,  // chunks = commitChunks + 1 (consumed directly by dsparkVerifyCombineWGSL)
		opts.kvHeads,      // kvHeads
		opts.chunkSize,    // chunkSize
		opts.relExtent,    // relExtent
		flags,             // flags: bit0=useSink, bit1=useGate
	]);
	new Float32Array(ab, 44, 1)[0] = sc;
	return ab;
}

const TREE_META_UNIFORM_WGSL = /* wgsl */ `struct TreeMetaUniform {
	m0: vec4<u32>,
	m1: vec4<u32>,
	m2: vec4<u32>,
}
fn treeMetaWord(tm: TreeMetaUniform, row: u32) -> u32 {
	switch (row) {
		case 0u: { return tm.m0.x; }
		case 1u: { return tm.m0.y; }
		case 2u: { return tm.m0.z; }
		case 3u: { return tm.m0.w; }
		case 4u: { return tm.m1.x; }
		case 5u: { return tm.m1.y; }
		case 6u: { return tm.m1.z; }
		default: { return tm.m1.w; }
	}
}`;

const TREE_VERIFY_PARAMS_WGSL = /* wgsl */ `struct VerifyParams {
	seqLen: u32,
	basePos: u32,
	numQueries: u32,
	start: u32,
	window: u32,
	ring: u32,
	chunks: u32,
	kvHeads: u32,
	chunkSize: u32,
	relExtent: u32,
	flags: u32,
	scale: f32,
}
@group(0) @binding(0) var<uniform> p: VerifyParams;`;

/**
 * 1. Tree-Depth Q & R L2-clip + scale + global logScaling.
 *    Uses logical token position `pos = p.basePos + depth(row)` instead of `p.basePos + row`.
 *    Storage buffers: 6. Uniform buffers: 2 (`p` + `treeMeta`). Dispatch: (numHeads, width, 1), @workgroup_size(32).
 */
export const SPEC_TREE_PREP_QR_WGSL = /* wgsl */ `enable subgroups;
struct TreePrepQrParams {
	numTokens: u32,
	numHeads: u32,
	basePos: u32,
	logScaling: u32,
	qkClip: f32,
	relClip: f32,
	logAlpha: f32,
	logNFloor: f32,
}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> p: TreePrepQrParams;
@group(0) @binding(1) var<storage, read> QIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> RIn: array<f32>;
@group(0) @binding(3) var<storage, read> QScale: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> RelScale: array<f32>;
@group(0) @binding(5) var<storage, read_write> QOut: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> ROut: array<f32>;
@group(0) @binding(7) var<uniform> treeMeta: TreeMetaUniform;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let k = wg.y;
	if (h >= p.numHeads || p.numTokens == 0u || p.numTokens > 8u || k >= p.numTokens || treeMeta.m2.x != p.numTokens) { return; }
	if (p.basePos > 0xfffffff7u) { return; }
	let lane = lid.x;
	let depth = (treeMetaWord(treeMeta, k) >> 20u) & 7u;
	let pos = p.basePos + depth;
	var tau = 1.0;
	if (p.logScaling != 0u && p.logNFloor > 0.0) {
		let ratio = max(f32(pos + 1u) / p.logNFloor, 1.0);
		tau = 1.0 + p.logAlpha * log(ratio);
	}

	let qRow = k * p.numHeads + h;
	let qv = QIn[qRow * 32u + lane] * QScale[h * 32u + lane];
	let qSs = subgroupAdd(dot(qv, qv));
	let qF = min(p.qkClip / (sqrt(qSs) + 1e-6), 1.0);
	QOut[qRow * 32u + lane] = qv * (qF * tau);

	var rVal = 0.0;
	if (lane < 16u) {
		rVal = RIn[qRow * 16u + lane] * RelScale[h * 16u + lane];
	}
	let rSs = subgroupAdd(rVal * rVal);
	let rF = min(p.relClip / (sqrt(rSs) + 1e-6), 1.0);
	if (lane < 16u) {
		ROut[qRow * 16u + lane] = rVal * (rF * tau);
	}
}`;

/**
 * 2. Ring-safe Staged Candidate K/V Prep (f16 or Q8).
 *    Writes prepped candidate K/V into staged row `k` (NEVER into committed KV cache!).
 *    Storage buffers: 4. Uniform buffers: 2 (`p` + `treeMeta`). Dispatch: (kvHeads, width, 1), @workgroup_size(32).
 */
export function specTreePrepKvStagedWGSL(kvFormat: KvFormat): string {
	if (kvFormat === "f16") {
		return /* wgsl */ `enable subgroups;
struct TreePrepKvParams { numTokens: u32, kvHeads: u32, _p0: u32, _p1: u32, qkClip: f32, rmsEps: f32, _p2: u32, _p3: u32 }
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> p: TreePrepKvParams;
@group(0) @binding(1) var<storage, read> KIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> VIn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> KStage: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> VStage: array<vec2<u32>>;
@group(0) @binding(5) var<uniform> treeMeta: TreeMetaUniform;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let k = wg.y;
	if (h >= p.kvHeads || p.numTokens == 0u || p.numTokens > 8u || k >= p.numTokens || treeMeta.m2.x != p.numTokens) { return; }
	let lane = lid.x;
	let row = k * p.kvHeads + h;
	let kv = KIn[row * 32u + lane];
	let vv = VIn[row * 32u + lane];
	let kSs = subgroupAdd(dot(kv, kv));
	let vSs = subgroupAdd(dot(vv, vv));
	let kF = min(p.qkClip / (sqrt(kSs) + 1e-6), 1.0);
	let vInv = inverseSqrt(vSs / ${HEAD_DIM}.0 + p.rmsEps);
	let kn = kv * kF;
	let vn = vv * vInv;
	let at = row * 32u + lane;
	KStage[at] = vec2<u32>(pack2x16float(kn.xy), pack2x16float(kn.zw));
	VStage[at] = vec2<u32>(pack2x16float(vn.xy), pack2x16float(vn.zw));
}`;
	}
	return /* wgsl */ `enable subgroups;
struct TreePrepKvParams { numTokens: u32, kvHeads: u32, _p0: u32, _p1: u32, qkClip: f32, rmsEps: f32, _p2: u32, _p3: u32 }
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> p: TreePrepKvParams;
@group(0) @binding(1) var<storage, read> KIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> VIn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> KvStageData: array<u32>;
@group(0) @binding(4) var<storage, read_write> KvStageMeta: array<vec4<u32>>;
@group(0) @binding(5) var<uniform> treeMeta: TreeMetaUniform;

var<workgroup> shMinK: array<f32, 32>;
var<workgroup> shMaxK: array<f32, 32>;
var<workgroup> shMinV: array<f32, 32>;
var<workgroup> shMaxV: array<f32, 32>;

fn quant4(v: vec4<f32>, minF16: f32, invSpan: f32) -> u32 {
	let q = clamp(floor((v - vec4<f32>(minF16)) * invSpan * 255.0 + 0.5), vec4<f32>(0.0), vec4<f32>(255.0));
	return (u32(q.x) & 0xffu) | ((u32(q.y) & 0xffu) << 8u) | ((u32(q.z) & 0xffu) << 16u) | ((u32(q.w) & 0xffu) << 24u);
}

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let k = wg.y;
	if (h >= p.kvHeads || p.numTokens == 0u || p.numTokens > 8u || k >= p.numTokens || treeMeta.m2.x != p.numTokens) { return; }
	let lane = lid.x;
	let grp = lane >> 4u;
	let row = k * p.kvHeads + h;
	let kv = KIn[row * 32u + lane];
	let vv = VIn[row * 32u + lane];
	let kSs = subgroupAdd(dot(kv, kv));
	let vSs = subgroupAdd(dot(vv, vv));
	let kF = min(p.qkClip / (sqrt(kSs) + 1e-6), 1.0);
	let vInv = inverseSqrt(vSs / ${HEAD_DIM}.0 + p.rmsEps);
	let kn = kv * kF;
	let vn = vv * vInv;
	shMinK[lane] = min(min(kn.x, kn.y), min(kn.z, kn.w));
	shMaxK[lane] = max(max(kn.x, kn.y), max(kn.z, kn.w));
	shMinV[lane] = min(min(vn.x, vn.y), min(vn.z, vn.w));
	shMaxV[lane] = max(max(vn.x, vn.y), max(vn.z, vn.w));
	workgroupBarrier();
	let base = grp * 16u;
	var mnK = shMinK[base]; var mxK = shMaxK[base];
	var mnV = shMinV[base]; var mxV = shMaxV[base];
	for (var i = 1u; i < 16u; i++) {
		mnK = min(mnK, shMinK[base + i]); mxK = max(mxK, shMaxK[base + i]);
		mnV = min(mnV, shMinV[base + i]); mxV = max(mxV, shMaxV[base + i]);
	}
	let mk = pack2x16float(vec2<f32>(mxK - mnK, mnK));
	let mv = pack2x16float(vec2<f32>(mxV - mnV, mnV));
	let pk = unpack2x16float(mk);
	let pv = unpack2x16float(mv);
	let invK = select(0.0, 1.0 / pk.x, pk.x > 0.0);
	let invV = select(0.0, 1.0 / pv.x, pv.x > 0.0);
	KvStageData[row * 64u + lane] = quant4(kn, pk.y, invK);
	KvStageData[row * 64u + 32u + lane] = quant4(vn, pv.y, invV);
	if (lane == 0u) {
		var mnK1 = shMinK[16]; var mxK1 = shMaxK[16];
		var mnV1 = shMinV[16]; var mxV1 = shMaxV[16];
		for (var i = 1u; i < 16u; i++) {
			mnK1 = min(mnK1, shMinK[16u + i]); mxK1 = max(mxK1, shMaxK[16u + i]);
			mnV1 = min(mnV1, shMinV[16u + i]); mxV1 = max(mxV1, shMaxV[16u + i]);
		}
		KvStageMeta[row] = vec4<u32>(
			mk,
			pack2x16float(vec2<f32>(mxK1 - mnK1, mnK1)),
			mv,
			pack2x16float(vec2<f32>(mxV1 - mnV1, mnV1)),
		);
	}
}`;
}

/**
 * 3. Tree Committed History Partial Flash-Decoding Pass (<= 8 storage buffers, <= 16 KiB SRAM).
 *    Attends tree rows [0..numQueries-1] to committed keys t in [start, basePos) using logical
 *    position `qPos = basePos + depth(row)` for BOTH sliding window and RelTable bias.
 *    Writes chunks 0..commitChunks-1 with stride `totalChunks = commitChunks + 1`.
 *    Dispatch: (kvHeads, commitChunks, ceil(numQueries / tileQ)), @workgroup_size(32, subgroups, 1).
 */
export function dsparkVerifyTreeCommittedPartialWGSL(
	group: number,
	kvFormat: KvFormat = "f16",
	tileQ = 2,
): string {
	assertIntRange(group, 1, 8, "group");
	assertIntRange(tileQ, 1, DFLASH_TREE_MAX_WIDTH, "tileQ");
	const totalHeadsPerWg = tileQ * group;
	const subgroups = Math.max(1, Math.min(8, Math.floor(24 / totalHeadsPerWg)));
	if (subgroups * totalHeadsPerWg * 32 * 16 + subgroups * totalHeadsPerWg * 8 > 16384) {
		throw new RangeError("tileQ * group * subgroups exceeds 16 KB workgroup storage");
	}
	const Q_INDICES = range(tileQ);
	const G_INDICES = range(group);
	const PAIRS = Q_INDICES.flatMap((qi) => G_INDICES.map((g) => ({ qi, g, idx: qi * group + g })));

	const kvDecl =
		kvFormat === "f16"
			? `@group(0) @binding(2) var<storage, read> K: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> V: array<vec2<u32>>;
fn loadF16x4(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }`
			: `@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
fn loadQ8x4(w: u32, sbPacked: u32) -> vec4<f32> {
	let sb = unpack2x16float(sbPacked);
	return unpack4x8unorm(w) * sb.x + vec4<f32>(sb.y);
}`;

	const kvSetup = kvFormat === "f16" ? "" : `\tlet grp = lane >> 4u;`;
	const loadKV =
		kvFormat === "f16"
			? `let at = (slotPos * p.kvHeads + h) * 32u + lane;
		let k = loadF16x4(K[at]);
		let v = loadF16x4(V[at]);`
			: `let headSlot = slotPos * p.kvHeads + h;
		let dataBase = headSlot * 64u + lane;
		let meta4 = KVMeta[headSlot];
		let kMeta = select(meta4.x, meta4.y, grp != 0u);
		let vMeta = select(meta4.z, meta4.w, grp != 0u);
		let k = loadQ8x4(KVData[dataBase], kMeta);
		let v = loadQ8x4(KVData[dataBase + 32u], vMeta);`;

	const fastAccum = PAIRS.map(
		({ idx }) => `		{
			let s = subgroupAdd(dot(q${idx}, k));
			let mNew = max(m${idx}, s);
			let corr = exp2(m${idx} - mNew);
			let e = exp2(s - mNew);
			l${idx} = l${idx} * corr + e;
			o${idx} = o${idx} * corr + e * v;
			m${idx} = mNew;
		}`,
	).join("\n");

	const generalAccum = Q_INDICES.map((qi) => {
		const headUpdates = G_INDICES.map((g) => {
			const idx = qi * group + g;
			return `				{
					var s = subgroupAdd(dot(q${idx}, k));
					if (hasBias_${qi}) {
						s += subgroupAdd(rq${idx} * relVal_${qi});
					}
					let mNew = max(m${idx}, s);
					let corr = exp2(m${idx} - mNew);
					let e = exp2(s - mNew);
					l${idx} = l${idx} * corr + e;
					o${idx} = o${idx} * corr + e * v;
					m${idx} = mNew;
				}`;
		}).join("\n");
		return `		if (lValid_${qi}) {
			let dist_${qi} = qPos_${qi} - t;
			if (p.window == 0u || dist_${qi} < p.window) {
				let hasBias_${qi} = dist_${qi} < p.relExtent;
				var relVal_${qi} = 0.0;
				if (hasBias_${qi} && lane < ${D_REL}u) {
					relVal_${qi} = RelTable[dist_${qi} * ${D_REL}u + lane];
				}
${headUpdates}
			}
		}`;
	}).join("\n");

	return /* wgsl */ `enable subgroups;
diagnostic(off, subgroup_uniformity);
const LOG2E: f32 = ${LOG2E};
${TREE_VERIFY_PARAMS_WGSL}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
${kvDecl}
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;
@group(0) @binding(9) var<uniform> treeMeta: TreeMetaUniform;

var<workgroup> wm: array<f32, ${subgroups * totalHeadsPerWg}>;
var<workgroup> wl: array<f32, ${subgroups * totalHeadsPerWg}>;
var<workgroup> wo: array<vec4<f32>, ${subgroups * totalHeadsPerWg * 32}>;

@compute @workgroup_size(32, ${subgroups}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let h = wg.x;
	let c = wg.y;
	if (p.numQueries == 0u || p.numQueries > 8u || treeMeta.m2.x != p.numQueries || h >= p.kvHeads) { return; }
	if (p.chunks < 2u || c >= p.chunks - 1u || p.chunkSize == 0u || p.basePos == 0u || p.basePos > 0xfffffff7u) { return; }
	if (p.start > p.basePos) { return; }
	if (p.ring > 0u && (p.basePos - p.start > p.ring || (p.window > 0u && p.ring < p.window))) { return; }
	let qTileBase = wg.z * ${tileQ}u;
	let numH = p.kvHeads * ${group}u;
	let qScale2 = p.scale * LOG2E;
${kvSetup}
${Q_INDICES.map(
	(qi) => `	let lIdx_${qi} = min(qTileBase + ${qi}u, p.numQueries - 1u);
	let lValid_${qi} = (qTileBase + ${qi}u) < p.numQueries;
	let qDepth_${qi} = (treeMetaWord(treeMeta, lIdx_${qi}) >> 20u) & 7u;
	let qPos_${qi} = p.basePos + qDepth_${qi};`,
).join("\n")}
${PAIRS.map(
	({ qi, g, idx }) => `	let qRow_${idx} = lIdx_${qi} * numH + h * ${group}u + ${g}u;
	let q${idx} = Q[qRow_${idx} * 32u + lane] * qScale2;
	var m${idx} = -1e30; var l${idx} = 0.0; var o${idx} = vec4<f32>(0.0);`,
).join("\n")}
	let t0 = p.start + c * p.chunkSize;
	let t1 = min(t0 + p.chunkSize, p.basePos);
	let hasKeys = t0 < t1;
	let newestT = select(0u, t1 - 1u, hasKeys);
	// Every tree node has depth >= 0, so qPos >= basePos > newestT; check fastChunk against basePos.
	let fastChunk = hasKeys && (p.window == 0u) && (p.relExtent == 0u || (p.basePos - newestT) >= p.relExtent);

	if (fastChunk) {
		for (var t = t0 + sg; t < t1; t += ${subgroups}u) {
			let slotPos = select(t, t % p.ring, p.ring > 0u);
			${loadKV}
${fastAccum}
		}
	} else if (hasKeys) {
${PAIRS.map(
	({ idx }) => `		var rq${idx} = 0.0;
		if (lane < ${D_REL}u) { rq${idx} = R[qRow_${idx} * ${D_REL}u + lane] * LOG2E; }`,
).join("\n")}
		for (var t = t0 + sg; t < t1; t += ${subgroups}u) {
			let slotPos = select(t, t % p.ring, p.ring > 0u);
			${loadKV}
${generalAccum}
		}
	}
${PAIRS.map(
	({ idx }) => `	wo[(${idx}u * ${subgroups}u + sg) * 32u + lane] = o${idx};
	if (lane == 0u) { wm[${idx}u * ${subgroups}u + sg] = m${idx}; wl[${idx}u * ${subgroups}u + sg] = l${idx}; }`,
).join("\n")}
	workgroupBarrier();

	for (var pIdx = sg; pIdx < ${totalHeadsPerWg}u; pIdx += ${subgroups}u) {
		let qi = pIdx / ${group}u;
		let g = pIdx % ${group}u;
		if (qTileBase + qi < p.numQueries) {
			let base = pIdx * ${subgroups}u;
			var M = wm[base];
			for (var i = 1u; i < ${subgroups}u; i++) { M = max(M, wm[base + i]); }
			var L = 0.0;
			var O = vec4<f32>(0.0);
			for (var i = 0u; i < ${subgroups}u; i++) {
				let w = exp2(wm[base + i] - M);
				L += w * wl[base + i];
				O += w * wo[(base + i) * 32u + lane];
			}
			let row = ((qTileBase + qi) * numH + h * ${group}u + g) * p.chunks + c;
			Po[row * 32u + lane] = O;
			if (lane == 0u) { Pm[row] = M; Pl[row] = L; }
		}
	}
}`;
}

/**
 * 3b. Shared-Decode W <= 8 Tree Committed Partial for f16/q8 (up to 4x less committed KV VRAM reads at W=8).
 *     One workgroup per (kvHead, chunk) serves `queries` tree nodes simultaneously (1 subgroup per node,
 *     1-D workgroup with explicit `@builtin(subgroup_invocation_id)` & `@builtin(subgroup_id)`).
 *     Each 8-position committed block is loaded once into 8 KB workgroup memory (or registers for W=1),
 *     reduced across all `group * 8` dot products via a 31-shuffle butterfly reduce-scatter, masked per
 *     node depth for sliding window & RelTable, and written to the exact same Pm/Pl/Po layout.
 *     Storage buffers: 8. Uniform buffers: 2 (`p` + `treeMeta`). Dispatch: (kvHeads, commitChunks, ceil(W / queries)).
 */
export function dsparkVerifyTreeCommittedPartialSharedWGSL(
	queries: number,
	group: number,
	kvFormat: KvFormat = "f16",
	registerForm = false,
): string {
	assertIntRange(queries, 1, DFLASH_TREE_MAX_WIDTH, "queries");
	if (registerForm && queries !== 1) {
		throw new RangeError("registerForm requires queries === 1");
	}
	const BLK = TREE_SHARED_BLOCK;
	if (!Number.isInteger(group) || group < 1 || group * BLK > 32) {
		throw new RangeError(`group (${group}) must be an integer in 1..4 for shared tree partial`);
	}
	const NV = group * BLK;
	const J = range(BLK);
	const GS = range(group);

	const rs: string[] = [];
	let cur = Array.from({ length: 32 }, (_, i) => (i < NV ? `pd${i}` : "0.0"));
	[16, 8, 4, 2, 1].forEach((mask, step) => {
		const half = cur.length / 2;
		rs.push(`\t\t\tlet b${step} = (lane & ${mask}u) != 0u;`);
		cur = Array.from({ length: half }, (_, k) => {
			const lo = cur[k]!;
			const hi = cur[k + half]!;
			const name = `r${step}_${k}`;
			rs.push(
				`\t\t\tlet ${name} = select(${lo}, ${hi}, b${step}) + subgroupShuffleXor(select(${hi}, ${lo}, b${step}), ${mask}u);`,
			);
			return name;
		});
	});

	const kvDecl =
		kvFormat === "f16"
			? `@group(0) @binding(2) var<storage, read> K: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> V: array<vec2<u32>>;
fn loadF16x4(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }`
			: `@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
fn loadQ8x4(w: u32, sbPacked: u32) -> vec4<f32> {
	let sb = unpack2x16float(sbPacked);
	return unpack4x8unorm(w) * sb.x + vec4<f32>(sb.y);
}`;

	const decode = (tp: string, sfx: string, kDst: (e: string) => string, vDst: (e: string) => string) =>
		kvFormat === "f16"
			? `
			let sp${sfx} = select(${tp}, ${tp} % p.ring, p.ring > 0u);
			let at${sfx} = (sp${sfx} * p.kvHeads + h) * 32u + lane;
			${kDst(`loadF16x4(K[at${sfx}])`)}
			${vDst(`loadF16x4(V[at${sfx}])`)}`
			: `
			let sp${sfx} = select(${tp}, ${tp} % p.ring, p.ring > 0u);
			let hs${sfx} = sp${sfx} * p.kvHeads + h;
			let mt${sfx} = KVMeta[hs${sfx}];
			${kDst(`loadQ8x4(KVData[hs${sfx} * 64u + lane], select(mt${sfx}.x, mt${sfx}.y, grp1))`)}
			${vDst(`loadQ8x4(KVData[hs${sfx} * 64u + 32u + lane], select(mt${sfx}.z, mt${sfx}.w, grp1))`)}`;

	const loadShared = `		for (var j = sg; j < ${BLK}u; j += NQ) {
			let tp = min(bs + j, t1 - 1u);${decode("tp", "", (e) => `kT[j * 32u + lane] = ${e};`, (e) => `vT[j * 32u + lane] = ${e};`)}
		}
		workgroupBarrier();`;

	const loadReg = J.map(
		(j) =>
			`			let tp${j} = min(bs + ${j}u, t1 - 1u);${decode(`tp${j}`, `${j}`, (e) => `let kr${j} = ${e};`, (e) => `let vr${j} = ${e};`)}`,
	).join("\n");

	const kOf = (j: number) => (registerForm ? `kr${j}` : `kT[${j * 32}u + lane]`);
	const vOf = (j: number) => (registerForm ? `vr${j}` : `vT[${j * 32}u + lane]`);

	const block = `${registerForm ? loadReg : ""}
			let lastPos = min(bs + ${BLK - 1}u, t1 - 1u);
			let blockBias = p.relExtent > 0u && (qPos - lastPos) < p.relExtent;
${J.map(
	(j) => `			let k${j} = ${kOf(j)};
			var rb${j} = 0.0;
			if (blockBias) {
				let tj${j} = min(bs + ${j}u, t1 - 1u);
				let dist${j} = qPos - tj${j};
				if (dist${j} < p.relExtent && (p.window == 0u || dist${j} < p.window) && lane < ${D_REL}u) {
					rb${j} = RelTable[dist${j} * ${D_REL}u + lane];
				}
			}
${GS.map((g) => `			let pd${g * BLK + j} = dot(q${g}, k${j}) + rq${g} * rb${j};`).join("\n")}`,
).join("\n")}
${rs.join("\n")}
			let posLane = min(bs + jj, t1 - 1u);
			let valid = lane < ${NV}u && (bs + jj) < t1 && (p.window == 0u || (qPos - posLane) < p.window);
			let s = select(-1e30, ${cur[0]!}, valid);
			var bm = s;
			bm = max(bm, subgroupShuffleXor(bm, 1u));
			bm = max(bm, subgroupShuffleXor(bm, 2u));
			bm = max(bm, subgroupShuffleXor(bm, 4u));
${GS.map(
	(g) => `			let mn${g} = max(m${g}, subgroupShuffle(bm, ${g * BLK}u));
			let corr${g} = exp2(m${g} - mn${g});`,
).join("\n")}
			var mnLane = mn0;
${GS.slice(1).map((g) => `			mnLane = select(mnLane, mn${g}, gg == ${g}u);`).join("\n")}
			let w = select(0.0, exp2(s - mnLane), valid);
${GS.map(
	(g) => `			o${g} = o${g} * corr${g};
			l${g} = l${g} * corr${g};
${J.map((j) => `			{ let wj = subgroupShuffle(w, ${g * BLK + j}u); o${g} = o${g} + wj * ${vOf(j)}; l${g} = l${g} + wj; }`).join("\n")}
			m${g} = mn${g};`,
).join("\n")}`;

	return /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
const LOG2E: f32 = ${LOG2E};
const NQ: u32 = ${queries}u;
${TREE_VERIFY_PARAMS_WGSL}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
${kvDecl}
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;
@group(0) @binding(9) var<uniform> treeMeta: TreeMetaUniform;
${registerForm ? "" : `var<workgroup> kT: array<vec4<f32>, ${BLK * 32}>;\nvar<workgroup> vT: array<vec4<f32>, ${BLK * 32}>;`}

@compute @workgroup_size(${32 * queries})
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(subgroup_invocation_id) lane: u32,
	@builtin(subgroup_id) sg: u32,
) {
	let h = wg.x;
	let c = wg.y;
	if (p.numQueries == 0u || p.numQueries > 8u || treeMeta.m2.x != p.numQueries || h >= p.kvHeads) { return; }
	if (p.chunks < 2u || c >= p.chunks - 1u || p.chunkSize == 0u || p.basePos == 0u || p.basePos > 0xfffffff7u) { return; }
	if (p.start > p.basePos) { return; }
	if (p.ring > 0u && (p.ring < p.window || p.ring < p.basePos - p.start)) { return; }
	let tok = wg.z * NQ + sg;
	let qLive = tok < p.numQueries;
	let tokC = min(tok, p.numQueries - 1u);
	let numH = p.kvHeads * ${group}u;
${kvFormat === "q8" ? "\tlet grp1 = lane >= 16u;\n" : ""}	let qDepth = (treeMetaWord(treeMeta, tokC) >> 20u) & 7u;
	let qPos = p.basePos + qDepth;
	let qScale2 = p.scale * LOG2E;
${GS.map(
	(g) => `	let qRow_${g} = tokC * numH + h * ${group}u + ${g}u;
	let q${g} = Q[qRow_${g} * 32u + lane] * qScale2;
	var rq${g} = 0.0;
	if (lane < ${D_REL}u) { rq${g} = R[qRow_${g} * ${D_REL}u + lane] * LOG2E; }
	var m${g} = -1e30; var l${g} = 0.0; var o${g} = vec4<f32>(0.0);`,
).join("\n")}
	let t0 = p.start + c * p.chunkSize;
	let t1 = min(t0 + p.chunkSize, p.basePos);
	let jj = lane & ${BLK - 1}u;
	let gg = lane >> 3u;
	if (t0 < t1) {
		for (var bs = t0; bs < t1; bs += ${BLK}u) {
${registerForm ? `			if (qLive) {\n${block}\n			}` : `${loadShared}\n			if (qLive) {\n${block}\n			}\n			workgroupBarrier();`}
		}
	}
	if (qLive) {
${GS.map(
	(g) => `		{
			let outRow = (tok * numH + h * ${group}u + ${g}u) * p.chunks + c;
			Po[outRow * 32u + lane] = o${g};
			if (lane == 0u) { Pm[outRow] = m${g}; Pl[outRow] = l${g}; }
		}`,
).join("\n")}
	}
}`;
}

/**
 * 4b. Parallel 8-Subgroup Split-K Combine for f16/q8 Tree Attention (same 7 bindings and dispatch
 *     `(numHeads, W, 1)` as `specVerifyCombineWGSL`, using explicit `subgroup_id` + 1-D workgroup).
 */
export function specTreeCombineParallelWGSL(group: number, subgroups = 8): string {
	assertIntRange(group, 1, 8, "group");
	assertIntRange(subgroups, 1, 8, "subgroups");
	const S = subgroups;
	return /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
const LOG2E: f32 = ${LOG2E};
${TREE_VERIFY_PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> Pm: array<f32>;
@group(0) @binding(2) var<storage, read> Pl: array<f32>;
@group(0) @binding(3) var<storage, read> Po: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> Sinks: array<f32>;
@group(0) @binding(6) var<storage, read> Gate: array<vec4<f32>>;
var<workgroup> cm: array<f32, ${S}>;
var<workgroup> cl: array<f32, ${S}>;
var<workgroup> co: array<vec4<f32>, ${S * 32}>;

fn sigmoid4(x: vec4<f32>) -> vec4<f32> {
	let c = clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0));
	return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-c));
}

@compute @workgroup_size(${32 * S})
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(subgroup_invocation_id) lane: u32,
	@builtin(subgroup_id) sg: u32,
) {
	let head = wg.x;
	let qi = wg.y;
	let numH = p.kvHeads * ${group}u;
	if (p.chunks == 0u || head >= numH || qi >= p.numQueries) { return; }
	let qRow = qi * numH + head;
	let base = qRow * p.chunks;
	let useSink = (p.flags & 1u) != 0u;
	let useGate = (p.flags & 2u) != 0u;
	var sink2 = 0.0;
	if (useSink) { sink2 = Sinks[qRow] * LOG2E; }

	var mLoc = -1e30;
	for (var c = sg; c < p.chunks; c += ${S}u) {
		mLoc = max(mLoc, Pm[base + c]);
	}
	if (lane == 0u) { cm[sg] = mLoc; }
	workgroupBarrier();
	var M = select(-1e30, sink2, useSink);
	for (var i = 0u; i < ${S}u; i++) { M = max(M, cm[i]); }

	var lLoc = 0.0;
	var oLoc = vec4<f32>(0.0);
	for (var c = sg; c < p.chunks; c += ${S}u) {
		let w = exp2(Pm[base + c] - M);
		lLoc += w * Pl[base + c];
		oLoc += w * Po[(base + c) * 32u + lane];
	}
	if (lane == 0u) { cl[sg] = lLoc; }
	co[sg * 32u + lane] = oLoc;
	workgroupBarrier();
	if (sg != 0u) { return; }

	var L = select(0.0, exp2(sink2 - M), useSink);
	var O = vec4<f32>(0.0);
	for (var i = 0u; i < ${S}u; i++) {
		L += cl[i];
		O += co[i * 32u + lane];
	}
	var res = O / L;
	if (useGate) { res = res * sigmoid4(Gate[qRow * 32u + lane]); }
	Out[qRow * 32u + lane] = res;
}`;
}

/**
 * 4. Tree Ancestor-Masked Staged Candidate Partial Pass (<= 8 storage buffers, 0 or 128 B SRAM).
 *    Attends tree row `tok` ONLY to staged candidate slots j in [0, W) with `(ancestorsMask(tok) & (1u << j)) != 0u`,
 *    using exact tree causal distance `dist = depth(tok) - depth(j)` (respecting window and RelTable).
 *    Writes into chunk index `c = p.commitChunks` (totalChunks = commitChunks + 1), combining directly
 *    with `dsparkVerifyCombine` (works even when basePos == 0!).
 *    Dispatch: (numHeads, numQueries, 1), @workgroup_size(32, 1, 1).
 */
export function dsparkVerifyTreeStagedPartialWGSL(
	group: number,
	kvFormat: KvFormat = "f16",
	useSubgroups = true,
): string {
	assertIntRange(group, 1, 8, "group");
	const header = useSubgroups ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const kvDecl =
		kvFormat === "f16"
			? `@group(0) @binding(2) var<storage, read> KStage: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> VStage: array<vec2<u32>>;
fn loadF16x4(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }`
			: `@group(0) @binding(2) var<storage, read> KVStageData: array<u32>;
@group(0) @binding(3) var<storage, read> KVStageMeta: array<vec4<u32>>;
fn loadQ8x4(w: u32, sbPacked: u32) -> vec4<f32> {
	let sb = unpack2x16float(sbPacked);
	return unpack4x8unorm(w) * sb.x + vec4<f32>(sb.y);
}`;
	const kvSetup = kvFormat === "f16" ? "" : `\tlet grp = lane >> 4u;`;
	const loadKV =
		kvFormat === "f16"
			? `let at = (j * p.kvHeads + kvH) * 32u + lane;
		let k = loadF16x4(KStage[at]);
		let v = loadF16x4(VStage[at]);`
			: `let headSlot = j * p.kvHeads + kvH;
		let dataBase = headSlot * 64u + lane;
		let meta4 = KVStageMeta[headSlot];
		let kMeta = select(meta4.x, meta4.y, grp != 0u);
		let vMeta = select(meta4.z, meta4.w, grp != 0u);
		let k = loadQ8x4(KVStageData[dataBase], kMeta);
		let v = loadQ8x4(KVStageData[dataBase + 32u], vMeta);`;
	const wgRedDecl = useSubgroups
		? ""
		: `var<workgroup> wgRed: array<f32, 32>;
fn laneSum(lane: u32, val: f32) -> f32 {
	wgRed[lane] = val;
	workgroupBarrier();
	if (lane < 16u) { wgRed[lane] += wgRed[lane + 16u]; } workgroupBarrier();
	if (lane < 8u) { wgRed[lane] += wgRed[lane + 8u]; } workgroupBarrier();
	if (lane < 4u) { wgRed[lane] += wgRed[lane + 4u]; } workgroupBarrier();
	if (lane < 2u) { wgRed[lane] += wgRed[lane + 2u]; } workgroupBarrier();
	if (lane == 0u) { wgRed[0] += wgRed[1]; } workgroupBarrier();
	let sum = wgRed[0];
	workgroupBarrier();
	return sum;
}`;
	const reduceExpr = (expr: string) => (useSubgroups ? `subgroupAdd(${expr})` : `laneSum(lane, ${expr})`);

	return /* wgsl */ `${header}const LOG2E: f32 = ${LOG2E};
${TREE_VERIFY_PARAMS_WGSL}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
${kvDecl}
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;
@group(0) @binding(9) var<uniform> treeMeta: TreeMetaUniform;
${wgRedDecl}

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let head = wg.x;
	let tok = wg.y;
	let numH = p.kvHeads * ${group}u;
	if (p.numQueries == 0u || p.numQueries > 8u || p.chunks == 0u || treeMeta.m2.x != p.numQueries || head >= numH || tok >= p.numQueries) { return; }
	let lane = lid.x;
	let kvH = head / ${group}u;
	let tokHead = tok * numH + head;
	let q = Q[tokHead * 32u + lane] * (p.scale * LOG2E);
	var rq = 0.0;
	if (lane < ${D_REL}u) { rq = R[tokHead * ${D_REL}u + lane] * LOG2E; }
${kvSetup}
	let tokWord = treeMetaWord(treeMeta, tok);
	let mask = (tokWord >> 12u) & 255u;
	let qDepth = (tokWord >> 20u) & 7u;

	var m = -1e30;
	var l = 0.0;
	var o = vec4<f32>(0.0);

	for (var j = 0u; j < p.numQueries; j++) {
		if ((mask & (1u << j)) == 0u) { continue; }
		let kDepth = (treeMetaWord(treeMeta, j) >> 20u) & 7u;
		if (kDepth > qDepth) { continue; }
		let dist = qDepth - kDepth;
		if (p.window > 0u && dist >= p.window) { continue; }
		${loadKV}
		var relTerm = 0.0;
		if (p.relExtent > 0u && dist < p.relExtent && lane < ${D_REL}u) {
			relTerm = rq * RelTable[dist * ${D_REL}u + lane];
		}
		let s = ${reduceExpr("dot(q, k) + relTerm")};
		let mNew = max(m, s);
		let corr = exp2(m - mNew);
		let e = exp2(s - mNew);
		l = l * corr + e;
		o = o * corr + e * v;
		m = mNew;
	}

	let row = tokHead * p.chunks + (p.chunks - 1u);
	Po[row * 32u + lane] = o;
	if (lane == 0u) { Pm[row] = m; Pl[row] = l; }
}`;
}

export interface DFlashTreeAttentionPipelines {
	prepQr: GPUComputePipeline;
	prepKvStaged: GPUComputePipeline;
	committedPartial: GPUComputePipeline;
	/**
	 * Shared-decode f16/q8 tree committed-partials indexed by `W - 1` (`W = 1..8`; entry 0 uses register form).
	 * Null unless explicitly enabled via `opts.shared === true`, with exact 32-lane subgroups, `subgroup_id`, and group 1..4.
	 */
	sharedCommittedPartials: readonly GPUComputePipeline[] | null;
	stagedPartial: GPUComputePipeline;
	/** 8-subgroup parallel split-K combine; null whenever `sharedCommittedPartials` is null. */
	parallelCombine: GPUComputePipeline | null;
}

export function createDFlashTreeAttentionPipelines(
	device: GPUDevice,
	group: number,
	kvFormat: KvFormat = "f16",
	tileQ = 2,
	useSubgroups = true,
	opts: { shared?: boolean } = {},
): DFlashTreeAttentionPipelines {
	const adapterInfo = (device as GPUDevice & {
		adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number };
	}).adapterInfo;
	// Q/R prep and committed attention reduce one logical 32-lane row per subgroup.
	if (!device.features.has("subgroups") ||
		adapterInfo?.subgroupMinSize !== 32 || adapterInfo.subgroupMaxSize !== 32) {
		throw new Error("DFlash tree attention requires 32-lane subgroups");
	}
	const hasSgId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const withShared =
		opts.shared === true && hasSgId && Number.isInteger(group) && group >= 1 && group * TREE_SHARED_BLOCK <= 32;
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		prepQr: mk("spec_tree_prep_qr", SPEC_TREE_PREP_QR_WGSL),
		prepKvStaged: mk(`spec_tree_prep_kv_staged_${kvFormat}`, specTreePrepKvStagedWGSL(kvFormat)),
		committedPartial: mk(
			`spec_tree_attn_committed_g${group}_${kvFormat}_t${tileQ}`,
			dsparkVerifyTreeCommittedPartialWGSL(group, kvFormat, tileQ),
		),
		sharedCommittedPartials: withShared
			? Array.from({ length: DFLASH_TREE_MAX_WIDTH }, (_, i) =>
					mk(
						`spec_tree_attn_committed_shared_w${i + 1}_g${group}_${kvFormat}`,
						dsparkVerifyTreeCommittedPartialSharedWGSL(i + 1, group, kvFormat, i === 0),
					),
				)
			: null,
		stagedPartial: mk(
			`spec_tree_attn_staged_g${group}_${kvFormat}`,
			dsparkVerifyTreeStagedPartialWGSL(group, kvFormat, useSubgroups),
		),
		parallelCombine: withShared
			? mk(`spec_tree_combine_parallel_g${group}`, specTreeCombineParallelWGSL(group, 8))
			: null,
	};
}

// --- Exact CPU Reference for Tree-Masked Attention (verifies parity with serial path attention) ---

export interface TreeAttentionRefInput {
	/** [W, numHeads, D] */
	Q: Float32Array;
	/** [W, numHeads, D_REL] */
	R: Float32Array;
	/** [basePos, kvHeads, D] committed K */
	KCommit: Float32Array;
	/** [basePos, kvHeads, D] committed V */
	VCommit: Float32Array;
	/** [W, kvHeads, D] staged tree K */
	KStage: Float32Array;
	/** [W, kvHeads, D] staged tree V */
	VStage: Float32Array;
	/** [relExtent, D_REL] */
	RelTable: Float32Array;
	/** [numHeads] */
	Sinks: Float32Array;
	/** [W, numHeads, D] */
	Gate: Float32Array;
	/** Packed Meta[0..8] */
	meta: ArrayLike<number>;
	width: number;
	basePos: number;
	numHeads: number;
	kvHeads: number;
	headDim?: number;
	window: number;
	relExtent: number;
	scale: number;
}

/** Exact CPU reference matching committedPartial + stagedPartial + combine for a W<=8 tree. */
export function referenceTreeAttentionCpu(inp: TreeAttentionRefInput): Float32Array {
	const D = inp.headDim ?? HEAD_DIM;
	assertIntRange(inp.width, 1, DFLASH_TREE_MAX_WIDTH, "width");
	assertIntRange(inp.basePos, 0, MAX_U32 - DFLASH_TREE_MAX_WIDTH, "basePos");
	assertIntRange(inp.numHeads, 1, MAX_WG_DIM, "numHeads");
	assertIntRange(inp.kvHeads, 1, MAX_WG_DIM, "kvHeads");
	assertIntRange(D, 1, MAX_WG_DIM, "headDim");
	if (inp.numHeads % inp.kvHeads !== 0) {
		throw new RangeError(`numHeads (${inp.numHeads}) must be divisible by kvHeads (${inp.kvHeads})`);
	}
	if (inp.Sinks.length !== inp.numHeads && inp.Sinks.length < inp.width * inp.numHeads) {
		throw new RangeError(`Sinks length (${inp.Sinks.length}) must be numHeads or >= width * numHeads`);
	}
	const group = inp.numHeads / inp.kvHeads;
	const out = new Float32Array(inp.width * inp.numHeads * D);
	if (inp.meta[8] !== inp.width) return out;

	for (let tok = 0; tok < inp.width; tok++) {
		const word = inp.meta[tok]!;
		const mask = treeMetaAncestorsMask(word);
		const qDepth = treeMetaDepth(word);
		const qPos = inp.basePos + qDepth;
		const winStart = inp.window > 0 && qPos + 1 > inp.window ? qPos + 1 - inp.window : 0;

		for (let h = 0; h < inp.numHeads; h++) {
			const kvH = Math.floor(h / group);
			const qOff = (tok * inp.numHeads + h) * D;
			const rOff = (tok * inp.numHeads + h) * D_REL;

			const scores: number[] = [];
			const values: Float32Array[] = [];

			// 1. Committed keys t in [winStart, basePos)
			for (let t = winStart; t < inp.basePos; t++) {
				const dist = qPos - t;
				if (inp.window > 0 && dist >= inp.window) continue;
				const kOff = (t * inp.kvHeads + kvH) * D;
				let dot = 0;
				for (let d = 0; d < D; d++) dot += inp.Q[qOff + d]! * inp.KCommit[kOff + d]!;
				let s = dot * inp.scale;
				if (inp.relExtent > 0 && dist < inp.relExtent) {
					const relOff = dist * D_REL;
					for (let d = 0; d < D_REL; d++) s += inp.R[rOff + d]! * inp.RelTable[relOff + d]!;
				}
				scores.push(s);
				values.push(inp.VCommit.subarray(kOff, kOff + D));
			}

			// 2. Staged ancestor candidate keys j in [0, W)
			for (let j = 0; j < inp.width; j++) {
				if ((mask & (1 << j)) === 0) continue;
				const kDepth = treeMetaDepth(inp.meta[j]!);
				if (kDepth > qDepth) continue;
				const dist = qDepth - kDepth;
				if (inp.window > 0 && dist >= inp.window) continue;
				const kOff = (j * inp.kvHeads + kvH) * D;
				let dot = 0;
				for (let d = 0; d < D; d++) dot += inp.Q[qOff + d]! * inp.KStage[kOff + d]!;
				let s = dot * inp.scale;
				if (inp.relExtent > 0 && dist < inp.relExtent) {
					const relOff = dist * D_REL;
					for (let d = 0; d < D_REL; d++) s += inp.R[rOff + d]! * inp.RelTable[relOff + d]!;
				}
				scores.push(s);
				values.push(inp.VStage.subarray(kOff, kOff + D));
			}

			// 3. Softmax with optional learned sink logit + output sigmoid gate
			const sinkVal = inp.Sinks.length === inp.numHeads ? inp.Sinks[h]! : inp.Sinks[tok * inp.numHeads + h]!;
			let maxS = sinkVal;
			for (const s of scores) if (s > maxS) maxS = s;
			let denom = Math.exp(sinkVal - maxS);
			const acc = new Float64Array(D);
			for (let i = 0; i < scores.length; i++) {
				const w = Math.exp(scores[i]! - maxS);
				denom += w;
				const v = values[i]!;
				for (let d = 0; d < D; d++) acc[d]! += w * v[d]!;
			}
			for (let d = 0; d < D; d++) {
				const g = Math.max(-40, Math.min(40, inp.Gate[qOff + d]!));
				const sig = 1 / (1 + Math.exp(-g));
				out[qOff + d] = (acc[d]! / denom) * sig;
			}
		}
	}
	return out;
}
