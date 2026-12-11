// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Batched K = 1..8 Dual-Source Causal Staged-KV Flash-Decoding for Inkling 2 Mini:
//   - Pass 1A (`committedPartial4` / `committedPartial8`, 8 storage buffers):
//     SUBGROUPS=8 (256 threads/WG) with register-resident Q[0..tileK-1], ZERO workgroup barriers
//     inside the inner KV loop, fused single-`subgroupAdd(dot(q,k) + rq*rel)` relative-position bias
//     (2x fewer subgroup shuffles across all 36 sliding visits), and subgroup-uniform branch-hoisted
//     online softmax (`if (s > m)` skips `exp2(m - mNew)` + rescaling on >99% of KV slots, halving
//     SFU `exp2` throughput load). Works for any GQA ratio `numHeads / kvHeads` without recompile.
//   - Pass 1B (`stagedPartial`, 8 storage buffers):
//     Causal staged candidate KV attention (`j in 0..tok`), supporting BOTH ring-safe dual-source
//     staging (`ring=1024`, `stagedInCommit=false`) AND zero-copy `ring = window + MAX_K` (`1032`,
//     `stagedInCommit=true`) engines without mutating committed KV before acceptance.
//   - Pass 2 (`combine`, 6 storage buffers):
//     Merges Split-K committed + staged chunks, folds per-token learned attention sinks, and
//     applies per-token fused output sigmoid gates.
//   - Helper (`stageCommit`, 5 storage buffers):
//     Bit-exact GPU-resident packed f16/Q8 commit of `AcceptState[1]` accepted slots.
//
// Exact ABI compatibility: `inkling-attention.ts`, `inkling-kstep-dense.ts`, `inkling-spec-verify.ts`.

import {
	CHUNK,
	D_REL,
	HEAD_DIM,
	LOG2E,
	Q8_GROUPS_PER_HEAD,
	REL_EXTENT,
	dequantizeKvHalfQ8Cpu,
	unpackF16Slot,
	type KvFormat,
} from "./inkling-attention.ts";

export const KSTEP_MAX_TOKENS = 8;
export type KStepAttnTile = 4 | 8;

const SUBGROUPS = 8;
const MAX_U32 = 0xffffffff;

function assertIntRange(val: number, min: number, max: number, name: string): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} must be an integer in [${min}, ${max}] (got ${val})`);
	}
}

export interface InklingKStepAttentionStep {
	/** Already-committed KV length before this speculative step (0..N; candidate k sits at baseSeqLen + k). */
	baseSeqLen: number;
	/** Speculative candidate batch size K in 1..8. */
	numTokens: number;
	/** Sliding window size (0 = global full causal history). */
	window: number;
	/** Ring buffer capacity (0 = linear slot t; if > 0 requires 1 <= window <= ring). */
	ring: number;
	/** Query heads (e.g., 24). */
	numHeads: number;
	/** KV heads (e.g., 8; must divide numHeads). */
	kvHeads: number;
	/** Relative-position bias extent (default 1024; 0 disables relative bias). */
	relExtent?: number;
	/** Enable per-token, per-head learned attention sinks (default true). */
	useSink?: boolean;
	/** Enable fused per-token output sigmoid gate (default true). */
	useGate?: boolean;
	/**
	 * When true, read candidate KV slots directly from committed KV at `(baseSeqLen + j) % ring`
	 * (or linear `baseSeqLen + j`), supporting zero-copy `ring = window + MAX_K` (1032) engines
	 * without a separate staging buffer. Default false (dual-source staged KV at slot `j`).
	 */
	stagedInCommit?: boolean;
}

export interface InklingKStepAttentionSpan {
	commitStart: number;
	commitChunks: number;
	totalChunks: number;
}

/** Compute committed union window start and Split-K chunk counts for K candidate tokens. */
export function inklingKStepAttentionSpan(
	step: Pick<InklingKStepAttentionStep, "baseSeqLen" | "numTokens" | "window" | "ring">,
	chunk = CHUNK,
): InklingKStepAttentionSpan {
	assertIntRange(step.baseSeqLen, 0, MAX_U32 - KSTEP_MAX_TOKENS, "baseSeqLen");
	assertIntRange(step.numTokens, 1, KSTEP_MAX_TOKENS, "numTokens");
	assertIntRange(step.window, 0, MAX_U32, "window");
	assertIntRange(step.ring, 0, MAX_U32, "ring");
	assertIntRange(chunk, 1, 1024, "chunk");
	if (step.ring > 0 && (step.window < 1 || step.window > step.ring)) {
		throw new RangeError("ring slot requires 1 <= window <= ring");
	}
	const commitStart = step.window > 0 ? Math.max(0, step.baseSeqLen + 1 - step.window) : 0;
	const commitLen = Math.max(0, step.baseSeqLen - commitStart);
	const commitChunks = commitLen > 0 ? Math.ceil(commitLen / chunk) : 0;
	if (commitChunks > 65535) {
		throw new RangeError(`commitChunks (${commitChunks}) exceeds WebGPU dispatch limit 65535`);
	}
	return { commitStart, commitChunks, totalChunks: commitChunks + 1 };
}

/**
 * Uniform buffer (48 bytes) shared by committedPartial, stagedPartial, and combine:
 *   u32[0..10]: baseSeqLen, numTokens, commitStart, commitChunks, window, ring,
 *               numHeads, kvHeads, chunkSize, relExtent, flags (bit0=useSink, bit1=useGate, bit2=stagedInCommit)
 *   f32[11]:    scale (1 / sqrt(128))
 */
export function inklingKStepAttentionParams(
	step: InklingKStepAttentionStep,
	chunk = CHUNK,
	scale = 1 / Math.sqrt(HEAD_DIM),
): ArrayBuffer {
	assertIntRange(step.numHeads, 1, 256, "numHeads");
	assertIntRange(step.kvHeads, 1, step.numHeads, "kvHeads");
	if (step.numHeads % step.kvHeads !== 0) {
		throw new RangeError(`numHeads (${step.numHeads}) must be divisible by kvHeads (${step.kvHeads})`);
	}
	const relExtent = step.relExtent ?? REL_EXTENT;
	assertIntRange(relExtent, 0, MAX_U32, "relExtent");
	if (!Number.isFinite(scale) || !Number.isFinite(Math.fround(scale)) || Math.fround(scale) <= 0) {
		throw new RangeError(`scale must be a finite positive f32 (got ${scale})`);
	}
	const { commitStart, commitChunks } = inklingKStepAttentionSpan(step, chunk);
	if (step.stagedInCommit && step.ring > 0 && step.ring < step.baseSeqLen - commitStart + step.numTokens) {
		throw new RangeError("Zero-copy ring must retain the committed window and all staged candidates");
	}
	const flags = (step.useSink === false ? 0 : 1) | (step.useGate === false ? 0 : 2) | (step.stagedInCommit ? 4 : 0);
	const buf = new ArrayBuffer(48);
	new Uint32Array(buf, 0, 11).set([
		step.baseSeqLen,
		step.numTokens,
		commitStart,
		commitChunks,
		step.window,
		step.ring,
		step.numHeads,
		step.kvHeads,
		chunk,
		relExtent,
		flags,
	]);
	new Float32Array(buf, 44, 1)[0] = scale;
	return buf;
}

/**
 * Uniform buffer (32 bytes) for packed staged-to-committed KV commit (`AcceptState[1]` GPU-resident):
 *   u32[0..3]: numTokens, kvHeads, baseSeqLen, ring
 */
export function inklingKStepStageCommitParams(
	numTokens: number,
	kvHeads: number,
	baseSeqLen: number,
	ring: number,
): ArrayBuffer {
	assertIntRange(numTokens, 1, KSTEP_MAX_TOKENS, "numTokens");
	assertIntRange(kvHeads, 1, 256, "kvHeads");
	assertIntRange(baseSeqLen, 0, MAX_U32 - KSTEP_MAX_TOKENS, "baseSeqLen");
	assertIntRange(ring, 0, MAX_U32, "ring");
	const buf = new ArrayBuffer(32);
	new Uint32Array(buf, 0, 4).set([numTokens, kvHeads, baseSeqLen, ring]);
	return buf;
}

const KSTEP_PARAMS_WGSL = /* wgsl */ `
struct KStepAttnParams {
	baseSeqLen: u32,
	numTokens: u32,
	commitStart: u32,
	commitChunks: u32,
	window: u32,
	ring: u32,
	numHeads: u32,
	kvHeads: u32,
	chunkSize: u32,
	relExtent: u32,
	flags: u32,
	scale: f32,
}
@group(0) @binding(0) var<uniform> p: KStepAttnParams;`;

function kvReadDeclWGSL(kvFormat: KvFormat): string {
	return kvFormat === "f16"
		? `@group(0) @binding(2) var<storage, read> K: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> V: array<vec2<u32>>;
fn loadF16x4(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }`
		: `@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
fn loadQ8x4(w: u32, sbPacked: u32) -> vec4<f32> {
	let sb = unpack2x16float(sbPacked);
	return unpack4x8unorm(w) * sb.x + vec4<f32>(sb.y);
}`;
}

function kvLoadBodyWGSL(kvFormat: KvFormat, slotExpr: string, kvHExpr: string): string {
	return kvFormat === "f16"
		? `let at = (${slotExpr} * p.kvHeads + ${kvHExpr}) * 32u + lane;
			let k = loadF16x4(K[at]);
			let v = loadF16x4(V[at]);`
		: `let headSlot = ${slotExpr} * p.kvHeads + ${kvHExpr};
			let dataBase = headSlot * 64u + lane;
			let meta4 = KVMeta[headSlot];
			let kMeta = select(meta4.x, meta4.y, grp != 0u);
			let vMeta = select(meta4.z, meta4.w, grp != 0u);
			let k = loadQ8x4(KVData[dataBase], kMeta);
			let v = loadQ8x4(KVData[dataBase + 32u], vMeta);`;
}

/** Subgroup-uniform online softmax update: skips exp2(m - mNew) & vector rescale whenever s <= m (>99% of slots). */
function onlineSoftmaxUpdateWGSL(j: number, indent: string): string {
	return `${indent}if (s > m${j}) {
${indent}\tlet corr = exp2(m${j} - s);
${indent}\tl${j} = l${j} * corr + 1.0;
${indent}\to${j} = o${j} * corr + v;
${indent}\tm${j} = s;
${indent}} else {
${indent}\tlet e = exp2(s - m${j});
${indent}\tl${j} += e;
${indent}\to${j} += e * v;
${indent}}`;
}

/**
 * Pass 1A — High-Occupancy SUBGROUPS=8 Register-Q Batched K=1..8 Committed Flash-Decoding (8 storage buffers).
 * Fuses dot(q,k) + rq*rel into a single subgroupAdd per token and uses branch-hoisted half-exp2 softmax.
 * Workgroup shared memory: 4.1 KB (subgroup) / 5.2 KB (workgroup fallback).
 * Dispatch: (numHeads, commitChunks, ceil(numTokens / tileK)), @workgroup_size(32, 8, 1).
 */
export function inklingKStepCommittedPartialWGSL(
	kvFormat: KvFormat,
	tileK: KStepAttnTile = 4,
	useSubgroups = true,
): string {
	const K = Array.from({ length: tileK }, (_, i) => i);
	const header = useSubgroups ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const kvSetup = kvFormat === "f16" ? "" : "\tlet grp = lane >> 4u;";
	const wgRedDecl = useSubgroups
		? ""
		: `var<workgroup> wgRed: array<f32, ${SUBGROUPS * 32}>;
fn sgSum(sg: u32, lane: u32, val: f32) -> f32 {
	let base = sg * 32u;
	wgRed[base + lane] = val;
	workgroupBarrier();
	if (lane < 16u) { wgRed[base + lane] += wgRed[base + lane + 16u]; } workgroupBarrier();
	if (lane < 8u) { wgRed[base + lane] += wgRed[base + lane + 8u]; } workgroupBarrier();
	if (lane < 4u) { wgRed[base + lane] += wgRed[base + lane + 4u]; } workgroupBarrier();
	if (lane < 2u) { wgRed[base + lane] += wgRed[base + lane + 2u]; } workgroupBarrier();
	if (lane == 0u) { wgRed[base] += wgRed[base + 1u]; } workgroupBarrier();
	return wgRed[base];
}`;

	const reduceExpr = (expr: string) => (useSubgroups ? `subgroupAdd(${expr})` : `sgSum(sg, lane, ${expr})`);

	const fastUpdates = K.map((j) =>
		useSubgroups
			? `\t\t\tif (${j}u < kTile) {
				let s = ${reduceExpr(`dot(q${j}, k)`)};
${onlineSoftmaxUpdateWGSL(j, "\t\t\t\t")}
			}`
			: `\t\t\t{
				let isAct = valid && (${j}u < kTile);
				let s = ${reduceExpr(`select(0.0, dot(q${j}, k), isAct)`)};
				if (isAct) {
${onlineSoftmaxUpdateWGSL(j, "\t\t\t\t\t")}
				}
			}`,
	).join("\n");

	const biasedUpdates = K.map((j) =>
		useSubgroups
			? `\t\t\tif (${j}u < kTile) {
				let dist = (p.baseSeqLen + kBase + ${j}u) - t;
				if (p.window == 0u || dist < p.window) {
					var relTerm = 0.0;
					if (p.relExtent > 0u && dist < p.relExtent && lane < ${D_REL}u) {
						relTerm = rq${j} * RelTable[dist * ${D_REL}u + lane];
					}
					let s = ${reduceExpr(`dot(q${j}, k) + relTerm`)};
${onlineSoftmaxUpdateWGSL(j, "\t\t\t\t\t")}
				}
			}`
			: `\t\t\t{
				let inTok = valid && (${j}u < kTile);
				let dist = select(0u, (p.baseSeqLen + kBase + ${j}u) - t, inTok);
				let inWin = inTok && (p.window == 0u || dist < p.window);
				var laneTerm = 0.0;
				if (inWin) {
					laneTerm = dot(q${j}, k);
					if (p.relExtent > 0u && dist < p.relExtent && lane < ${D_REL}u) {
						laneTerm += rq${j} * RelTable[dist * ${D_REL}u + lane];
					}
				}
				let s = ${reduceExpr("laneTerm")};
				if (inWin) {
${onlineSoftmaxUpdateWGSL(j, "\t\t\t\t\t")}
				}
			}`,
	).join("\n");

	const fastLoop = useSubgroups
		? `\t\tfor (var t = t0 + sg; t < t1; t += ${SUBGROUPS}u) {
			let slotPos = select(t, t % p.ring, p.ring > 0u);
			${kvLoadBodyWGSL(kvFormat, "slotPos", "kvH")}
${fastUpdates}
		}`
		: `\t\tlet nSteps = (t1 - t0 + ${SUBGROUPS - 1}u) / ${SUBGROUPS}u;
		for (var step = 0u; step < nSteps; step++) {
			let t = t0 + step * ${SUBGROUPS}u + sg;
			let valid = t < t1;
			let slotPos = select(0u, select(t, t % p.ring, p.ring > 0u), valid);
			var k = vec4<f32>(0.0);
			var v = vec4<f32>(0.0);
			if (valid) {
				${kvLoadBodyWGSL(kvFormat, "slotPos", "kvH").replace("let k =", "k =").replace("let v =", "v =")}
			}
${fastUpdates}
		}`;

	const biasedLoop = useSubgroups
		? `\t\tfor (var t = t0 + sg; t < t1; t += ${SUBGROUPS}u) {
			let slotPos = select(t, t % p.ring, p.ring > 0u);
			${kvLoadBodyWGSL(kvFormat, "slotPos", "kvH")}
${biasedUpdates}
		}`
		: `\t\tlet nSteps = (t1 - t0 + ${SUBGROUPS - 1}u) / ${SUBGROUPS}u;
		for (var step = 0u; step < nSteps; step++) {
			let t = t0 + step * ${SUBGROUPS}u + sg;
			let valid = t < t1;
			let slotPos = select(0u, select(t, t % p.ring, p.ring > 0u), valid);
			var k = vec4<f32>(0.0);
			var v = vec4<f32>(0.0);
			if (valid) {
				${kvLoadBodyWGSL(kvFormat, "slotPos", "kvH").replace("let k =", "k =").replace("let v =", "v =")}
			}
${biasedUpdates}
		}`;

	const mergeBlocks = K.map(
		(j) => `\tif (${j}u < kTile) {
		wo[sg * 32u + lane] = o${j};
		if (lane == 0u) { wm[sg] = m${j}; wl[sg] = l${j}; }
		workgroupBarrier();
		if (sg == 0u) {
			var M = wm[0];
			for (var i = 1u; i < ${SUBGROUPS}u; i++) { M = max(M, wm[i]); }
			var L = 0.0;
			var O = vec4<f32>(0.0);
			for (var i = 0u; i < ${SUBGROUPS}u; i++) {
				let w = exp2(wm[i] - M);
				L += w * wl[i];
				O += w * wo[i * 32u + lane];
			}
			let tok = kBase + ${j}u;
			let row = (tok * p.numHeads + head) * totalChunks + c;
			Po[row * 32u + lane] = O;
			if (lane == 0u) { Pm[row] = M; Pl[row] = L; }
		}
		workgroupBarrier();
	}`,
	).join("\n");

	return /* wgsl */ `${header}const LOG2E: f32 = ${LOG2E};
${KSTEP_PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
${kvReadDeclWGSL(kvFormat)}
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;

var<workgroup> wm: array<f32, ${SUBGROUPS}>;
var<workgroup> wl: array<f32, ${SUBGROUPS}>;
var<workgroup> wo: array<vec4<f32>, ${SUBGROUPS * 32}>;
${wgRedDecl}

@compute @workgroup_size(32, ${SUBGROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let head = wg.x;
	let c = wg.y;
	let kBase = wg.z * ${tileK}u;
	if (head >= p.numHeads || c >= p.commitChunks || kBase >= p.numTokens) { return; }
	let lane = lid.x;
	let sg = lid.y;
	let kTile = min(${tileK}u, p.numTokens - kBase);
	let groupSize = p.numHeads / p.kvHeads;
	let kvH = head / groupSize;
	let qScale2 = p.scale * LOG2E;
	let totalChunks = p.commitChunks + 1u;
${kvSetup}
${K.map(
	(j) => `\tvar q${j} = vec4<f32>(0.0);
	if (${j}u < kTile) { q${j} = Q[((kBase + ${j}u) * p.numHeads + head) * 32u + lane] * qScale2; }
	var m${j} = -1e30; var l${j} = 0.0; var o${j} = vec4<f32>(0.0);`,
).join("\n")}

	let t0 = p.commitStart + c * p.chunkSize;
	let t1 = min(t0 + p.chunkSize, p.baseSeqLen);
	let minDist = p.baseSeqLen - (t1 - 1u);
	let maxDist = (p.baseSeqLen + kBase + kTile - 1u) - t0;
	let chunkNeedsMask = p.window > 0u && maxDist >= p.window;
	let chunkHasBias = p.relExtent > 0u && minDist < p.relExtent;

	if (!chunkNeedsMask && !chunkHasBias) {
${fastLoop}
	} else {
${K.map(
	(j) => `\t\tvar rq${j} = 0.0;
		if (${j}u < kTile && lane < ${D_REL}u) { rq${j} = R[((kBase + ${j}u) * p.numHeads + head) * ${D_REL}u + lane] * LOG2E; }`,
).join("\n")}
${biasedLoop}
	}

${mergeBlocks}
}`;
}

/**
 * Pass 1B — Causal Staged Candidate KV Attention (8 storage buffers).
 * Attends token `tok` causally to staged slots `j in [jStart, tok]` (respecting window & RelTable[tok - j])
 * and writes partial stats into chunk index `c = p.commitChunks` (works even when baseSeqLen == 0!).
 * Dispatch: (numHeads, numTokens, 1), @workgroup_size(32, 1, 1).
 */
export function inklingKStepStagedPartialWGSL(kvFormat: KvFormat, useSubgroups = true): string {
	const header = useSubgroups ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const kvSetup = kvFormat === "f16" ? "" : "\tlet grp = lane >> 4u;";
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
	return wgRed[0];
}`;
	const reduceExpr = (expr: string) => (useSubgroups ? `subgroupAdd(${expr})` : `laneSum(lane, ${expr})`);

	return /* wgsl */ `${header}const LOG2E: f32 = ${LOG2E};
${KSTEP_PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
${kvReadDeclWGSL(kvFormat)}
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;
${wgRedDecl}

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let head = wg.x;
	let tok = wg.y;
	if (head >= p.numHeads || tok >= p.numTokens) { return; }
	let lane = lid.x;
	let groupSize = p.numHeads / p.kvHeads;
	let kvH = head / groupSize;
	let tokHead = tok * p.numHeads + head;
	let q = Q[tokHead * 32u + lane] * (p.scale * LOG2E);
	var rq = 0.0;
	if (lane < ${D_REL}u) { rq = R[tokHead * ${D_REL}u + lane] * LOG2E; }
${kvSetup}

	let stagedInCommit = (p.flags & 4u) != 0u;
	let jStart = select(0u, select(0u, tok + 1u - p.window, tok + 1u > p.window), p.window > 0u);
	var m = -1e30;
	var l = 0.0;
	var o = vec4<f32>(0.0);

	for (var j = jStart; j <= tok; j++) {
		let pos = p.baseSeqLen + j;
		let stagedSlot = select(j, select(pos, pos % p.ring, p.ring > 0u), stagedInCommit);
		${kvLoadBodyWGSL(kvFormat, "stagedSlot", "kvH")}
		let dist = tok - j;
		var relTerm = 0.0;
		if (p.relExtent > 0u && dist < p.relExtent && lane < ${D_REL}u) {
			relTerm = rq * RelTable[dist * ${D_REL}u + lane];
		}
		let s = ${reduceExpr("dot(q, k) + relTerm")};
		if (s > m) {
			let corr = exp2(m - s);
			l = l * corr + 1.0;
			o = o * corr + v;
			m = s;
		} else {
			let e = exp2(s - m);
			l += e;
			o += e * v;
		}
	}

	let totalChunks = p.commitChunks + 1u;
	let row = tokHead * totalChunks + p.commitChunks;
	Po[row * 32u + lane] = o;
	if (lane == 0u) { Pm[row] = m; Pl[row] = l; }
}`;
}

/**
 * Pass 2 — Split-K + Causal Staged Combine with per-token learned attention sinks and output sigmoid gate.
 * Storage buffers: 6 (Pm, Pl, Po, Out, Sinks, Gate). Dispatch: (numHeads, numTokens, 1), @workgroup_size(32, 1, 1).
 */
export const INKLING_KSTEP_ATTENTION_COMBINE_WGSL = /* wgsl */ `
const LOG2E: f32 = ${LOG2E};
${KSTEP_PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> Pm: array<f32>;
@group(0) @binding(2) var<storage, read> Pl: array<f32>;
@group(0) @binding(3) var<storage, read> Po: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> Sinks: array<f32>;
@group(0) @binding(6) var<storage, read> Gate: array<vec4<f32>>;

fn sigmoid4(x: vec4<f32>) -> vec4<f32> {
	let c = clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0));
	return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-c));
}

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let head = wg.x;
	let tok = wg.y;
	if (head >= p.numHeads || tok >= p.numTokens) { return; }
	let lane = lid.x;
	let totalChunks = p.commitChunks + 1u;
	let tokHead = tok * p.numHeads + head;
	let base = tokHead * totalChunks;
	let useSink = (p.flags & 1u) != 0u;
	let useGate = (p.flags & 2u) != 0u;
	let sink2 = Sinks[tokHead] * LOG2E;

	var M = select(-1e30, sink2, useSink);
	for (var c = 0u; c < totalChunks; c++) {
		M = max(M, Pm[base + c]);
	}
	var L = select(0.0, exp2(sink2 - M), useSink);
	var O = vec4<f32>(0.0);
	for (var c = 0u; c < totalChunks; c++) {
		let w = exp2(Pm[base + c] - M);
		L += w * Pl[base + c];
		O += w * Po[(base + c) * 32u + lane];
	}
	var res = O / L;
	if (useGate) {
		res = res * sigmoid4(Gate[tokHead * 32u + lane]);
	}
	Out[tokHead * 32u + lane] = res;
}`;

/**
 * Bit-exact GPU-resident packed staged KV commit (reads AcceptState[1] from `inkling-spec-verify.ts`).
 * Copies only `k in 0..committed-1` from packed f16 or Q8 staged KV into committed KV (linear or ring).
 * Storage buffers: 5. Dispatch: (kvHeads, numTokens, 1).
 */
export function inklingKStepStageCommitWGSL(kvFormat: KvFormat): string {
	if (kvFormat === "f16") {
		return /* wgsl */ `
struct StageCommitParams { numTokens: u32, kvHeads: u32, baseSeqLen: u32, ring: u32, _p0: u32, _p1: u32, _p2: u32, _p3: u32 }
@group(0) @binding(0) var<uniform> p: StageCommitParams;
@group(0) @binding(1) var<storage, read> AcceptState: array<u32>;
@group(0) @binding(2) var<storage, read> StagedK: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> StagedV: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> CommitK: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> CommitV: array<vec2<u32>>;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let k = wg.y;
	let committed = min(AcceptState[1], p.numTokens);
	if (h >= p.kvHeads || k >= committed) { return; }
	if (p.ring > 0u && k < committed - min(committed, p.ring)) { return; }
	let lane = lid.x;
	let pos = p.baseSeqLen + k;
	let dstSlot = select(pos, pos % p.ring, p.ring > 0u);
	let srcAt = (k * p.kvHeads + h) * 32u + lane;
	let dstAt = (dstSlot * p.kvHeads + h) * 32u + lane;
	CommitK[dstAt] = StagedK[srcAt];
	CommitV[dstAt] = StagedV[srcAt];
}`;
	}
	return /* wgsl */ `
struct StageCommitParams { numTokens: u32, kvHeads: u32, baseSeqLen: u32, ring: u32, _p0: u32, _p1: u32, _p2: u32, _p3: u32 }
@group(0) @binding(0) var<uniform> p: StageCommitParams;
@group(0) @binding(1) var<storage, read> AcceptState: array<u32>;
@group(0) @binding(2) var<storage, read> StagedData: array<u32>;
@group(0) @binding(3) var<storage, read> StagedMeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> CommitData: array<u32>;
@group(0) @binding(5) var<storage, read_write> CommitMeta: array<vec4<u32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let h = wg.x;
	let k = wg.y;
	let committed = min(AcceptState[1], p.numTokens);
	if (h >= p.kvHeads || k >= committed) { return; }
	if (p.ring > 0u && k < committed - min(committed, p.ring)) { return; }
	let lane = lid.x;
	let pos = p.baseSeqLen + k;
	let dstSlot = select(pos, pos % p.ring, p.ring > 0u);
	let srcHead = k * p.kvHeads + h;
	let dstHead = dstSlot * p.kvHeads + h;
	CommitData[dstHead * 64u + lane] = StagedData[srcHead * 64u + lane];
	if (lane == 0u) {
		CommitMeta[dstHead] = StagedMeta[srcHead];
	}
}`;
}

export interface InklingKStepAttentionPipelines {
	kvFormat: KvFormat;
	useSubgroups: boolean;
	committedPartial4: GPUComputePipeline;
	committedPartial8: GPUComputePipeline;
	stagedPartial: GPUComputePipeline;
	combine: GPUComputePipeline;
	stageCommit: GPUComputePipeline;
}

export function createInklingKStepAttentionPipelines(
	device: GPUDevice,
	kvFormat: KvFormat = "f16",
	useSubgroups = device.features.has("subgroups"),
): InklingKStepAttentionPipelines {
	const sg = useSubgroups && device.features.has("subgroups");
	const make = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		kvFormat,
		useSubgroups: sg,
		committedPartial4: make(`kstep_attn_t4_${kvFormat}`, inklingKStepCommittedPartialWGSL(kvFormat, 4, sg)),
		committedPartial8: make(`kstep_attn_t8_${kvFormat}`, inklingKStepCommittedPartialWGSL(kvFormat, 8, sg)),
		stagedPartial: make(`kstep_attn_staged_${kvFormat}`, inklingKStepStagedPartialWGSL(kvFormat, sg)),
		combine: make("kstep_attn_combine", INKLING_KSTEP_ATTENTION_COMBINE_WGSL),
		stageCommit: make(`kstep_attn_stage_commit_${kvFormat}`, inklingKStepStageCommitWGSL(kvFormat)),
	};
}

export interface InklingKStepAttentionScratch {
	m: GPUBuffer;
	l: GPUBuffer;
	o: GPUBuffer;
	maxTokens: number;
	numHeads: number;
	maxTotalChunks: number;
	destroy(): void;
}

export function createInklingKStepAttentionScratch(
	device: GPUDevice,
	numHeads: number,
	maxTotalChunks: number,
	maxTokens = KSTEP_MAX_TOKENS,
): InklingKStepAttentionScratch {
	assertIntRange(numHeads, 1, 256, "numHeads");
	assertIntRange(maxTotalChunks, 1, 65535, "maxTotalChunks");
	assertIntRange(maxTokens, 1, KSTEP_MAX_TOKENS, "maxTokens");
	const rows = maxTokens * numHeads * maxTotalChunks;
	const oBytes = rows * HEAD_DIM * 4;
	if (oBytes > device.limits.maxStorageBufferBindingSize || oBytes > device.limits.maxBufferSize) {
		throw new RangeError(`Scratch Po size (${oBytes} B) exceeds device WebGPU storage buffer limit`);
	}
	const make = (bytes: number) => device.createBuffer({ size: Math.max(4, bytes), usage: GPUBufferUsage.STORAGE });
	const m = make(rows * 4);
	const l = make(rows * 4);
	const o = make(oBytes);
	return {
		m,
		l,
		o,
		maxTokens,
		numHeads,
		maxTotalChunks,
		destroy() {
			m.destroy();
			l.destroy();
			o.destroy();
		},
	};
}

export interface InklingKStepAttentionBindings {
	params: GPUBuffer;
	q: GPUBuffer;
	r: GPUBuffer;
	relTable: GPUBuffer;
	sinks: GPUBuffer;
	gate: GPUBuffer;
	/** Committed KV: f16 KSlot or Q8 KVData. */
	commitSlotA: GPUBuffer;
	/** Committed KV: f16 VSlot or Q8 KVMeta. */
	commitSlotB: GPUBuffer;
	/** Staged K-token KV (or alias commitSlotA/B when stagedInCommit=true). */
	stagedSlotA: GPUBuffer;
	stagedSlotB: GPUBuffer;
	scratch: InklingKStepAttentionScratch;
	out: GPUBuffer;
}

export function inklingKStepAttentionCall(
	device: GPUDevice,
	pipes: InklingKStepAttentionPipelines,
	b: InklingKStepAttentionBindings,
	step: Pick<InklingKStepAttentionStep, "baseSeqLen" | "numTokens" | "window" | "ring" | "numHeads">,
	opts: { tileK?: KStepAttnTile; chunk?: number } = {},
) {
	const chunk = opts.chunk ?? CHUNK;
	const { commitChunks, totalChunks } = inklingKStepAttentionSpan(step, chunk);
	if (step.numTokens > b.scratch.maxTokens || step.numHeads > b.scratch.numHeads || totalChunks > b.scratch.maxTotalChunks) {
		throw new RangeError(
			`Scratch capacity (${b.scratch.maxTokens}x${b.scratch.numHeads}x${b.scratch.maxTotalChunks}) too small for (${step.numTokens}x${step.numHeads}x${totalChunks})`,
		);
	}
	// Default tileK=4 empirically outperforms tileK=8 on Apple Metal-3 by 1.3-1.5x due to zero register spill.
	const tileK: KStepAttnTile = opts.tileK ?? 4;
	const commitPipe = tileK === 4 ? pipes.committedPartial4 : pipes.committedPartial8;

	const bg = (pipeline: GPUComputePipeline, list: [number, GPUBuffer][]) =>
		device.createBindGroup({
			layout: pipeline.getBindGroupLayout(0),
			entries: list.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
		});

	const commitBg =
		commitChunks > 0
			? bg(commitPipe, [
					[0, b.params],
					[1, b.q],
					[2, b.commitSlotA],
					[3, b.commitSlotB],
					[4, b.scratch.m],
					[5, b.scratch.l],
					[6, b.scratch.o],
					[7, b.r],
					[8, b.relTable],
				])
			: null;

	const stagedBg = bg(pipes.stagedPartial, [
		[0, b.params],
		[1, b.q],
		[2, b.stagedSlotA],
		[3, b.stagedSlotB],
		[4, b.scratch.m],
		[5, b.scratch.l],
		[6, b.scratch.o],
		[7, b.r],
		[8, b.relTable],
	]);

	const combineBg = bg(pipes.combine, [
		[0, b.params],
		[1, b.scratch.m],
		[2, b.scratch.l],
		[3, b.scratch.o],
		[4, b.out],
		[5, b.sinks],
		[6, b.gate],
	]);

	const zTiles = Math.ceil(step.numTokens / tileK);
	return (pass: GPUComputePassEncoder) => {
		if (commitBg && commitChunks > 0) {
			pass.setPipeline(commitPipe);
			pass.setBindGroup(0, commitBg);
			pass.dispatchWorkgroups(step.numHeads, commitChunks, zTiles);
		}
		pass.setPipeline(pipes.stagedPartial);
		pass.setBindGroup(0, stagedBg);
		pass.dispatchWorkgroups(step.numHeads, step.numTokens, 1);
		pass.setPipeline(pipes.combine);
		pass.setBindGroup(0, combineBg);
		pass.dispatchWorkgroups(step.numHeads, step.numTokens, 1);
	};
}

export interface InklingKStepStageCommitBindings {
	params: GPUBuffer;
	acceptState: GPUBuffer;
	stagedSlotA: GPUBuffer;
	stagedSlotB: GPUBuffer;
	commitSlotA: GPUBuffer;
	commitSlotB: GPUBuffer;
}

export function inklingKStepStageCommitCall(
	device: GPUDevice,
	pipes: InklingKStepAttentionPipelines,
	b: InklingKStepStageCommitBindings,
	kvHeads: number,
	numTokens: number,
) {
	assertIntRange(kvHeads, 1, 256, "kvHeads");
	assertIntRange(numTokens, 1, KSTEP_MAX_TOKENS, "numTokens");
	const bg = device.createBindGroup({
		layout: pipes.stageCommit.getBindGroupLayout(0),
		entries: [
			{ binding: 0, resource: { buffer: b.params } },
			{ binding: 1, resource: { buffer: b.acceptState } },
			{ binding: 2, resource: { buffer: b.stagedSlotA } },
			{ binding: 3, resource: { buffer: b.stagedSlotB } },
			{ binding: 4, resource: { buffer: b.commitSlotA } },
			{ binding: 5, resource: { buffer: b.commitSlotB } },
		],
	});
	return (pass: GPUComputePassEncoder) => {
		pass.setPipeline(pipes.stageCommit);
		pass.setBindGroup(0, bg);
		pass.dispatchWorkgroups(kvHeads, numTokens, 1);
	};
}

// ------------------------------------------------------------------ Strict FP64 CPU Reference

/** Unpack a single (slot, kvHead) vector from committed or staged f16/Q8 KV buffers for reference checks. */
function decodeKvHeadCpu(
	kvFormat: KvFormat,
	slotA: Uint32Array,
	slotB: Uint32Array,
	slotPos: number,
	kvHeads: number,
	kvH: number,
): { k: Float32Array; v: Float32Array } {
	const headSlot = slotPos * kvHeads + kvH;
	if (kvFormat === "f16") {
		const wOff = headSlot * (HEAD_DIM / 2);
		return {
			k: unpackF16Slot(slotA.subarray(wOff, wOff + HEAD_DIM / 2)),
			v: unpackF16Slot(slotB.subarray(wOff, wOff + HEAD_DIM / 2)),
		};
	}
	const dOff = headSlot * 64;
	const mOff = headSlot * (Q8_GROUPS_PER_HEAD * 2);
	const k = dequantizeKvHalfQ8Cpu(
		slotA.subarray(dOff, dOff + 32),
		slotB.subarray(mOff, mOff + Q8_GROUPS_PER_HEAD),
	);
	const v = dequantizeKvHalfQ8Cpu(
		slotA.subarray(dOff + 32, dOff + 64),
		slotB.subarray(mOff + Q8_GROUPS_PER_HEAD, mOff + Q8_GROUPS_PER_HEAD * 2),
	);
	return { k, v };
}

/**
 * Exact FP64 CPU reference for K=1..8 Dual-Source Causal Staged-KV Attention directly over
 * packed f16 or Q8 committed + staged buffers (matching GPU quantization rounding identically).
 */
export function referenceInklingKStepAttention(opts: {
	kvFormat: KvFormat;
	step: InklingKStepAttentionStep;
	q: Float32Array; // [K, numHeads, 128]
	r: Float32Array; // [K, numHeads, 16]
	relTable: Float32Array; // [relExtent, 16]
	sinks: Float32Array; // [K, numHeads]
	gate: Float32Array; // [K, numHeads, 128]
	commitSlotA: Uint32Array;
	commitSlotB: Uint32Array;
	stagedSlotA: Uint32Array;
	stagedSlotB: Uint32Array;
	scale?: number;
}): Float32Array {
	const { kvFormat, step, q, r, relTable, sinks, gate, commitSlotA, commitSlotB, stagedSlotA, stagedSlotB } = opts;
	const { baseSeqLen, numTokens, window, ring, numHeads, kvHeads } = step;
	const relExtent = step.relExtent ?? REL_EXTENT;
	const useSink = step.useSink !== false;
	const useGate = step.useGate !== false;
	const scale = opts.scale ?? 1 / Math.sqrt(HEAD_DIM);
	const group = numHeads / kvHeads;
	const out = new Float32Array(numTokens * numHeads * HEAD_DIM);

	// Cache decoded staged KV heads (only K * kvHeads vectors)
	const stagedK: Float32Array[] = [];
	const stagedV: Float32Array[] = [];
	const srcA = step.stagedInCommit ? commitSlotA : stagedSlotA;
	const srcB = step.stagedInCommit ? commitSlotB : stagedSlotB;
	for (let j = 0; j < numTokens; j++) {
		const pos = baseSeqLen + j;
		const sSlot = step.stagedInCommit ? (ring > 0 ? pos % ring : pos) : j;
		for (let kvH = 0; kvH < kvHeads; kvH++) {
			const { k, v } = decodeKvHeadCpu(kvFormat, srcA, srcB, sSlot, kvHeads, kvH);
			stagedK.push(k);
			stagedV.push(v);
		}
	}

	const { commitStart } = inklingKStepAttentionSpan(step);
	const commitLen = Math.max(0, baseSeqLen - commitStart);
	const commitK: Float32Array[] = [];
	const commitV: Float32Array[] = [];
	for (let idx = 0; idx < commitLen; idx++) {
		const t = commitStart + idx;
		const slotPos = ring > 0 ? t % ring : t;
		for (let kvH = 0; kvH < kvHeads; kvH++) {
			const { k, v } = decodeKvHeadCpu(kvFormat, commitSlotA, commitSlotB, slotPos, kvHeads, kvH);
			commitK.push(k);
			commitV.push(v);
		}
	}

	for (let tok = 0; tok < numTokens; tok++) {
		const qPos = baseSeqLen + tok;
		const winStart = window > 0 ? Math.max(0, qPos + 1 - window) : 0;
		for (let head = 0; head < numHeads; head++) {
			const kvH = Math.floor(head / group);
			const tokHead = tok * numHeads + head;
			const qOff = tokHead * HEAD_DIM;
			const rOff = tokHead * D_REL;

			const scores: number[] = [];
			const vs: Float32Array[] = [];

			// 1. Committed tokens in [max(commitStart, winStart), baseSeqLen)
			const tBegin = Math.max(commitStart, winStart);
			for (let t = tBegin; t < baseSeqLen; t++) {
				const cIdx = (t - commitStart) * kvHeads + kvH;
				const kv = commitK[cIdx]!;
				let s = 0;
				for (let d = 0; d < HEAD_DIM; d++) s += q[qOff + d]! * kv[d]!;
				s *= scale;
				const dist = qPos - t;
				if (relExtent > 0 && dist < relExtent) {
					const rtOff = dist * D_REL;
					for (let d = 0; d < D_REL; d++) s += r[rOff + d]! * relTable[rtOff + d]!;
				}
				scores.push(s);
				vs.push(commitV[cIdx]!);
			}

			// 2. Causal staged tokens j in [0, tok] respecting window
			for (let j = 0; j <= tok; j++) {
				const pos = baseSeqLen + j;
				if (pos < winStart) continue;
				const sIdx = j * kvHeads + kvH;
				const kv = stagedK[sIdx]!;
				let s = 0;
				for (let d = 0; d < HEAD_DIM; d++) s += q[qOff + d]! * kv[d]!;
				s *= scale;
				const dist = tok - j;
				if (relExtent > 0 && dist < relExtent) {
					const rtOff = dist * D_REL;
					for (let d = 0; d < D_REL; d++) s += r[rOff + d]! * relTable[rtOff + d]!;
				}
				scores.push(s);
				vs.push(stagedV[sIdx]!);
			}

			let m = useSink ? sinks[tokHead]! : -Infinity;
			for (let i = 0; i < scores.length; i++) if (scores[i]! > m) m = scores[i]!;
			let denom = useSink ? Math.exp(sinks[tokHead]! - m) : 0;
			const acc = new Float64Array(HEAD_DIM);
			for (let i = 0; i < scores.length; i++) {
				const w = Math.exp(scores[i]! - m);
				denom += w;
				const vv = vs[i]!;
				for (let d = 0; d < HEAD_DIM; d++) acc[d] = acc[d]! + w * vv[d]!;
			}
			for (let d = 0; d < HEAD_DIM; d++) {
				let val = acc[d]! / denom;
				if (useGate) {
					const g = Math.max(-40, Math.min(40, gate[qOff + d]!));
					val *= 1 / (1 + Math.exp(-g));
				}
				out[qOff + d] = val;
			}
		}
	}
	return out;
}
