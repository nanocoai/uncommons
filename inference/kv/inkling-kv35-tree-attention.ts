// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Ancestor-masked W <= 8 DFlash2 Tree Verification Attention for 3.5-bit Hadamard KV (KV35).
//
// Completes the W <= 8 tree verification shader stack for Uncommons' default 1M / 16 GB KV35 profile
// alongside `inkling-dflash-tree.ts` and `inkling-dflash-tree-attention.ts` (nod_8958711b43):
//   1. inklingTreePrepKv35WGSL — Fused depth-aware Q/R prep (`pos = basePos + depth`) + FWHT_128 + 3.5-bit pack
//                                into contiguous staged candidate buffers `StagedData[W, kvHeads, 24]` &
//                                `StagedMeta[W, kvHeads, 4]` (matching `SPEC_TREE_KV35_COMMIT_WGSL` byte-for-byte
//                                without mutating the committed PosBlock8 resident KV cache!).
//   2. inklingTreeCommittedPartialKv35WGSL — Split-K rotated-domain partial over committed PosBlock8 KV35 history
//                                            `t in [start, basePos)` using `qPos = basePos + depth(row)` for both
//                                            sliding window and RelTable, <= 8 storage buffers via TreeMetaUniform.
//   3. inklingTreeStagedPartialKv35WGSL — Ancestor-masked rotated-domain candidate partial over staged KV35 rows
//                                         `j in [0, W)` with `(ancestorsMask(row) & (1u << j)) != 0u`,
//                                         `dist = depth(row) - depth(j)`, writing chunk `commitChunks = p.chunks - 1`.
//   4. inklingTreeCombineKv35WGSL — Batched (numHeads, W, 1) split-K combine + per-token sink + single inverse
//                                   FWHT_128 + signV unflip + sigmoid gate -> Out[W, numHeads, 128].
//
// Zero-copy GPU-resident metadata binding:
//   Binds the 48-byte `Meta[0..8]` buffer written by `DF2_TREE_BUILD_WGSL` directly as `@binding(9)` (or `@binding(7)`
//   on prep/combine) `var<uniform> treeMeta: TreeMetaUniform` (0 copies, 0 CPU readback, <= 8 storage buffers).

import { D_REL, HEAD_DIM } from "../webgpu/inkling-attention.ts";
import {
	DFLASH_TREE_MAX_WIDTH,
	treeMetaAncestorsMask,
	treeMetaDepth,
} from "../webgpu/inkling-dflash-tree.ts";
import {
	KV35_DATA_WORDS_PER_SLOT,
	KV35_INV_SQRT_128,
	KV35_SIGN_K_WORDS,
	KV35_SIGN_V_WORDS,
	dequantizeCombinedKv35Cpu,
	invHadamard128Cpu,
	packCombinedKv35Cpu,
	rotateQueriesKv35Cpu,
} from "./inkling-hadamard-kv35.ts";

const MAX_U32 = 0xffffffff;
const MAX_WG_DIM = 65535;
const LOG2E = 1.4426950408889634;
const TREE_SHARED_BLOCK = 8;

const KV35_TREE_MAP_DECL = `var<workgroup> kv35_bad: atomic<u32>;
var<workgroup> kv35_flag: u32;`;
const KV35_TREE_SG_PARAMS = `,
	@builtin(subgroup_invocation_id) sg_lane: u32,
	@builtin(subgroup_size) sg_size: u32,
	@builtin(subgroup_id) sg_id: u32`;

/** One lane publishes the vote. workgroupUniformLoad makes the branch uniform, so a barrier inside it is legal. */
function kv35TreeMapVote(localExpr: string): string {
	return `	if (${localExpr} == 0u) { atomicStore(&kv35_bad, 0u); }
	workgroupBarrier();
	if (sg_size != 32u || sg_id * 32u + sg_lane != ${localExpr}) { atomicStore(&kv35_bad, 1u); }
	workgroupBarrier();
	if (${localExpr} == 0u) { kv35_flag = atomicLoad(&kv35_bad); }
	workgroupBarrier();
	let kv35_mapped = workgroupUniformLoad(&kv35_flag) == 0u;
`;
}

/** Fail closed: a missing feature list must not emit `requires subgroup_id`. */
function kv35TreeSubgroupIdPresent(): boolean {
	const features = globalThis.navigator?.gpu?.wgslLanguageFeatures;
	if (!features || typeof features.has !== "function") return false;
	return features.has("subgroup_id");
}

/**
 * Split-K chunk length for shared-decode KV35 tree committed-partial: 32 below 2K committed keys,
 * doubling every 2x up to 256 at 8K+ so `maxChunks <= 64` through 16K context (`verify_tree_po <= 6.00 MiB`,
 * staying aliasable onto the shared 6.13 MiB `verify_logits` buffer instead of allocating a separate 12 MiB buffer).
 */
export function kv35TreeSharedChunk(committedLen: number): number {
	if (!Number.isSafeInteger(committedLen) || committedLen < 1) {
		throw new RangeError(`committedLen (${committedLen}) must be a positive integer`);
	}
	let chunk = 32;
	while (chunk < 256 && committedLen >= chunk * 64) chunk *= 2;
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

function defaultSubgroups(group: number): number {
	return Math.max(1, Math.min(8, Math.floor(24 / group)));
}

export interface Kv35TreePrepParamsInput {
	numTokens: number;
	numHeads: number;
	kvHeads: number;
	basePos: number;
	logScaling: boolean;
	qkClip: number;
	relClip: number;
	rmsEps: number;
	logAlpha: number;
	logNFloor: number;
	/** Vec4 stride per token in `inAct` (default `(numHeads + 2 * kvHeads) * 32 + numHeads * 4`). */
	inStride4?: number;
}

export function kv35TreePrepParams(opts: Kv35TreePrepParamsInput): ArrayBuffer {
	assertIntRange(opts.numTokens, 1, DFLASH_TREE_MAX_WIDTH, "numTokens");
	assertIntRange(opts.numHeads, 1, MAX_WG_DIM, "numHeads");
	assertIntRange(opts.kvHeads, 1, MAX_WG_DIM, "kvHeads");
	if (2 * opts.numHeads + opts.kvHeads > MAX_WG_DIM) {
		throw new RangeError(`prep dispatch wgX (${2 * opts.numHeads + opts.kvHeads}) exceeds ${MAX_WG_DIM}`);
	}
	assertIntRange(opts.basePos, 0, MAX_U32 - DFLASH_TREE_MAX_WIDTH, "basePos");
	const minInStride4 = (opts.numHeads + 2 * opts.kvHeads) * 32 + opts.numHeads * 4;
	const inStride4 = opts.inStride4 ?? minInStride4;
	assertIntRange(inStride4, minInStride4, MAX_U32, "inStride4");
	if ((opts.numTokens - 1) * inStride4 + minInStride4 - 1 > MAX_U32) {
		throw new RangeError("tree prep input indexing exceeds u32 bounds");
	}
	for (const [k, v] of [
		["qkClip", opts.qkClip],
		["relClip", opts.relClip],
		["rmsEps", opts.rmsEps],
		["logAlpha", opts.logAlpha],
		["logNFloor", opts.logNFloor],
	] as const) {
		const f = Math.fround(v);
		if (!Number.isFinite(f)) throw new RangeError(`${k} (${v}) must be finite in f32`);
	}
	if (Math.fround(opts.qkClip) < 0) throw new RangeError(`qkClip (${opts.qkClip}) must be >= 0`);
	if (Math.fround(opts.relClip) < 0) throw new RangeError(`relClip (${opts.relClip}) must be >= 0`);
	if (Math.fround(opts.rmsEps) < 0) throw new RangeError(`rmsEps (${opts.rmsEps}) must be >= 0`);
	if (Math.fround(opts.logNFloor) <= 0) throw new RangeError(`logNFloor (${opts.logNFloor}) must be > 0 in f32`);

	const ab = new ArrayBuffer(48);
	const u32 = new Uint32Array(ab);
	const f32 = new Float32Array(ab);
	u32[0] = opts.numTokens;
	u32[1] = opts.numHeads;
	u32[2] = opts.kvHeads;
	u32[3] = opts.basePos;
	u32[4] = opts.logScaling ? 1 : 0;
	u32[5] = inStride4;
	f32[6] = Math.fround(opts.qkClip);
	f32[7] = Math.fround(opts.relClip);
	f32[8] = Math.fround(opts.rmsEps);
	f32[9] = Math.fround(opts.logAlpha);
	f32[10] = Math.fround(opts.logNFloor);
	u32[11] = 0;
	return ab;
}

export interface Kv35TreePrepSplitParamsInput extends Omit<Kv35TreePrepParamsInput, "inStride4"> {
	/** Offset of R inside `qrIn` in f32 elements (must be a multiple of 4; Q starts at 0). */
	rInOffF32: number;
	/** Offset of V inside `kvIn` in f32 elements (must be a multiple of 4; K starts at 0). */
	vInOffF32: number;
}

export function kv35TreePrepSplitParams(opts: Kv35TreePrepSplitParamsInput): ArrayBuffer {
	assertIntRange(opts.numTokens, 1, DFLASH_TREE_MAX_WIDTH, "numTokens");
	assertIntRange(opts.numHeads, 1, MAX_WG_DIM, "numHeads");
	assertIntRange(opts.kvHeads, 1, MAX_WG_DIM, "kvHeads");
	if (2 * opts.numHeads + opts.kvHeads > MAX_WG_DIM) {
		throw new RangeError(`prepSplit dispatch wgX (${2 * opts.numHeads + opts.kvHeads}) exceeds ${MAX_WG_DIM}`);
	}
	assertIntRange(opts.basePos, 0, MAX_U32 - DFLASH_TREE_MAX_WIDTH, "basePos");
	if (!Number.isSafeInteger(opts.rInOffF32) || opts.rInOffF32 < 0 || opts.rInOffF32 % 4 !== 0) {
		throw new RangeError(`rInOffF32 (${opts.rInOffF32}) must be a non-negative integer multiple of 4`);
	}
	if (!Number.isSafeInteger(opts.vInOffF32) || opts.vInOffF32 < 0 || opts.vInOffF32 % 4 !== 0) {
		throw new RangeError(`vInOffF32 (${opts.vInOffF32}) must be a non-negative integer multiple of 4`);
	}
	const rInOff4 = opts.rInOffF32 / 4;
	const vInOff4 = opts.vInOffF32 / 4;
	const rNeed4 = opts.numTokens * opts.numHeads * 4;
	const kNeed4 = opts.numTokens * opts.kvHeads * 32;
	if (rInOff4 > MAX_U32 - rNeed4) {
		throw new RangeError(`rInOff4 + rNeed4 (${rInOff4 + rNeed4}) exceeds u32 bounds`);
	}
	if (vInOff4 > MAX_U32 - kNeed4) {
		throw new RangeError(`vInOff4 + kNeed4 (${vInOff4 + kNeed4}) exceeds u32 bounds`);
	}
	for (const [k, v] of [
		["qkClip", opts.qkClip],
		["relClip", opts.relClip],
		["rmsEps", opts.rmsEps],
		["logAlpha", opts.logAlpha],
		["logNFloor", opts.logNFloor],
	] as const) {
		const f = Math.fround(v);
		if (!Number.isFinite(f)) throw new RangeError(`${k} (${v}) must be finite in f32`);
	}
	if (Math.fround(opts.qkClip) < 0) throw new RangeError(`qkClip (${opts.qkClip}) must be >= 0`);
	if (Math.fround(opts.relClip) < 0) throw new RangeError(`relClip (${opts.relClip}) must be >= 0`);
	if (Math.fround(opts.rmsEps) < 0) throw new RangeError(`rmsEps (${opts.rmsEps}) must be >= 0`);
	if (Math.fround(opts.logNFloor) <= 0) throw new RangeError(`logNFloor (${opts.logNFloor}) must be > 0 in f32`);

	const ab = new ArrayBuffer(64);
	const u32 = new Uint32Array(ab);
	const f32 = new Float32Array(ab);
	u32[0] = opts.numTokens;
	u32[1] = opts.numHeads;
	u32[2] = opts.kvHeads;
	u32[3] = opts.basePos;
	u32[4] = opts.logScaling ? 1 : 0;
	u32[5] = rInOff4;
	u32[6] = vInOff4;
	u32[7] = 0;
	f32[8] = Math.fround(opts.qkClip);
	f32[9] = Math.fround(opts.relClip);
	f32[10] = Math.fround(opts.rmsEps);
	f32[11] = Math.fround(opts.logAlpha);
	f32[12] = Math.fround(opts.logNFloor);
	u32[13] = 0;
	u32[14] = 0;
	u32[15] = 0;
	return ab;
}

export interface Kv35TreeAttnParamsInput {
	basePos: number;
	numQueries: number;
	window: number;
	ring: number;
	commitChunks: number;
	chunkSize: number;
	kvHeads: number;
	relExtent: number;
	scale: number;
	useSink?: boolean;
	useGate?: boolean;
}

export function kv35TreeAttnSpan(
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
	const start = window > 0 && basePos + 1 > window ? basePos + 1 - window : 0;
	const commitLen = basePos - start;
	const commitChunks = commitLen > 0 ? Math.ceil(commitLen / chunkSize) : 0;
	if (start + commitChunks * chunkSize > MAX_U32) {
		throw new RangeError("kv35 tree attention chunk iteration exceeds u32 bounds");
	}
	return { start, commitChunks, totalChunks: commitChunks + 1, chunkSize };
}

export function kv35TreeAttnParams(opts: Kv35TreeAttnParamsInput): ArrayBuffer {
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
	const span = kv35TreeAttnSpan(opts.basePos, opts.numQueries, opts.window, opts.chunkSize);
	if (opts.commitChunks !== span.commitChunks) {
		throw new RangeError(`commitChunks (${opts.commitChunks}) must equal expected ${span.commitChunks}`);
	}
	const committedKeys = opts.basePos - span.start;
	if (opts.ring > 0) {
		if (opts.ring < 8 || opts.ring % 8 !== 0) {
			throw new RangeError(`KV35 ring (${opts.ring}) must be 0 or a positive multiple of 8`);
		}
		const minRing = Math.max(opts.window, committedKeys);
		if (opts.ring < minRing) {
			throw new RangeError(`KV35 ring (${opts.ring}) must be >= max(window, committedKeys) (${minRing})`);
		}
	}
	const flags = (opts.useSink === false ? 0 : 1) | (opts.useGate === false ? 0 : 2);
	const ab = new ArrayBuffer(48);
	new Uint32Array(ab, 0, 11).set([
		opts.basePos,
		opts.basePos,
		opts.numQueries,
		span.start,
		opts.window,
		opts.ring,
		span.totalChunks,
		opts.kvHeads,
		opts.chunkSize,
		opts.relExtent,
		flags,
	]);
	new Float32Array(ab, 44, 1)[0] = sc;
	return ab;
}

const TREE_META_UNIFORM_WGSL = /* wgsl */ `struct TreeMetaUniform {
	m0: vec4<u32>,
	m1: vec4<u32>,
	m2: vec4<u32>,
}
fn treeMetaWord(tm: TreeMetaUniform, rowIdx: u32) -> u32 {
	switch (rowIdx) {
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

const KV35_SIGN_FWHT_WGSL = /* wgsl */ `
const INV_SQRT_128: f32 = ${KV35_INV_SQRT_128};
const INV7: f32 = 0.14285714285714285;

fn signMask4(lane: u32, w0: u32, w1: u32, w2: u32, w3: u32) -> vec4<f32> {
	let wordIdx = lane >> 3u;
	let word = select(select(w2, w3, wordIdx == 3u), select(w0, w1, wordIdx == 1u), wordIdx < 2u);
	let m = word >> ((lane & 7u) * 4u);
	return vec4<f32>(
		select(-1.0, 1.0, (m & 1u) != 0u),
		select(-1.0, 1.0, (m & 2u) != 0u),
		select(-1.0, 1.0, (m & 4u) != 0u),
		select(-1.0, 1.0, (m & 8u) != 0u),
	);
}

fn signK(lane: u32) -> vec4<f32> {
	return signMask4(lane, ${KV35_SIGN_K_WORDS[0]}u, ${KV35_SIGN_K_WORDS[1]}u, ${KV35_SIGN_K_WORDS[2]}u, ${KV35_SIGN_K_WORDS[3]}u);
}

fn signV(lane: u32) -> vec4<f32> {
	return signMask4(lane, ${KV35_SIGN_V_WORDS[0]}u, ${KV35_SIGN_V_WORDS[1]}u, ${KV35_SIGN_V_WORDS[2]}u, ${KV35_SIGN_V_WORDS[3]}u);
}

fn fwht4(v: vec4<f32>) -> vec4<f32> {
	let a0 = v.x + v.y;
	let a1 = v.x - v.y;
	let a2 = v.z + v.w;
	let a3 = v.z - v.w;
	return vec4<f32>(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
}`;

function emitFwht128(varName: string, useSubgroups: boolean): string {
	if (!useSubgroups) {
		// Unroll the 5 butterfly stages explicitly (avoids Apple Metal-3 loop back-edge barrier race).
		const stages = [1, 2, 4, 8, 16]
			.map(
				(bit) => `		{
			wgFwht[lane] = ${varName};
			workgroupBarrier();
			let peer = wgFwht[lane ^ ${bit}u];
			workgroupBarrier();
			${varName} = select(${varName} + peer, peer - ${varName}, (lane & ${bit}u) != 0u);
		}`,
			)
			.join("\n");
		return `		${varName} = fwht4(${varName});
${stages}
		${varName} *= INV_SQRT_128;`;
	}
	return `		${varName} = fwht4(${varName});
		for (var bit = 1u; bit < 32u; bit <<= 1u) {
			let peer = subgroupShuffleXor(${varName}, bit);
			${varName} = select(${varName} + peer, peer - ${varName}, (lane & bit) != 0u);
		}
		${varName} *= INV_SQRT_128;`;
}

/** Subgroup Walsh when the lane map is identity; workgroup Walsh otherwise. The parallel combine stays on emitFwht128. */
function emitFwht128Guarded(varName: string): string {
	const nest = (body: string) => body.split("\n").map((line) => (line.length ? `\t${line}` : line)).join("\n");
	return `		if (kv35_mapped) {
${nest(emitFwht128(varName, true))}
		} else {
${nest(emitFwht128(varName, false))}
		}`;
}

const KV35_TREE_ATTN_PARAMS_WGSL = /* wgsl */ `struct Kv35TreeAttnParams {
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
@group(0) @binding(0) var<uniform> p: Kv35TreeAttnParams;`;

/**
 * 1. Tree-Depth KV35 Prep + FWHT_128 + Ring-Safe Contiguous Staged 3.5-bit Pack.
 *    Computes `tau` at logical position `basePos + depth(tok)` and writes K/V into contiguous
 *    staged slot `(tok * kvHeads + h)` matching `SPEC_TREE_KV35_COMMIT_WGSL` (never touches resident KV).
 *    Storage buffers: 6. Uniform buffers: 2 (`p` + `treeMeta`). Dispatch: (2*numHeads + kvHeads, W, 1), @workgroup_size(32).
 */
export function inklingTreePrepKv35WGSL(useSubgroups = true, fixedSubgroups32 = false): string {
	return emitKv35TreePrepWGSL(useSubgroups, false, fixedSubgroups32);
}

/**
 * 1b. Split-Input Tree-Depth KV35 Prep + FWHT_128 + Staged 3.5-bit Pack (0-ULP identical to `inklingTreePrepKv35WGSL`).
 *     Reads Q/R directly from `fusedQgrsOutBuf` (`qrIn`) and K/V from `kvConvOutBuf` (`kvIn`), eliminating
 *     48 `kv35PackPrepPipe` dispatches per tree verify step.
 *     Storage buffers: 7. Uniform buffers: 2 (`p` + `treeMeta`). Dispatch: (2*numHeads + kvHeads, W, 1), @workgroup_size(32).
 */
export function inklingTreePrepKv35SplitWGSL(useSubgroups = true, fixedSubgroups32 = false): string {
	return emitKv35TreePrepWGSL(useSubgroups, true, fixedSubgroups32);
}

function emitKv35TreePrepWGSL(useSubgroups: boolean, split: boolean, fixedSubgroups32 = false): string {
	if (typeof fixedSubgroups32 !== "boolean") throw new RangeError("fixedSubgroups32 must be a boolean");
	if (fixedSubgroups32 && !useSubgroups) throw new RangeError("fixedSubgroups32 requires useSubgroups === true");
	const sgHeader = useSubgroups ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const wgArrays = `var<workgroup> wgSum: array<f32, 32>;
var<workgroup> wgMin: array<f32, 32>;
var<workgroup> wgMax: array<f32, 32>;
var<workgroup> wgFwht: array<vec4<f32>, 32>;
var<workgroup> wgPackK: array<u32, 32>;
var<workgroup> wgPackV: array<u32, 32>;
var<workgroup> wgPackH: array<u32, 32>;`;
	const wgDecl = fixedSubgroups32 ? "" : useSubgroups ? `${wgArrays}\n${KV35_TREE_MAP_DECL}` : wgArrays;

	const reduceSum = (varName: string, initVal: string) =>
		fixedSubgroups32
			? `let ${varName} = subgroupAdd(${initVal});`
			: useSubgroups
			? `var ${varName}: f32;
		if (kv35_mapped) {
			${varName} = subgroupAdd(${initVal});
		} else {
			wgSum[lane] = ${initVal};
			workgroupBarrier();
			if (lane < 16u) { wgSum[lane] += wgSum[lane + 16u]; } workgroupBarrier();
			if (lane < 8u) { wgSum[lane] += wgSum[lane + 8u]; } workgroupBarrier();
			if (lane < 4u) { wgSum[lane] += wgSum[lane + 4u]; } workgroupBarrier();
			if (lane < 2u) { wgSum[lane] += wgSum[lane + 2u]; } workgroupBarrier();
			if (lane == 0u) { wgSum[0] += wgSum[1]; } workgroupBarrier();
			${varName} = wgSum[0];
			workgroupBarrier();
		}`
			: `wgSum[lane] = ${initVal};
		workgroupBarrier();
		if (lane < 16u) { wgSum[lane] += wgSum[lane + 16u]; } workgroupBarrier();
		if (lane < 8u) { wgSum[lane] += wgSum[lane + 8u]; } workgroupBarrier();
		if (lane < 4u) { wgSum[lane] += wgSum[lane + 4u]; } workgroupBarrier();
		if (lane < 2u) { wgSum[lane] += wgSum[lane + 2u]; } workgroupBarrier();
		if (lane == 0u) { wgSum[0] += wgSum[1]; } workgroupBarrier();
		let ${varName} = wgSum[0];
		workgroupBarrier();`;

	const quantizeHalfBlock3Bit = (prefix: string, vecExpr: string) =>
		fixedSubgroups32
			? `var ${prefix}Min = min(min(${vecExpr}.x, ${vecExpr}.y), min(${vecExpr}.z, ${vecExpr}.w));
		var ${prefix}Max = max(max(${vecExpr}.x, ${vecExpr}.y), max(${vecExpr}.z, ${vecExpr}.w));
		${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 8u));
		${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 8u));
		${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 4u));
		${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 4u));
		${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 2u));
		${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 2u));
		${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 1u));
		${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 1u));
		let ${prefix}Span = ${prefix}Max - ${prefix}Min;
		let ${prefix}Meta = pack2x16float(vec2<f32>(${prefix}Span, ${prefix}Min));
		let ${prefix}Sb = unpack2x16float(${prefix}Meta);
		let ${prefix}InvSpan = select(0.0, 1.0 / ${prefix}Sb.x, ${prefix}Sb.x > 0.0);
		let ${prefix}Norm = clamp((${vecExpr} - vec4<f32>(${prefix}Sb.y)) * ${prefix}InvSpan, vec4<f32>(0.0), vec4<f32>(1.0));
		let ${prefix}Q = vec4<u32>(floor(${prefix}Norm * 7.0 + 0.5));`
			: useSubgroups
			? `var ${prefix}Meta: u32;
		var ${prefix}Q: vec4<u32>;
		if (kv35_mapped) {
			var ${prefix}Min = min(min(${vecExpr}.x, ${vecExpr}.y), min(${vecExpr}.z, ${vecExpr}.w));
			var ${prefix}Max = max(max(${vecExpr}.x, ${vecExpr}.y), max(${vecExpr}.z, ${vecExpr}.w));
			${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 8u));
			${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 8u));
			${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 4u));
			${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 4u));
			${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 2u));
			${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 2u));
			${prefix}Min = min(${prefix}Min, subgroupShuffleXor(${prefix}Min, 1u));
			${prefix}Max = max(${prefix}Max, subgroupShuffleXor(${prefix}Max, 1u));
			let ${prefix}Span = ${prefix}Max - ${prefix}Min;
			${prefix}Meta = pack2x16float(vec2<f32>(${prefix}Span, ${prefix}Min));
			let ${prefix}Sb = unpack2x16float(${prefix}Meta);
			let ${prefix}InvSpan = select(0.0, 1.0 / ${prefix}Sb.x, ${prefix}Sb.x > 0.0);
			let ${prefix}Norm = clamp((${vecExpr} - vec4<f32>(${prefix}Sb.y)) * ${prefix}InvSpan, vec4<f32>(0.0), vec4<f32>(1.0));
			${prefix}Q = vec4<u32>(floor(${prefix}Norm * 7.0 + 0.5));
		} else {
			wgMin[lane] = min(min(${vecExpr}.x, ${vecExpr}.y), min(${vecExpr}.z, ${vecExpr}.w));
			wgMax[lane] = max(max(${vecExpr}.x, ${vecExpr}.y), max(${vecExpr}.z, ${vecExpr}.w));
			workgroupBarrier();
			if ((lane & 15u) < 8u) {
				wgMin[lane] = min(wgMin[lane], wgMin[lane + 8u]);
				wgMax[lane] = max(wgMax[lane], wgMax[lane + 8u]);
			}
			workgroupBarrier();
			if ((lane & 15u) < 4u) {
				wgMin[lane] = min(wgMin[lane], wgMin[lane + 4u]);
				wgMax[lane] = max(wgMax[lane], wgMax[lane + 4u]);
			}
			workgroupBarrier();
			if ((lane & 15u) < 2u) {
				wgMin[lane] = min(wgMin[lane], wgMin[lane + 2u]);
				wgMax[lane] = max(wgMax[lane], wgMax[lane + 2u]);
			}
			workgroupBarrier();
			if ((lane & 15u) == 0u) {
				wgMin[gBase] = min(wgMin[gBase], wgMin[gBase + 1u]);
				wgMax[gBase] = max(wgMax[gBase], wgMax[gBase + 1u]);
			}
			workgroupBarrier();
			let ${prefix}Min = wgMin[gBase];
			let ${prefix}Span = wgMax[gBase] - ${prefix}Min;
			workgroupBarrier();
			${prefix}Meta = pack2x16float(vec2<f32>(${prefix}Span, ${prefix}Min));
			let ${prefix}Sb = unpack2x16float(${prefix}Meta);
			let ${prefix}InvSpan = select(0.0, 1.0 / ${prefix}Sb.x, ${prefix}Sb.x > 0.0);
			let ${prefix}Norm = clamp((${vecExpr} - vec4<f32>(${prefix}Sb.y)) * ${prefix}InvSpan, vec4<f32>(0.0), vec4<f32>(1.0));
			${prefix}Q = vec4<u32>(floor(${prefix}Norm * 7.0 + 0.5));
		}`
			: `wgMin[lane] = min(min(${vecExpr}.x, ${vecExpr}.y), min(${vecExpr}.z, ${vecExpr}.w));
		wgMax[lane] = max(max(${vecExpr}.x, ${vecExpr}.y), max(${vecExpr}.z, ${vecExpr}.w));
		workgroupBarrier();
		if ((lane & 15u) < 8u) {
			wgMin[lane] = min(wgMin[lane], wgMin[lane + 8u]);
			wgMax[lane] = max(wgMax[lane], wgMax[lane + 8u]);
		}
		workgroupBarrier();
		if ((lane & 15u) < 4u) {
			wgMin[lane] = min(wgMin[lane], wgMin[lane + 4u]);
			wgMax[lane] = max(wgMax[lane], wgMax[lane + 4u]);
		}
		workgroupBarrier();
		if ((lane & 15u) < 2u) {
			wgMin[lane] = min(wgMin[lane], wgMin[lane + 2u]);
			wgMax[lane] = max(wgMax[lane], wgMax[lane + 2u]);
		}
		workgroupBarrier();
		if ((lane & 15u) == 0u) {
			wgMin[gBase] = min(wgMin[gBase], wgMin[gBase + 1u]);
			wgMax[gBase] = max(wgMax[gBase], wgMax[gBase + 1u]);
		}
		workgroupBarrier();
		let ${prefix}Min = wgMin[gBase];
		let ${prefix}Span = wgMax[gBase] - ${prefix}Min;
		workgroupBarrier();
		let ${prefix}Meta = pack2x16float(vec2<f32>(${prefix}Span, ${prefix}Min));
		let ${prefix}Sb = unpack2x16float(${prefix}Meta);
		let ${prefix}InvSpan = select(0.0, 1.0 / ${prefix}Sb.x, ${prefix}Sb.x > 0.0);
		let ${prefix}Norm = clamp((${vecExpr} - vec4<f32>(${prefix}Sb.y)) * ${prefix}InvSpan, vec4<f32>(0.0), vec4<f32>(1.0));
		let ${prefix}Q = vec4<u32>(floor(${prefix}Norm * 7.0 + 0.5));`;

	const packWords = fixedSubgroups32
		? `let kLo1 = subgroupShuffleXor(kLoByte, 1u);
		let kLo2 = subgroupShuffleXor(kLoByte, 2u);
		let kLo3 = subgroupShuffleXor(kLoByte, 3u);
		let vLo1 = subgroupShuffleXor(vLoByte, 1u);
		let vLo2 = subgroupShuffleXor(vLoByte, 2u);
		let vLo3 = subgroupShuffleXor(vLoByte, 3u);
		let h1 = subgroupShuffleXor(hiByte, 1u);
		let h2 = subgroupShuffleXor(hiByte, 2u);
		let h3 = subgroupShuffleXor(hiByte, 3u);
		if ((lane & 3u) == 0u) {
			let w = lane >> 2u;
			StagedData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + w] = kLoByte | (kLo1 << 8u) | (kLo2 << 16u) | (kLo3 << 24u);
			StagedData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + 8u + w] = vLoByte | (vLo1 << 8u) | (vLo2 << 16u) | (vLo3 << 24u);
			StagedData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + 16u + w] = hiByte | (h1 << 8u) | (h2 << 16u) | (h3 << 24u);
		}`
		: useSubgroups
		? `if (kv35_mapped) {
			let kLo1 = subgroupShuffleXor(kLoByte, 1u);
			let kLo2 = subgroupShuffleXor(kLoByte, 2u);
			let kLo3 = subgroupShuffleXor(kLoByte, 3u);
			let vLo1 = subgroupShuffleXor(vLoByte, 1u);
			let vLo2 = subgroupShuffleXor(vLoByte, 2u);
			let vLo3 = subgroupShuffleXor(vLoByte, 3u);
			let h1 = subgroupShuffleXor(hiByte, 1u);
			let h2 = subgroupShuffleXor(hiByte, 2u);
			let h3 = subgroupShuffleXor(hiByte, 3u);
			if ((lane & 3u) == 0u) {
				let w = lane >> 2u;
				StagedData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + w] = kLoByte | (kLo1 << 8u) | (kLo2 << 16u) | (kLo3 << 24u);
				StagedData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + 8u + w] = vLoByte | (vLo1 << 8u) | (vLo2 << 16u) | (vLo3 << 24u);
				StagedData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + 16u + w] = hiByte | (h1 << 8u) | (h2 << 16u) | (h3 << 24u);
			}
		} else {
			wgPackK[lane] = kLoByte;
			wgPackV[lane] = vLoByte;
			wgPackH[lane] = hiByte;
			workgroupBarrier();
			if ((lane & 3u) == 0u) {
				let w = lane >> 2u;
				StagedData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + w] =
					wgPackK[lane] | (wgPackK[lane + 1u] << 8u) | (wgPackK[lane + 2u] << 16u) | (wgPackK[lane + 3u] << 24u);
				StagedData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + 8u + w] =
					wgPackV[lane] | (wgPackV[lane + 1u] << 8u) | (wgPackV[lane + 2u] << 16u) | (wgPackV[lane + 3u] << 24u);
				StagedData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + 16u + w] =
					wgPackH[lane] | (wgPackH[lane + 1u] << 8u) | (wgPackH[lane + 2u] << 16u) | (wgPackH[lane + 3u] << 24u);
			}
		}`
		: `wgPackK[lane] = kLoByte;
		wgPackV[lane] = vLoByte;
		wgPackH[lane] = hiByte;
		workgroupBarrier();
		if ((lane & 3u) == 0u) {
			let w = lane >> 2u;
			StagedData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + w] =
				wgPackK[lane] | (wgPackK[lane + 1u] << 8u) | (wgPackK[lane + 2u] << 16u) | (wgPackK[lane + 3u] << 24u);
			StagedData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + 8u + w] =
				wgPackV[lane] | (wgPackV[lane + 1u] << 8u) | (wgPackV[lane + 2u] << 16u) | (wgPackV[lane + 3u] << 24u);
			StagedData[headSlot * ${KV35_DATA_WORDS_PER_SLOT}u + 16u + w] =
				wgPackH[lane] | (wgPackH[lane + 1u] << 8u) | (wgPackH[lane + 2u] << 16u) | (wgPackH[lane + 3u] << 24u);
		}`;

	const paramsAndBindings = split
		? `struct Kv35TreePrepSplitParams {
	numTokens: u32,
	numHeads: u32,
	kvHeads: u32,
	basePos: u32,
	logScaling: u32,
	rInOff4: u32,
	vInOff4: u32,
	_p0: u32,
	qkClip: f32,
	relClip: f32,
	rmsEps: f32,
	logAlpha: f32,
	logNFloor: f32,
	_p1: u32,
	_p2: u32,
	_p3: u32,
}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> p: Kv35TreePrepSplitParams;
@group(0) @binding(1) var<storage, read> qrIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kvIn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> scales: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> qOut: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> rOut: array<f32>;
@group(0) @binding(6) var<storage, read_write> StagedData: array<u32>;
@group(0) @binding(7) var<storage, read_write> StagedMeta: array<u32>;
@group(0) @binding(8) var<uniform> treeMeta: TreeMetaUniform;`
		: `struct Kv35TreePrepParams {
	numTokens: u32,
	numHeads: u32,
	kvHeads: u32,
	basePos: u32,
	logScaling: u32,
	inStride4: u32,
	qkClip: f32,
	relClip: f32,
	rmsEps: f32,
	logAlpha: f32,
	logNFloor: f32,
	_p0: u32,
}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> p: Kv35TreePrepParams;
@group(0) @binding(1) var<storage, read> inAct: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> scales: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> qOut: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> rOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> StagedData: array<u32>;
@group(0) @binding(6) var<storage, read_write> StagedMeta: array<u32>;
@group(0) @binding(7) var<uniform> treeMeta: TreeMetaUniform;`;

	const inputBoundsCheck = split
		? `	let qrLen = arrayLength(&qrIn);
	let kvLen = arrayLength(&kvIn);
	let qNeed = p.numTokens * H * 32u;
	let rNeed = p.numTokens * H * 4u;
	let kNeed = p.numTokens * KV * 32u;
	if (qrLen < qNeed || p.rInOff4 > qrLen || qrLen - p.rInOff4 < rNeed) { return; }
	if (kvLen < kNeed || p.vInOff4 > kvLen || kvLen - p.vInOff4 < kNeed) { return; }
	if (arrayLength(&scales) < H * 36u || arrayLength(&qOut) < qNeed || arrayLength(&rOut) < p.numTokens * H * 16u) { return; }
	if (arrayLength(&StagedData) < p.numTokens * KV * 24u || arrayLength(&StagedMeta) < p.numTokens * KV * 4u) { return; }`
		: `	let minStride = (H + 2u * KV) * 32u + H * 4u;
	let inputLength = arrayLength(&inAct);
	// Check the complete record before multiplying its index by a padded stride.
	if (p.inStride4 < minStride || inputLength < minStride || tok > (inputLength - minStride) / p.inStride4) { return; }
	let inBase = tok * p.inStride4;`;

	const loadQ = split ? "qrIn[tok * (H * 32u) + idx]" : "inAct[inBase + idx]";
	const loadK = split ? "kvIn[tok * (KV * 32u) + h * 32u + lane]" : "inAct[inBase + (H + h) * 32u + lane]";
	const loadV = split ? "kvIn[p.vInOff4 + tok * (KV * 32u) + h * 32u + lane]" : "inAct[inBase + (H + KV + h) * 32u + lane]";
	const loadRBase = split ? "p.rInOff4 + tok * (H * 4u) + h * 4u" : "inBase + (H + 2u * KV) * 32u + h * 4u";
	const loadRBuf = split ? "qrIn" : "inAct";

	const fwhtEmit = (varName: string) =>
		fixedSubgroups32 ? emitFwht128(varName, true) : useSubgroups ? emitFwht128Guarded(varName) : emitFwht128(varName, false);
	const prepMainArgs = fixedSubgroups32
		? `@builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32`
		: `@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? KV35_TREE_SG_PARAMS : ""}`;
	const prepLaneInit = fixedSubgroups32 ? "" : `\tlet lane = lid.x;\n${useSubgroups ? kv35TreeMapVote("lane") : ""}`;

	return /* wgsl */ `${sgHeader}${paramsAndBindings}
${wgDecl}
${KV35_SIGN_FWHT_WGSL}

@compute @workgroup_size(32, 1, 1)
fn main(${prepMainArgs}) {
${prepLaneInit}	let row = wg.x;
	let tok = wg.y;
	if (p.numTokens == 0u || p.numTokens > 8u || tok >= p.numTokens || treeMeta.m2.x != p.numTokens || p.basePos > 0xfffffff7u) {
		return;
	}
	let H = p.numHeads;
	let KV = p.kvHeads;
	if (H == 0u || H > 65535u || KV == 0u || KV > 65535u || 2u * H + KV > 65535u) { return; }
${inputBoundsCheck}
	let depth = (treeMetaWord(treeMeta, tok) >> 20u) & 7u;
	let pos = p.basePos + depth;
	var tau = 1.0;
	if (p.logScaling != 0u && p.logNFloor > 0.0) {
		let ratio = max(f32(pos + 1u) / p.logNFloor, 1.0);
		tau = 1.0 + p.logAlpha * log(ratio);
	}

	if (row < H) {
		let idx = row * 32u + lane;
		let xv = ${loadQ} * scales[idx];
		${reduceSum("ss", "dot(xv, xv)")}
		let f = min(p.qkClip / (sqrt(ss) + 1e-6), 1.0);
		var qRot = ((xv * f) * tau) * signK(lane);
${fwhtEmit("qRot")}
		qOut[(tok * H + row) * 32u + lane] = qRot;
		return;
	}
	if (row < H + KV) {
		let h = row - H;
		let grp = lane >> 4u;
		let gBase = grp * 16u;

		let xk = ${loadK};
		${reduceSum("ssK", "dot(xk, xk)")}
		let fK = min(p.qkClip / (sqrt(ssK) + 1e-6), 1.0);
		var rotK = (xk * fK) * signK(lane);
${fwhtEmit("rotK")}
		${quantizeHalfBlock3Bit("k", "rotK")}

		let xv = ${loadV};
		${reduceSum("ssV", "dot(xv, xv)")}
		let invRms = inverseSqrt(ssV / ${HEAD_DIM}.0 + p.rmsEps);
		var rotV = (xv * invRms) * signV(lane);
${fwhtEmit("rotV")}
		${quantizeHalfBlock3Bit("v", "rotV")}

		let kLoByte = (kQ.x & 3u) | ((kQ.y & 3u) << 2u) | ((kQ.z & 3u) << 4u) | ((kQ.w & 3u) << 6u);
		let vLoByte = (vQ.x & 3u) | ((vQ.y & 3u) << 2u) | ((vQ.z & 3u) << 4u) | ((vQ.w & 3u) << 6u);
		let kHiNib = ((kQ.x >> 2u) & 1u) | (((kQ.y >> 2u) & 1u) << 1u) | (((kQ.z >> 2u) & 1u) << 2u) | (((kQ.w >> 2u) & 1u) << 3u);
		let vHiNib = ((vQ.x >> 2u) & 1u) | (((vQ.y >> 2u) & 1u) << 1u) | (((vQ.z >> 2u) & 1u) << 2u) | (((vQ.w >> 2u) & 1u) << 3u);
		let hiByte = kHiNib | (vHiNib << 4u);

		// Contiguous (tok * KV + h) staged slot matching SPEC_TREE_KV35_COMMIT_WGSL.
		let headSlot = tok * KV + h;
		${packWords}
		if ((lane & 15u) == 0u) {
			StagedMeta[headSlot * 4u + grp] = kMeta;
			StagedMeta[headSlot * 4u + 2u + grp] = vMeta;
		}
		return;
	}
	let h = row - H - KV;
	if (h < H) {
		var a = 0.0;
		if (lane < ${D_REL}u) {
			let rVecBase = ${loadRBase};
			let sVecBase = H * 32u + h * 4u;
			let vIdx = lane >> 2u;
			let comp = lane & 3u;
			a = ${loadRBuf}[rVecBase + vIdx][comp] * scales[sVecBase + vIdx][comp];
		}
		${reduceSum("ss", "a * a")}
		let f = min(p.relClip / (sqrt(ss) + 1e-6), 1.0);
		if (lane < ${D_REL}u) {
			rOut[(tok * H + h) * ${D_REL}u + lane] = (a * f) * tau;
		}
	}
}`;
}

/**
 * 2. Tree Committed History Partial over PosBlock8 KV35 (`t in [start, basePos)`).
 *    Each workgroup handles `(kvHead = wg.x, chunk = wg.y, treeRow = wg.z)` using logical position
 *    `qPos = basePos + depth(treeRow)` for both sliding window and RelTable bias.
 *    Storage buffers: 8. Uniform buffers: 2 (`p` + `treeMeta`). Dispatch: (kvHeads, commitChunks, W).
 */
export function inklingTreeCommittedPartialKv35WGSL(
	group: number,
	subgroups?: number,
	useSubgroups = true,
	fixedSubgroups32 = false,
): string {
	assertIntRange(group, 1, 8, "group");
	if (typeof fixedSubgroups32 !== "boolean") throw new RangeError("fixedSubgroups32 must be a boolean");
	if (fixedSubgroups32 && !useSubgroups) throw new RangeError("fixedSubgroups32 requires useSubgroups === true");
	const SUBGROUPS = subgroups ?? defaultSubgroups(group);
	assertIntRange(SUBGROUPS, 1, 8, "subgroups");
	const rows = group * SUBGROUPS;
	const statsBytes = 2 * Math.ceil(rows * 4 / 16) * 16;
	const scratchBytes = fixedSubgroups32 ? 0 : useSubgroups ? 32 : SUBGROUPS * 32 * 4;
	if (rows * 32 * 16 + statsBytes + scratchBytes > 16384) {
		throw new RangeError("KV35 tree committed partial exceeds 16 KB workgroup storage");
	}
	const G = range(group);
	const sgHeader = useSubgroups ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const wgDotDecl = fixedSubgroups32
		? ""
		: useSubgroups
		? KV35_TREE_MAP_DECL
		: `var<workgroup> wgDot: array<f32, ${SUBGROUPS * 32}>;`;
	// The guarded kernel can stage dots in the first group's output scratch before publishing any partials.
	const scratch = (index: string) => useSubgroups ? `wo[${index}].x` : `wgDot[${index}]`;
	const local = scratch("sgBase + lane");
	const first = scratch("sgBase");
	const dotSum = (name: string, expr: string, sgPath: boolean) =>
		sgPath
			? `let ${name} = subgroupAdd(${expr});`
			: `${local} = ${expr};
				workgroupBarrier();
				if (lane < 16u) { ${local} += ${scratch("sgBase + lane + 16u")}; } workgroupBarrier();
				if (lane < 8u) { ${local} += ${scratch("sgBase + lane + 8u")}; } workgroupBarrier();
				if (lane < 4u) { ${local} += ${scratch("sgBase + lane + 4u")}; } workgroupBarrier();
				if (lane < 2u) { ${local} += ${scratch("sgBase + lane + 2u")}; } workgroupBarrier();
				if (lane == 0u) { ${first} += ${scratch("sgBase + 1u")}; } workgroupBarrier();
				let ${name} = ${first};
				workgroupBarrier();`;

	const slotBody = (withBias: boolean, sgPath: boolean) => {
		const loadKv = `let sp = select(t, t % p.ring, p.ring > 0u);
			let hs = ((sp >> 3u) * p.kvHeads + h) * 8u + (sp & 7u);
			let kvMeta = KVMeta[hs];
			let kSb = unpack2x16float(select(kvMeta.x, kvMeta.y, grp1));
			let vSb = unpack2x16float(select(kvMeta.z, kvMeta.w, grp1));
			let baseW = hs * ${KV35_DATA_WORDS_PER_SLOT}u + wordInQuad;
			let kLoB = (KVData[baseW] >> byteShift) & 0xffu;
			let vLoB = (KVData[baseW + 8u] >> byteShift) & 0xffu;
			let hiB = (KVData[baseW + 16u] >> byteShift) & 0xffu;
			let k = fma(decode3bit4(kLoB, hiB & 15u), vec4<f32>(kSb.x * INV7), vec4<f32>(kSb.y));
			let v = fma(decode3bit4(vLoB, hiB >> 4u), vec4<f32>(vSb.x * INV7), vec4<f32>(vSb.y));`;

		const biasDecls = withBias
			? `let dist = qPos - t;
			let inWin = p.window == 0u || dist < p.window;
			let inBias = inWin && dist < p.relExtent;
			var rb = 0.0;
			if (inBias && lane < ${D_REL}u) { rb = RelTable[dist * ${D_REL}u + lane]; }`
			: `let inWin = true;`;

		const updateGroups = G.map((g) =>
			withBias
				? `			{
				${dotSum("s", `dot(q${g}, k) + rq${g} * rb`, sgPath)}
				if (valid && inWin) {
					let mn = max(m${g}, s);
					let corr = exp2(m${g} - mn);
					let w = exp2(s - mn);
					l${g} = l${g} * corr + w;
					o${g} = o${g} * corr + w * v;
					m${g} = mn;
				}
			}`
				: `			{
				${dotSum("s", `dot(q${g}, k)`, sgPath)}
				if (valid && inWin) {
					let mn = max(m${g}, s);
					let corr = exp2(m${g} - mn);
					let w = exp2(s - mn);
					l${g} = l${g} * corr + w;
					o${g} = o${g} * corr + w * v;
					m${g} = mn;
				}
			}`,
		).join("\n");

		if (sgPath) {
			return `		for (var t = t0 + sg; t < t1; t += ${SUBGROUPS}u) {
			let valid = true;
			${loadKv}
			${biasDecls}
${updateGroups}
		}`;
		}
		return `		for (var tb = t0; tb < t1; tb += ${SUBGROUPS}u) {
			let tRaw = tb + sg;
			let valid = tRaw < t1;
			let t = min(tRaw, t1 - 1u);
			${loadKv}
			${biasDecls}
${updateGroups}
		}`;
	};
	const slotStep = (withBias: boolean) => {
		if (fixedSubgroups32) return slotBody(withBias, true);
		if (!useSubgroups) return slotBody(withBias, false);
		const nest = (body: string) => body.split("\n").map((line) => (line.length ? `\t${line}` : line)).join("\n");
		return `		if (kv35_mapped) {
${nest(slotBody(withBias, true))}
		} else {
${nest(slotBody(withBias, false))}
		}`;
	};
	const committedMainArgs = fixedSubgroups32
		? `@builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_id) sg: u32`
		: `@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? KV35_TREE_SG_PARAMS : ""}`;
	const committedLaneInit = fixedSubgroups32
		? ""
		: `\tlet lane = lid.x;\n\tlet sg = lid.y;\n${useSubgroups ? kv35TreeMapVote("lane + sg * 32u") : ""}\tlet sgBase = sg * 32u;\n`;

	return /* wgsl */ `${sgHeader}const LOG2E: f32 = ${LOG2E};
const INV7: f32 = 0.14285714285714285;
${KV35_TREE_ATTN_PARAMS_WGSL}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;
@group(0) @binding(9) var<uniform> treeMeta: TreeMetaUniform;

var<workgroup> wm: array<f32, ${group * SUBGROUPS}>;
var<workgroup> wl: array<f32, ${group * SUBGROUPS}>;
var<workgroup> wo: array<vec4<f32>, ${group * SUBGROUPS * 32}>;
${wgDotDecl}

fn decode3bit4(loByte: u32, hiNib: u32) -> vec4<f32> {
	let c0 = (loByte & 3u) | ((hiNib & 1u) << 2u);
	let c1 = ((loByte >> 2u) & 3u) | ((hiNib & 2u) << 1u);
	let c2 = ((loByte >> 4u) & 3u) | (hiNib & 4u);
	let c3 = ((loByte >> 6u) & 3u) | ((hiNib & 8u) >> 1u);
	return vec4<f32>(f32(c0), f32(c1), f32(c2), f32(c3));
}

@compute @workgroup_size(32, ${SUBGROUPS}, 1)
fn main(${committedMainArgs}) {
${committedLaneInit}	let h = wg.x;
	let c = wg.y;
	let tok = wg.z;
	if (p.numQueries == 0u || p.numQueries > 8u || treeMeta.m2.x != p.numQueries || h >= p.kvHeads || tok >= p.numQueries) { return; }
	if (p.chunks < 2u || c >= p.chunks - 1u || p.chunkSize == 0u || p.basePos == 0u || p.basePos > 0xfffffff7u) { return; }
	if (p.ring > 0u && (p.ring < 8u || (p.ring % 8u) != 0u || p.ring < p.window || p.ring < p.basePos - p.start)) { return; }
	let numH = p.kvHeads * ${group}u;
	let grp1 = lane >= 16u;
	let wordInQuad = lane >> 2u;
	let byteShift = (lane & 3u) * 8u;
	let qDepth = (treeMetaWord(treeMeta, tok) >> 20u) & 7u;
	let qPos = p.basePos + qDepth;
	let qScale2 = p.scale * LOG2E;
${G.map(
	(g) => `	let qRow_${g} = tok * numH + h * ${group}u + ${g}u;
	let q${g} = Q[qRow_${g} * 32u + lane] * qScale2;
	var m${g} = -1e30; var l${g} = 0.0; var o${g} = vec4<f32>(0.0);`,
).join("\n")}
	let t0 = p.start + c * p.chunkSize;
	let t1 = min(t0 + p.chunkSize, p.basePos);
	let hasKeys = t0 < t1;
	let fastChunk = hasKeys && (p.window == 0u) && (p.relExtent == 0u || (qPos - (t1 - 1u)) >= p.relExtent);
	if (fastChunk) {
${slotStep(false)}
	} else if (hasKeys) {
${G.map(
	(g) => `		var rq${g} = 0.0;
		if (lane < ${D_REL}u) { rq${g} = R[qRow_${g} * ${D_REL}u + lane] * LOG2E; }`,
).join("\n")}
${slotStep(true)}
	}
${G.map(
	(g) => `	wo[(${g}u * ${SUBGROUPS}u + sg) * 32u + lane] = o${g};
	if (lane == 0u) { wm[${g}u * ${SUBGROUPS}u + sg] = m${g}; wl[${g}u * ${SUBGROUPS}u + sg] = l${g}; }`,
).join("\n")}
	workgroupBarrier();
	for (var g = sg; g < ${group}u; g += ${SUBGROUPS}u) {
		let base = g * ${SUBGROUPS}u;
		var M = wm[base];
		for (var i = 1u; i < ${SUBGROUPS}u; i++) { M = max(M, wm[base + i]); }
		var L = 0.0;
		var O = vec4<f32>(0.0);
		for (var i = 0u; i < ${SUBGROUPS}u; i++) {
			let w = exp2(wm[base + i] - M);
			L += w * wl[base + i];
			O += w * wo[(base + i) * 32u + lane];
		}
		let outRow = (tok * numH + h * ${group}u + g) * p.chunks + c;
		Po[outRow * 32u + lane] = O;
		if (lane == 0u) { Pm[outRow] = M; Pl[outRow] = L; }
	}
}`;
}

/**
 * 2b. Shared-Decode W <= 8 Tree Committed KV35 Partial (up to Wx less KV35 VRAM reads & 3.5-bit dequant).
 *     One workgroup per (kvHead, chunk) serves `queries` tree nodes simultaneously (1 subgroup per tree node).
 *     Each 8-position block of committed KV35 history is loaded and dequantized ONCE into shared memory (or
 *     registers when `registerForm` is true for `queries === 1`), then each query subgroup reduces all
 *     `group * 8` dot products via a single 31-shuffle butterfly reduce-scatter, applies per-query `qDepth`
 *     sliding-window + RelTable masking, and writes the exact same Pm/Pl/Po layout as `inklingTreeCommittedPartialKv35WGSL`.
 *     Storage buffers: 8. Uniform buffers: 2 (`p` + `treeMeta`). Dispatch: (kvHeads, commitChunks, ceil(W / queries)).
 *     Requires exact 32-lane subgroups and `group * 8 <= 32` (`group` in 1..4).
 */
export function inklingTreeCommittedPartialKv35SharedWGSL(
	queries: number,
	group: number,
	registerForm = false,
	fixedSubgroups32 = false,
): string {
	assertIntRange(queries, 1, DFLASH_TREE_MAX_WIDTH, "queries");
	if (registerForm && queries !== 1) {
		throw new RangeError("registerForm requires queries === 1");
	}
	if (typeof fixedSubgroups32 !== "boolean") {
		throw new RangeError("fixedSubgroups32 must be a boolean");
	}
	const BLK = TREE_SHARED_BLOCK;
	if (!Number.isInteger(group) || group < 1 || group * BLK > 32) {
		throw new RangeError(`group (${group}) must be an integer in 1..4 for shared KV35 tree partial`);
	}
	const NV = group * BLK;
	const J = range(BLK);
	const GS = range(group);

	if (fixedSubgroups32) {
		// Fixed 32-lane subgroup path (mirroring Patch #14 in inkling-kv35-multi.ts): uses (subgroup_id,
		// subgroup_invocation_id) directly, eliminating kv35_bad/flag, rs[queries*32] (-1,024 B workgroup storage at
		// queries=8; 0 B total in registerForm), 3 startup barriers, and the workgroup fallback tree. Stages step 0/1
		// of the exact same 5-stage butterfly per position j (0-ULP exact) to cut live dot/reduce registers from
		// 40 -> 8 (sharedForm) or 3 (DFS + lazy-V registerForm).
		const bFlags = `${NV > 16 ? "let b0 = (lane & 16u) != 0u; " : ""}${NV > 8 ? "let b1 = (lane & 8u) != 0u; " : ""}let b2 = (lane & 4u) != 0u; let b3 = (lane & 2u) != 0u; let b4 = (lane & 1u) != 0u;`;
		const emitReduceR1 = (j: number, lines: string[]) => {
			const p0 = `pd0_${j}`;
			const p1 = group > 1 ? `pd1_${j}` : "0.0";
			const p2 = group > 2 ? `pd2_${j}` : "0.0";
			const p3 = group > 3 ? `pd3_${j}` : "0.0";
			if (NV <= 16) {
				lines.push(`\t\t\tlet r0a_${j} = ${p0} + subgroupShuffleXor(${p0}, 16u);`);
				if (NV <= 8) {
					lines.push(`\t\t\tlet r1_${j} = r0a_${j} + subgroupShuffleXor(r0a_${j}, 8u);`);
				} else {
					lines.push(`\t\t\tlet r0b_${j} = ${p1} + subgroupShuffleXor(${p1}, 16u);`);
					lines.push(`\t\t\tlet r1_${j} = select(r0a_${j}, r0b_${j}, b1) + subgroupShuffleXor(select(r0b_${j}, r0a_${j}, b1), 8u);`);
				}
			} else {
				lines.push(`\t\t\tlet r0a_${j} = select(${p0}, ${p2}, b0) + subgroupShuffleXor(select(${p2}, ${p0}, b0), 16u);`);
				if (group === 3) {
					lines.push(`\t\t\tlet r0b_${j} = select(${p1} + subgroupShuffleXor(${p1}, 16u), 0.0, b0);`);
				} else {
					lines.push(`\t\t\tlet r0b_${j} = select(${p1}, ${p3}, b0) + subgroupShuffleXor(select(${p3}, ${p1}, b0), 16u);`);
				}
				lines.push(`\t\t\tlet r1_${j} = select(r0a_${j}, r0b_${j}, b1) + subgroupShuffleXor(select(r0b_${j}, r0a_${j}, b1), 8u);`);
			}
		};

		if (registerForm) {
			const emitRegBlk = (withBias: boolean, interior: boolean) => {
				const lines: string[] = [
					`\t\t\tlet baseSp = select(bs, bs % p.ring, p.ring > 0u);`,
					`\t\t\tlet noWrap = p.ring == 0u || (p.ring - baseSp >= ${BLK}u);`,
					`\t\t\t${bFlags}`,
				];
				const emitRegR1 = (j: number) => {
					lines.push(
						`\t\t\tlet tp${j} = ${interior ? `bs + ${j}u` : `min(bs + ${j}u, t1 - 1u)`};`,
						`\t\t\tlet sp${j} = select(select(tp${j}, tp${j} % p.ring, p.ring > 0u), baseSp + ${interior ? `${j}u` : `(tp${j} - bs)`}, noWrap);`,
						`\t\t\tlet hs${j} = ((sp${j} >> 3u) * p.kvHeads + h) * 8u + (sp${j} & 7u);`,
						`\t\t\tlet mt${j} = KVMeta[hs${j}];`,
						`\t\t\tlet kSb${j} = unpack2x16float(select(mt${j}.x, mt${j}.y, grp1));`,
						`\t\t\tlet bw${j} = hs${j} * ${KV35_DATA_WORDS_PER_SLOT}u + wordInQuad;`,
						`\t\t\tlet kLo${j} = (KVData[bw${j}] >> byteShift) & 0xffu;`,
						`\t\t\tlet hi${j} = (KVData[bw${j} + 16u] >> byteShift) & 0xffu;`,
						`\t\t\tlet kr${j} = fma(decode3bit4(kLo${j}, hi${j} & 15u), vec4<f32>(kSb${j}.x * INV7), vec4<f32>(kSb${j}.y));`,
					);
					if (withBias) {
						lines.push(
							`\t\t\tvar rb${j} = 0.0;`,
							`\t\t\t{ let dist${j} = qPos - tp${j}; if (dist${j} < p.relExtent && (p.window == 0u || dist${j} < p.window) && lane < ${D_REL}u) { rb${j} = RelTable[dist${j} * ${D_REL}u + lane]; } }`,
						);
						for (const g of GS) lines.push(`\t\t\tlet pd${g}_${j} = dot(q${g}, kr${j}) + rq${g} * rb${j};`);
					} else {
						for (const g of GS) lines.push(`\t\t\tlet pd${g}_${j} = dot(q${g}, kr${j});`);
					}
					emitReduceR1(j, lines);
				};
				const emitRegR2 = (k: number) => {
					emitRegR1(k);
					emitRegR1(k + 4);
					lines.push(`\t\t\tlet r2_${k} = select(r1_${k}, r1_${k + 4}, b2) + subgroupShuffleXor(select(r1_${k + 4}, r1_${k}, b2), 4u);`);
				};
				emitRegR2(0);
				emitRegR2(2);
				lines.push(`\t\t\tlet r3_0 = select(r2_0, r2_2, b3) + subgroupShuffleXor(select(r2_2, r2_0, b3), 2u);`);
				emitRegR2(1);
				emitRegR2(3);
				lines.push(`\t\t\tlet r3_1 = select(r2_1, r2_3, b3) + subgroupShuffleXor(select(r2_3, r2_1, b3), 2u);`);
				lines.push(`\t\t\tlet r4_0 = select(r3_0, r3_1, b4) + subgroupShuffleXor(select(r3_1, r3_0, b4), 1u);`);
				lines.push(
					interior
						? `\t\t\tlet valid = lane < ${NV}u;`
						: `\t\t\tlet posLane = min(bs + jj, t1 - 1u);\n\t\t\tlet valid = lane < ${NV}u && (bs + jj) < t1 && (p.window == 0u || (qPos - posLane) < p.window);`,
				);
				lines.push(`\t\t\tlet s = select(-1e30, r4_0, valid);`);
				lines.push(`\t\t\tvar bm = s; bm = max(bm, subgroupShuffleXor(bm, 1u)); bm = max(bm, subgroupShuffleXor(bm, 2u)); bm = max(bm, subgroupShuffleXor(bm, 4u));`);
				for (const g of GS) lines.push(`\t\t\tlet mn${g} = max(m${g}, subgroupShuffle(bm, ${g * BLK}u)); let corr${g} = exp2(m${g} - mn${g});`);
				lines.push(`\t\t\tvar mnLane = mn0;`);
				for (const g of GS.slice(1)) lines.push(`\t\t\tmnLane = select(mnLane, mn${g}, gg == ${g}u);`);
				lines.push(`\t\t\tlet w = select(0.0, exp2(s - mnLane), valid);`);
				for (const g of GS) lines.push(`\t\t\to${g} = o${g} * corr${g}; l${g} = l${g} * corr${g}; m${g} = mn${g};`);
				for (const j of J) {
					lines.push(
						`\t\t\t{ let vSb = unpack2x16float(select(mt${j}.z, mt${j}.w, grp1)); let vLo = (KVData[bw${j} + 8u] >> byteShift) & 0xffu; let vr = fma(decode3bit4(vLo, hi${j} >> 4u), vec4<f32>(vSb.x * INV7), vec4<f32>(vSb.y)); ${GS.map((g) => `{ let wj = subgroupShuffle(w, ${g * BLK + j}u); o${g} = o${g} + wj * vr; l${g} = l${g} + wj; }`).join(" ")} }`,
					);
				}
				return lines.join("\n");
			};
			return /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
const LOG2E: f32 = ${LOG2E};
const INV7: f32 = 0.14285714285714285;
${KV35_TREE_ATTN_PARAMS_WGSL}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;
@group(0) @binding(9) var<uniform> treeMeta: TreeMetaUniform;

fn decode3bit4(loByte: u32, hiNib: u32) -> vec4<f32> {
	let c0 = (loByte & 3u) | ((hiNib & 1u) << 2u);
	let c1 = ((loByte >> 2u) & 3u) | ((hiNib & 2u) << 1u);
	let c2 = ((loByte >> 4u) & 3u) | (hiNib & 4u);
	let c3 = ((loByte >> 6u) & 3u) | ((hiNib & 8u) >> 1u);
	return vec4<f32>(f32(c0), f32(c1), f32(c2), f32(c3));
}

@compute @workgroup_size(32, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(subgroup_invocation_id) lane: u32,
) {
	let h = wg.x;
	let c = wg.y;
	let tok = wg.z;
	if (p.numQueries == 0u || p.numQueries > 8u || treeMeta.m2.x != p.numQueries || h >= p.kvHeads || tok >= p.numQueries) { return; }
	if (p.chunks < 2u || c >= p.chunks - 1u || p.chunkSize == 0u || p.basePos == 0u || p.basePos > 0xfffffff7u) { return; }
	if (p.ring > 0u && (p.ring < 8u || (p.ring % 8u) != 0u || p.ring < p.window || p.ring < p.basePos - p.start)) { return; }
	let numH = p.kvHeads * ${group}u;
	let grp1 = lane >= 16u;
	let wordInQuad = lane >> 2u;
	let byteShift = (lane & 3u) * 8u;
	let qDepth = (treeMetaWord(treeMeta, tok) >> 20u) & 7u;
	let qPos = p.basePos + qDepth;
	let qScale2 = p.scale * LOG2E;
${GS.map(
	(g) => `	let qRow_${g} = tok * numH + h * ${group}u + ${g}u;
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
		let chunkHasBias = p.relExtent > 0u && (qPos - (t1 - 1u)) < p.relExtent;
		let isInterior = !chunkHasBias && (((t1 - t0) & ${BLK - 1}u) == 0u) && (p.window == 0u || (qPos - t0) < p.window);
		if (isInterior) {
			for (var bs = t0; bs < t1; bs += ${BLK}u) {
${emitRegBlk(false, true)}
			}
		} else {
			for (var bs = t0; bs < t1; bs += ${BLK}u) {
				let lastPos = min(bs + ${BLK - 1}u, t1 - 1u);
				if (!chunkHasBias || (qPos - lastPos) >= p.relExtent) {
${emitRegBlk(false, false)}
				} else {
${emitRegBlk(true, false)}
				}
			}
		}
	}
${GS.map(
	(g) => `	{
		let outRow = (tok * numH + h * ${group}u + ${g}u) * p.chunks + c;
		Po[outRow * 32u + lane] = o${g};
		if (lane == 0u) { Pm[outRow] = m${g}; Pl[outRow] = l${g}; }
	}`,
).join("\n")}
}`;
		}

		// Shared-KV form with fixed 32-lane subgroups (workgroup storage = 8,192 B: kT[256] + vT[256]).
		const loadSharedFsg = (interior: boolean) => `			let baseSp = select(bs, bs % p.ring, p.ring > 0u);
			let noWrap = p.ring == 0u || (p.ring - baseSp >= ${BLK}u);
			for (var j = sg; j < ${BLK}u; j += NQ) {
				let tp = ${interior ? "bs + j" : "min(bs + j, t1 - 1u)"};
				let sp = select(select(tp, tp % p.ring, p.ring > 0u), baseSp + ${interior ? "j" : "(tp - bs)"}, noWrap);
				let hs = ((sp >> 3u) * p.kvHeads + h) * 8u + (sp & 7u);
				let mt = KVMeta[hs];
				let kSb = unpack2x16float(select(mt.x, mt.y, grp1));
				let vSb = unpack2x16float(select(mt.z, mt.w, grp1));
				let bw = hs * ${KV35_DATA_WORDS_PER_SLOT}u + wordInQuad;
				let kLo = (KVData[bw] >> byteShift) & 0xffu;
				let vLo = (KVData[bw + 8u] >> byteShift) & 0xffu;
				let hi = (KVData[bw + 16u] >> byteShift) & 0xffu;
				kT[j * 32u + lane] = fma(decode3bit4(kLo, hi & 15u), vec4<f32>(kSb.x * INV7), vec4<f32>(kSb.y));
				vT[j * 32u + lane] = fma(decode3bit4(vLo, hi >> 4u), vec4<f32>(vSb.x * INV7), vec4<f32>(vSb.y));
			}
			workgroupBarrier();`;

		const emitSharedFsgBlock = (withBias: boolean, fullValid: boolean) => {
			const lines: string[] = [`\t\t\t${bFlags}`];
			for (const j of J) {
				lines.push(`\t\t\tlet k${j} = kT[${j * 32}u + lane];`);
				if (withBias) {
					lines.push(
						`\t\t\tvar rb${j} = 0.0;`,
						`\t\t\t{ let tj${j} = min(bs + ${j}u, t1 - 1u); let dist${j} = qPos - tj${j}; if (dist${j} < p.relExtent && (p.window == 0u || dist${j} < p.window) && lane < ${D_REL}u) { rb${j} = RelTable[dist${j} * ${D_REL}u + lane]; } }`,
					);
					for (const g of GS) lines.push(`\t\t\tlet pd${g}_${j} = dot(q${g}, k${j}) + rq${g} * rb${j};`);
				} else {
					for (const g of GS) lines.push(`\t\t\tlet pd${g}_${j} = dot(q${g}, k${j});`);
				}
				emitReduceR1(j, lines);
			}
			for (let k = 0; k < 4; k++) {
				lines.push(`\t\t\tlet r2_${k} = select(r1_${k}, r1_${k + 4}, b2) + subgroupShuffleXor(select(r1_${k + 4}, r1_${k}, b2), 4u);`);
			}
			lines.push(`\t\t\tlet r3_0 = select(r2_0, r2_2, b3) + subgroupShuffleXor(select(r2_2, r2_0, b3), 2u);`);
			lines.push(`\t\t\tlet r3_1 = select(r2_1, r2_3, b3) + subgroupShuffleXor(select(r2_3, r2_1, b3), 2u);`);
			lines.push(`\t\t\tlet r4_0 = select(r3_0, r3_1, b4) + subgroupShuffleXor(select(r3_1, r3_0, b4), 1u);`);
			lines.push(
				fullValid
					? `\t\t\tlet valid = lane < ${NV}u;`
					: `\t\t\tlet posLane = min(bs + jj, t1 - 1u);\n\t\t\tlet valid = lane < ${NV}u && (bs + jj) < t1 && (p.window == 0u || (qPos - posLane) < p.window);`,
			);
			lines.push(`\t\t\tlet s = select(-1e30, r4_0, valid);`);
			lines.push(`\t\t\tvar bm = s; bm = max(bm, subgroupShuffleXor(bm, 1u)); bm = max(bm, subgroupShuffleXor(bm, 2u)); bm = max(bm, subgroupShuffleXor(bm, 4u));`);
			for (const g of GS) lines.push(`\t\t\tlet mn${g} = max(m${g}, subgroupShuffle(bm, ${g * BLK}u)); let corr${g} = exp2(m${g} - mn${g});`);
			lines.push(`\t\t\tvar mnLane = mn0;`);
			for (const g of GS.slice(1)) lines.push(`\t\t\tmnLane = select(mnLane, mn${g}, gg == ${g}u);`);
			lines.push(`\t\t\tlet w = select(0.0, exp2(s - mnLane), valid);`);
			for (const g of GS) lines.push(`\t\t\to${g} = o${g} * corr${g}; l${g} = l${g} * corr${g};`);
			if (group === 1) {
				for (const j of J) lines.push(`\t\t\t{ let wj = subgroupShuffle(w, ${j}u); o0 = o0 + wj * vT[${j * 32}u + lane]; l0 = l0 + wj; }`);
			} else {
				for (const j of J) {
					lines.push(`\t\t\t{ let vj = vT[${j * 32}u + lane]; ${GS.map((g) => `{ let wj = subgroupShuffle(w, ${g * BLK + j}u); o${g} = o${g} + wj * vj; l${g} = l${g} + wj; }`).join(" ")} }`);
				}
			}
			for (const g of GS) lines.push(`\t\t\tm${g} = mn${g};`);
			return lines.join("\n");
		};

		return /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
const LOG2E: f32 = ${LOG2E};
const INV7: f32 = 0.14285714285714285;
const NQ: u32 = ${queries}u;
${KV35_TREE_ATTN_PARAMS_WGSL}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;
@group(0) @binding(9) var<uniform> treeMeta: TreeMetaUniform;
var<workgroup> kT: array<vec4<f32>, ${BLK * 32}>;
var<workgroup> vT: array<vec4<f32>, ${BLK * 32}>;

fn decode3bit4(loByte: u32, hiNib: u32) -> vec4<f32> {
	let c0 = (loByte & 3u) | ((hiNib & 1u) << 2u);
	let c1 = ((loByte >> 2u) & 3u) | ((hiNib & 2u) << 1u);
	let c2 = ((loByte >> 4u) & 3u) | (hiNib & 4u);
	let c3 = ((loByte >> 6u) & 3u) | ((hiNib & 8u) >> 1u);
	return vec4<f32>(f32(c0), f32(c1), f32(c2), f32(c3));
}

@compute @workgroup_size(${32 * queries}, 1, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(subgroup_invocation_id) lane: u32,
	@builtin(subgroup_id) sg: u32,
) {
	let h = wg.x;
	let c = wg.y;
	if (p.numQueries == 0u || p.numQueries > 8u || treeMeta.m2.x != p.numQueries || h >= p.kvHeads) { return; }
	if (p.chunks < 2u || c >= p.chunks - 1u || p.chunkSize == 0u || p.basePos == 0u || p.basePos > 0xfffffff7u) { return; }
	if (p.ring > 0u && (p.ring < 8u || (p.ring % 8u) != 0u || p.ring < p.window || p.ring < p.basePos - p.start)) { return; }
	let tok = wg.z * NQ + sg;
	let qLive = tok < p.numQueries;
	let tokC = min(tok, p.numQueries - 1u);
	let numH = p.kvHeads * ${group}u;
	let grp1 = lane >= 16u;
	let wordInQuad = lane >> 2u;
	let byteShift = (lane & 3u) * 8u;
	let qDepth = (treeMetaWord(treeMeta, tokC) >> 20u) & 7u;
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
		let chunkHasBias = p.relExtent > 0u && (p.basePos - (t1 - 1u)) < p.relExtent;
		let allLive = (p.numQueries / NQ) > wg.z;
		let fullInterior = !chunkHasBias && allLive && (((t1 - t0) & ${BLK - 1}u) == 0u) && (p.window == 0u || (p.basePos + 7u - t0) < p.window);
		if (fullInterior) {
			for (var bs = t0; bs < t1; bs += ${BLK}u) {
${loadSharedFsg(true)}
${emitSharedFsgBlock(false, true)}
				workgroupBarrier();
			}
		} else {
			for (var bs = t0; bs < t1; bs += ${BLK}u) {
${loadSharedFsg(false)}
				if (qLive) {
					let lastPos = min(bs + ${BLK - 1}u, t1 - 1u);
					if (!chunkHasBias || (qPos - lastPos) >= p.relExtent) {
${emitSharedFsgBlock(false, false)}
					} else {
${emitSharedFsgBlock(true, false)}
					}
				}
				workgroupBarrier();
			}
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

	// 31-shuffle butterfly reduce-scatter: lane L ends with the 32-lane sum for (g = L >> 3, j = L & 7).
	// When NV <= half (G=2 -> step 0, G=1 -> steps 0..1), the upper half is identically 0 and lanes >= NV are masked
	// out by `valid`, so `lo + subgroupShuffleXor(lo, mask)` yields the bit-exact same sum on lanes 0..NV-1 without selects.
	const rs: string[] = [];
	let cur = Array.from({ length: 32 }, (_, i) => (i < NV ? `pd${i}` : "0.0"));
	[16, 8, 4, 2, 1].forEach((mask, step) => {
		const half = cur.length / 2;
		if (!registerForm && NV <= half) {
			cur = Array.from({ length: half }, (_, k) => {
				const lo = cur[k]!;
				if (lo === "0.0") return "0.0";
				const name = `r${step}_${k}`;
				rs.push(`\t\t\tlet ${name} = ${lo} + subgroupShuffleXor(${lo}, ${mask}u);`);
				return name;
			});
		} else {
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
		}
	});

	const decode = (tp: string, sfx: string, kDst: (e: string) => string, vDst: (e: string) => string, spExpr?: string) => `
			let sp${sfx} = ${spExpr ?? `select(${tp}, ${tp} % p.ring, p.ring > 0u)`};
			let hs${sfx} = ((sp${sfx} >> 3u) * p.kvHeads + h) * 8u + (sp${sfx} & 7u);
			let mt${sfx} = KVMeta[hs${sfx}];
			let kSb${sfx} = unpack2x16float(select(mt${sfx}.x, mt${sfx}.y, grp1));
			let vSb${sfx} = unpack2x16float(select(mt${sfx}.z, mt${sfx}.w, grp1));
			let bw${sfx} = hs${sfx} * ${KV35_DATA_WORDS_PER_SLOT}u + wordInQuad;
			let kLo${sfx} = (KVData[bw${sfx}] >> byteShift) & 0xffu;
			let vLo${sfx} = (KVData[bw${sfx} + 8u] >> byteShift) & 0xffu;
			let hi${sfx} = (KVData[bw${sfx} + 16u] >> byteShift) & 0xffu;
			${kDst(`fma(decode3bit4(kLo${sfx}, hi${sfx} & 15u), vec4<f32>(kSb${sfx}.x * INV7), vec4<f32>(kSb${sfx}.y))`)}
			${vDst(`fma(decode3bit4(vLo${sfx}, hi${sfx} >> 4u), vec4<f32>(vSb${sfx}.x * INV7), vec4<f32>(vSb${sfx}.y))`)}`;

	const loadShared = (interior: boolean) => `			let baseSp = select(bs, bs % p.ring, p.ring > 0u);
			let noWrap = p.ring == 0u || (p.ring - baseSp >= ${BLK}u);
			for (var j = sg; j < ${BLK}u; j += NQ) {
				let tp = ${interior ? "bs + j" : "min(bs + j, t1 - 1u)"};${decode(
					"tp",
					"",
					(e) => `kT[j * 32u + lane] = ${e};`,
					(e) => `vT[j * 32u + lane] = ${e};`,
					`select(select(tp, tp % p.ring, p.ring > 0u), baseSp + ${interior ? "j" : "(tp - bs)"}, noWrap)`,
				)}
			}
			workgroupBarrier();`;

	const loadReg = J.map(
		(j) =>
			`			let tp${j} = min(bs + ${j}u, t1 - 1u);${decode(`tp${j}`, `${j}`, (e) => `let kr${j} = ${e};`, (e) => `let vr${j} = ${e};`)}`,
	).join("\n");

	const kOf = (j: number) => (registerForm ? `kr${j}` : `kT[${j * 32}u + lane]`);
	const vOf = (j: number) => (registerForm ? `vr${j}` : `vT[${j * 32}u + lane]`);

	const emitSharedBlock = (withBias: boolean, fullValid: boolean) => `
${J.map(
	(j) => `			let k${j} = ${kOf(j)};` + (withBias ? `
			var rb${j} = 0.0;
			{
				let tj${j} = min(bs + ${j}u, t1 - 1u);
				let dist${j} = qPos - tj${j};
				if (dist${j} < p.relExtent && (p.window == 0u || dist${j} < p.window) && lane < ${D_REL}u) {
					rb${j} = RelTable[dist${j} * ${D_REL}u + lane];
				}
			}
${GS.map((g) => `			let pd${g * BLK + j} = dot(q${g}, k${j}) + rq${g} * rb${j};`).join("\n")}` : `
${GS.map((g) => `			let pd${g * BLK + j} = dot(q${g}, k${j});`).join("\n")}`),
).join("\n")}
${rs.join("\n")}
			${fullValid
				? `let valid = lane < ${NV}u;`
				: `let posLane = min(bs + jj, t1 - 1u);\n\t\t\tlet valid = lane < ${NV}u && (bs + jj) < t1 && (p.window == 0u || (qPos - posLane) < p.window);`}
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
			l${g} = l${g} * corr${g};`,
).join("\n")}
${group === 1
	? J.map((j) => `			{ let wj = subgroupShuffle(w, ${j}u); o0 = o0 + wj * ${vOf(j)}; l0 = l0 + wj; }`).join("\n")
	: J.map((j) => `			{ let vj = ${vOf(j)}; ${GS.map((g) => `{ let wj = subgroupShuffle(w, ${g * BLK + j}u); o${g} = o${g} + wj * vj; l${g} = l${g} + wj; }`).join(" ")} }`).join("\n")}
${GS.map((g) => `			m${g} = mn${g};`).join("\n")}`;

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

	const dotsOf = (src: string) => {
		const marker = rs[0];
		if (!marker) throw new Error("kv35 tree shared: missing reduce-scatter");
		const at = src.indexOf(marker);
		if (at < 0) throw new Error("kv35 tree shared: reduce-scatter not in block");
		return src.slice(0, at).replace(/\s*$/, "");
	};
	const nestBlock = (body: string) => body.split("\n").map((line) => (line.length ? `\t${line}` : line)).join("\n");
	// Workgroup tree over local lanes. Barriers stay outside non-uniform query checks.
	const emitWgTail = (validExpr: string) => {
		const lines: string[] = ["\t\t\tvar s = 0.0;"];
		for (let i = 0; i < NV; i++) {
			lines.push(
				`\t\t\trs[sg * 32u + lane] = pd${i};`,
				`\t\t\tworkgroupBarrier();`,
				`\t\t\tif (lane < 16u) { rs[sg * 32u + lane] += rs[sg * 32u + lane + 16u]; }`,
				`\t\t\tworkgroupBarrier();`,
				`\t\t\tif (lane < 8u) { rs[sg * 32u + lane] += rs[sg * 32u + lane + 8u]; }`,
				`\t\t\tworkgroupBarrier();`,
				`\t\t\tif (lane < 4u) { rs[sg * 32u + lane] += rs[sg * 32u + lane + 4u]; }`,
				`\t\t\tworkgroupBarrier();`,
				`\t\t\tif (lane < 2u) { rs[sg * 32u + lane] += rs[sg * 32u + lane + 2u]; }`,
				`\t\t\tworkgroupBarrier();`,
				`\t\t\tif (lane == 0u) { rs[sg * 32u] += rs[sg * 32u + 1u]; }`,
				`\t\t\tworkgroupBarrier();`,
				`\t\t\ts = select(s, rs[sg * 32u], lane == ${i}u);`,
				`\t\t\tworkgroupBarrier();`,
			);
		}
		lines.push(
			`\t\t\tlet sOut = select(-1e30, s, ${validExpr});`,
			`\t\t\trs[sg * 32u + lane] = sOut;`,
			`\t\t\tworkgroupBarrier();`,
			`\t\t\tif ((lane & 7u) < 4u) { rs[sg * 32u + lane] = max(rs[sg * 32u + lane], rs[sg * 32u + lane + 4u]); }`,
			`\t\t\tworkgroupBarrier();`,
			`\t\t\tif ((lane & 7u) < 2u) { rs[sg * 32u + lane] = max(rs[sg * 32u + lane], rs[sg * 32u + lane + 2u]); }`,
			`\t\t\tworkgroupBarrier();`,
			`\t\t\tif ((lane & 7u) == 0u) { rs[sg * 32u + lane] = max(rs[sg * 32u + lane], rs[sg * 32u + lane + 1u]); }`,
			`\t\t\tworkgroupBarrier();`,
		);
		for (const g of GS) {
			lines.push(`\t\t\tlet mn${g} = max(m${g}, rs[sg * 32u + ${g * BLK}u]);`);
			lines.push(`\t\t\tlet corr${g} = exp2(m${g} - mn${g});`);
		}
		lines.push(`\t\t\tvar mnLane = mn0;`);
		for (const g of GS.slice(1)) lines.push(`\t\t\tmnLane = select(mnLane, mn${g}, gg == ${g}u);`);
		lines.push(`\t\t\tlet w = select(0.0, exp2(sOut - mnLane), ${validExpr});`);
		for (const g of GS) {
			lines.push(`\t\t\to${g} = o${g} * corr${g};`);
			lines.push(`\t\t\tl${g} = l${g} * corr${g};`);
		}
		// Every lane must finish reading the octet maxima before the same slots hold weights.
		lines.push(`\t\t\tworkgroupBarrier();`, `\t\t\trs[sg * 32u + lane] = w;`, `\t\t\tworkgroupBarrier();`);
		if (group === 1) {
			for (const j of J) lines.push(`\t\t\t{ let wj = rs[sg * 32u + ${j}u]; o0 = o0 + wj * ${vOf(j)}; l0 = l0 + wj; }`);
		} else {
			for (const j of J) {
				const parts = GS.map((g) => `{ let wj = rs[sg * 32u + ${g * BLK + j}u]; o${g} = o${g} + wj * vj; l${g} = l${g} + wj; }`).join(" ");
				lines.push(`\t\t\t{ let vj = ${vOf(j)}; ${parts} }`);
			}
		}
		for (const g of GS) lines.push(`\t\t\tm${g} = mn${g};`);
		// The shared form already has a barrier at the loop tail.
		if (registerForm) lines.push(`\t\t\tworkgroupBarrier();`);
		return lines.join("\n");
	};
	const regDots = dotsOf(block);
	const plainDots = dotsOf(emitSharedBlock(false, true));
	const biasDots = dotsOf(emitSharedBlock(true, false));
	const tailFull = emitWgTail(`lane < ${NV}u`);
	const tailReg = emitWgTail(`lane < ${NV}u && (bs + jj) < t1 && (p.window == 0u || (qPos - min(bs + jj, t1 - 1u)) < p.window)`);
	const tailMasked = emitWgTail(`qLive && lane < ${NV}u && (bs + jj) < t1 && (p.window == 0u || (qPos - min(bs + jj, t1 - 1u)) < p.window)`);

	return /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
const LOG2E: f32 = ${LOG2E};
const INV7: f32 = 0.14285714285714285;
const NQ: u32 = ${queries}u;
${KV35_TREE_ATTN_PARAMS_WGSL}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;
@group(0) @binding(9) var<uniform> treeMeta: TreeMetaUniform;
${registerForm ? "" : `var<workgroup> kT: array<vec4<f32>, ${BLK * 32}>;\nvar<workgroup> vT: array<vec4<f32>, ${BLK * 32}>;`}
${KV35_TREE_MAP_DECL}
var<workgroup> rs: array<f32, ${queries * 32}>;

fn decode3bit4(loByte: u32, hiNib: u32) -> vec4<f32> {
	let c0 = (loByte & 3u) | ((hiNib & 1u) << 2u);
	let c1 = ((loByte >> 2u) & 3u) | ((hiNib & 2u) << 1u);
	let c2 = ((loByte >> 4u) & 3u) | (hiNib & 4u);
	let c3 = ((loByte >> 6u) & 3u) | ((hiNib & 8u) >> 1u);
	return vec4<f32>(f32(c0), f32(c1), f32(c2), f32(c3));
}

@compute @workgroup_size(${32 * queries})
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sg_lane: u32,
	@builtin(subgroup_size) sg_size: u32,
	@builtin(subgroup_id) sg_id: u32,
) {
	let h = wg.x;
	let c = wg.y;
	if (p.numQueries == 0u || p.numQueries > 8u || treeMeta.m2.x != p.numQueries || h >= p.kvHeads) { return; }
	if (p.chunks < 2u || c >= p.chunks - 1u || p.chunkSize == 0u || p.basePos == 0u || p.basePos > 0xfffffff7u) { return; }
	if (p.ring > 0u && (p.ring < 8u || (p.ring % 8u) != 0u || p.ring < p.window || p.ring < p.basePos - p.start)) { return; }
${kv35TreeMapVote("lid.x")}	let lane = lid.x % 32u;
	let sg = ${registerForm ? "0u" : "lid.x / 32u"};
	let tok = wg.z * NQ + sg;
	let qLive = tok < p.numQueries;
	let tokC = min(tok, p.numQueries - 1u);
	let numH = p.kvHeads * ${group}u;
	let grp1 = lane >= 16u;
	let wordInQuad = lane >> 2u;
	let byteShift = (lane & 3u) * 8u;
	let qDepth = (treeMetaWord(treeMeta, tokC) >> 20u) & 7u;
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
${registerForm
	? `		for (var bs = t0; bs < t1; bs += ${BLK}u) {
			if (qLive) {
				if (kv35_mapped) {
${nestBlock(block)}
				} else {
${nestBlock(regDots)}
${nestBlock(tailReg)}
				}
			}
		}`
	: `		let chunkHasBias = p.relExtent > 0u && (p.basePos - (t1 - 1u)) < p.relExtent;
		let allLive = (p.numQueries / NQ) > wg.z;
		let fullInterior = !chunkHasBias && allLive && (((t1 - t0) & ${BLK - 1}u) == 0u) && (p.window == 0u || (p.basePos + 7u - t0) < p.window);
		if (fullInterior) {
			for (var bs = t0; bs < t1; bs += ${BLK}u) {
${loadShared(true)}
				if (kv35_mapped) {
${nestBlock(emitSharedBlock(false, true))}
				} else {
${nestBlock(plainDots)}
${nestBlock(tailFull)}
				}
				workgroupBarrier();
			}
		} else {
			for (var bs = t0; bs < t1; bs += ${BLK}u) {
${loadShared(false)}
				if (kv35_mapped) {
					if (qLive) {
						let lastPos = min(bs + ${BLK - 1}u, t1 - 1u);
						if (!chunkHasBias || (qPos - lastPos) >= p.relExtent) {
${nestBlock(emitSharedBlock(false, false))}
						} else {
${nestBlock(emitSharedBlock(true, false))}
						}
					}
				} else {
${nestBlock(biasDots)}
${nestBlock(tailMasked)}
				}
				workgroupBarrier();
			}
		}`}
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
 * 3. Tree Ancestor-Masked Staged KV35 Candidate Partial (`j in [0, W)`).
 *    Reads contiguous staged KV35 rows `StagedData[j * kvHeads + kvH]` / `StagedMeta[j * kvHeads + kvH]`
 *    only when `(ancestorsMask(tok) & (1u << j)) != 0u`, with `dist = depth(tok) - depth(j)`.
 *    Writes chunk index `c = p.chunks - 1` (works when basePos == 0 too!).
 *    Storage buffers: 8. Uniform buffers: 2 (`p` + `treeMeta`). Dispatch: (numHeads, W, 1), @workgroup_size(32).
 */
export function inklingTreeStagedPartialKv35WGSL(group: number, useSubgroups = true, fixedSubgroups32 = false): string {
	assertIntRange(group, 1, 8, "group");
	if (typeof fixedSubgroups32 !== "boolean") throw new RangeError("fixedSubgroups32 must be a boolean");
	if (fixedSubgroups32 && !useSubgroups) throw new RangeError("fixedSubgroups32 requires useSubgroups === true");
	const sgHeader = useSubgroups ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const laneSumFn = `var<workgroup> wgRed: array<f32, 32>;
fn laneSum(lane: u32, val: f32) -> f32 {
	wgRed[lane] = val;
	workgroupBarrier();
	if (lane < 16u) { wgRed[lane] += wgRed[lane + 16u]; } workgroupBarrier();
	if (lane < 8u) { wgRed[lane] += wgRed[lane + 8u]; } workgroupBarrier();
	if (lane < 4u) { wgRed[lane] += wgRed[lane + 4u]; } workgroupBarrier();
	if (lane < 2u) { wgRed[lane] += wgRed[lane + 2u]; } workgroupBarrier();
	if (lane == 0u) { wgRed[0] += wgRed[1]; } workgroupBarrier();
	let total = wgRed[0];
	workgroupBarrier();
	return total;
}`;
	const wgRedDecl = fixedSubgroups32 ? "" : useSubgroups ? `${laneSumFn}\n${KV35_TREE_MAP_DECL}` : laneSumFn;
	const stagedMainArgs = fixedSubgroups32
		? `@builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32`
		: `@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? KV35_TREE_SG_PARAMS : ""}`;
	const stagedLaneInit = fixedSubgroups32 ? "" : `\tlet lane = lid.x;\n${useSubgroups ? kv35TreeMapVote("lane") : ""}`;

	return /* wgsl */ `${sgHeader}const LOG2E: f32 = ${LOG2E};
const INV7: f32 = 0.14285714285714285;
${KV35_TREE_ATTN_PARAMS_WGSL}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> StagedData: array<u32>;
@group(0) @binding(3) var<storage, read> StagedMeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;
@group(0) @binding(9) var<uniform> treeMeta: TreeMetaUniform;
${wgRedDecl}

fn decode3bit4(loByte: u32, hiNib: u32) -> vec4<f32> {
	let c0 = (loByte & 3u) | ((hiNib & 1u) << 2u);
	let c1 = ((loByte >> 2u) & 3u) | ((hiNib & 2u) << 1u);
	let c2 = ((loByte >> 4u) & 3u) | (hiNib & 4u);
	let c3 = ((loByte >> 6u) & 3u) | ((hiNib & 8u) >> 1u);
	return vec4<f32>(f32(c0), f32(c1), f32(c2), f32(c3));
}

@compute @workgroup_size(32, 1, 1)
fn main(${stagedMainArgs}) {
	let head = wg.x;
	let tok = wg.y;
	let numH = p.kvHeads * ${group}u;
	if (p.numQueries == 0u || p.numQueries > 8u || p.chunks == 0u || treeMeta.m2.x != p.numQueries || head >= numH || tok >= p.numQueries) {
		return;
	}
${stagedLaneInit}	let kvH = head / ${group}u;
	let grp1 = lane >= 16u;
	let wordInQuad = lane >> 2u;
	let byteShift = (lane & 3u) * 8u;
	let tokHead = tok * numH + head;
	let q = Q[tokHead * 32u + lane] * (p.scale * LOG2E);
	var rq = 0.0;
	if (lane < ${D_REL}u) { rq = R[tokHead * ${D_REL}u + lane] * LOG2E; }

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

		let hs = j * p.kvHeads + kvH;
		let kvMeta = StagedMeta[hs];
		let kSb = unpack2x16float(select(kvMeta.x, kvMeta.y, grp1));
		let vSb = unpack2x16float(select(kvMeta.z, kvMeta.w, grp1));
		let baseW = hs * ${KV35_DATA_WORDS_PER_SLOT}u + wordInQuad;
		let kLoB = (StagedData[baseW] >> byteShift) & 0xffu;
		let vLoB = (StagedData[baseW + 8u] >> byteShift) & 0xffu;
		let hiB = (StagedData[baseW + 16u] >> byteShift) & 0xffu;
		let k = fma(decode3bit4(kLoB, hiB & 15u), vec4<f32>(kSb.x * INV7), vec4<f32>(kSb.y));
		let v = fma(decode3bit4(vLoB, hiB >> 4u), vec4<f32>(vSb.x * INV7), vec4<f32>(vSb.y));

		var relTerm = 0.0;
		if (p.relExtent > 0u && dist < p.relExtent && lane < ${D_REL}u) {
			relTerm = rq * RelTable[dist * ${D_REL}u + lane];
		}
${fixedSubgroups32
			? `		let s = subgroupAdd(dot(q, k) + relTerm);`
			: useSubgroups
			? `		var s: f32;
		if (kv35_mapped) {
			s = subgroupAdd(dot(q, k) + relTerm);
		} else {
			s = laneSum(lane, dot(q, k) + relTerm);
		}`
			: `		let s = laneSum(lane, dot(q, k) + relTerm);`}
		let mNew = max(m, s);
		let corr = exp2(m - mNew);
		let e = exp2(s - mNew);
		l = l * corr + e;
		o = o * corr + e * v;
		m = mNew;
	}

	let outRow = tokHead * p.chunks + (p.chunks - 1u);
	Po[outRow * 32u + lane] = o;
	if (lane == 0u) { Pm[outRow] = m; Pl[outRow] = l; }
}`;
}

/**
 * 4. Batched Tree KV35 Split-K Combine + Single Inverse FWHT_128 + signV Unflip + Sigmoid Gate.
 *    Combines chunks 0..p.chunks-1 (committed + staged) for every (head, tok) in ONE dispatch.
 *    Storage buffers: 6. Uniform buffers: 2 (`p` + `treeMeta`). Dispatch: (numHeads, W, 1), @workgroup_size(32).
 */
export function inklingTreeCombineKv35WGSL(group: number, useSubgroups = true, fixedSubgroups32 = false): string {
	assertIntRange(group, 1, 8, "group");
	if (typeof fixedSubgroups32 !== "boolean") throw new RangeError("fixedSubgroups32 must be a boolean");
	if (fixedSubgroups32 && !useSubgroups) throw new RangeError("fixedSubgroups32 requires useSubgroups === true");
	const sgHeader = useSubgroups ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const wgDecl = fixedSubgroups32
		? ""
		: useSubgroups
		? `var<workgroup> wgFwht: array<vec4<f32>, 32>;\n${KV35_TREE_MAP_DECL}`
		: "var<workgroup> wgFwht: array<vec4<f32>, 32>;";
	const combineMainArgs = fixedSubgroups32
		? `@builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32`
		: `@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${useSubgroups ? KV35_TREE_SG_PARAMS : ""}`;
	const combineLaneInit = fixedSubgroups32 ? "" : `\tlet lane = lid.x;\n${useSubgroups ? kv35TreeMapVote("lane") : ""}`;
	return /* wgsl */ `${sgHeader}const LOG2E: f32 = ${LOG2E};
${KV35_TREE_ATTN_PARAMS_WGSL}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(1) var<storage, read> Pm: array<f32>;
@group(0) @binding(2) var<storage, read> Pl: array<f32>;
@group(0) @binding(3) var<storage, read> Po: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> Sinks: array<f32>;
@group(0) @binding(6) var<storage, read> Gate: array<vec4<f32>>;
@group(0) @binding(7) var<uniform> treeMeta: TreeMetaUniform;
${wgDecl}
${KV35_SIGN_FWHT_WGSL}

fn sigmoid4(x: vec4<f32>) -> vec4<f32> {
	let c = clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0));
	return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-c));
}

@compute @workgroup_size(32, 1, 1)
fn main(${combineMainArgs}) {
${combineLaneInit}	let head = wg.x;
	let tok = wg.y;
	let numH = p.kvHeads * ${group}u;
	if (p.numQueries == 0u || p.numQueries > 8u || p.chunks == 0u || treeMeta.m2.x != p.numQueries || head >= numH || tok >= p.numQueries) {
		return;
	}
	let qRow = tok * numH + head;
	let base = qRow * p.chunks;
	let useSink = (p.flags & 1u) != 0u;
	let useGate = (p.flags & 2u) != 0u;
	var sink2 = 0.0;
	if (useSink) { sink2 = Sinks[qRow] * LOG2E; }

	var M = select(-1e30, sink2, useSink);
	for (var c = 0u; c < p.chunks; c++) {
		M = max(M, Pm[base + c]);
	}
	var L = select(0.0, exp2(sink2 - M), useSink);
	var O = vec4<f32>(0.0);
	for (var c = 0u; c < p.chunks; c++) {
		let w = exp2(Pm[base + c] - M);
		L += w * Pl[base + c];
		O += w * Po[(base + c) * 32u + lane];
	}
	var res = O / L;
${fixedSubgroups32 ? emitFwht128("res", true) : useSubgroups ? emitFwht128Guarded("res") : emitFwht128("res", false)}
	res = res * signV(lane);
	if (useGate) {
		res = res * sigmoid4(Gate[qRow * 32u + lane]);
	}
	Out[qRow * 32u + lane] = res;
}`;
}

/**
 * 4b. Parallel 8-Subgroup Tree KV35 Split-K Combine + Inverse FWHT_128 + signV Unflip + Sigmoid Gate.
 *     Splits `p.chunks` across `subgroups` subgroups (identical bindings, params, and dispatch `(numHeads, W, 1)`
 *     as `inklingTreeCombineKv35WGSL`), eliminating the serial combine bottleneck for both `chunk = 32` short/medium
 *     contexts and long 32K–1M contexts. Requires exact 32-lane subgroups.
 */
export function inklingTreeCombineKv35ParallelWGSL(group: number, subgroups = 8): string {
	assertIntRange(group, 1, 8, "group");
	assertIntRange(subgroups, 1, 8, "subgroups");
	const S = subgroups;
	return /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
const LOG2E: f32 = ${LOG2E};
${KV35_TREE_ATTN_PARAMS_WGSL}
${TREE_META_UNIFORM_WGSL}
@group(0) @binding(1) var<storage, read> Pm: array<f32>;
@group(0) @binding(2) var<storage, read> Pl: array<f32>;
@group(0) @binding(3) var<storage, read> Po: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> Sinks: array<f32>;
@group(0) @binding(6) var<storage, read> Gate: array<vec4<f32>>;
@group(0) @binding(7) var<uniform> treeMeta: TreeMetaUniform;
var<workgroup> cm: array<f32, ${S}>;
var<workgroup> cl: array<f32, ${S}>;
var<workgroup> co: array<vec4<f32>, ${S * 32}>;
${KV35_SIGN_FWHT_WGSL}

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
	let tok = wg.y;
	let numH = p.kvHeads * ${group}u;
	if (p.numQueries == 0u || p.numQueries > 8u || p.chunks == 0u || treeMeta.m2.x != p.numQueries || head >= numH || tok >= p.numQueries) {
		return;
	}
	let qRow = tok * numH + head;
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
${emitFwht128("res", true)}
	res = res * signV(lane);
	if (useGate) {
		res = res * sigmoid4(Gate[qRow * 32u + lane]);
	}
	Out[qRow * 32u + lane] = res;
}`;
}

export interface InklingKv35TreePipelines {
	prep: GPUComputePipeline;
	prepSplit: GPUComputePipeline;
	committedPartial: GPUComputePipeline;
	/**
	 * Shared-decode tree committed-partials indexed by `W - 1` (`W = 1..8`; entry 0 uses register form).
	 * Null unless explicitly enabled, with exact 32-lane subgroups and group 1..4.
	 */
	sharedCommittedPartials: readonly GPUComputePipeline[] | null;
	stagedPartial: GPUComputePipeline;
	combine: GPUComputePipeline;
	/** 8-subgroup parallel split-K tree combine; null whenever `sharedCommittedPartials` is null. */
	parallelCombine: GPUComputePipeline | null;
	usesSubgroups: boolean;
	readonly usesFixedSubgroups32?: boolean;
}

export function deviceSupportsExactSg32(device: GPUDevice): boolean {
	if (!device.features.has("subgroups")) return false;
	const info = (device as unknown as { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).adapterInfo;
	return info !== undefined && info.subgroupMinSize === 32 && info.subgroupMaxSize === 32;
}

export function createInklingKv35TreePipelines(
	device: GPUDevice,
	group: number,
	opts: { subgroups?: number; useSubgroups?: boolean; shared?: boolean; fixedSubgroups32?: boolean } = {},
): InklingKv35TreePipelines {
	if (opts.fixedSubgroups32 !== undefined && typeof opts.fixedSubgroups32 !== "boolean") {
		throw new RangeError("fixedSubgroups32 must be a boolean");
	}
	const hasSgId = kv35TreeSubgroupIdPresent();
	const useSg = opts.useSubgroups === false ? false : deviceSupportsExactSg32(device) && hasSgId;
	const withShared =
		opts.shared === true && useSg && hasSgId && Number.isInteger(group) && group >= 1 && group * TREE_SHARED_BLOCK <= 32;
	const usesFixedSubgroups32 = opts.fixedSubgroups32 === false ? false : useSg;
	const sgTag = usesFixedSubgroups32 ? "fsg32" : useSg ? "sg" : "wg";
	const mk = (label: string, code: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	return {
		prep: mk(`kv35_tree_prep_${sgTag}`, inklingTreePrepKv35WGSL(useSg, usesFixedSubgroups32)),
		prepSplit: mk(`kv35_tree_prep_split_${sgTag}`, inklingTreePrepKv35SplitWGSL(useSg, usesFixedSubgroups32)),
		committedPartial: mk(
			`kv35_tree_committed_g${group}_${sgTag}`,
			inklingTreeCommittedPartialKv35WGSL(group, opts.subgroups, useSg, usesFixedSubgroups32),
		),
		sharedCommittedPartials: withShared
			? Array.from({ length: DFLASH_TREE_MAX_WIDTH }, (_, i) => {
				// On Metal the G=1 register path rounds some values differently.
				// Keep the guarded shader for that shape until it matches exactly.
				const fixed = usesFixedSubgroups32 && !(group === 1 && i === 0);
				return mk(
					`kv35_tree_committed_shared_w${i + 1}_g${group}${fixed ? "_fsg32" : ""}`,
					inklingTreeCommittedPartialKv35SharedWGSL(i + 1, group, i === 0, fixed),
				);
			})
			: null,
		stagedPartial: mk(
			`kv35_tree_staged_g${group}_${sgTag}`,
			inklingTreeStagedPartialKv35WGSL(group, useSg, usesFixedSubgroups32),
		),
		combine: mk(`kv35_tree_combine_g${group}_${sgTag}`, inklingTreeCombineKv35WGSL(group, useSg, usesFixedSubgroups32)),
		parallelCombine: withShared
			? mk(`kv35_tree_combine_parallel_g${group}`, inklingTreeCombineKv35ParallelWGSL(group, 8))
			: null,
		usesSubgroups: useSg,
		usesFixedSubgroups32,
	};
}

// --- Exact CPU Reference for KV35 Hadamard Tree Attention (proves parity with serial single-path KV35) ---

export interface Kv35TreeAttentionRefInput {
	/** Unrotated Q [W, numHeads, 128] (post clip + depth-aware tau) */
	Q: Float32Array;
	/** Prepped R [W, numHeads, D_REL] */
	R: Float32Array;
	/** Committed unrotated K/V [basePos, kvHeads, 128] (will be packed via packCombinedKv35Cpu) */
	KCommit: Float32Array;
	VCommit: Float32Array;
	/** Staged tree unrotated K/V [W, kvHeads, 128] (will be packed via packCombinedKv35Cpu) */
	KStage: Float32Array;
	VStage: Float32Array;
	RelTable: Float32Array;
	/** [W * numHeads] or [numHeads] */
	Sinks: Float32Array;
	/** [W, numHeads, 128] */
	Gate: Float32Array;
	meta: ArrayLike<number>;
	width: number;
	basePos: number;
	numHeads: number;
	kvHeads: number;
	window: number;
	relExtent: number;
	scale: number;
}

/** Exact rotated-domain KV35 tree attention reference matching prep + committedPartial + stagedPartial + combine. */
export function referenceKv35TreeAttentionCpu(inp: Kv35TreeAttentionRefInput): Float32Array {
	const D = HEAD_DIM;
	const group = inp.numHeads / inp.kvHeads;
	const out = new Float32Array(inp.width * inp.numHeads * D);
	if (inp.meta[8] !== inp.width) return out;

	const qRotAll = rotateQueriesKv35Cpu(inp.Q);
	const commitPacked = inp.basePos > 0 ? packCombinedKv35Cpu(inp.KCommit, inp.VCommit, inp.kvHeads) : null;
	const commitDequant = commitPacked
		? dequantizeCombinedKv35Cpu(commitPacked.data, commitPacked.meta, inp.kvHeads, inp.basePos, { skipHadamard: true })
		: null;
	const stagePacked = packCombinedKv35Cpu(inp.KStage, inp.VStage, inp.kvHeads);
	const stageDequant = dequantizeCombinedKv35Cpu(stagePacked.data, stagePacked.meta, inp.kvHeads, inp.width, { skipHadamard: true });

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
			const vals: Float32Array[] = [];

			if (commitDequant) {
				for (let t = winStart; t < inp.basePos; t++) {
					const dist = qPos - t;
					if (inp.window > 0 && dist >= inp.window) continue;
					const kOff = (t * inp.kvHeads + kvH) * D;
					let dot = 0;
					for (let d = 0; d < D; d++) dot += qRotAll[qOff + d]! * commitDequant.keys[kOff + d]!;
					let s = dot * inp.scale;
					if (inp.relExtent > 0 && dist < inp.relExtent) {
						const relOff = dist * D_REL;
						for (let d = 0; d < D_REL; d++) s += inp.R[rOff + d]! * inp.RelTable[relOff + d]!;
					}
					scores.push(s);
					vals.push(commitDequant.values.subarray(kOff, kOff + D));
				}
			}

			for (let j = 0; j < inp.width; j++) {
				if ((mask & (1 << j)) === 0) continue;
				const kDepth = treeMetaDepth(inp.meta[j]!);
				if (kDepth > qDepth) continue;
				const dist = qDepth - kDepth;
				if (inp.window > 0 && dist >= inp.window) continue;
				const kOff = (j * inp.kvHeads + kvH) * D;
				let dot = 0;
				for (let d = 0; d < D; d++) dot += qRotAll[qOff + d]! * stageDequant.keys[kOff + d]!;
				let s = dot * inp.scale;
				if (inp.relExtent > 0 && dist < inp.relExtent) {
					const relOff = dist * D_REL;
					for (let d = 0; d < D_REL; d++) s += inp.R[rOff + d]! * inp.RelTable[relOff + d]!;
				}
				scores.push(s);
				vals.push(stageDequant.values.subarray(kOff, kOff + D));
			}

			const sinkVal = inp.Sinks.length === inp.numHeads ? inp.Sinks[h]! : inp.Sinks[tok * inp.numHeads + h]!;
			let maxS = sinkVal;
			for (const s of scores) if (s > maxS) maxS = s;
			let denom = Math.exp(sinkVal - maxS);
			const accRot = new Float32Array(D);
			for (let i = 0; i < scores.length; i++) {
				const w = Math.exp(scores[i]! - maxS);
				denom += w;
				const v = vals[i]!;
				for (let d = 0; d < D; d++) accRot[d] = accRot[d]! + w * v[d]!;
			}
			for (let d = 0; d < D; d++) accRot[d] = accRot[d]! / denom;
			const unrot = invHadamard128Cpu(accRot, 0, KV35_SIGN_V_WORDS);
			for (let d = 0; d < D; d++) {
				const g = Math.max(-40, Math.min(40, inp.Gate[qOff + d]!));
				out[qOff + d] = unrot[d]! / (1 + Math.exp(-g));
			}
		}
	}
	return out;
}
