// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Multi-token (K-query) variants of the 3.5-bit Hadamard KV prep / split-K partial / combine kernels.
// =====================================================================================================
// A chunk of T prompt (or verify) tokens runs as one prep dispatch (grid y = token) followed by one partial and one
// combine dispatch (grid z / y = query token), instead of T sequential prep -> partial -> combine triples.
//
// Each multi kernel is generated from the deployed single-token WGSL by replacing only the parameter reads and the
// buffer base offsets, so every token's arithmetic is the deployed code path verbatim: outputs (rotated Q, R, KV slot
// words + metadata, attention output) are bit-identical to running the single-token kernels token by token.
//
// Requirements for the caller (same as running the single kernels in order):
//   - Run the multi prep before the multi partial (separate dispatches), so every token's K/V is written before any
//     query reads it. Query t only reads positions <= its own (per-query seqLen), so causality holds.
//   - For sliding (ring) visits the ring must hold window + T - 1 positions, otherwise a later token in the chunk
//     overwrites a slot an earlier query still reads. Global visits (ring = 0) have no constraint.
//   - Per-query (seqLen, start, chunks) come from the same inklingAttentionSpan math as the single path.

import {
	CHUNK,
	D_REL,
	type InklingAttentionStep,
	inklingAttentionParams,
	inklingPrepParams,
	type InklingPrepConfig,
} from "../webgpu/inkling-attention.ts";
import {
	inklingAttentionCombineKv35WGSL,
	inklingAttentionPartialKv35WGSL,
	inklingAttnPrepKv35WGSL,
	kv35SubgroupsSupported,
	KV35_DATA_WORDS_PER_SLOT,
} from "./inkling-hadamard-kv35.ts";

/** Tokens per multi dispatch (uniform arrays are sized to this). */
export const KV35_MULTI_MAX_TOKENS = 64;
const MAXT = KV35_MULTI_MAX_TOKENS;

const PREP_PARAMS_SINGLE = /* wgsl */ `struct PrepParams {
	numHeads: u32,
	kvHeads: u32,
	position: u32,
	ring: u32,
	qkClip: f32,
	relClip: f32,
	rmsEps: f32,
	tau: f32,
}`;

const PREP_PARAMS_MULTI = /* wgsl */ `struct PrepParams {
	numHeads: u32,
	kvHeads: u32,
	ring: u32,
	tokens: u32,
	qkClip: f32,
	relClip: f32,
	rmsEps: f32,
	inStride: u32,
	qStride: u32,
	rStride: u32,
	rInOff4: u32,
	vInOff4: u32,
	tok: array<vec4<u32>, ${MAXT}>,
}`;

const ATTN_PARAMS_SINGLE = /* wgsl */ `struct AttnParams {
	seqLen: u32,
	start: u32,
	ring: u32,
	chunks: u32,
	kvHeads: u32,
	chunkSize: u32,
	relExtent: u32,
	flags: u32,
	scale: f32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}`;

const ATTN_PARAMS_MULTI = /* wgsl */ `struct AttnParams {
	kvHeads: u32,
	chunkSize: u32,
	relExtent: u32,
	flags: u32,
	scale: f32,
	ring: u32,
	maxChunks: u32,
	numQHeads: u32,
	qStride: u32,
	rStride: u32,
	outStride: u32,
	gateStride: u32,
	tokens: u32,
	sinkStride: u32,
	_p1: u32,
	_p2: u32,
	q: array<vec4<u32>, ${MAXT}>,
}`;

/** Replace `from` with `to`, requiring exactly `count` occurrences (guards against silent drift of the source WGSL). */
function rep(src: string, from: string, to: string, count: number): string {
	const n = src.split(from).length - 1;
	if (n !== count) throw new Error(`kv35 multi: expected ${count} occurrence(s) of ${JSON.stringify(from)}, found ${n}`);
	return src.split(from).join(to);
}

/**
 * Multi-token prep: dispatch (2 * numHeads + kvHeads, tokens, 1). Token t reads `inAct` at `t * inStride` (vec4),
 * writes rotated Q at `t * qStride` (vec4) and R at `t * rStride` (f32), and its K/V into the slot for its own
 * position. Same 6 storage buffers + 1 uniform as the single prep.
 */
export function inklingAttnPrepKv35MultiWGSL(useSubgroups = true): string {
	let s = inklingAttnPrepKv35WGSL(useSubgroups);
	s = rep(s, PREP_PARAMS_SINGLE, PREP_PARAMS_MULTI, 1);
	s = rep(
		s,
		"\tlet row = wg.x;\n",
		"\tlet row = wg.x;\n\tlet tq = wg.y;\n\tlet tokPos = p.tok[tq].x;\n\tlet tokTau = bitcast<f32>(p.tok[tq].y);\n\tlet inB = tq * p.inStride;\n\tlet qB = tq * p.qStride;\n\tlet rB = tq * p.rStride;\n",
		1,
	);
	s = rep(s, "p.position", "tokPos", 2);
	s = rep(s, "p.tau", "tokTau", 2);
	s = rep(s, "inAct[", "inAct[inB + ", 4);
	s = rep(s, "qOut[idx]", "qOut[qB + idx]", 1);
	s = rep(s, "rOut[", "rOut[rB + ", 1);
	return s;
}

/**
 * Split-input multi-token prep: eliminates the separate `spec_pack_kv35_prep` copy pass by reading Q and R directly
 * from `qrIn` (Q at `0`, R at `p.rInOff4`) and K and V directly from `kvIn` (K at `0`, V at `p.vInOff4`).
 * Uses 7 storage buffers (<= 8) + 1 uniform and executes the exact same Hadamard rotation and 3-bit quantization as
 * `inklingAttnPrepKv35MultiWGSL` (0-ULP bit-exact).
 */
export function inklingAttnPrepKv35SplitMultiWGSL(useSubgroups = true): string {
	let s = inklingAttnPrepKv35WGSL(useSubgroups);
	s = rep(s, PREP_PARAMS_SINGLE, PREP_PARAMS_MULTI, 1);
	s = rep(
		s,
		`@group(0) @binding(1) var<storage, read> inAct: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> scales: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> qOut: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> rOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> KVData: array<u32>;
@group(0) @binding(6) var<storage, read_write> KVMeta: array<u32>;`,
		`@group(0) @binding(1) var<storage, read> qrIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> kvIn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> scales: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> qOut: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> rOut: array<f32>;
@group(0) @binding(6) var<storage, read_write> KVData: array<u32>;
@group(0) @binding(7) var<storage, read_write> KVMeta: array<u32>;`,
		1,
	);
	s = rep(
		s,
		"\tlet row = wg.x;\n",
		"\tlet row = wg.x;\n\tlet tq = wg.y;\n\tlet tokPos = p.tok[tq].x;\n\tlet tokTau = bitcast<f32>(p.tok[tq].y);\n\tlet qB = tq * p.qStride;\n\tlet rB = tq * p.rStride;\n",
		1,
	);
	s = rep(s, "p.position", "tokPos", 2);
	s = rep(s, "p.tau", "tokTau", 2);
	s = rep(s, "inAct[idx]", "qrIn[tq * (H * 32u) + idx]", 1);
	s = rep(s, "inAct[(H + h) * 32u + lane]", "kvIn[tq * (KV * 32u) + h * 32u + lane]", 1);
	s = rep(s, "inAct[(H + KV + h) * 32u + lane]", "kvIn[p.vInOff4 + tq * (KV * 32u) + h * 32u + lane]", 1);
	s = rep(s, "let rVecBase = (H + 2u * KV) * 32u + h * 4u;", "let rVecBase = p.rInOff4 + tq * (H * 4u) + h * 4u;", 1);
	s = rep(s, "inAct[rVecBase + vIdx]", "qrIn[rVecBase + vIdx]", 1);
	s = rep(s, "qOut[idx]", "qOut[qB + idx]", 1);
	s = rep(s, "rOut[", "rOut[rB + ", 1);
	return s;
}

/**
 * Multi-query split-K partial: dispatch (kvHeads, maxChunks, tokens). Query t uses its own (seqLen, start, chunks)
 * from `q[t]`, reads Q/R at `t * qStride` / `t * rStride`, and writes partials at row
 * `(t * numQHeads + head) * maxChunks + chunk`; workgroups past the query's chunk count exit before any barrier.
 */
export function inklingAttentionPartialKv35MultiWGSL(group: number, subgroups?: number, useSubgroups = true): string {
	let s = inklingAttentionPartialKv35WGSL(group, subgroups, useSubgroups);
	s = rep(s, ATTN_PARAMS_SINGLE, ATTN_PARAMS_MULTI, 1);
	s = rep(
		s,
		"\tlet c = wg.y;\n",
		"\tlet c = wg.y;\n\tlet tq = wg.z;\n\tlet qp = p.q[tq];\n\tif (c >= qp.z) { return; }\n\tlet qSeqLen = qp.x;\n\tlet qStart = qp.y;\n\tlet qB = tq * p.qStride;\n\tlet rB = tq * p.rStride;\n",
		1,
	);
	s = rep(s, "p.seqLen", "qSeqLen", 2);
	s = rep(s, "p.start", "qStart", 1);
	s = rep(s, "Q[(h * ", "Q[qB + (h * ", group);
	s = rep(s, "R[(h * ", "R[rB + (h * ", group);
	s = rep(s, `let row = (h * ${group}u + g) * p.chunks + c;`, `let row = (tq * p.numQHeads + h * ${group}u + g) * p.maxChunks + c;`, 1);
	return s;
}

/**
 * Multi-query combine: dispatch (numHeads, tokens, 1). Query t merges its own chunk count of partials and writes its
 * gated output at `t * outStride` (vec4), reading the gate at `t * gateStride` (vec4) and its attention sinks at
 * `t * sinkStride` (f32; 0 shares one row across tokens).
 */
export function inklingAttentionCombineKv35MultiWGSL(useSubgroups = true, guardSubgroupLayout = true): string {
	let s = inklingAttentionCombineKv35WGSL(useSubgroups, guardSubgroupLayout);
	s = rep(s, ATTN_PARAMS_SINGLE, ATTN_PARAMS_MULTI, 1);
	s = rep(
		s,
		"\tlet base = head * p.chunks;\n",
		"\tlet tq = wg.y;\n\tlet qChunks = p.q[tq].z;\n\tlet base = (tq * p.numQHeads + head) * p.maxChunks;\n",
		1,
	);
	s = rep(s, "c < p.chunks", "c < qChunks", 2);
	s = rep(s, "Gate[head * 32u + lane]", "Gate[tq * p.gateStride + head * 32u + lane]", 1);
	// Sinks come from the per-token fused projection ([T, numHeads]); sinkStride 0 means one shared row.
	s = rep(s, "Sinks[head]", "Sinks[tq * p.sinkStride + head]", 1);
	s = rep(s, "Out[head * 32u + lane]", "Out[tq * p.outStride + head * 32u + lane]", 1);
	return s;
}

/**
 * Most queries one shared-decode partial workgroup serves (one subgroup per query); more queries take more
 * workgroups along grid z.
 */
export const KV35_SHARED_MAX_QUERIES = 8;
/** Positions per shared-decode block (blocks start at multiples of this, so the split does not depend on batching). */
const SHARED_BLOCK = 8;

/**
 * Split-K chunk length for a shared-decode global query whose attention span is `seqLen` positions: 32 below 8K
 * (about seqLen / 32 chunks, so short contexts still fill the GPU with one subgroup per chunk), doubling with every
 * doubling of seqLen up to 256 from 32K on (so the combine stays small at long context). It depends only on the
 * query's own seqLen, so a query splits the same way whether it is verified alone or in a batch.
 */
export function kv35SharedChunk(seqLen: number): number {
	if (!Number.isSafeInteger(seqLen) || seqLen < 1) throw new RangeError("seqLen must be a positive integer");
	let chunk = 32;
	while (chunk < 256 && seqLen >= chunk * 256) chunk *= 2;
	return chunk;
}

/** Most chunks `kv35SharedChunk` gives any query with seqLen <= `positions` (scratch sizing). */
export function kv35SharedMaxChunks(positions: number): number {
	if (!Number.isSafeInteger(positions) || positions < 1) throw new RangeError("positions must be a positive integer");
	return Math.max(Math.ceil(Math.min(positions, 8191) / 32), Math.ceil(positions / 256));
}

/**
 * Shared-decode multi-query split-K partial for global visits (same bindings, params and Pm/Pl/Po layout as
 * `inklingAttentionPartialKv35MultiWGSL`; per-query chunk length in `q[t].w`, see `kv35MultiAttnParams` `chunkFor`).
 * Dispatch (kvHeads, maxChunks, ceil(T / queries)); subgroup s of workgroup z is query z * queries + s.
 *
 * The multi partial repeats every K/V load and dequantization once per query and reduces each (head, position) dot
 * product with its own subgroupAdd. Here, per block of 8 positions:
 *   1. the rows are loaded and dequantized once (the deployed decode math), into workgroup memory shared by the
 *      workgroup's query subgroups, or into registers in the single-query `registerForm`;
 *   2. each query's subgroup forms its group x 8 lane-partial dot products, reduces all of them with one butterfly
 *      reduce-scatter (31 shuffles), runs the online softmax once per block and accumulates P.V.
 * A query's arithmetic is the same in both forms and for any batch, so its partials are bit-identical whether it is
 * dispatched alone or with others (K=1, K=4 and dynamic-K verify agree). Needs subgroups of exactly 32 lanes and
 * group * 8 <= 32.
 */
/**
 * True when `device` supports 32-lane fixed-size subgroups plus `subgroup_id` (`subgroupMinSize === 32` and
 * `subgroupMaxSize === 32`). Under this contract, `@workgroup_size(32 * queries, 1, 1)` partitions into exactly
 * `queries` full 32-lane subgroups with unique `(subgroup_id, subgroup_invocation_id)` pairs covering every workgroup
 * invocation, so shared-decode partials can index directly by `(sg_id, sg_lane)` with zero runtime map-vote barriers,
 * zero `rs` workgroup scratch, and no workgroup-reduction fallback branch.
 */
function kv35FixedSubgroups32Supported(device: GPUDevice): boolean {
	if (!kv35SubgroupsSupported(device)) return false;
	const info = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }).adapterInfo;
	return info?.subgroupMinSize === 32 && info?.subgroupMaxSize === 32;
}

export function inklingAttentionPartialKv35SharedWGSL(
	queries: number,
	group: number,
	registerForm = false,
	fixedSubgroups32 = false,
): string {
	if (!Number.isInteger(queries) || queries < 1 || queries > KV35_SHARED_MAX_QUERIES) {
		throw new RangeError(`queries must be 1..${KV35_SHARED_MAX_QUERIES}`);
	}
	if (registerForm && queries !== 1) throw new RangeError("the register form serves one query per workgroup");
	if (typeof fixedSubgroups32 !== "boolean") throw new RangeError("fixedSubgroups32 must be a boolean");
	const G = group;
	const BLK = SHARED_BLOCK;
	if (!Number.isInteger(G) || G < 1 || G * BLK > 32) throw new RangeError("group must be 1..4 for the shared partial");
	const NV = G * BLK;
	const J = Array.from({ length: BLK }, (_, j) => j);
	const GS = Array.from({ length: G }, (_, g) => g);

	if (fixedSubgroups32) {
		// Fixed 32-lane subgroup path: uses (subgroup_id, subgroup_invocation_id) directly, eliminating kv35_bad/flag,
		// rs[queries*32] (-1,024 B workgroup storage at queries=8; 0 B total in registerForm), 3 startup barriers, and
		// the workgroup fallback tree. Stages step 0/1 of the exact same 5-stage butterfly per position j (0-ULP exact)
		// to cut live dot/reduce registers from 40 -> 8 (sharedForm) or 3 (DFS + lazy-V registerForm).
		const emitReduceR1 = (j: number, lines: string[]) => {
			const p0 = `pd0_${j}`;
			const p1 = G > 1 ? `pd1_${j}` : "0.0";
			const p2 = G > 2 ? `pd2_${j}` : "0.0";
			const p3 = G > 3 ? `pd3_${j}` : "0.0";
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
				if (G === 3) {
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
					`\t\t\tlet noWrap = p.ring == 0u || (baseSp + ${BLK}u <= p.ring);`,
					`\t\t\tlet b0 = (lane & 16u) != 0u; let b1 = (lane & 8u) != 0u; let b2 = (lane & 4u) != 0u; let b3 = (lane & 2u) != 0u; let b4 = (lane & 1u) != 0u;`,
				];
				const emitRegR1 = (j: number) => {
					lines.push(
						`\t\t\tlet tp${j} = ${interior ? `bs + ${j}u` : `clamp(bs + ${j}u, t0, t1 - 1u)`};`,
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
							`\t\t\t{ let dist${j} = qPos - min(bs + ${j}u, qPos); if (dist${j} < p.relExtent && lane < ${D_REL}u) { rb${j} = RelTable[dist${j} * ${D_REL}u + lane]; } }`,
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
				lines.push(`\t\t\tlet valid = ${interior ? `lane < ${NV}u` : `lane < ${NV}u && bs + jj >= t0 && bs + jj < t1`};`);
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
const LOG2E: f32 = 1.4426950408889634;
const INV7: f32 = 0.14285714285714285;
${ATTN_PARAMS_MULTI}
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;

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
	let tq = wg.z;
	if (tq >= p.tokens) { return; }
	let qp = p.q[tq];
	if (c >= qp.z) { return; }
	let qPos = qp.x - 1u;
	let qB = tq * p.qStride;
	let rB = tq * p.rStride;
	let grp1 = lane >= 16u;
	let wordInQuad = lane >> 2u;
	let byteShift = (lane & 3u) * 8u;
	let qScale2 = p.scale * LOG2E;
${GS.map((g) => `	let q${g} = Q[qB + (h * ${G}u + ${g}u) * 32u + lane] * qScale2;
	var rq${g} = 0.0;
	if (lane < ${D_REL}u) { rq${g} = R[rB + (h * ${G}u + ${g}u) * ${D_REL}u + lane] * LOG2E; }
	var m${g} = -1e30; var l${g} = 0.0; var o${g} = vec4<f32>(0.0);`).join("\n")}
	let t0 = qp.y + c * qp.w;
	let t1 = min(t0 + qp.w, qp.x);
	let jj = lane & ${BLK - 1}u;
	let gg = lane >> 3u;
	let hasBias = p.relExtent > 0u && t1 > 0u && (qPos <= (t1 - 1u) || (qPos - (t1 - 1u)) < p.relExtent);
	let isInterior = !hasBias && ((t0 & ${BLK - 1}u) == 0u) && ((t1 & ${BLK - 1}u) == 0u) && t0 < t1;
	if (isInterior) {
		for (var bs = t0; bs < t1; bs += ${BLK}u) {
${emitRegBlk(false, true)}
		}
	} else {
		for (var bs = t0 & ~${BLK - 1}u; bs < t1; bs += ${BLK}u) {
			let lastT = min(bs + ${BLK - 1}u, t1 - 1u);
			if (!hasBias || (qPos >= lastT && (qPos - lastT) >= p.relExtent)) {
${emitRegBlk(false, false)}
			} else {
${emitRegBlk(true, false)}
			}
		}
	}
${GS.map((g) => `	{
		let row = (tq * p.numQHeads + h * ${G}u + ${g}u) * p.maxChunks + c;
		Po[row * 32u + lane] = o${g};
		if (lane == 0u) { Pm[row] = m${g}; Pl[row] = l${g}; }
	}`).join("\n")}
}`;
		}

		// Shared-KV form with fixed 32-lane subgroups (workgroup storage = 8,192 B: kT[256] + vT[256]).
		const loadSharedFsg = (interior: boolean) => `		let baseSp = select(bs, bs % p.ring, p.ring > 0u);
		let noWrap = p.ring == 0u || (baseSp + ${BLK}u <= p.ring);
		for (var j = sg; j < ${BLK}u; j += NQ) {
			let tp = ${interior ? "bs + j" : "clamp(bs + j, wStart, wEnd - 1u)"};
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
			const lines: string[] = [
				`\t\t\tlet b0 = (lane & 16u) != 0u; let b1 = (lane & 8u) != 0u; let b2 = (lane & 4u) != 0u; let b3 = (lane & 2u) != 0u; let b4 = (lane & 1u) != 0u;`,
			];
			for (const j of J) {
				lines.push(`\t\t\tlet k${j} = kT[${j * 32}u + lane];`);
				if (withBias) {
					lines.push(
						`\t\t\tvar rb${j} = 0.0;`,
						`\t\t\t{ let dist${j} = qPos - min(bs + ${j}u, qPos); if (dist${j} < p.relExtent && lane < ${D_REL}u) { rb${j} = RelTable[dist${j} * ${D_REL}u + lane]; } }`,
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
			lines.push(`\t\t\tlet valid = ${fullValid ? `lane < ${NV}u` : `lane < ${NV}u && bs + jj >= t0 && bs + jj < t1`};`);
			lines.push(`\t\t\tlet s = select(-1e30, r4_0, valid);`);
			lines.push(`\t\t\tvar bm = s; bm = max(bm, subgroupShuffleXor(bm, 1u)); bm = max(bm, subgroupShuffleXor(bm, 2u)); bm = max(bm, subgroupShuffleXor(bm, 4u));`);
			for (const g of GS) lines.push(`\t\t\tlet mn${g} = max(m${g}, subgroupShuffle(bm, ${g * BLK}u)); let corr${g} = exp2(m${g} - mn${g});`);
			lines.push(`\t\t\tvar mnLane = mn0;`);
			for (const g of GS.slice(1)) lines.push(`\t\t\tmnLane = select(mnLane, mn${g}, gg == ${g}u);`);
			lines.push(`\t\t\tlet w = select(0.0, exp2(s - mnLane), valid);`);
			for (const g of GS) lines.push(`\t\t\to${g} = o${g} * corr${g}; l${g} = l${g} * corr${g};`);
			if (G === 1) {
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
const LOG2E: f32 = 1.4426950408889634;
const INV7: f32 = 0.14285714285714285;
const NQ: u32 = ${queries}u;
${ATTN_PARAMS_MULTI}
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;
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
	let tq = wg.z * NQ + sg;
	let tqc = min(tq, p.tokens - 1u);
	let qp = p.q[tqc];
	let qLive = tq < p.tokens && c < qp.z;
	let qPos = qp.x - 1u;
	let qB = tqc * p.qStride;
	let rB = tqc * p.rStride;
	let grp1 = lane >= 16u;
	let wordInQuad = lane >> 2u;
	let byteShift = (lane & 3u) * 8u;
	let qScale2 = p.scale * LOG2E;
${GS.map((g) => `	let q${g} = Q[qB + (h * ${G}u + ${g}u) * 32u + lane] * qScale2;
	var rq${g} = 0.0;
	if (lane < ${D_REL}u) { rq${g} = R[rB + (h * ${G}u + ${g}u) * ${D_REL}u + lane] * LOG2E; }
	var m${g} = -1e30; var l${g} = 0.0; var o${g} = vec4<f32>(0.0);`).join("\n")}
	let t0 = qp.y + c * qp.w;
	let t1 = min(t0 + qp.w, qp.x);
	let jj = lane & ${BLK - 1}u;
	let gg = lane >> 3u;
	var wStart = 0xffffffffu;
	var wEnd = 0u;
	var wMinQPos = 0xffffffffu;
	var maxStart = 0u;
	var minEnd = 0xffffffffu;
	var firstW = 0u;
	var sameW = true;
	var allLive = true;
	var allSameRange = true;
	var refT0 = 0u;
	var refT1 = 0u;
	var hasRef = false;
	for (var s = 0u; s < NQ; s++) {
		let ts = wg.z * NQ + s;
		if (ts < p.tokens) {
			let qs = p.q[ts];
			if (c < qs.z) {
				let a = qs.y + c * qs.w;
				let b = min(a + qs.w, qs.x);
				wStart = min(wStart, a);
				wEnd = max(wEnd, b);
				maxStart = max(maxStart, a);
				minEnd = min(minEnd, b);
				wMinQPos = min(wMinQPos, qs.x - 1u);
				if (firstW == 0u) { firstW = qs.w; } else if (qs.w != firstW) { sameW = false; }
				if (!hasRef) { refT0 = a; refT1 = b; hasRef = true; } else if (a != refT0 || b != refT1) { allSameRange = false; }
			} else {
				allLive = false;
			}
		} else {
			allLive = false;
		}
	}
	let wgHasBias = p.relExtent > 0u && wEnd > 0u && (wMinQPos <= (wEnd - 1u) || (wMinQPos - (wEnd - 1u)) < p.relExtent);
	let fullInterior = sameW && !wgHasBias && allLive && allSameRange && ((wStart & ${BLK - 1}u) == 0u) && ((wEnd & ${BLK - 1}u) == 0u) && wStart < wEnd;
	if (fullInterior) {
		for (var bs = wStart; bs < wEnd; bs += ${BLK}u) {
${loadSharedFsg(true)}
${emitSharedFsgBlock(false, true)}
			workgroupBarrier();
		}
	} else {
		let contiguous = maxStart <= minEnd;
		var bs = wStart & ~${BLK - 1}u;
		loop {
			if (bs >= wEnd) { break; }
${loadSharedFsg(false)}
			if (qLive && bs + ${BLK}u > t0 && bs < t1) {
				let lastT = min(bs + ${BLK - 1}u, t1 - 1u);
				if (!wgHasBias || (qPos >= lastT && (qPos - lastT) >= p.relExtent)) {
${emitSharedFsgBlock(false, false)}
				} else {
${emitSharedFsgBlock(true, false)}
				}
			}
			workgroupBarrier();
			if (contiguous) {
				bs += ${BLK}u;
			} else {
				var nextBs = 0xffffffffu;
				for (var s = 0u; s < NQ; s++) {
					let ts = wg.z * NQ + s;
					if (ts < p.tokens) {
						let qs = p.q[ts];
						if (c < qs.z) {
							let a = qs.y + c * qs.w;
							if (min(a + qs.w, qs.x) > bs + ${BLK}u) { nextBs = min(nextBs, max(bs + ${BLK}u, a & ~${BLK - 1}u)); }
						}
					}
				}
				bs = nextBs;
			}
		}
	}
	if (qLive) {
${GS.map((g) => `		{
			let row = (tq * p.numQHeads + h * ${G}u + ${g}u) * p.maxChunks + c;
			Po[row * 32u + lane] = o${g};
			if (lane == 0u) { Pm[row] = m${g}; Pl[row] = l${g}; }
		}`).join("\n")}
	}
}`;
	}

	// Reduce-scatter: lane L ends with the full 32-lane sum of value index L (index g * 8 + j = head g, position j).
	// When NV <= half (e.g. G=2 -> step 0, G=1 -> steps 0..1), the upper half is identically 0 and lanes >= NV are masked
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
				const lo = cur[k]!, hi = cur[k + half]!, name = `r${step}_${k}`;
				rs.push(`\t\t\tlet ${name} = select(${lo}, ${hi}, b${step}) + subgroupShuffleXor(select(${hi}, ${lo}, b${step}), ${mask}u);`);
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
	// Shared form: positions are clamped into the workgroup range and register form into the query's range, so no
	// slot outside what some query attends to is read; masked positions get weight exactly 0.
	const loadShared = (interior: boolean) => `		let baseSp = select(bs, bs % p.ring, p.ring > 0u);
		let noWrap = p.ring == 0u || (baseSp + ${BLK}u <= p.ring);
		for (var j = sg; j < ${BLK}u; j += NQ) {
			let tp = ${interior ? "bs + j" : "clamp(bs + j, wStart, wEnd - 1u)"};${decode(
				"tp",
				"",
				(e) => `kT[j * 32u + lane] = ${e};`,
				(e) => `vT[j * 32u + lane] = ${e};`,
				`select(select(tp, tp % p.ring, p.ring > 0u), baseSp + ${interior ? "j" : "(tp - bs)"}, noWrap)`,
			)}
		}
		workgroupBarrier();`;
	const loadReg = J.map((j) => `			let tp${j} = clamp(bs + ${j}u, t0, t1 - 1u);${decode(`tp${j}`, `${j}`, (e) => `let kr${j} = ${e};`, (e) => `let vr${j} = ${e};`)}`).join("\n");
	const kOf = (j: number) => (registerForm ? `kr${j}` : `kT[${j * 32}u + lane]`);
	const vOf = (j: number) => (registerForm ? `vr${j}` : `vT[${j * 32}u + lane]`);
	const emitSharedBlock = (withBias: boolean, fullValid: boolean) => `
${J.map((j) => `			let k${j} = ${kOf(j)};` + (withBias ? `
			var rb${j} = 0.0;
			{
				let dist${j} = qPos - min(bs + ${j}u, qPos);
				if (dist${j} < p.relExtent && lane < ${D_REL}u) { rb${j} = RelTable[dist${j} * ${D_REL}u + lane]; }
			}
${GS.map((g) => `			let pd${g * BLK + j} = dot(q${g}, k${j}) + rq${g} * rb${j};`).join("\n")}` : `
${GS.map((g) => `			let pd${g * BLK + j} = dot(q${g}, k${j});`).join("\n")}`)).join("\n")}
${rs.join("\n")}
			let valid = ${fullValid ? `lane < ${NV}u` : `lane < ${NV}u && bs + jj >= t0 && bs + jj < t1`};
			let s = select(-1e30, ${cur[0]!}, valid);
			var bm = s;
			bm = max(bm, subgroupShuffleXor(bm, 1u));
			bm = max(bm, subgroupShuffleXor(bm, 2u));
			bm = max(bm, subgroupShuffleXor(bm, 4u));
${GS.map((g) => `			let mn${g} = max(m${g}, subgroupShuffle(bm, ${g * BLK}u));
			let corr${g} = exp2(m${g} - mn${g});`).join("\n")}
			var mnLane = mn0;
${GS.slice(1).map((g) => `			mnLane = select(mnLane, mn${g}, gg == ${g}u);`).join("\n")}
			let w = select(0.0, exp2(s - mnLane), valid);
${GS.map((g) => `			o${g} = o${g} * corr${g};
			l${g} = l${g} * corr${g};`).join("\n")}
${G === 1
	? J.map((j) => `			{ let wj = subgroupShuffle(w, ${j}u); o0 = o0 + wj * ${vOf(j)}; l0 = l0 + wj; }`).join("\n")
	: J.map((j) => `			{ let vj = ${vOf(j)}; ${GS.map((g) => `{ let wj = subgroupShuffle(w, ${g * BLK + j}u); o${g} = o${g} + wj * vj; l${g} = l${g} + wj; }`).join(" ")} }`).join("\n")}
${GS.map((g) => `			m${g} = mn${g};`).join("\n")}`;
	const block = `${registerForm ? loadReg : ""}
			let blockBias = p.relExtent > 0u && (qPos - min(bs + ${BLK - 1}u, t1 - 1u)) < p.relExtent;
${J.map((j) => `			let k${j} = ${kOf(j)};
			var rb${j} = 0.0;
			if (blockBias) {
				let dist${j} = qPos - min(bs + ${j}u, qPos);
				if (dist${j} < p.relExtent && lane < ${D_REL}u) { rb${j} = RelTable[dist${j} * ${D_REL}u + lane]; }
			}
${GS.map((g) => `			let pd${g * BLK + j} = dot(q${g}, k${j}) + rq${g} * rb${j};`).join("\n")}`).join("\n")}
${rs.join("\n")}
			let valid = lane < ${NV}u && bs + jj >= t0 && bs + jj < t1;
			let s = select(-1e30, ${cur[0]!}, valid);
			var bm = s;
			bm = max(bm, subgroupShuffleXor(bm, 1u));
			bm = max(bm, subgroupShuffleXor(bm, 2u));
			bm = max(bm, subgroupShuffleXor(bm, 4u));
${GS.map((g) => `			let mn${g} = max(m${g}, subgroupShuffle(bm, ${g * BLK}u));
			let corr${g} = exp2(m${g} - mn${g});`).join("\n")}
			var mnLane = mn0;
${GS.slice(1).map((g) => `			mnLane = select(mnLane, mn${g}, gg == ${g}u);`).join("\n")}
			let w = select(0.0, exp2(s - mnLane), valid);
${GS.map((g) => `			o${g} = o${g} * corr${g};
			l${g} = l${g} * corr${g};
${J.map((j) => `			{ let wj = subgroupShuffle(w, ${g * BLK + j}u); o${g} = o${g} + wj * ${vOf(j)}; l${g} = l${g} + wj; }`).join("\n")}
			m${g} = mn${g};`).join("\n")}`;

	const dotsOf = (src: string) => {
		const marker = rs[0];
		if (!marker) throw new Error("kv35 shared partial: missing reduce-scatter");
		const at = src.indexOf(marker);
		if (at < 0) throw new Error("kv35 shared partial: reduce-scatter not in block");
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
		if (G === 1) {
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
	const tailReg = emitWgTail(`lane < ${NV}u && bs + jj >= t0 && bs + jj < t1`);
	const tailMasked = emitWgTail(`qLive && lane < ${NV}u && bs + jj >= t0 && bs + jj < t1`);

	return /* wgsl */ `enable subgroups;
requires subgroup_id;
diagnostic(off, subgroup_uniformity);
const LOG2E: f32 = 1.4426950408889634;
const INV7: f32 = 0.14285714285714285;
const NQ: u32 = ${queries}u;
${ATTN_PARAMS_MULTI}
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> KVData: array<u32>;
@group(0) @binding(3) var<storage, read> KVMeta: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;
${registerForm ? "" : `var<workgroup> kT: array<vec4<f32>, ${BLK * 32}>;
var<workgroup> vT: array<vec4<f32>, ${BLK * 32}>;`}
var<workgroup> kv35_bad: atomic<u32>;
var<workgroup> kv35_flag: u32;
var<workgroup> rs: array<f32, ${queries * 32}>;

fn decode3bit4(loByte: u32, hiNib: u32) -> vec4<f32> {
	let c0 = (loByte & 3u) | ((hiNib & 1u) << 2u);
	let c1 = ((loByte >> 2u) & 3u) | ((hiNib & 2u) << 1u);
	let c2 = ((loByte >> 4u) & 3u) | (hiNib & 4u);
	let c3 = ((loByte >> 6u) & 3u) | ((hiNib & 8u) >> 1u);
	return vec4<f32>(f32(c0), f32(c1), f32(c2), f32(c3));
}

@compute @workgroup_size(32, ${queries}, 1)
fn main(
	@builtin(workgroup_id) wg: vec3<u32>,
	@builtin(local_invocation_id) lid: vec3<u32>,
	@builtin(subgroup_invocation_id) sg_lane: u32,
	@builtin(subgroup_size) sg_size: u32,
	@builtin(subgroup_id) sg_id: u32,
) {
	let lane = lid.x;
	let sg = ${registerForm ? "0u" : "lid.y"};
	if (lane + sg * 32u == 0u) { atomicStore(&kv35_bad, 0u); }
	workgroupBarrier();
	if (sg_size != 32u || sg_id * 32u + sg_lane != lane + sg * 32u) { atomicStore(&kv35_bad, 1u); }
	workgroupBarrier();
	if (lane + sg * 32u == 0u) { kv35_flag = atomicLoad(&kv35_bad); }
	workgroupBarrier();
	let kv35_mapped = workgroupUniformLoad(&kv35_flag) == 0u;
	let h = wg.x;
	let c = wg.y;
	let tq = wg.z * NQ + sg;
	let tqc = min(tq, p.tokens - 1u);
	let qp = p.q[tqc];
	let qLive = tq < p.tokens && c < qp.z;
	let qPos = qp.x - 1u;
	let qB = tqc * p.qStride;
	let rB = tqc * p.rStride;
	let grp1 = lane >= 16u;
	let wordInQuad = lane >> 2u;
	let byteShift = (lane & 3u) * 8u;
	let qScale2 = p.scale * LOG2E;
${GS.map((g) => `	let q${g} = Q[qB + (h * ${G}u + ${g}u) * 32u + lane] * qScale2;
	var rq${g} = 0.0;
	if (lane < ${D_REL}u) { rq${g} = R[rB + (h * ${G}u + ${g}u) * ${D_REL}u + lane] * LOG2E; }
	var m${g} = -1e30; var l${g} = 0.0; var o${g} = vec4<f32>(0.0);`).join("\n")}
	let t0 = qp.y + c * qp.w;
	let t1 = min(t0 + qp.w, qp.x);
	let jj = lane & ${BLK - 1}u;
	let gg = lane >> 3u;
${registerForm
	? `	if (qLive) {
		for (var bs = t0 & ~${BLK - 1}u; bs < t1; bs += ${BLK}u) {
			if (kv35_mapped) {
${nestBlock(block)}
			} else {
${nestBlock(regDots)}
${nestBlock(tailReg)}
			}
		}
	}`
	: `	// Workgroup range: union of its live queries' chunk ranges (all workgroup-uniform, so every barrier is reached).
	var wStart = 0xffffffffu;
	var wEnd = 0u;
	var wMinQPos = 0xffffffffu;
	var maxStart = 0u;
	var minEnd = 0xffffffffu;
	var firstW = 0u;
	var sameW = true;
	var allLive = true;
	var allSameRange = true;
	var refT0 = 0u;
	var refT1 = 0u;
	var hasRef = false;
	for (var s = 0u; s < NQ; s++) {
		let ts = wg.z * NQ + s;
		if (ts < p.tokens) {
			let qs = p.q[ts];
			if (c < qs.z) {
				let a = qs.y + c * qs.w;
				let b = min(a + qs.w, qs.x);
				wStart = min(wStart, a);
				wEnd = max(wEnd, b);
				maxStart = max(maxStart, a);
				minEnd = min(minEnd, b);
				wMinQPos = min(wMinQPos, qs.x - 1u);
				if (firstW == 0u) { firstW = qs.w; } else if (qs.w != firstW) { sameW = false; }
				if (!hasRef) { refT0 = a; refT1 = b; hasRef = true; } else if (a != refT0 || b != refT1) { allSameRange = false; }
			} else {
				allLive = false;
			}
		} else {
			allLive = false;
		}
	}
	let wgHasBias = p.relExtent > 0u && wEnd > 0u && (wMinQPos <= (wEnd - 1u) || (wMinQPos - (wEnd - 1u)) < p.relExtent);
	let fullInterior = sameW && !wgHasBias && allLive && allSameRange && ((wStart & ${BLK - 1}u) == 0u) && ((wEnd & ${BLK - 1}u) == 0u) && wStart < wEnd;
	if (fullInterior) {
		for (var bs = wStart; bs < wEnd; bs += ${BLK}u) {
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
		// Walk only blocks some live query attends to: overlapping or touching ranges step by BLK directly. Queries straddling
		// a chunk-length step (kv35SharedChunk doubles at 8K, 16K, 32K) skip the gap between their ranges.
		let contiguous = maxStart <= minEnd;
		var bs = wStart & ~${BLK - 1}u;
		loop {
			if (bs >= wEnd) { break; }
${loadShared(false)}
			if (kv35_mapped) {
				if (qLive && bs + ${BLK}u > t0 && bs < t1) {
					let lastT = min(bs + ${BLK - 1}u, t1 - 1u);
					if (!wgHasBias || (qPos >= lastT && (qPos - lastT) >= p.relExtent)) {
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
			if (contiguous) {
				bs += ${BLK}u;
			} else {
				var nextBs = 0xffffffffu;
				for (var s = 0u; s < NQ; s++) {
					let ts = wg.z * NQ + s;
					if (ts < p.tokens) {
						let qs = p.q[ts];
						if (c < qs.z) {
							let a = qs.y + c * qs.w;
							if (min(a + qs.w, qs.x) > bs + ${BLK}u) { nextBs = min(nextBs, max(bs + ${BLK}u, a & ~${BLK - 1}u)); }
						}
					}
				}
				bs = nextBs;
			}
		}
	}`}
	if (qLive) {
${GS.map((g) => `		{
			let row = (tq * p.numQHeads + h * ${G}u + ${g}u) * p.maxChunks + c;
			Po[row * 32u + lane] = o${g};
			if (lane == 0u) { Pm[row] = m${g}; Pl[row] = l${g}; }
		}`).join("\n")}
	}
}`;
}

/**
 * Multi-query combine with `subgroups` subgroups splitting each query head's chunk loop (chunk c goes to subgroup
 * c % subgroups) and merging their sums in a fixed order; same bindings, params, dispatch (numHeads, tokens, 1) and
 * output as `inklingAttentionCombineKv35MultiWGSL`. The single-subgroup combine walks every chunk serially per
 * (query, head), which at 256K context (2048 chunks) costs about as much as the partial. A query's result does not
 * depend on how many queries share the dispatch. Needs subgroups of exactly 32 lanes.
 */
export function inklingAttentionCombineKv35ParallelWGSL(subgroups = 8): string {
	if (!Number.isInteger(subgroups) || subgroups < 1 || subgroups > 8) throw new RangeError("subgroups must be 1..8");
	const S = subgroups;
	// Other subgroups return before rotation, so preserve its subgroup-only path.
	let s = inklingAttentionCombineKv35MultiWGSL(true, false);
	s = rep(
		s,
		"@compute @workgroup_size(32)\n",
		`var<workgroup> cm: array<f32, ${S}>;\nvar<workgroup> cl: array<f32, ${S}>;\nvar<workgroup> co: array<vec4<f32>, ${S * 32}>;\n\n@compute @workgroup_size(32, ${S}, 1)\n`,
		1,
	);
	s = rep(s, "\tlet lane = lid.x;\n", "\tlet lane = lid.x;\n\tlet sg = lid.y;\n", 1);
	s = rep(
		s,
		`	var M = select(-1e30, sink2, useSink);
	for (var c = 0u; c < qChunks; c++) {
		M = max(M, Pm[base + c]);
	}
	var L = select(0.0, exp2(sink2 - M), useSink);
	var O = vec4<f32>(0.0);
	for (var c = 0u; c < qChunks; c++) {
		let w = exp2(Pm[base + c] - M);
		L += w * Pl[base + c];
		O += w * Po[(base + c) * 32u + lane];
	}
`,
		`	var mLoc = -1e30;
	for (var c = sg; c < qChunks; c += ${S}u) {
		mLoc = max(mLoc, Pm[base + c]);
	}
	if (lane == 0u) { cm[sg] = mLoc; }
	workgroupBarrier();
	var M = select(-1e30, sink2, useSink);
	for (var i = 0u; i < ${S}u; i++) { M = max(M, cm[i]); }
	var lLoc = 0.0;
	var oLoc = vec4<f32>(0.0);
	for (var c = sg; c < qChunks; c += ${S}u) {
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
`,
		1,
	);
	return s;
}

/**
 * Pipeline and grid z for the shared-decode partial over `tokens` queries: dispatch
 * (kvHeads, maxChunks, z) with the returned pipeline. Requires `pipes.sharedPartials`.
 */
export function kv35SharedPartialDispatch(
	pipes: InklingKv35MultiPipelines,
	tokens: number,
): { pipeline: GPUComputePipeline; z: number } {
	checkTokens(tokens);
	if (!pipes.sharedPartials) throw new Error("shared-decode KV35 partials are not available on this device");
	const perGroup = Math.min(tokens, KV35_SHARED_MAX_QUERIES);
	return { pipeline: pipes.sharedPartials[perGroup - 1]!, z: Math.ceil(tokens / perGroup) };
}

export interface InklingKv35MultiPipelines {
	group: number;
	prep: GPUComputePipeline;
	prepSplit: GPUComputePipeline;
	partial: GPUComputePipeline;
	combine: GPUComputePipeline;
	/**
	 * Shared-decode partials; entry n - 1 serves n queries per workgroup (entry 0 is the register form). Null without
	 * 32-lane subgroups, for group > 4, or when not requested.
	 */
	sharedPartials: readonly GPUComputePipeline[] | null;
	/** Combine with 8 subgroups splitting the chunk loop; null whenever `sharedPartials` is null. */
	parallelCombine: GPUComputePipeline | null;
	/** True when `sharedPartials` were compiled with fixed 32-lane subgroups (zero map-vote barriers, zero `rs`). */
	readonly usesFixedSubgroups32?: boolean;
}

/**
 * `shared` (default `useSubgroups`) also builds the shared-decode partials and the parallel combine when the device
 * supports them (`useSubgroups` true, which callers set only for subgroups of exactly 32 lanes, and group <= 4).
 */
export function createInklingKv35MultiPipelines(
	device: GPUDevice,
	group: number,
	subgroups?: number,
	useSubgroups = true,
	shared = useSubgroups,
	lazy = false,
): InklingKv35MultiPipelines {
	if (!Number.isSafeInteger(group) || group < 1) {
		throw new RangeError(`group (${group}) must be a positive integer`);
	}
	const subgroupsOn = useSubgroups && kv35SubgroupsSupported(device);
	const make = (label: string, code: string) =>
		device.createComputePipeline({ label, layout: "auto", compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" } });
	const withShared = shared && subgroupsOn && Number.isInteger(group) && group >= 1 && group * SHARED_BLOCK <= 32;
	const usesFixedSubgroups32 = withShared && kv35FixedSubgroups32Supported(device);
	const out = {
		group,
		usesFixedSubgroups32,
		sharedPartials: withShared
			? Array.from({ length: KV35_SHARED_MAX_QUERIES }, (_, i) =>
					make(
						`kv35_hadamard_partial_shared_${i + 1}${usesFixedSubgroups32 ? "_fsg32" : ""}`,
						inklingAttentionPartialKv35SharedWGSL(i + 1, group, i === 0, usesFixedSubgroups32),
					),
				)
			: null,
		parallelCombine: withShared ? make("kv35_hadamard_combine_parallel", inklingAttentionCombineKv35ParallelWGSL(8)) : null,
	} as InklingKv35MultiPipelines;
	const bind = (key: "prep" | "prepSplit" | "partial" | "combine", create: () => GPUComputePipeline) => {
		if (!lazy) {
			(out as unknown as Record<string, unknown>)[key] = create();
			return;
		}
		Object.defineProperty(out, key, {
			enumerable: true,
			configurable: true,
			get() {
				const value = create();
				Object.defineProperty(out, key, { value, enumerable: true, writable: false, configurable: false });
				return value;
			},
		});
	};
	bind("prep", () => make("kv35_hadamard_prep_multi", inklingAttnPrepKv35MultiWGSL(subgroupsOn)));
	bind("prepSplit", () => make("kv35_hadamard_prep_split_multi", inklingAttnPrepKv35SplitMultiWGSL(subgroupsOn)));
	bind("partial", () => make("kv35_hadamard_partial_multi", inklingAttentionPartialKv35MultiWGSL(group, subgroups, subgroupsOn)));
	bind("combine", () => make("kv35_hadamard_combine_multi", inklingAttentionCombineKv35MultiWGSL(subgroupsOn)));
	return out;
}

/** Chat length from which `kv35SharedChunk` is at least CHUNK, so scratch sized for the single-token kernels fits. */
export const KV35_LONG_SCAN_MIN_POSITIONS = 16384;

/**
 * Shared-decode partial and parallel combine for one query, in the layout `inklingAttentionKv35Encoder` binds (uniform
 * from `kv35MultiAttnParams` with `chunkFor: kv35SharedChunk`). Null without 32-lane subgroups or for group > 4.
 */
export function createInklingKv35LongScanPipelines(
	device: GPUDevice,
	group: number,
): { group: number; partial: GPUComputePipeline; combine: GPUComputePipeline; readonly usesFixedSubgroups32?: boolean } | null {
	if (!kv35SubgroupsSupported(device) || group * SHARED_BLOCK > 32) return null;
	const usesFixedSubgroups32 = kv35FixedSubgroups32Supported(device);
	const make = (label: string, code: string) =>
		device.createComputePipeline({ label, layout: "auto", compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" } });
	return {
		group,
		usesFixedSubgroups32,
		partial: make(
			`kv35_hadamard_partial_shared_1${usesFixedSubgroups32 ? "_fsg32" : ""}`,
			inklingAttentionPartialKv35SharedWGSL(1, group, true, usesFixedSubgroups32),
		),
		combine: make("kv35_hadamard_combine_parallel", inklingAttentionCombineKv35ParallelWGSL(8)),
	};
}

function checkTokens(n: number): void {
	if (!Number.isInteger(n) || n < 1 || n > MAXT) throw new RangeError(`tokens must be an integer in 1..${MAXT}`);
}

function checkStride(name: string, value: number, min: number, vec4: boolean, tokens: number): number {
	if (!Number.isSafeInteger(value) || value < min || (vec4 && value % 4 !== 0)) {
		throw new RangeError(`${name} must be an integer >= ${min}${vec4 ? " and a multiple of 4" : ""}`);
	}
	const units = vec4 ? value / 4 : value;
	if (units > 0xffffffff || (tokens - 1) * units + (vec4 ? min / 4 : min) > 0x100000000) {
		throw new RangeError(`${name} span exceeds u32`);
	}
	return units;
}

/**
 * Uniform for the multi prep. `tokens[t]` carries each token's single-token prep config (position, ring, log
 * scaling...); tau is computed by the deployed `inklingPrepParams`, so every token's constants match the single path.
 * Strides are in floats: `inStride` >= the single-token inAct length, `qStride` >= numHeads * 128,
 * `rStride` >= numHeads * 16.
 */
export function kv35MultiPrepParams(
	tokens: readonly InklingPrepConfig[],
	strides: { inStride: number; qStride: number; rStride: number; rInOff?: number; vInOff?: number },
): ArrayBuffer {
	checkTokens(tokens.length);
	const first = new DataView(inklingPrepParams(tokens[0]!));
	const ab = new ArrayBuffer(48 + 16 * MAXT);
	const v = new DataView(ab);
	const numHeads = first.getUint32(0, true);
	const kvHeads = first.getUint32(4, true);
	const ring = first.getUint32(12, true);
	v.setUint32(0, numHeads, true);
	v.setUint32(4, kvHeads, true);
	v.setUint32(8, ring, true);
	v.setUint32(12, tokens.length, true);
	v.setUint32(16, first.getUint32(16, true), true); // qkClip bits
	v.setUint32(20, first.getUint32(20, true), true); // relClip bits
	v.setUint32(24, first.getUint32(24, true), true); // rmsEps bits
	v.setUint32(28, checkStride("inStride", strides.inStride, (numHeads + 2 * kvHeads) * 128 + numHeads * 16, true, tokens.length), true);
	v.setUint32(32, checkStride("qStride", strides.qStride, numHeads * 128, true, tokens.length), true);
	v.setUint32(36, checkStride("rStride", strides.rStride, numHeads * 16, false, tokens.length), true);
	const rInOff = strides.rInOff ?? 0;
	const vInOff = strides.vInOff ?? 0;
	if (!Number.isSafeInteger(rInOff) || rInOff < 0 || rInOff % 4 !== 0 || rInOff / 4 > 0xffffffff) throw new RangeError("rInOff must be a non-negative multiple of 4");
	if (!Number.isSafeInteger(vInOff) || vInOff < 0 || vInOff % 4 !== 0 || vInOff / 4 > 0xffffffff) throw new RangeError("vInOff must be a non-negative multiple of 4");
	v.setUint32(40, rInOff / 4, true);
	v.setUint32(44, vInOff / 4, true);
	const occupied = new Set<number>();
	tokens.forEach((cfg, t) => {
		if (!Number.isSafeInteger(cfg.position) || cfg.position < 0 || cfg.position > 0xffffffff) throw new RangeError("position must fit u32");
		const slot = ring === 0 ? cfg.position : cfg.position % ring;
		if (occupied.has(slot)) throw new RangeError("multi prep tokens must write distinct KV slots");
		occupied.add(slot);
		const one = new DataView(inklingPrepParams(cfg));
		for (const [off, name] of [[0, "numHeads"], [4, "kvHeads"], [12, "ring"], [16, "qkClip"], [20, "relClip"], [24, "rmsEps"]] as const) {
			if (one.getUint32(off, true) !== first.getUint32(off, true)) throw new RangeError(`all tokens must share ${name}`);
		}
		v.setUint32(48 + 16 * t, one.getUint32(8, true), true); // position
		v.setUint32(48 + 16 * t + 4, one.getUint32(28, true), true); // tau bits
	});
	return ab;
}

/** Byte size of the `kv35MultiAttnParams` uniform. */
export const kv35MultiAttnParamsBytes = 64 + 16 * MAXT;

/**
 * Uniform for the multi partial + combine. `queries[t]` is each query's single-token attention step; start, chunks,
 * flags and scale come from the deployed `inklingAttentionParams`. Strides are in floats. Each query's chunk length
 * goes to `q[t].w`. With `chunkFor` (for example `kv35SharedChunk`) every query gets its own chunk length from its
 * seqLen; such params are for the shared-decode partial only, since the multi partial reads the one `chunkSize`.
 */
export function kv35MultiAttnParams(
	queries: readonly InklingAttentionStep[],
	o: {
		kvHeads: number;
		numHeads: number;
		qStride: number;
		rStride: number;
		outStride: number;
		gateStride: number;
		/** Floats between consecutive tokens' sink rows (default numHeads; 0 = every token shares one row). */
		sinkStride?: number;
		chunk?: number;
		/** Per-query chunk length from the query's seqLen (a multiple of 8); overrides `chunk` for every query. */
		chunkFor?: (seqLen: number) => number;
	},
): { params: ArrayBuffer; maxChunks: number } {
	checkTokens(queries.length);
	if (
		!Number.isSafeInteger(o.kvHeads) ||
		o.kvHeads < 1 ||
		!Number.isSafeInteger(o.numHeads) ||
		o.numHeads < o.kvHeads ||
		o.numHeads % o.kvHeads !== 0
	) {
		throw new RangeError(`numHeads (${o.numHeads}) must be a positive multiple of kvHeads (${o.kvHeads})`);
	}
	const chunk = o.chunk ?? CHUNK;
	if (!Number.isSafeInteger(chunk) || chunk < 1 || chunk > 0xffffffff) {
		throw new RangeError(`chunk (${chunk}) must be a positive u32`);
	}
	const singles = queries.map((q) => {
		if (!Number.isSafeInteger(q.seqLen) || q.seqLen < 1 || q.seqLen > 0xffffffff) throw new RangeError("seqLen must be a positive u32");
		const qChunk = o.chunkFor ? o.chunkFor(q.seqLen) : chunk;
		if (o.chunkFor && (!Number.isSafeInteger(qChunk) || qChunk < 8 || qChunk % 8 !== 0 || qChunk > 0xffff)) {
			throw new RangeError("chunkFor must return a positive multiple of 8");
		}
		return new DataView(inklingAttentionParams(q, o.kvHeads, qChunk));
	});
	const first = singles[0]!;
	const maxChunks = Math.max(...singles.map((d) => d.getUint32(12, true)));
	kv35MultiScratchSizes(queries.length, o.numHeads, maxChunks);
	const ring = first.getUint32(8, true);
	const end = Math.max(...queries.map((q) => q.seqLen));
	const start = Math.min(...singles.map((d) => d.getUint32(4, true)));
	if (ring > 0 && end - start > ring) throw new RangeError("ring cannot hold the full multi-query attention span");
	const ab = new ArrayBuffer(kv35MultiAttnParamsBytes);
	const v = new DataView(ab);
	v.setUint32(0, o.kvHeads, true);
	v.setUint32(4, chunk, true);
	v.setUint32(8, first.getUint32(24, true), true); // relExtent
	v.setUint32(12, first.getUint32(28, true), true); // flags
	v.setUint32(16, first.getUint32(32, true), true); // scale bits
	v.setUint32(20, first.getUint32(8, true), true); // ring
	v.setUint32(24, maxChunks, true);
	v.setUint32(28, o.numHeads, true);
	v.setUint32(32, checkStride("qStride", o.qStride, o.numHeads * 128, true, queries.length), true);
	v.setUint32(36, checkStride("rStride", o.rStride, o.numHeads * 16, false, queries.length), true);
	v.setUint32(40, checkStride("outStride", o.outStride, o.numHeads * 128, true, queries.length), true);
	v.setUint32(44, checkStride("gateStride", o.gateStride, o.numHeads * 128, true, queries.length), true);
	v.setUint32(48, queries.length, true);
	const sinkStride = o.sinkStride ?? o.numHeads;
	v.setUint32(52, sinkStride === 0 ? 0 : checkStride("sinkStride", sinkStride, o.numHeads, false, queries.length), true);
	singles.forEach((d, t) => {
		for (const [off, name] of [[8, "ring"], [24, "relExtent"], [28, "flags"], [32, "scale"]] as const) {
			if (d.getUint32(off, true) !== first.getUint32(off, true)) throw new RangeError(`all queries must share ${name}`);
		}
		v.setUint32(64 + 16 * t, d.getUint32(0, true), true); // seqLen
		v.setUint32(64 + 16 * t + 4, d.getUint32(4, true), true); // start
		v.setUint32(64 + 16 * t + 8, d.getUint32(12, true), true); // chunks
		v.setUint32(64 + 16 * t + 12, d.getUint32(20, true), true); // chunk length
	});
	return { params: ab, maxChunks };
}

/** Scratch floats the multi partial needs: Pm / Pl rows and Po vec4 rows for T queries. */
export function kv35MultiScratchSizes(tokens: number, numHeads: number, maxChunks: number): { rows: number; pmBytes: number; poBytes: number } {
	checkTokens(tokens);
	if (!Number.isSafeInteger(numHeads) || numHeads < 1 || !Number.isSafeInteger(maxChunks) || maxChunks < 1 || maxChunks > 65535) {
		throw new RangeError("invalid multi attention scratch shape");
	}
	const rows = tokens * numHeads * maxChunks;
	if (rows * 32 > 0x100000000) throw new RangeError("multi attention scratch span exceeds u32");
	return { rows, pmBytes: rows * 4, poBytes: rows * 32 * 16 };
}

