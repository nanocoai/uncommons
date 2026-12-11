// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Production Inkling 2 Mini single-token WebGPU decode attention kernels:
//   1. inklingAttnPrep (<= 7 storage buffers): fused per-visit Q/K/R L2-clip (with learned
//      q_scale / rel_scale), unweighted V RMSNorm, global-layer log position scaling
//      tau = 1 + alpha * ln(max((pos + 1) / n_floor, 1)), and direct KV cache write in either
//      f16 (matching attention.ts) or 128-byte-aligned affine Q8 group-64 format.
//   2. inklingAttentionPartial (8 storage buffers): 8-subgroup GQA flash-decoding over f16 or
//      128-byte-aligned Q8 KV slots (linear global or 1024-token sliding ring) using native
//      exp2() softmax, single-instruction unpack4x8unorm Q8 decode, on-the-fly banded
//      relative-position bias dot(r[h], RelTable[dist]) for 0 <= dist < rel_extent, and a
//      zero-overhead hoisted fast loop for long-context chunks beyond rel_extent.
//   3. inklingAttentionCombine (6 storage buffers): merges partial chunks, folds per-head
//      query-dependent learned attention sinks into the softmax denominator (virtual zero-value
//      token), and applies the fused output sigmoid gate (out = (O / L) * sigmoid(gate)).
//
// All kernels fit within WebGPU's default maxStorageBuffersPerShaderStage = 8.
// Matches thinkingmachines/Inkling-2-Mini @ fcd43a4 (modeling_inkling2_loop.py) and
// Quorafind/inkling2-mlx @ 495e4a9 (fused.py, decode_kernels.py, decode_attention.py).

export const HEAD_DIM = 128;
export const D_REL = 16;
export const REL_EXTENT = 1024;
export const SLIDING_WINDOW = 1024;
export const QK_L2_CLIP = 22.627416997969522;
export const REL_L2_CLIP = 8.0;
export const LOG_SCALING_ALPHA = 0.1;
export const LOG_SCALING_N_FLOOR = 8192;
export const RMS_NORM_EPS = 1e-6;
export const CHUNK = 128;
export const Q8_GROUP = 64;
export const Q8_GROUPS_PER_HEAD = HEAD_DIM / Q8_GROUP; // 2
export const LOG2E = Math.LOG2E;

export type KvFormat = "f16" | "q8";

const defaultSubgroups = (group: number) => (group <= 3 ? 8 : group <= 4 ? 4 : 2);
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

/** u32 words per K (or V) slot in f16 format (pack2x16float, identical to inference/webgpu/attention.ts). */
export const kvSlotWordsF16 = (positions: number, kvHeads: number) => positions * kvHeads * (HEAD_DIM / 2);

/**
 * Interleaved K+V payload words in 128-byte-aligned Q8 format:
 *   For each (pos, kvHead), words [0..31] hold K (128 B) and words [32..63] hold V (128 B).
 *   Adjacent K+V avoids 32 MiB power-of-2 cache-set aliasing at 32K context and needs no slotCapacity stride.
 */
export const kvCombinedWordsQ8 = (positions: number, kvHeads: number) => positions * kvHeads * (HEAD_DIM / 4) * 2;

/**
 * Interleaved KMeta+VMeta words in Q8 format:
 *   For each (pos, kvHead), one vec4<u32> = [kMeta0, kMeta1, vMeta0, vMeta1] (16 B, single load).
 */
export const kvCombinedMetaWordsQ8 = (positions: number, kvHeads: number) => positions * kvHeads * Q8_GROUPS_PER_HEAD * 2;

/** Pack single-token inputs into the contiguous inAct layout [qIn | kIn | vIn | rIn]. */
export function packPrepInputs(qIn: Float32Array, kIn: Float32Array, vIn: Float32Array, rIn: Float32Array): Float32Array {
	const out = new Float32Array(qIn.length + kIn.length + vIn.length + rIn.length);
	let off = 0;
	out.set(qIn, off);
	off += qIn.length;
	out.set(kIn, off);
	off += kIn.length;
	out.set(vIn, off);
	off += vIn.length;
	out.set(rIn, off);
	return out;
}

/** Pack per-layer clip scales into the contiguous scales layout [qScale | relScale]. */
export function packPrepScales(qScale: Float32Array, relScale: Float32Array): Float32Array {
	const out = new Float32Array(qScale.length + relScale.length);
	out.set(qScale, 0);
	out.set(relScale, qScale.length);
	return out;
}

export interface InklingAttentionStep {
	/** Tokens in the context including the new one (new token sits at position seqLen - 1). */
	seqLen: number;
	/** Attend to the last `window` positions only (0 = full causal history). */
	window: number;
	/** Ring capacity if slot is a ring buffer (0 = linear slot position t). */
	ring: number;
	/** Relative-position bias extent (default 1024; 0 disables relative bias). */
	relExtent?: number;
	/** Enable per-head learned attention sinks (default true). */
	useSink?: boolean;
	/** Enable fused output sigmoid gate (default true). */
	useGate?: boolean;
}

export function inklingAttentionSpan(step: InklingAttentionStep, chunk = CHUNK) {
	if (!Number.isSafeInteger(step.seqLen) || step.seqLen < 1 || step.seqLen > 0xffffffff) {
		throw new RangeError("seqLen must be an integer in [1, 2^32 - 1]");
	}
	if (!Number.isSafeInteger(step.window) || step.window < 0 || step.window > 0xffffffff) {
		throw new RangeError("window must be a non-negative u32 integer");
	}
	if (!Number.isSafeInteger(step.ring) || step.ring < 0 || step.ring > 0xffffffff) {
		throw new RangeError("ring must be a non-negative u32 integer");
	}
	if (!Number.isSafeInteger(chunk) || chunk < 1 || chunk > 0xffffffff) {
		throw new RangeError("chunk must be a positive u32 integer");
	}
	if (step.ring > 0 && (step.window < 1 || step.window > step.ring)) {
		throw new RangeError("ring slot requires 1 <= window <= ring");
	}
	const start = step.window > 0 ? Math.max(0, step.seqLen - step.window) : 0;
	return { start, chunks: Math.ceil((step.seqLen - start) / chunk) };
}

/**
 * Uniform buffer (48 bytes) for inklingAttentionPartial & inklingAttentionCombine:
 *   u32[0..7]: seqLen, start, ring, chunks, kvHeads, chunkSize, relExtent, flags (bit0=useSink, bit1=useGate)
 *   f32[8]:    scale (1 / sqrt(128))
 */
export function inklingAttentionParams(
	step: InklingAttentionStep,
	kvHeads: number,
	chunk = CHUNK,
	scale = 1 / Math.sqrt(HEAD_DIM),
): ArrayBuffer {
	const { start, chunks } = inklingAttentionSpan(step, chunk);
	if (!Number.isSafeInteger(kvHeads) || kvHeads < 1 || kvHeads > 65535) {
		throw new RangeError(`kvHeads (${kvHeads}) must be an integer in [1, 65535]`);
	}
	const relExtent = step.relExtent ?? REL_EXTENT;
	if (!Number.isSafeInteger(relExtent) || relExtent < 0 || relExtent > 0xffffffff) {
		throw new RangeError(`relExtent (${relExtent}) must be a non-negative u32 integer`);
	}
	const sc = Math.fround(scale);
	if (!Number.isFinite(sc) || sc <= 0) {
		throw new RangeError(`scale (${scale}) must be finite > 0 in f32`);
	}
	const flags = (step.useSink === false ? 0 : 1) | (step.useGate === false ? 0 : 2);
	const buf = new ArrayBuffer(48);
	new Uint32Array(buf, 0, 8).set([step.seqLen, start, step.ring, chunks, kvHeads, chunk, relExtent, flags]);
	new Float32Array(buf, 32, 1)[0] = sc;
	return buf;
}

export interface InklingPrepConfig {
	numHeads: number;
	kvHeads: number;
	/** 0-based position of the new token (seqLen - 1). */
	position: number;
	/** Ring capacity (0 = linear slot at `position`). */
	ring: number;
	/** Enable global-layer log position scaling on Q and R. */
	logScaling: boolean;
	qkClip?: number;
	relClip?: number;
	rmsEps?: number;
	logAlpha?: number;
	logNFloor?: number;
}

/** Compute exact Inkling log position scale tau = 1 + alpha * ln(max((pos + 1) / nFloor, 1)). */
export function inklingLogScaleTau(
	position: number,
	logScaling: boolean,
	alpha = LOG_SCALING_ALPHA,
	nFloor = LOG_SCALING_N_FLOOR,
): number {
	if (!Number.isSafeInteger(position) || position < 0) throw new RangeError("position must be a non-negative integer");
	if (!logScaling) return 1.0;
	if (!Number.isFinite(alpha)) throw new RangeError(`logAlpha (${alpha}) must be finite`);
	if (!Number.isFinite(nFloor) || nFloor <= 0) throw new RangeError(`logNFloor (${nFloor}) must be finite > 0`);
	const ratio = Math.max((position + 1) / nFloor, 1.0);
	return 1.0 + alpha * Math.log(ratio);
}

/**
 * Uniform buffer (32 bytes) for inklingAttnPrep:
 *   u32[0..3]: numHeads, kvHeads, position, ring
 *   f32[4..7]: qkClip, relClip, rmsEps, tau
 */
export function inklingPrepParams(cfg: InklingPrepConfig): ArrayBuffer {
	if (!Number.isSafeInteger(cfg.numHeads) || cfg.numHeads < 1 || cfg.numHeads > 65535) {
		throw new RangeError(`numHeads (${cfg.numHeads}) must be an integer in [1, 65535]`);
	}
	if (!Number.isSafeInteger(cfg.kvHeads) || cfg.kvHeads < 1 || cfg.kvHeads > 65535) {
		throw new RangeError(`kvHeads (${cfg.kvHeads}) must be an integer in [1, 65535]`);
	}
	if (!Number.isSafeInteger(cfg.position) || cfg.position < 0 || cfg.position > 0xffffffff) {
		throw new RangeError("position must be a non-negative u32 integer");
	}
	if (!Number.isSafeInteger(cfg.ring) || cfg.ring < 0 || cfg.ring > 0xffffffff) {
		throw new RangeError("ring must be a non-negative u32 integer");
	}
	const qkClip = Math.fround(cfg.qkClip ?? QK_L2_CLIP);
	const relClip = Math.fround(cfg.relClip ?? REL_L2_CLIP);
	const rmsEps = Math.fround(cfg.rmsEps ?? RMS_NORM_EPS);
	if (!Number.isFinite(qkClip) || qkClip < 0) throw new RangeError(`qkClip (${cfg.qkClip}) must be finite >= 0`);
	if (!Number.isFinite(relClip) || relClip < 0) throw new RangeError(`relClip (${cfg.relClip}) must be finite >= 0`);
	if (!Number.isFinite(rmsEps) || rmsEps < 0) throw new RangeError(`rmsEps (${cfg.rmsEps}) must be finite >= 0`);
	const tau = inklingLogScaleTau(
		cfg.position,
		cfg.logScaling,
		cfg.logAlpha ?? LOG_SCALING_ALPHA,
		cfg.logNFloor ?? LOG_SCALING_N_FLOOR,
	);
	const buf = new ArrayBuffer(32);
	new Uint32Array(buf, 0, 4).set([cfg.numHeads, cfg.kvHeads, cfg.position, cfg.ring]);
	new Float32Array(buf, 16, 4).set([qkClip, relClip, rmsEps, tau]);
	return buf;
}

/** Transpose HF `rel_logits_proj.proj` [dRel, relExtent] into GPU-contiguous RelTable [relExtent, dRel]. */
export function transposeRelProj(proj: Float32Array, dRel = D_REL, relExtent = REL_EXTENT): Float32Array {
	if (proj.length !== dRel * relExtent) {
		throw new RangeError(`Expected rel_logits_proj length ${dRel * relExtent}, got ${proj.length}`);
	}
	const table = new Float32Array(relExtent * dRel);
	for (let d = 0; d < dRel; d++) {
		for (let dist = 0; dist < relExtent; dist++) {
			table[dist * dRel + d] = proj[d * relExtent + dist]!;
		}
	}
	return table;
}

const ATTN_PARAMS_WGSL = /* wgsl */ `
struct AttnParams {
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
}
@group(0) @binding(0) var<uniform> p: AttnParams;`;

/**
 * Fused pre-attention prep + KV cache write (1 dispatch per visit, 32 threads/workgroup, 6 storage buffers).
 * Bindings:
 *   f16: 0 params, 1 inAct, 2 scales, 3 qOut, 4 rOut, 5 KSlot (vec2<u32>), 6 VSlot (vec2<u32>)
 *   q8:  0 params, 1 inAct, 2 scales, 3 qOut, 4 rOut, 5 KVData (u32, K|V), 6 KVMeta (u32, KMeta|VMeta)
 */
export function inklingAttnPrepWGSL(kvFormat: KvFormat, useSubgroups = true): string {
	const sgHeader = useSubgroups
		? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n"
		: "";
	const wgDecl =
		kvFormat === "q8"
			? "var<workgroup> wgSum: array<f32, 32>;\nvar<workgroup> wgMin: array<f32, 32>;\nvar<workgroup> wgMax: array<f32, 32>;"
			: "var<workgroup> wgSum: array<f32, 32>;";
	const sgInputs = useSubgroups
		? ", @builtin(subgroup_id) sg: u32, @builtin(num_subgroups) sgCount: u32"
		: "";

	const reduceSum = (varName: string, initVal: string) =>
		useSubgroups
			? `let _sg_${varName} = subgroupAdd(${initVal});
		var ${varName} = _sg_${varName};
		if (sgCount > 1u) {
			wgSum[lane] = 0.0;
			workgroupBarrier();
			if (subgroupElect()) { wgSum[sg] = _sg_${varName}; }
			workgroupBarrier();
			${varName} = wgSum[0];
			for (var _i_${varName} = 1u; _i_${varName} < sgCount; _i_${varName}++) {
				${varName} += wgSum[_i_${varName}];
			}
			workgroupBarrier();
		}`
			: `wgSum[lane] = ${initVal};
		workgroupBarrier();
		if (lane < 16u) { wgSum[lane] += wgSum[lane + 16u]; } workgroupBarrier();
		if (lane < 8u) { wgSum[lane] += wgSum[lane + 8u]; } workgroupBarrier();
		if (lane < 4u) { wgSum[lane] += wgSum[lane + 4u]; } workgroupBarrier();
		if (lane < 2u) { wgSum[lane] += wgSum[lane + 2u]; } workgroupBarrier();
		if (lane == 0u) { wgSum[0] += wgSum[1]; } workgroupBarrier();
		let ${varName} = wgSum[0];`;

	const kvDecls =
		kvFormat === "f16"
			? `@group(0) @binding(5) var<storage, read_write> KSlot: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> VSlot: array<vec2<u32>>;`
			: `@group(0) @binding(5) var<storage, read_write> KVData: array<u32>;
@group(0) @binding(6) var<storage, read_write> KVMeta: array<u32>;`;

	const kvStoreBlock = (isV: boolean) =>
		kvFormat === "f16"
			? `let base = (slotPos * p.kvHeads + h) * 32u + lane;
		${isV ? "VSlot" : "KSlot"}[base] = vec2<u32>(pack2x16float(outV.xy), pack2x16float(outV.zw));`
			: `let lo4 = min(min(outV.x, outV.y), min(outV.z, outV.w));
		let hi4 = max(max(outV.x, outV.y), max(outV.z, outV.w));
		wgMin[lane] = lo4;
		wgMax[lane] = hi4;
		workgroupBarrier();
		let grp = lane >> 4u;
		let gBase = grp * 16u;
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
		let gMin = wgMin[gBase];
		let gSpan = wgMax[gBase] - gMin;
		let packedMeta = pack2x16float(vec2<f32>(gSpan, gMin));
		let sb = unpack2x16float(packedMeta);
		let invSpan = select(0.0, 1.0 / sb.x, sb.x > 0.0);
		let norm = clamp((outV - vec4<f32>(sb.y)) * invSpan, vec4<f32>(0.0), vec4<f32>(1.0));
		let headSlot = slotPos * p.kvHeads + h;
		KVData[headSlot * 64u + ${isV ? "32u" : "0u"} + lane] = pack4x8unorm(norm);
		if ((lane & 15u) == 0u) {
			KVMeta[headSlot * 4u + ${isV ? "2u" : "0u"} + grp] = packedMeta;
		}`;

	return /* wgsl */ `${sgHeader}struct PrepParams {
	numHeads: u32,
	kvHeads: u32,
	position: u32,
	ring: u32,
	qkClip: f32,
	relClip: f32,
	rmsEps: f32,
	tau: f32,
}
@group(0) @binding(0) var<uniform> p: PrepParams;
@group(0) @binding(1) var<storage, read> inAct: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> scales: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> qOut: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> rOut: array<f32>;
${kvDecls}
${wgDecl}

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${sgInputs}) {
	let lane = lid.x;
	let row = wg.x;
	let H = p.numHeads;
	let KV = p.kvHeads;
	let slotPos = select(p.position, p.position % p.ring, p.ring > 0u);

	if (row < H) {
		let idx = row * 32u + lane;
		let xv = inAct[idx] * scales[idx];
		${reduceSum("ss", "dot(xv, xv)")}
		let f = min(p.qkClip / (sqrt(ss) + 1e-6), 1.0);
		qOut[idx] = (xv * f) * p.tau;
		return;
	}
	if (row < H + KV) {
		let h = row - H;
		let xv = inAct[(H + h) * 32u + lane];
		${reduceSum("ss", "dot(xv, xv)")}
		let f = min(p.qkClip / (sqrt(ss) + 1e-6), 1.0);
		let outV = xv * f;
		${kvStoreBlock(false)}
		return;
	}
	if (row < H + 2u * KV) {
		let h = row - H - KV;
		let xv = inAct[(H + KV + h) * 32u + lane];
		${reduceSum("ss", "dot(xv, xv)")}
		let invRms = inverseSqrt(ss / 128.0 + p.rmsEps);
		let outV = xv * invRms;
		${kvStoreBlock(true)}
		return;
	}
	let h = row - H - 2u * KV;
	if (h < H) {
		var a = 0.0;
		if (lane < ${D_REL}u) {
			let rVecBase = (H + 2u * KV) * 32u + h * 4u;
			let sVecBase = H * 32u + h * 4u;
			let vIdx = lane >> 2u;
			let comp = lane & 3u;
			a = inAct[rVecBase + vIdx][comp] * scales[sVecBase + vIdx][comp];
		}
		${reduceSum("ss", "a * a")}
		let f = min(p.relClip / (sqrt(ss) + 1e-6), 1.0);
		if (lane < ${D_REL}u) {
			rOut[h * ${D_REL}u + lane] = (a * f) * p.tau;
		}
	}
}`;
}

/**
 * Partial pass for Inkling 2 Mini GQA flash-decoding with on-the-fly banded relative-position bias,
 * native exp2() online softmax, single-instruction unpack4x8unorm Q8 decode, and a hoisted zero-bias
 * fast loop for long-context chunks entirely outside rel_extent.
 *
 * Bindings (exactly 8 storage buffers for both f16 and Q8):
 *   f16: 0 params, 1 Q, 2 KSlot,  3 VSlot,  4 Pm, 5 Pl, 6 Po, 7 R, 8 RelTable
 *   q8:  0 params, 1 Q, 2 KVData, 3 KVMeta, 4 Pm, 5 Pl, 6 Po, 7 R, 8 RelTable
 */
export function inklingAttentionPartialWGSL(
	group: number,
	kvFormat: KvFormat = "f16",
	subgroups = defaultSubgroups(group),
	useSubgroups = true,
): string {
	const G = range(group);
	const SUBGROUPS = subgroups;
	if (SUBGROUPS * group * 32 * 16 + SUBGROUPS * group * 8 + SUBGROUPS * 32 * 4 > 16384) {
		throw new RangeError("subgroups * group exceeds 16 KB workgroup storage limit");
	}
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

	const kvSetup = kvFormat === "f16" ? "" : `	let grp = lane >> 4u;`;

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

	const fastBodySg = G.map(
		(g) => `			{
				let s = subgroupAdd(dot(q${g}, k));
				let mNew = max(m${g}, s);
				let corr = exp2(m${g} - mNew);
				let e = exp2(s - mNew);
				l${g} = l${g} * corr + e;
				o${g} = o${g} * corr + e * v;
				m${g} = mNew;
			}`,
	).join("\n");

	const biasedBodySg = G.map(
		(g) => `			{
				var s = subgroupAdd(dot(q${g}, k));
				if (hasBias) {
					s += subgroupAdd(rq${g} * relVal);
				}
				let mNew = max(m${g}, s);
				let corr = exp2(m${g} - mNew);
				let e = exp2(s - mNew);
				l${g} = l${g} * corr + e;
				o${g} = o${g} * corr + e * v;
				m${g} = mNew;
			}`,
	).join("\n");

	const wgDotBody = (g: number, valExpr: string) => `			{
				let _db = sg * 32u;
				wgDot[_db + lane] = ${valExpr};
				workgroupBarrier();
				if (lane < 16u) { wgDot[_db + lane] += wgDot[_db + lane + 16u]; } workgroupBarrier();
				if (lane < 8u) { wgDot[_db + lane] += wgDot[_db + lane + 8u]; } workgroupBarrier();
				if (lane < 4u) { wgDot[_db + lane] += wgDot[_db + lane + 4u]; } workgroupBarrier();
				if (lane < 2u) { wgDot[_db + lane] += wgDot[_db + lane + 2u]; } workgroupBarrier();
				let s = wgDot[_db] + wgDot[_db + 1u];
				workgroupBarrier();
				if (valid) {
					let mNew = max(m${g}, s);
					let corr = exp2(m${g} - mNew);
					let e = exp2(s - mNew);
					l${g} = l${g} * corr + e;
					o${g} = o${g} * corr + e * v;
					m${g} = mNew;
				}
			}`;

	const fastBodyWg = G.map((g) => wgDotBody(g, `dot(q${g}, k)`)).join("\n");
	const biasedBodyWg = G.map((g) => wgDotBody(g, `dot(q${g}, k) + select(0.0, rq${g} * relVal, hasBias)`)).join("\n");

	const fastLoopWg = `		for (var tb = t0; tb < t1; tb += ${SUBGROUPS}u) {
			let tRaw = tb + sg;
			let valid = tRaw < t1;
			let t = min(tRaw, t1 - 1u);
			let slotPos = select(t, t % p.ring, p.ring > 0u);
			${loadKV}
${fastBodyWg}
		}`;

	const biasedLoopWg = `		for (var tb = t0; tb < t1; tb += ${SUBGROUPS}u) {
			let tRaw = tb + sg;
			let valid = tRaw < t1;
			let t = min(tRaw, t1 - 1u);
			let slotPos = select(t, t % p.ring, p.ring > 0u);
			${loadKV}
			let dist = qPos - t;
			let hasBias = valid && dist < p.relExtent;
			var relVal = 0.0;
			if (hasBias && lane < ${D_REL}u) {
				relVal = RelTable[dist * ${D_REL}u + lane];
			}
${biasedBodyWg}
		}`;

	const fastLoop = useSubgroups
		? `		if (fullSubgroups) {
			for (var t = t0 + sg; t < t1; t += ${SUBGROUPS}u) {
				let slotPos = select(t, t % p.ring, p.ring > 0u);
				${loadKV}
${fastBodySg}
			}
		} else {
${fastLoopWg}
		}`
		: fastLoopWg;

	const biasedLoop = useSubgroups
		? `		if (fullSubgroups) {
			for (var t = t0 + sg; t < t1; t += ${SUBGROUPS}u) {
				let slotPos = select(t, t % p.ring, p.ring > 0u);
				${loadKV}
				let dist = qPos - t;
				let hasBias = dist < p.relExtent;
				var relVal = 0.0;
				if (hasBias && lane < ${D_REL}u) {
					relVal = RelTable[dist * ${D_REL}u + lane];
				}
${biasedBodySg}
			}
		} else {
${biasedLoopWg}
		}`
		: biasedLoopWg;

	const sgHeader = useSubgroups
		? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n"
		: "";
	const sgInputs = useSubgroups
		? ", @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32"
		: "";
	// WGSL 15.5: a reported subgroup size is a maximum. Full participation requires
	// sgSize == 32 and exactly SUBGROUPS subgroups covering all 32 * SUBGROUPS threads;
	// otherwise local IDs + uniform-barrier wgDot partition every 128-dim dot safely.
	const laneMapping = useSubgroups
		? `	let fullSubgroups = sgSize == 32u && sgCount == ${SUBGROUPS}u;
	let lane = select(lid.x, sgLane, fullSubgroups);
	let sg = select(lid.y, sgId, fullSubgroups);`
		: `	let lane = lid.x;
	let sg = lid.y;`;

	return /* wgsl */ `${sgHeader}const LOG2E: f32 = 1.4426950408889634;
${ATTN_PARAMS_WGSL}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
${kvDecl}
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> R: array<f32>;
@group(0) @binding(8) var<storage, read> RelTable: array<f32>;

var<workgroup> wm: array<f32, ${SUBGROUPS * group}>;
var<workgroup> wl: array<f32, ${SUBGROUPS * group}>;
var<workgroup> wo: array<vec4<f32>, ${SUBGROUPS * group * 32}>;
var<workgroup> wgDot: array<f32, ${SUBGROUPS * 32}>;

@compute @workgroup_size(32, ${SUBGROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${sgInputs}) {
${laneMapping}
	let h = wg.x;
	let c = wg.y;
	let qPos = p.seqLen - 1u;
	let qScale2 = p.scale * LOG2E;
${kvSetup}
${G.map(
	(g) => `	let q${g} = Q[(h * ${group}u + ${g}u) * 32u + lane] * qScale2;
	var m${g} = -1e30; var l${g} = 0.0; var o${g} = vec4<f32>(0.0);`,
).join("\n")}
	let t0 = p.start + c * p.chunkSize;
	let t1 = min(t0 + p.chunkSize, p.seqLen);
	// Chunk-uniform check: skip RelTable & R completely when the newest position in this chunk is outside relExtent
	let chunkHasBias = p.relExtent > 0u && (qPos - (t1 - 1u)) < p.relExtent;
	if (!chunkHasBias) {
${fastLoop}
	} else {
${G.map(
	(g) => `		let rq${g} = select(0.0, R[(h * ${group}u + ${g}u) * ${D_REL}u + lane] * LOG2E, lane < ${D_REL}u);`,
).join("\n")}
${biasedLoop}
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
		let row = (h * ${group}u + g) * p.chunks + c;
		Po[row * 32u + lane] = O;
		if (lane == 0u) { Pm[row] = M; Pl[row] = L; }
	}
}`;
}

/**
 * Combine pass with fused per-head attention sinks (virtual zero-value logit, in base-2 log space
 * matching partial's exp2) and fused output sigmoid gate.
 * Bindings (6 storage buffers): 0 params, 4 Pm, 5 Pl, 6 Po, 7 Out [H*128], 8 Sinks [H], 9 Gate [H*128].
 */
export const INKLING_ATTENTION_COMBINE_WGSL = /* wgsl */ `
const LOG2E: f32 = 1.4426950408889634;
${ATTN_PARAMS_WGSL}
@group(0) @binding(4) var<storage, read> Pm: array<f32>;
@group(0) @binding(5) var<storage, read> Pl: array<f32>;
@group(0) @binding(6) var<storage, read> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> Out: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> Sinks: array<f32>;
@group(0) @binding(9) var<storage, read> Gate: array<vec4<f32>>;

fn sigmoid4(x: vec4<f32>) -> vec4<f32> {
	let c = clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0));
	return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-c));
}

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let head = wg.x;
	let base = head * p.chunks;
	let useSink = (p.flags & 1u) != 0u;
	let useGate = (p.flags & 2u) != 0u;
	let sink2 = Sinks[head] * LOG2E;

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
	if (useGate) {
		res = res * sigmoid4(Gate[head * 32u + lane]);
	}
	Out[head * 32u + lane] = res;
}`;

export interface InklingAttentionPipelines {
	group: number;
	kvFormat: KvFormat;
	prep: GPUComputePipeline;
	partial: GPUComputePipeline;
	combine: GPUComputePipeline;
}

export function createInklingAttentionPipelines(
	device: GPUDevice,
	group: number,
	kvFormat: KvFormat = "f16",
	subgroups?: number,
	useSubgroupsPrep = true,
): InklingAttentionPipelines {
	if (!Number.isInteger(group) || group < 1 || group > 8) {
		throw new RangeError("group must be 1..8 query heads per KV head");
	}
	const hasSubgroups = device.features.has("subgroups");
	const hasSubgroupId = globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false;
	const sgInfo = (
		device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
	).adapterInfo;
	const prepSubgroups = useSubgroupsPrep && hasSubgroups && hasSubgroupId;
	const partialSubgroups = prepSubgroups && sgInfo?.subgroupMinSize === 32 && sgInfo?.subgroupMaxSize === 32;
	const make = (code: string) =>
		device.createComputePipeline({
			layout: "auto",
			compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
		});
	return {
		group,
		kvFormat,
		prep: make(inklingAttnPrepWGSL(kvFormat, prepSubgroups)),
		partial: make(inklingAttentionPartialWGSL(group, kvFormat, subgroups, partialSubgroups)),
		combine: make(INKLING_ATTENTION_COMBINE_WGSL),
	};
}

export function createInklingAttentionScratch(device: GPUDevice, heads: number, maxChunks: number) {
	if (!Number.isSafeInteger(heads) || heads < 1) throw new RangeError(`heads (${heads}) must be an integer >= 1`);
	if (!Number.isSafeInteger(maxChunks) || maxChunks < 1) {
		throw new RangeError(`maxChunks (${maxChunks}) must be an integer >= 1`);
	}
	const allocated: GPUBuffer[] = [];
	try {
		const make = (bytes: number) => {
			const buffer = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE });
			allocated.push(buffer);
			return buffer;
		};
		return {
			m: make(heads * maxChunks * 4),
			l: make(heads * maxChunks * 4),
			o: make(heads * maxChunks * HEAD_DIM * 4),
		};
	} catch (error) {
		for (const buffer of allocated) buffer.destroy();
		throw error;
	}
}

export interface InklingPrepBindings {
	params: GPUBuffer;
	inAct: GPUBuffer;
	scales: GPUBuffer;
	qOut: GPUBuffer;
	rOut: GPUBuffer;
	/** For f16: KSlot. For q8: combined KVData (K followed by V). */
	slotA: GPUBuffer;
	/** For f16: VSlot. For q8: combined KVMeta (KMeta followed by VMeta). */
	slotB: GPUBuffer;
}

export function inklingPrepCall(
	device: GPUDevice,
	pipes: InklingAttentionPipelines,
	b: InklingPrepBindings,
	numHeads: number,
	kvHeads: number,
) {
	const list: [number, GPUBuffer][] = [
		[0, b.params],
		[1, b.inAct],
		[2, b.scales],
		[3, b.qOut],
		[4, b.rOut],
		[5, b.slotA],
		[6, b.slotB],
	];
	const bg = device.createBindGroup({
		layout: pipes.prep.getBindGroupLayout(0),
		entries: list.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
	});
	const workgroups = 2 * numHeads + 2 * kvHeads;
	return (pass: GPUComputePassEncoder) => {
		pass.setPipeline(pipes.prep);
		pass.setBindGroup(0, bg);
		pass.dispatchWorkgroups(workgroups);
	};
}

export interface InklingAttentionBindings {
	params: GPUBuffer;
	q: GPUBuffer;
	r: GPUBuffer;
	relTable: GPUBuffer;
	/** A whole buffer, or a slice of one (for example a fused projection output). */
	sinks: GPUBuffer | GPUBufferBinding;
	gate: GPUBuffer | GPUBufferBinding;
	/** For f16: KSlot. For q8: combined KVData (K followed by V). */
	slotA: GPUBuffer;
	/** For f16: VSlot. For q8: combined KVMeta (KMeta followed by VMeta). */
	slotB: GPUBuffer;
	scratch: ReturnType<typeof createInklingAttentionScratch>;
	out: GPUBuffer;
}

export function inklingAttentionCall(
	device: GPUDevice,
	pipes: InklingAttentionPipelines,
	b: InklingAttentionBindings,
	kvHeads: number,
	chunks: number,
) {
	const encode = inklingAttentionEncoder(device, pipes, b, kvHeads);
	return (pass: GPUComputePassEncoder) => encode(pass, chunks);
}

/**
 * Same dispatches as `inklingAttentionCall`, but the chunk count is given per call, so one encoder (and its two
 * bind groups) can be kept for a visit and reused for every token instead of creating bind groups per token.
 */
export function inklingAttentionEncoder(
	device: GPUDevice,
	pipes: InklingAttentionPipelines,
	b: InklingAttentionBindings,
	kvHeads: number,
): (pass: GPUComputePassEncoder, chunks: number) => void {
	const entries = (pipeline: GPUComputePipeline, list: [number, GPUBuffer | GPUBufferBinding][]) =>
		device.createBindGroup({
			layout: pipeline.getBindGroupLayout(0),
			entries: list.map(([binding, res]) => ({ binding, resource: "buffer" in res ? res : { buffer: res } })),
		});
	const partial = entries(pipes.partial, [
		[0, b.params],
		[1, b.q],
		[2, b.slotA],
		[3, b.slotB],
		[4, b.scratch.m],
		[5, b.scratch.l],
		[6, b.scratch.o],
		[7, b.r],
		[8, b.relTable],
	]);
	const combine = entries(pipes.combine, [
		[0, b.params],
		[4, b.scratch.m],
		[5, b.scratch.l],
		[6, b.scratch.o],
		[7, b.out],
		[8, b.sinks],
		[9, b.gate],
	]);
	return (pass: GPUComputePassEncoder, chunks: number) => {
		pass.setPipeline(pipes.partial);
		pass.setBindGroup(0, partial);
		pass.dispatchWorkgroups(kvHeads, chunks);
		pass.setPipeline(pipes.combine);
		pass.setBindGroup(0, combine);
		pass.dispatchWorkgroups(kvHeads * pipes.group);
	};
}

// ------------------------------------------------------------------ CPU FP64 Reference & Codecs

const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);

/** Round JS number to IEEE-754 binary16 and return as uint16 (matches WGSL pack2x16float). */
export function floatToF16Bits(val: number): number {
	f32View[0] = val;
	const x = u32View[0]!;
	const sign = (x >>> 16) & 0x8000;
	const exp = (x >>> 23) & 0xff;
	const mant = x & 0x7fffff;
	if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x0200 : 0);
	const hExp = exp - 127 + 15;
	if (hExp >= 31) return sign | 0x7c00;
	if (hExp <= 0) {
		if (hExp < -10) return sign;
		const full = mant | 0x800000;
		const shift = 14 - hExp;
		const half = full >>> shift;
		const rem = full & ((1 << shift) - 1);
		const mid = 1 << (shift - 1);
		return sign | (half + (rem > mid || (rem === mid && (half & 1) !== 0) ? 1 : 0));
	}
	const half = (hExp << 10) | (mant >>> 13);
	const rem = mant & 0x1fff;
	return sign | (half + (rem > 0x1000 || (rem === 0x1000 && (half & 1) !== 0) ? 1 : 0));
}

/** Decode IEEE-754 binary16 uint16 bits to JS number. */
export function f16BitsToFloat(bits: number): number {
	const sign = bits & 0x8000 ? -1 : 1;
	const exp = (bits >>> 10) & 0x1f;
	const mant = bits & 0x3ff;
	if (exp === 0) return sign * Math.pow(2, -14) * (mant / 1024);
	if (exp === 31) return mant ? NaN : sign * Infinity;
	return sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
}

/** Pack Float32Array [N] (even length) into f16 pairs in Uint32Array [N/2]. */
export function packF16Slot(src: Float32Array): Uint32Array {
	if (src.length % 2 !== 0) throw new RangeError(`packF16Slot length (${src.length}) must be even`);
	const out = new Uint32Array(src.length / 2);
	for (let i = 0; i < out.length; i++) {
		out[i] = floatToF16Bits(src[i * 2]!) | (floatToF16Bits(src[i * 2 + 1]!) << 16);
	}
	return out;
}

/** Unpack f16 pairs Uint32Array [N/2] into Float32Array [N]. */
export function unpackF16Slot(packed: Uint32Array): Float32Array {
	const out = new Float32Array(packed.length * 2);
	for (let i = 0; i < packed.length; i++) {
		const w = packed[i]!;
		out[i * 2] = f16BitsToFloat(w & 0xffff);
		out[i * 2 + 1] = f16BitsToFloat(w >>> 16);
	}
	return out;
}

/**
 * Quantize a single K (or V) Float32Array of 128-dim heads into 128-byte-aligned affine Q8 group-64:
 *   data: Uint32Array [totalHeads * 32] (pack4x8unorm normalized to [0, 1])
 *   meta: Uint32Array [totalHeads * 2]  (pack2x16float(span, min))
 */
export function quantizeKvHalfQ8Cpu(src: Float32Array): { data: Uint32Array; meta: Uint32Array } {
	if (src.length % HEAD_DIM !== 0) throw new RangeError("length must be a multiple of HEAD_DIM");
	const totalHeads = src.length / HEAD_DIM;
	const data = new Uint32Array(totalHeads * 32);
	const meta = new Uint32Array(totalHeads * Q8_GROUPS_PER_HEAD);
	for (let h = 0; h < totalHeads; h++) {
		for (let g = 0; g < Q8_GROUPS_PER_HEAD; g++) {
			const off = h * HEAD_DIM + g * Q8_GROUP;
			let lo = Infinity;
			let hi = -Infinity;
			for (let i = 0; i < Q8_GROUP; i++) {
				const v = src[off + i]!;
				if (v < lo) lo = v;
				if (v > hi) hi = v;
			}
			const spanBits = floatToF16Bits(hi - lo);
			const minBits = floatToF16Bits(lo);
			meta[h * Q8_GROUPS_PER_HEAD + g] = (spanBits | (minBits << 16)) >>> 0;
			const spanF16 = f16BitsToFloat(spanBits);
			const minF16 = f16BitsToFloat(minBits);
			const invSpan = spanF16 > 0 ? 1 / spanF16 : 0;
			const wordBase = h * 32 + g * 16;
			for (let w = 0; w < 16; w++) {
				const q = (idx: number) => {
					const norm = Math.max(0, Math.min(1, (src[off + idx]! - minF16) * invSpan));
					return Math.floor(norm * 255 + 0.5);
				};
				data[wordBase + w] = (q(w * 4) | (q(w * 4 + 1) << 8) | (q(w * 4 + 2) << 16) | (q(w * 4 + 3) << 24)) >>> 0;
			}
		}
	}
	return { data, meta };
}

/** Interleave K and V Q8 halves per head slot into contiguous (KVData, KVMeta) buffers expected by Q8 kernels. */
export function packCombinedKvQ8Cpu(keys: Float32Array, values: Float32Array): { data: Uint32Array; meta: Uint32Array } {
	if (keys.length !== values.length) throw new RangeError("keys and values must have equal length");
	const qk = quantizeKvHalfQ8Cpu(keys);
	const qv = quantizeKvHalfQ8Cpu(values);
	const totalHeads = keys.length / HEAD_DIM;
	const data = new Uint32Array(totalHeads * 64);
	const meta = new Uint32Array(totalHeads * 4);
	for (let h = 0; h < totalHeads; h++) {
		data.set(qk.data.subarray(h * 32, (h + 1) * 32), h * 64);
		data.set(qv.data.subarray(h * 32, (h + 1) * 32), h * 64 + 32);
		meta[h * 4] = qk.meta[h * 2]!;
		meta[h * 4 + 1] = qk.meta[h * 2 + 1]!;
		meta[h * 4 + 2] = qv.meta[h * 2]!;
		meta[h * 4 + 3] = qv.meta[h * 2 + 1]!;
	}
	return { data, meta };
}

/** Dequantize interleaved combined Q8 (KVData, KVMeta) back to separate K and V Float32Arrays. */
export function dequantizeCombinedKvQ8Cpu(data: Uint32Array, meta: Uint32Array): { keys: Float32Array; values: Float32Array } {
	if (data.length % 64 !== 0) throw new RangeError(`combined Q8 data length (${data.length}) must be a multiple of 64`);
	const totalHeads = data.length / 64;
	if (meta.length !== totalHeads * 4) {
		throw new RangeError(`combined Q8 meta length (${meta.length}) must equal ${totalHeads * 4}`);
	}
	const kData = new Uint32Array(totalHeads * 32);
	const vData = new Uint32Array(totalHeads * 32);
	const kMeta = new Uint32Array(totalHeads * 2);
	const vMeta = new Uint32Array(totalHeads * 2);
	for (let h = 0; h < totalHeads; h++) {
		kData.set(data.subarray(h * 64, h * 64 + 32), h * 32);
		vData.set(data.subarray(h * 64 + 32, h * 64 + 64), h * 32);
		kMeta[h * 2] = meta[h * 4]!;
		kMeta[h * 2 + 1] = meta[h * 4 + 1]!;
		vMeta[h * 2] = meta[h * 4 + 2]!;
		vMeta[h * 2 + 1] = meta[h * 4 + 3]!;
	}
	return { keys: dequantizeKvHalfQ8Cpu(kData, kMeta), values: dequantizeKvHalfQ8Cpu(vData, vMeta) };
}

/** Dequantize one Q8 half (data [totalHeads*32], meta [totalHeads*2]) back to Float32Array. */
export function dequantizeKvHalfQ8Cpu(data: Uint32Array, meta: Uint32Array): Float32Array {
	if (data.length % 32 !== 0) throw new RangeError(`Q8 half data length (${data.length}) must be a multiple of 32`);
	const totalHeads = data.length / 32;
	if (meta.length !== totalHeads * Q8_GROUPS_PER_HEAD) {
		throw new RangeError(`Q8 half meta length (${meta.length}) must equal ${totalHeads * Q8_GROUPS_PER_HEAD}`);
	}
	const out = new Float32Array(totalHeads * HEAD_DIM);
	for (let h = 0; h < totalHeads; h++) {
		for (let g = 0; g < Q8_GROUPS_PER_HEAD; g++) {
			const packed = meta[h * Q8_GROUPS_PER_HEAD + g]!;
			const span = f16BitsToFloat(packed & 0xffff);
			const min = f16BitsToFloat(packed >>> 16);
			const scale = span / 255;
			const off = h * HEAD_DIM + g * Q8_GROUP;
			const wordBase = h * 32 + g * 16;
			for (let w = 0; w < 16; w++) {
				const word = data[wordBase + w]!;
				out[off + w * 4] = (word & 255) * scale + min;
				out[off + w * 4 + 1] = ((word >>> 8) & 255) * scale + min;
				out[off + w * 4 + 2] = ((word >>> 16) & 255) * scale + min;
				out[off + w * 4 + 3] = ((word >>> 24) & 255) * scale + min;
			}
		}
	}
	return out;
}

/** FP64-accumulated exact CPU reference for inklingAttnPrep. */
export function referenceInklingAttnPrep(
	qIn: Float32Array,
	kIn: Float32Array,
	vIn: Float32Array,
	rIn: Float32Array,
	qScale: Float32Array,
	relScale: Float32Array,
	cfg: InklingPrepConfig,
): { q: Float32Array; k: Float32Array; v: Float32Array; r: Float32Array } {
	const qkClip = cfg.qkClip ?? QK_L2_CLIP;
	const relClip = cfg.relClip ?? REL_L2_CLIP;
	const eps = cfg.rmsEps ?? RMS_NORM_EPS;
	const tau = inklingLogScaleTau(
		cfg.position,
		cfg.logScaling,
		cfg.logAlpha ?? LOG_SCALING_ALPHA,
		cfg.logNFloor ?? LOG_SCALING_N_FLOOR,
	);
	const q = new Float32Array(cfg.numHeads * HEAD_DIM);
	const k = new Float32Array(cfg.kvHeads * HEAD_DIM);
	const v = new Float32Array(cfg.kvHeads * HEAD_DIM);
	const r = new Float32Array(cfg.numHeads * D_REL);

	for (let h = 0; h < cfg.numHeads; h++) {
		const off = h * HEAD_DIM;
		let ss = 0;
		for (let d = 0; d < HEAD_DIM; d++) {
			const val = qIn[off + d]! * qScale[off + d]!;
			ss += val * val;
		}
		const f = Math.min(qkClip / (Math.sqrt(ss) + 1e-6), 1.0);
		for (let d = 0; d < HEAD_DIM; d++) {
			q[off + d] = qIn[off + d]! * qScale[off + d]! * f * tau;
		}
	}
	for (let h = 0; h < cfg.kvHeads; h++) {
		const off = h * HEAD_DIM;
		let ssK = 0;
		let ssV = 0;
		for (let d = 0; d < HEAD_DIM; d++) {
			ssK += kIn[off + d]! * kIn[off + d]!;
			ssV += vIn[off + d]! * vIn[off + d]!;
		}
		const fK = Math.min(qkClip / (Math.sqrt(ssK) + 1e-6), 1.0);
		const invRms = 1 / Math.sqrt(ssV / HEAD_DIM + eps);
		for (let d = 0; d < HEAD_DIM; d++) {
			k[off + d] = kIn[off + d]! * fK;
			v[off + d] = vIn[off + d]! * invRms;
		}
	}
	for (let h = 0; h < cfg.numHeads; h++) {
		const off = h * D_REL;
		let ss = 0;
		for (let d = 0; d < D_REL; d++) {
			const val = rIn[off + d]! * relScale[off + d]!;
			ss += val * val;
		}
		const f = Math.min(relClip / (Math.sqrt(ss) + 1e-6), 1.0);
		for (let d = 0; d < D_REL; d++) {
			r[off + d] = rIn[off + d]! * relScale[off + d]! * f * tau;
		}
	}
	return { q, k, v, r };
}

/**
 * FP64-accumulated exact CPU reference for Inkling 2 Mini decode attention:
 *   score(h, t) = dot(q[h], k[t]) * scale + (dist < relExtent ? dot(r[h], RelTable[dist]) : 0)
 *   sink(h)     = virtual zero-value token with logit sinks[h] (when useSink != false)
 *   out[h, d]   = (sum_t p(h, t) * v[t, d]) * sigmoid(gate[h, d]) (when useGate != false)
 */
export function referenceInklingAttention(
	q: Float32Array,
	keys: Float32Array,
	values: Float32Array,
	r: Float32Array,
	relTable: Float32Array,
	sinks: Float32Array,
	gate: Float32Array,
	kvHeads: number,
	group: number,
	step: InklingAttentionStep,
	scale = 1 / Math.sqrt(HEAD_DIM),
): Float32Array {
	const { start } = inklingAttentionSpan(step);
	const relExtent = step.relExtent ?? REL_EXTENT;
	const useSink = step.useSink !== false;
	const useGate = step.useGate !== false;
	const heads = kvHeads * group;
	const qPos = step.seqLen - 1;
	const out = new Float32Array(heads * HEAD_DIM);

	for (let qh = 0; qh < heads; qh++) {
		const kvH = Math.floor(qh / group);
		const scores: number[] = [];
		let maxScore = useSink ? sinks[qh]! : -Infinity;
		for (let t = start; t < step.seqLen; t++) {
			const slotPos = step.ring > 0 ? t % step.ring : t;
			const kvOff = (slotPos * kvHeads + kvH) * HEAD_DIM;
			let dotQK = 0;
			for (let d = 0; d < HEAD_DIM; d++) {
				dotQK += q[qh * HEAD_DIM + d]! * keys[kvOff + d]!;
			}
			let s = dotQK * scale;
			const dist = qPos - t;
			if (dist < relExtent) {
				let bias = 0;
				const rOff = qh * D_REL;
				const tabOff = dist * D_REL;
				for (let d = 0; d < D_REL; d++) {
					bias += r[rOff + d]! * relTable[tabOff + d]!;
				}
				s += bias;
			}
			scores.push(s);
			if (s > maxScore) maxScore = s;
		}
		let denom = useSink ? Math.exp(sinks[qh]! - maxScore) : 0;
		const weights = new Float64Array(scores.length);
		for (let i = 0; i < scores.length; i++) {
			const e = Math.exp(scores[i]! - maxScore);
			weights[i] = e;
			denom += e;
		}
		const acc = new Float64Array(HEAD_DIM);
		for (let i = 0; i < scores.length; i++) {
			const t = start + i;
			const slotPos = step.ring > 0 ? t % step.ring : t;
			const kvOff = (slotPos * kvHeads + kvH) * HEAD_DIM;
			const p = weights[i]! / denom;
			for (let d = 0; d < HEAD_DIM; d++) {
				acc[d] += p * values[kvOff + d]!;
			}
		}
		for (let d = 0; d < HEAD_DIM; d++) {
			let val = acc[d]!;
			if (useGate) {
				const g = Math.max(-40, Math.min(40, gate[qh * HEAD_DIM + d]!));
				val *= 1 / (1 + Math.exp(-g));
			}
			out[qh * HEAD_DIM + d] = val;
		}
	}
	return out;
}
