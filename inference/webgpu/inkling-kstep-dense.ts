// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Batched multi-token (K = 1..8) target-verification dense WebGPU kernels for Inkling 2 Mini.
// Eliminates the batch-1 dense weight & dispatch bottleneck during DSpark speculative verification
// by reading every BF16 weight matrix ONCE across all K = 1..8 candidate tokens (3.53 GB / 8 =
// 441 MB/tok in zero-quantization BF16) while remaining ABI-compatible with landed bf16-dense.ts,
// inkling-attention.ts, dspark-verify.ts, nvfp4-grouped-moe.ts, and inkling-spec-verify.ts:
//
//   1. bf16KStepGemm (3 storage buffers): subgroup-reduced thin-GEMM reading raw HuggingFace BF16
//      weights once across K = 1..4 (R=2 rows/sg, 8 acc/lane) or K = 1..8 (R=1 row/sg, 8 acc/lane),
//      supporting epilogues "none" (qkv_fused / router), "add" (wo_ud residual), and "softcap"
//      (200,058 x 2,304 lm_head with LOGIT_SOFTCAP = 30.0 & configurable outStride = 201,024).
//   2. inklingKStepAttnPrep (6 storage buffers): fused K-token Q/K/R L2-clip, unweighted V RMSNorm,
//      per-token global log position scaling tau(basePos + k), and f16 or 128B-aligned affine Q8
//      KV cache packing — directly reading either compact [Q|K|V|R] or fused [Q|Gate|K|V|R|Sink]
//      projections, and writing either direct (ring/linear) or ring-safe staged slots [0..K-1].
//   3. inklingKStepAttnRes (4 storage buffers): batched K-token depth-wise block attention residual
//      over S block states [S, K, hidden] with unweighted RMSNorm keys/values and optional output norm.
//   4. inklingKStepRouterTopK (4 storage buffers): batched K-token sigmoid + correction-bias top-8 router (x route_scale)
//      writing [K, topK] RouteIds & RouteGates directly for landed nvfp4-grouped-moe.ts.
//
// Every shader uses <= 6 storage buffers per stage (within WebGPU's default limit of 8).

import {
	HIDDEN_SIZE,
	LOGIT_SOFTCAP,
	RMS_NORM_EPS,
	packBf16,
	referenceAttnRes,
	referenceBf16Matvec,
	unpackBf16,
	type Bf16Epilogue,
} from "./bf16-dense.ts";
import {
	D_REL,
	HEAD_DIM,
	LOG_SCALING_ALPHA,
	LOG_SCALING_N_FLOOR,
	QK_L2_CLIP,
	REL_L2_CLIP,
	inklingLogScaleTau,
	packPrepInputs,
	referenceInklingAttnPrep,
	type KvFormat,
} from "./inkling-attention.ts";
import { cpuSigmoidBiasRoute } from "./inkling-loop-router.ts";

export const KSTEP_MAX_TOKENS = 8;
export const KSTEP_SUBGROUPS = 4;
export const KSTEP_LANES = 32;
export const KSTEP_QKV_FUSED_ROWS = 8576; // 3072(Q) + 3072(Gate) + 1024(K) + 1024(V) + 384(R)
export const KSTEP_VOCAB_VALID = 200058;
export const KSTEP_VOCAB_STRIDE = 201024;
export const KSTEP_MAX_EXPERTS = 128;

export type KStepTileMax = 4 | 8;

function checkInt(name: string, val: number, min: number, max: number): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be an integer in ${min}..${max}`);
	}
}

// ------------------------------------------------------------------ 1. Batched K=1..8 BF16 Thin-GEMM

export interface Bf16KStepGemmConfig {
	rows: number;
	cols: number;
	numTokens: number;
	/** Row stride in Y per token in f32 elements (default = rows; e.g. 201024 for lm_head). */
	outStride?: number;
	/** Row stride in X per token in f32 elements (default = cols; must be multiple of 4). */
	xStride?: number;
	/** Logit softcap when using epilogue="softcap" (default = 30.0). */
	softcap?: number;
	/**
	 * Token tile of the pipeline this uniform will be used with (4 or 8). The shader only loops over maxK tokens,
	 * so numTokens > maxK would silently drop tokens; pass it to get a RangeError instead.
	 */
	maxK?: KStepTileMax;
}

/** Uniform buffer (32 bytes) for bf16KStepGemm. */
export function bf16KStepGemmParams(cfg: Bf16KStepGemmConfig): ArrayBuffer {
	checkInt("rows", cfg.rows, 1, 1 << 24);
	checkInt("cols", cfg.cols, 8, 1 << 20);
	if (cfg.cols % 8 !== 0) throw new RangeError(`bf16KStepGemm cols (${cfg.cols}) must be a multiple of 8`);
	checkInt("numTokens", cfg.numTokens, 1, cfg.maxK ?? KSTEP_MAX_TOKENS);
	const outStride = cfg.outStride ?? cfg.rows;
	const xStride = cfg.xStride ?? cfg.cols;
	if (outStride < cfg.rows) throw new RangeError(`outStride (${outStride}) must be >= rows (${cfg.rows})`);
	if (xStride < cfg.cols || xStride % 4 !== 0) {
		throw new RangeError(`xStride (${xStride}) must be >= cols (${cfg.cols}) and a multiple of 4`);
	}
	const softcap = cfg.softcap ?? LOGIT_SOFTCAP;
	if (!Number.isFinite(softcap) || softcap < 0) throw new RangeError(`softcap must be finite >= 0`);
	const buf = new ArrayBuffer(32);
	new Uint32Array(buf, 0, 6).set([cfg.rows, cfg.cols, cfg.numTokens, outStride, xStride, 0]);
	new Float32Array(buf, 24, 1)[0] = softcap;
	return buf;
}

/** Workgroups along X for bf16KStepGemm (4 rows/WG for maxK=8, 8 rows/WG for maxK=4). */
export function bf16KStepGemmWorkgroups(rows: number, maxK: KStepTileMax): [number, number, number] {
	checkInt("rows", rows, 1, 1 << 24);
	const rowsPerWg = maxK === 4 ? KSTEP_SUBGROUPS * 2 : KSTEP_SUBGROUPS;
	return [Math.ceil(rows / rowsPerWg), 1, 1];
}

/**
 * Native raw-BF16 thin-GEMM for K = 1..8 speculative target verification:
 *   Y[k * outStride + r] = dot(W[r, :], X[k * xStride + :])  (k = 0..numTokens-1)
 *
 * Reads each vec4<u32> (8 BF16 weights) ONCE from VRAM and reuses across all K tokens:
 *   - maxK = 4: 2 output rows/subgroup (8 rows/WG), 8 f32 accumulators/lane
 *   - maxK = 8: 1 output row/subgroup (4 rows/WG), 8 f32 accumulators/lane
 * Storage buffers: 3 (W, X, Y).
 */
export function bf16KStepGemmWGSL(
	epilogue: Bf16Epilogue = "none",
	maxK: KStepTileMax = 8,
	useSubgroups = true,
): string {
	const sgHeader = useSubgroups ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const rowsPerSg = maxK === 4 ? 2 : 1;
	const rowsPerWg = KSTEP_SUBGROUPS * rowsPerSg;

	const writeExpr = (rowVar: string, kIdx: number, valExpr: string): string => {
		const yIdx = `${kIdx}u * p.outStride + ${rowVar}`;
		if (epilogue === "add") {
			return `if (${kIdx}u < p.numTokens && ${rowVar} < p.rows) { Y[${yIdx}] = Y[${yIdx}] + ${valExpr}; }`;
		}
		if (epilogue === "softcap") {
			return `if (${kIdx}u < p.numTokens && ${rowVar} < p.rows) {
			let v = ${valExpr};
			Y[${yIdx}] = select(v, p.softcap * tanh(clamp(v / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
		}`;
		}
		return `if (${kIdx}u < p.numTokens && ${rowVar} < p.rows) { Y[${yIdx}] = ${valExpr}; }`;
	};

	const accDecls: string[] = [];
	for (let r = 0; r < rowsPerSg; r++) {
		for (let k = 0; k < maxK; k++) {
			accDecls.push(`\tvar acc_${r}_${k} = 0.0;`);
		}
	}

	const rowDecls: string[] = [];
	const rowValidDecls: string[] = [];
	const rowBaseDecls: string[] = [];
	for (let r = 0; r < rowsPerSg; r++) {
		rowDecls.push(`\tlet r${r} = wg.x * ${rowsPerWg}u + sg * ${rowsPerSg}u + ${r}u;`);
		rowValidDecls.push(`\tlet ok${r} = r${r} < p.rows;`);
		rowBaseDecls.push(`\tlet wBase${r} = select(0u, r${r} * rowVec4, ok${r});`);
	}

	// Inner loop body: decode weights ONCE per row, reuse across all maxK tokens.
	const decodeRow = (r: number) => {
		const wLoad = `\t\tlet w4_${r} = select(vec4<u32>(0u), W[wBase${r} + idx], ok${r});
		let wLo_${r} = vec4<f32>(
			bitcast<f32>(w4_${r}.x << 16u),
			bitcast<f32>(w4_${r}.x & 0xffff0000u),
			bitcast<f32>(w4_${r}.y << 16u),
			bitcast<f32>(w4_${r}.y & 0xffff0000u),
		);
		let wHi_${r} = vec4<f32>(
			bitcast<f32>(w4_${r}.z << 16u),
			bitcast<f32>(w4_${r}.z & 0xffff0000u),
			bitcast<f32>(w4_${r}.w << 16u),
			bitcast<f32>(w4_${r}.w & 0xffff0000u),
		);`;
		return wLoad;
	};

	const innerDots: string[] = [];
	for (let r = 0; r < rowsPerSg; r++) innerDots.push(decodeRow(r));
	for (let k = 0; k < maxK; k++) {
		const dots = Array.from(
			{ length: rowsPerSg },
			(_, r) => `acc_${r}_${k} += dot(wLo_${r}, xLo) + dot(wHi_${r}, xHi);`,
		).join(" ");
		innerDots.push(
			`\t\t{ let xb = min(${k}u, lastTok) * xVec4Stride + idx * 2u; let xLo = X[xb]; let xHi = X[xb + 1u]; ${dots} }`,
		);
	}

	const reduceLines: string[] = [];
	if (useSubgroups) {
		for (let r = 0; r < rowsPerSg; r++) {
			for (let k = 0; k < maxK; k++) {
				reduceLines.push(`\t{ let s = subgroupAdd(acc_${r}_${k}); if (lane == 0u) { ${writeExpr(`r${r}`, k, "s")} } }`);
			}
		}
	} else {
		reduceLines.push(`\tlet sb = sg * 32u;`);
		for (let r = 0; r < rowsPerSg; r++) {
			for (let k = 0; k < maxK; k++) {
				reduceLines.push(`\twgRed[sb + lane] = acc_${r}_${k};
	workgroupBarrier();
	if (lane < 16u) { wgRed[sb + lane] += wgRed[sb + lane + 16u]; } workgroupBarrier();
	if (lane < 8u) { wgRed[sb + lane] += wgRed[sb + lane + 8u]; } workgroupBarrier();
	if (lane < 4u) { wgRed[sb + lane] += wgRed[sb + lane + 4u]; } workgroupBarrier();
	if (lane < 2u) { wgRed[sb + lane] += wgRed[sb + lane + 2u]; } workgroupBarrier();
	if (lane == 0u) { let s = wgRed[sb] + wgRed[sb + 1u]; ${writeExpr(`r${r}`, k, "s")} }
	workgroupBarrier();`);
			}
		}
	}

	return /* wgsl */ `${sgHeader}struct KStepGemmParams {
	rows: u32,
	cols: u32,
	numTokens: u32,
	outStride: u32,
	xStride: u32,
	flags: u32,
	softcap: f32,
	_pad: u32,
}
@group(0) @binding(0) var<uniform> p: KStepGemmParams;
@group(0) @binding(1) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
${useSubgroups ? "" : "var<workgroup> wgRed: array<f32, 128>;\n"}
@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	let sg = tid >> 5u;
	let lane = tid & 31u;
	let rowVec4 = p.cols >> 3u;
	let xVec4Stride = p.xStride >> 2u;
	let lastTok = p.numTokens - 1u;
${rowDecls.join("\n")}
${rowValidDecls.join("\n")}
${rowBaseDecls.join("\n")}
${accDecls.join("\n")}

	for (var idx = lane; idx < rowVec4; idx += 32u) {
${innerDots.join("\n")}
	}

${reduceLines.join("\n")}
}`;
}

// ------------------------------------------------------------------ 2. Batched K=1..8 Attention Prep + KV Pack

export interface KStepAttnPrepConfig {
	numHeads: number;
	kvHeads: number;
	numTokens: number;
	/** 0-based sequence position of token 0 in this verification batch. */
	basePos: number;
	/** Ring capacity (0 = linear slot at basePos + tok). Ignored when stageMode = true. */
	ring: number;
	/** Enable global-layer per-token log position scaling tau(basePos + tok). */
	logScaling: boolean;
	/** When true, writes KV into ring-safe staged slots 0..numTokens-1 instead of committed ring/linear KV. */
	stageMode?: boolean;
	/**
	 * Input layout per token:
	 *   - "compact": [Q (H*128) | K (KV*128) | V (KV*128) | R (H*16)] (matches packPrepInputs)
	 *   - "fused":   [Q (H*128) | Gate (H*128) | K (KV*128) | V (KV*128) | R (H*16) | Sink (H)] (direct QKV GEMM output!)
	 */
	inputLayout?: "compact" | "fused";
	qkClip?: number;
	relClip?: number;
	rmsEps?: number;
	logAlpha?: number;
	logNFloor?: number;
}

/** Uniform buffer (64 bytes) for inklingKStepAttnPrep. */
export function inklingKStepAttnPrepParams(cfg: KStepAttnPrepConfig): ArrayBuffer {
	checkInt("numHeads", cfg.numHeads, 1, 128);
	checkInt("kvHeads", cfg.kvHeads, 1, 128);
	checkInt("numTokens", cfg.numTokens, 1, KSTEP_MAX_TOKENS);
	checkInt("basePos", cfg.basePos, 0, 1 << 24);
	checkInt("ring", cfg.ring, 0, 1 << 24);
	const H = cfg.numHeads;
	const KV = cfg.kvHeads;
	const layout = cfg.inputLayout ?? "compact";
	const qVecOff = 0;
	const kVecOff = layout === "fused" ? 2 * H * 32 : H * 32;
	const vVecOff = kVecOff + KV * 32;
	const rVecOff = vVecOff + KV * 32;
	const tokenVecStride = rVecOff + H * 4;
	const flags = (cfg.logScaling ? 1 : 0) | (cfg.stageMode ? 2 : 0);
	const buf = new ArrayBuffer(64);
	new Uint32Array(buf, 0, 11).set([
		H,
		KV,
		cfg.numTokens,
		cfg.basePos,
		cfg.ring,
		flags,
		tokenVecStride,
		qVecOff,
		kVecOff,
		vVecOff,
		rVecOff,
	]);
	new Float32Array(buf, 44, 5).set([
		cfg.qkClip ?? QK_L2_CLIP,
		cfg.relClip ?? REL_L2_CLIP,
		cfg.rmsEps ?? RMS_NORM_EPS,
		cfg.logAlpha ?? LOG_SCALING_ALPHA,
		cfg.logNFloor ?? LOG_SCALING_N_FLOOR,
	]);
	return buf;
}

export function inklingKStepAttnPrepWorkgroups(
	numHeads: number,
	kvHeads: number,
	numTokens: number,
): [number, number, number] {
	return [2 * numHeads + 2 * kvHeads, numTokens, 1];
}

/**
 * Batched K=1..8 pre-attention prep + KV write (1 dispatch per visit across all K tokens).
 * Dispatched (2*H + 2*KV, numTokens, 1), @workgroup_size(32, 1, 1).
 * Matches landed inklingAttnPrepWGSL bit-for-bit on Q/R/f16/Q8, adding per-token log scaling
 * tau(basePos + tok), fused QKV+Gate+Rel+Sink input striding, and ring-safe stageMode.
 * Storage buffers: 6 (InAct, Scales, QOut, ROut, KvA, KvB).
 */
export function inklingKStepAttnPrepWGSL(kvFormat: KvFormat, useSubgroups = true): string {
	const sgHeader = useSubgroups ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const wgDecl = useSubgroups
		? kvFormat === "q8"
			? "var<workgroup> wgMin: array<f32, 32>;\nvar<workgroup> wgMax: array<f32, 32>;"
			: ""
		: kvFormat === "q8"
			? "var<workgroup> wgSum: array<f32, 32>;\nvar<workgroup> wgMin: array<f32, 32>;\nvar<workgroup> wgMax: array<f32, 32>;"
			: "var<workgroup> wgSum: array<f32, 32>;";

	const reduceSum = (varName: string, initVal: string) =>
		useSubgroups
			? `let ${varName} = subgroupAdd(${initVal});`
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

	return /* wgsl */ `${sgHeader}struct KStepPrepParams {
	numHeads: u32,
	kvHeads: u32,
	numTokens: u32,
	basePos: u32,
	ring: u32,
	flags: u32,
	tokenVecStride: u32,
	qVecOff: u32,
	kVecOff: u32,
	vVecOff: u32,
	rVecOff: u32,
	qkClip: f32,
	relClip: f32,
	rmsEps: f32,
	logAlpha: f32,
	logNFloor: f32,
}
@group(0) @binding(0) var<uniform> p: KStepPrepParams;
@group(0) @binding(1) var<storage, read> inAct: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> scales: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> qOut: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> rOut: array<f32>;
${kvDecls}
${wgDecl}

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let row = wg.x;
	let tok = wg.y;
	if (tok >= p.numTokens) { return; }
	let H = p.numHeads;
	let KV = p.kvHeads;
	let pos = p.basePos + tok;
	let useLogScale = (p.flags & 1u) != 0u;
	let stageMode = (p.flags & 2u) != 0u;
	let tau = select(1.0, 1.0 + p.logAlpha * log(max(f32(pos + 1u) / p.logNFloor, 1.0)), useLogScale);
	let directSlot = select(pos, pos % p.ring, p.ring > 0u);
	let slotPos = select(directSlot, tok, stageMode);
	let tokInBase = tok * p.tokenVecStride;

	if (row < H) {
		let inIdx = tokInBase + p.qVecOff + row * 32u + lane;
		let scIdx = row * 32u + lane;
		let xv = inAct[inIdx] * scales[scIdx];
		${reduceSum("ss", "dot(xv, xv)")}
		let f = min(p.qkClip / (sqrt(ss) + 1e-6), 1.0);
		qOut[(tok * H + row) * 32u + lane] = (xv * f) * tau;
		return;
	}
	if (row < H + KV) {
		let h = row - H;
		let xv = inAct[tokInBase + p.kVecOff + h * 32u + lane];
		${reduceSum("ss", "dot(xv, xv)")}
		let f = min(p.qkClip / (sqrt(ss) + 1e-6), 1.0);
		let outV = xv * f;
		${kvStoreBlock(false)}
		return;
	}
	if (row < H + 2u * KV) {
		let h = row - H - KV;
		let xv = inAct[tokInBase + p.vVecOff + h * 32u + lane];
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
			let rVecBase = tokInBase + p.rVecOff + h * 4u;
			let sVecBase = H * 32u + h * 4u;
			let vIdx = lane >> 2u;
			let comp = lane & 3u;
			a = inAct[rVecBase + vIdx][comp] * scales[sVecBase + vIdx][comp];
		}
		${reduceSum("ss", "a * a")}
		let f = min(p.relClip / (sqrt(ss) + 1e-6), 1.0);
		if (lane < ${D_REL}u) {
			rOut[(tok * H + h) * ${D_REL}u + lane] = (a * f) * tau;
		}
	}
}`;
}

// ------------------------------------------------------------------ 3. Batched K=1..8 AttnRes Depth Mixer

/** Uniform buffer (32 bytes) for inklingKStepAttnRes. */
export function inklingKStepAttnResParams(
	hiddenSize: number,
	numStates: number,
	numQueries: number,
	numTokens: number,
	applyOutNorm = false,
): ArrayBuffer {
	checkInt("hiddenSize", hiddenSize, 4, 1 << 16);
	if (hiddenSize % 4 !== 0) throw new RangeError("hiddenSize must be a multiple of 4");
	checkInt("numStates", numStates, 1, 32);
	checkInt("numQueries", numQueries, 1, 16);
	checkInt("numTokens", numTokens, 1, KSTEP_MAX_TOKENS);
	const buf = new ArrayBuffer(32);
	new Uint32Array(buf, 0, 5).set([hiddenSize, numStates, numQueries, numTokens, applyOutNorm ? 1 : 0]);
	return buf;
}

export function inklingKStepAttnResWorkgroups(numQueries: number, numTokens: number): [number, number, number] {
	return [numQueries, numTokens, 1];
}

/**
 * Batched K=1..8 Inkling2LoopMessageAttentionResidual:
 *   States:   [numStates, numTokens, hiddenSize] (vec4<f32>)
 *   Queries:  [numQueries, hiddenSize] (vec4<f32>, shared across all K tokens)
 *   OutNormW: [numQueries, hiddenSize] (vec4<f32>, used when flags & 1u)
 *   Out:      [numQueries, numTokens, hiddenSize] (vec4<f32>, contiguous [K, H] per query!)
 * Dispatched (numQueries, numTokens, 1), @workgroup_size(128).
 * Storage buffers: 4 (States, Queries, OutNormW, Out).
 */
export function inklingKStepAttnResWGSL(useSubgroups = true): string {
	const sgHeader = useSubgroups ? "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n" : "";
	const WG = 128;
	const reduce128 = (inVar: string, outVar: string) =>
		useSubgroups
			? `let s_${outVar} = subgroupAdd(${inVar});
	if (lane == 0u) { sgBuf[sg] = s_${outVar}; }
	workgroupBarrier();
	let ${outVar} = sgBuf[0] + sgBuf[1] + sgBuf[2] + sgBuf[3];
	workgroupBarrier();`
			: `wgBuf[tid] = ${inVar};
	workgroupBarrier();
	if (tid < 64u) { wgBuf[tid] += wgBuf[tid + 64u]; } workgroupBarrier();
	if (tid < 32u) { wgBuf[tid] += wgBuf[tid + 32u]; } workgroupBarrier();
	if (tid < 16u) { wgBuf[tid] += wgBuf[tid + 16u]; } workgroupBarrier();
	if (tid < 8u) { wgBuf[tid] += wgBuf[tid + 8u]; } workgroupBarrier();
	if (tid < 4u) { wgBuf[tid] += wgBuf[tid + 4u]; } workgroupBarrier();
	if (tid < 2u) { wgBuf[tid] += wgBuf[tid + 2u]; } workgroupBarrier();
	if (tid == 0u) { wgBuf[0] += wgBuf[1]; } workgroupBarrier();
	let ${outVar} = wgBuf[0];`;

	return /* wgsl */ `${sgHeader}struct KStepAttnResParams {
	hiddenSize: u32,
	numStates: u32,
	numQueries: u32,
	numTokens: u32,
	flags: u32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: KStepAttnResParams;
@group(0) @binding(1) var<storage, read> States: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> Queries: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> OutNormW: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Out: array<vec4<f32>>;

var<workgroup> stateWeights: array<f32, 32>;
var<workgroup> stateInvRms: array<f32, 32>;
${useSubgroups ? "var<workgroup> sgBuf: array<f32, 4>;" : `var<workgroup> wgBuf: array<f32, ${WG}>;`}

const EPS: f32 = ${RMS_NORM_EPS};

@compute @workgroup_size(${WG}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tid = lid.x;
	let sg = tid >> 5u;
	let lane = tid & 31u;
	let q = wg.x;
	let tok = wg.y;
	if (q >= p.numQueries || tok >= p.numTokens) { return; }

	let vecH = p.hiddenSize >> 2u;
	let qBase = q * vecH;
	let outBase = (q * p.numTokens + tok) * vecH;
	let invSqrtH = inverseSqrt(f32(p.hiddenSize));

	for (var s = 0u; s < p.numStates; s++) {
		let sBase = (s * p.numTokens + tok) * vecH;
		var ss = 0.0;
		var qd = 0.0;
		for (var i = tid; i < vecH; i += ${WG}u) {
			let v = States[sBase + i];
			ss += dot(v, v);
			qd += dot(v, Queries[qBase + i]);
		}
		${reduce128("ss", "totSS")}
		${reduce128("qd", "totQD")}
		if (tid == 0u) {
			let invRms = inverseSqrt(totSS / f32(p.hiddenSize) + EPS);
			stateInvRms[s] = invRms;
			stateWeights[s] = (totQD * invRms) * invSqrtH;
		}
		workgroupBarrier();
	}

	if (tid == 0u) {
		var mx = -3.4028234e38;
		for (var s = 0u; s < p.numStates; s++) {
			mx = max(mx, stateWeights[s]);
		}
		var denom = 0.0;
		for (var s = 0u; s < p.numStates; s++) {
			let e = exp(stateWeights[s] - mx);
			stateWeights[s] = e;
			denom += e;
		}
		let invD = 1.0 / denom;
		for (var s = 0u; s < p.numStates; s++) {
			stateWeights[s] = stateWeights[s] * invD * stateInvRms[s];
		}
	}
	workgroupBarrier();

	let applyNorm = (p.flags & 1u) != 0u;
	if (!applyNorm) {
		for (var i = tid; i < vecH; i += ${WG}u) {
			var acc = vec4<f32>(0.0);
			for (var s = 0u; s < p.numStates; s++) {
				acc += stateWeights[s] * States[(s * p.numTokens + tok) * vecH + i];
			}
			Out[outBase + i] = acc;
		}
		return;
	}

	var mixSS = 0.0;
	for (var i = tid; i < vecH; i += ${WG}u) {
		var acc = vec4<f32>(0.0);
		for (var s = 0u; s < p.numStates; s++) {
			acc += stateWeights[s] * States[(s * p.numTokens + tok) * vecH + i];
		}
		Out[outBase + i] = acc;
		mixSS += dot(acc, acc);
	}
	${reduce128("mixSS", "totMixSS")}
	let outInvRms = inverseSqrt(totMixSS / f32(p.hiddenSize) + EPS);
	for (var i = tid; i < vecH; i += ${WG}u) {
		Out[outBase + i] = (Out[outBase + i] * outInvRms) * OutNormW[qBase + i];
	}
}`;
}

// ------------------------------------------------------------------ 4. Batched K=1..8 Sigmoid + Bias Router Top-K

/**
 * Uniform buffer (32 bytes) for inklingKStepRouterTopK: [numTokens, numExperts, topK, biasOffset, routeScale, 0, 0, 0].
 * Inkling 2 Mini routing (matches landed inkling-loop-router.ts and llama.cpp SIGMOID gating with exp_probs_b):
 * score = sigmoid(logit), experts ranked by score + e_score_correction_bias, and the selected UNBIASED scores
 * normalized to sum 1 and multiplied by route_scale (8.0).
 */
export function inklingKStepRouterTopKParams(
	numTokens: number,
	numExperts = KSTEP_MAX_EXPERTS,
	topK = 8,
	routeScale = 8.0,
	biasOffset = 0,
): ArrayBuffer {
	checkInt("numTokens", numTokens, 1, KSTEP_MAX_TOKENS);
	checkInt("numExperts", numExperts, 1, KSTEP_MAX_EXPERTS);
	checkInt("topK", topK, 1, Math.min(16, numExperts));
	checkInt("biasOffset", biasOffset, 0, 1 << 24);
	if (!Number.isFinite(routeScale) || routeScale <= 0) throw new RangeError("routeScale must be finite and > 0");
	const buf = new ArrayBuffer(32);
	new Uint32Array(buf, 0, 4).set([numTokens, numExperts, topK, biasOffset]);
	new Float32Array(buf, 16, 1)[0] = routeScale;
	return buf;
}

/**
 * Batched K=1..8 Inkling 2 Mini expert router (1 dispatch for all K tokens, zero CPU readback):
 * sigmoid scores, top-K by score + correction bias (lowest expert id wins ties), weights = selected unbiased
 * scores / their sum * routeScale. Writes RouteIds[tok * topK + j] and RouteGates[tok * topK + j] in the layout
 * consumed by landed nvfp4-grouped-moe.ts. One 128-thread workgroup per token (numExperts <= 128).
 * Storage buffers: 4 (Logits, RouteIds, RouteGates, Bias).
 */
export const INKLING_KSTEP_ROUTER_TOPK_WGSL = /* wgsl */ `struct RouterParams {
	numTokens: u32,
	numExperts: u32,
	topK: u32,
	biasOffset: u32,
	routeScale: f32,
	_p0: u32,
	_p1: u32,
	_p2: u32,
}
@group(0) @binding(0) var<uniform> p: RouterParams;
@group(0) @binding(1) var<storage, read> Logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> RouteIds: array<u32>;
@group(0) @binding(3) var<storage, read_write> RouteGates: array<f32>;
@group(0) @binding(4) var<storage, read> Bias: array<f32>;

var<workgroup> shVal: array<f32, 128>;
var<workgroup> shIdx: array<u32, 128>;
var<workgroup> shSelIdx: array<u32, 16>;
var<workgroup> shSelScore: array<f32, 16>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let tok = wg.x;
	let tid = lid.x;
	if (tok >= p.numTokens) { return; }

	var alive = tid < p.numExperts;
	var score = 0.0;
	var key = -3.4028234e38;
	if (alive) {
		let l = Logits[tok * p.numExperts + tid];
		score = 1.0 / (1.0 + exp(-l));
		key = score + Bias[p.biasOffset + tid];
	}

	for (var j = 0u; j < p.topK; j++) {
		shVal[tid] = select(-3.4028234e38, key, alive);
		shIdx[tid] = tid;
		workgroupBarrier();
		for (var off = 64u; off >= 1u; off >>= 1u) {
			if (tid < off) {
				let a = shVal[tid];
				let b = shVal[tid + off];
				let ia = shIdx[tid];
				let ib = shIdx[tid + off];
				if (b > a || (b == a && ib < ia)) {
					shVal[tid] = b;
					shIdx[tid] = ib;
				}
			}
			workgroupBarrier();
		}
		let best = shIdx[0];
		if (tid == best) {
			alive = false;
			shSelIdx[j] = best;
			shSelScore[j] = score;
		}
		workgroupBarrier();
	}

	if (tid < p.topK) {
		var tot = 0.0;
		for (var j = 0u; j < p.topK; j++) { tot += shSelScore[j]; }
		let outBase = tok * p.topK;
		RouteIds[outBase + tid] = shSelIdx[tid];
		RouteGates[outBase + tid] = (shSelScore[tid] / (tot + 1e-20)) * p.routeScale;
	}
}`;

// ------------------------------------------------------------------ Pipeline Bundle

export interface KStepDensePipelines {
	gemm4None: GPUComputePipeline;
	gemm4Add: GPUComputePipeline;
	gemm4Softcap: GPUComputePipeline;
	gemm8None: GPUComputePipeline;
	gemm8Add: GPUComputePipeline;
	gemm8Softcap: GPUComputePipeline;
	attnPrepF16: GPUComputePipeline;
	attnPrepQ8: GPUComputePipeline;
	attnRes: GPUComputePipeline;
	routerTopK: GPUComputePipeline;
}

export function createKStepDensePipelines(device: GPUDevice, useSubgroups = true): KStepDensePipelines {
	const make = (code: string, label: string) =>
		device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
		});
	return {
		gemm4None: make(bf16KStepGemmWGSL("none", 4, useSubgroups), "kstep_bf16_gemm4_none"),
		gemm4Add: make(bf16KStepGemmWGSL("add", 4, useSubgroups), "kstep_bf16_gemm4_add"),
		gemm4Softcap: make(bf16KStepGemmWGSL("softcap", 4, useSubgroups), "kstep_bf16_gemm4_softcap"),
		gemm8None: make(bf16KStepGemmWGSL("none", 8, useSubgroups), "kstep_bf16_gemm8_none"),
		gemm8Add: make(bf16KStepGemmWGSL("add", 8, useSubgroups), "kstep_bf16_gemm8_add"),
		gemm8Softcap: make(bf16KStepGemmWGSL("softcap", 8, useSubgroups), "kstep_bf16_gemm8_softcap"),
		attnPrepF16: make(inklingKStepAttnPrepWGSL("f16", useSubgroups), "kstep_attn_prep_f16"),
		attnPrepQ8: make(inklingKStepAttnPrepWGSL("q8", useSubgroups), "kstep_attn_prep_q8"),
		attnRes: make(inklingKStepAttnResWGSL(useSubgroups), "kstep_attn_res"),
		routerTopK: make(INKLING_KSTEP_ROUTER_TOPK_WGSL, "kstep_router_topk"),
	};
}

// ------------------------------------------------------------------ Exact FP64 CPU Reference Helpers

/** Exact FP64 CPU reference for batched K-step BF16 GEMM (matching referenceBf16Matvec per token). */
export function referenceBf16KStepGemm(
	wPacked: Uint32Array,
	x: Float32Array,
	rows: number,
	cols: number,
	numTokens: number,
	opts?: { addTo?: Float32Array; softcap?: number; outStride?: number; xStride?: number },
): Float32Array<ArrayBuffer> {
	const outStride = opts?.outStride ?? rows;
	const xStride = opts?.xStride ?? cols;
	const out = new Float32Array(new ArrayBuffer(numTokens * outStride * 4));
	if (opts?.addTo) out.set(opts.addTo.subarray(0, numTokens * outStride));
	for (let k = 0; k < numTokens; k++) {
		const xk = x.subarray(k * xStride, k * xStride + cols);
		const addSlice = opts?.addTo ? opts.addTo.subarray(k * outStride, k * outStride + rows) : undefined;
		const yk = referenceBf16Matvec(wPacked, xk, rows, cols, {
			addTo: addSlice,
			softcap: opts?.softcap,
		});
		out.set(yk, k * outStride);
	}
	return out;
}

/** Exact FP64 CPU reference for batched K-step Inkling attention prep (matching referenceInklingAttnPrep). */
export function referenceKStepAttnPrep(
	qIn: Float32Array,
	kIn: Float32Array,
	vIn: Float32Array,
	rIn: Float32Array,
	qScale: Float32Array,
	relScale: Float32Array,
	cfg: KStepAttnPrepConfig,
): { qOut: Float32Array<ArrayBuffer>; kOut: Float32Array<ArrayBuffer>; vOut: Float32Array<ArrayBuffer>; rOut: Float32Array<ArrayBuffer> } {
	const H = cfg.numHeads;
	const KV = cfg.kvHeads;
	const K = cfg.numTokens;
	const qOut = new Float32Array(new ArrayBuffer(K * H * HEAD_DIM * 4));
	const kOut = new Float32Array(new ArrayBuffer(K * KV * HEAD_DIM * 4));
	const vOut = new Float32Array(new ArrayBuffer(K * KV * HEAD_DIM * 4));
	const rOut = new Float32Array(new ArrayBuffer(K * H * D_REL * 4));
	for (let t = 0; t < K; t++) {
		const res = referenceInklingAttnPrep(
			qIn.subarray(t * H * HEAD_DIM, (t + 1) * H * HEAD_DIM),
			kIn.subarray(t * KV * HEAD_DIM, (t + 1) * KV * HEAD_DIM),
			vIn.subarray(t * KV * HEAD_DIM, (t + 1) * KV * HEAD_DIM),
			rIn.subarray(t * H * D_REL, (t + 1) * H * D_REL),
			qScale,
			relScale,
			{
				numHeads: H,
				kvHeads: KV,
				position: cfg.basePos + t,
				ring: cfg.ring,
				logScaling: cfg.logScaling,
				qkClip: cfg.qkClip,
				relClip: cfg.relClip,
				rmsEps: cfg.rmsEps,
				logAlpha: cfg.logAlpha,
				logNFloor: cfg.logNFloor,
			},
		);
		qOut.set(res.q, t * H * HEAD_DIM);
		kOut.set(res.k, t * KV * HEAD_DIM);
		vOut.set(res.v, t * KV * HEAD_DIM);
		rOut.set(res.r, t * H * D_REL);
	}
	return { qOut, kOut, vOut, rOut };
}

/** Exact FP64 CPU reference for batched K-step AttnRes (States [S, K, H] -> Out [Q, K, H]). */
export function referenceKStepAttnRes(
	states: Float32Array,
	queries: Float32Array,
	numStates: number,
	numQueries: number,
	numTokens: number,
	hiddenSize: number,
	outNormW?: Float32Array,
): Float32Array<ArrayBuffer> {
	const out = new Float32Array(new ArrayBuffer(numQueries * numTokens * hiddenSize * 4));
	const tokStates = new Float32Array(numStates * hiddenSize);
	for (let t = 0; t < numTokens; t++) {
		for (let s = 0; s < numStates; s++) {
			const srcOff = (s * numTokens + t) * hiddenSize;
			tokStates.set(states.subarray(srcOff, srcOff + hiddenSize), s * hiddenSize);
		}
		const res = referenceAttnRes(tokStates, queries, numStates, numQueries, hiddenSize, outNormW);
		for (let q = 0; q < numQueries; q++) {
			out.set(res.subarray(q * hiddenSize, (q + 1) * hiddenSize), (q * numTokens + t) * hiddenSize);
		}
	}
	return out;
}

/**
 * CPU reference for the batched K-step router. Delegates per token to the landed cpuSigmoidBiasRoute
 * (inkling-loop-router.ts) with an identity BF16 gate matrix, so the logits pass through exactly and the
 * selection/weight rule is the landed, llama.cpp-matching one rather than a re-implementation.
 */
export function referenceKStepRouterTopK(
	logits: Float32Array,
	numTokens: number,
	numExperts: number,
	topK: number,
	bias: Float32Array,
	routeScale = 8.0,
): { ids: Uint32Array<ArrayBuffer>; gates: Float32Array<ArrayBuffer> } {
	const ids = new Uint32Array(new ArrayBuffer(numTokens * topK * 4));
	const gates = new Float32Array(new ArrayBuffer(numTokens * topK * 4));
	const identity = new Uint8Array(numExperts * numExperts * 2);
	for (let e = 0; e < numExperts; e++) {
		const o = (e * numExperts + e) * 2;
		identity[o] = 0x80; // BF16 1.0 = 0x3F80, little-endian
		identity[o + 1] = 0x3f;
	}
	for (let t = 0; t < numTokens; t++) {
		const x = logits.subarray(t * numExperts, (t + 1) * numExperts);
		const r = cpuSigmoidBiasRoute(x, identity, bias, numExperts, numExperts, topK, routeScale);
		ids.set(r.indices, t * topK);
		gates.set(r.weights, t * topK);
	}
	return { ids, gates };
}

export { HIDDEN_SIZE, LOGIT_SOFTCAP, RMS_NORM_EPS, inklingLogScaleTau, packBf16, packPrepInputs, unpackBf16 };
