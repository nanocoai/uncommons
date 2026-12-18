// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
import { bf16BitsToFloat, type Bf16Epilogue } from "./bf16-dense.ts";
export const DENSE_QUANT_GROUP = 64;
export const DENSE_QUANT_SUBGROUPS = 4;
export const DENSE_QUANT_DEFAULT_Q8_ROWS_PER_SG: DenseQuantRowsPerSubgroup = 2; // empirical Chrome Metal-3 winner with vec2
export const DENSE_QUANT_DEFAULT_Q6_ROWS_PER_SG: DenseQuantRowsPerSubgroup = 4; // empirical Chrome Metal-3 winner
export const DENSE_QUANT_DEFAULT_Q4_ROWS_PER_SG: DenseQuantRowsPerSubgroup = 4; // same lo4 stream as Q6, minus hi2
export const DENSE_QUANT_DEFAULT_Q8_LOAD: DenseQuantLoad = "vec2"; // 9.0/12.0 exact full-warp iters for cols=2304/3072
export const DENSE_QUANT_DEFAULT_ROWS_PER_SG = DENSE_QUANT_DEFAULT_Q6_ROWS_PER_SG;
export const DENSE_QUANT_QUANT_TILE_Y = 32768; // 2D (y, z) grid supports > 65535 rows (e.g. lm_head 200,058)
export type DenseQuantFormat = "q8" | "q6";
/** Every stored dense format, including Q4_G64 (single-token matvec only; the K-step kernels cover Q8/Q6). */
export type DenseQuantStorageFormat = DenseQuantFormat | "q4";
export type DenseQuantRowsPerSubgroup = 2 | 4;
export type DenseQuantLoad = "vec2" | "vec4";
export const INKLING_FUSED_QKV_SLICES = {
 q: { offset: 0, rows: 3072 },
 gate: { offset: 3072, rows: 3072 },
 r: { offset: 6144, rows: 384 },
 sink: { offset: 6528, rows: 24 },
 qGroup: { offset: 0, rows: 6552 }, // q + gate + r + sink (message-pass query group)
 k: { offset: 6552, rows: 1024 },
 v: { offset: 7576, rows: 1024 },
 kv: { offset: 6552, rows: 2048 }, // k + v contiguous (message-pass KV group)
 all: { offset: 0, rows: 8600 }, // non-message visits: all 6 projections in 1 dispatch
} as const;
export function validateDenseShape(rows: number, cols: number): void {
 u32(rows, "rows", 1);
 u32(cols, "cols", DENSE_QUANT_GROUP);
 if (rows * cols > 0x100000000) throw new RangeError("Dense element indices exceed u32");
 if (!Number.isInteger(cols) || cols < DENSE_QUANT_GROUP || cols % DENSE_QUANT_GROUP !== 0) {
  throw new RangeError(`cols must be a positive multiple of ${DENSE_QUANT_GROUP} (got ${cols})`);
 }
}
function u32(value: number, name: string, min = 0): void {
 if (!Number.isSafeInteger(value) || value < min || value > 0xffffffff) throw new RangeError(`${name} exceeds u32 bounds`);
}
function rowSpan(offset: number, rows: number, cols: number): void {
 u32(offset, "row offset");
 if ((offset + rows) * cols > 0x100000000) throw new RangeError("Dense row span exceeds u32 indices");
}
export function denseQuantBufferSizes(
 format: DenseQuantStorageFormat,
 rows: number,
 cols: number,
): {
 groupsPerRow: number;
 metaBytes: number;
 dataBytes: number;
 lo4Bytes: number;
 hi2Bytes: number;
 totalBytes: number;
} {
 validateDenseShape(rows, cols);
 if (format !== "q8" && format !== "q6" && format !== "q4") throw new RangeError("Unknown dense quantization format");
 const groupsPerRow = cols / DENSE_QUANT_GROUP;
 const metaBytes = rows * groupsPerRow * 4;
 if (format === "q8") {
  const dataBytes = rows * cols;
  return { groupsPerRow, metaBytes, dataBytes, lo4Bytes: 0, hi2Bytes: 0, totalBytes: dataBytes + metaBytes };
 }
 const lo4Bytes = (rows * cols) / 2;
 if (format === "q4") return { groupsPerRow, metaBytes, dataBytes: 0, lo4Bytes, hi2Bytes: 0, totalBytes: lo4Bytes + metaBytes };
 const hi2Bytes = (rows * cols) / 4;
 return { groupsPerRow, metaBytes, dataBytes: 0, lo4Bytes, hi2Bytes, totalBytes: lo4Bytes + hi2Bytes + metaBytes };
}
export function denseQuantizeDispatch(rows: number, cols: number): [number, number, number] {
 validateDenseShape(rows, cols);
 const groupsPerRow = cols / DENSE_QUANT_GROUP;
 const wgY = Math.min(rows, DENSE_QUANT_QUANT_TILE_Y);
 const wgZ = Math.ceil(rows / DENSE_QUANT_QUANT_TILE_Y);
 if (groupsPerRow > 65535 || wgZ > 65535) throw new RangeError("Quantization dispatch exceeds WebGPU grid limits");
 return [groupsPerRow, wgY, wgZ];
}
export function denseQuantizeParams(
 rows: number,
 cols: number,
 srcRowOffset = 0,
 dstRowOffset = 0,
): ArrayBuffer {
 validateDenseShape(rows, cols);
 rowSpan(srcRowOffset, rows, cols);
 rowSpan(dstRowOffset, rows, cols);
 const ab = new ArrayBuffer(16);
 new Uint32Array(ab, 0, 4).set([rows, cols, srcRowOffset, dstRowOffset]);
 return ab;
}
/**
 * Optional multi-input split for one fused matvec: local rows [0, split0) read input slot `slots[0]`,
 * [split0, split1) slot `slots[1]`, and [split1, rows) slot `slots[2]`. Slot `s` is the `s`-th `cols`-float
 * vector in X (X must hold `max(slots) + 1` vectors). Splits must be multiples of 16 rows so every subgroup
 * reads one input.
 */
export interface DenseQuantInputSplit {
 split0: number;
 split1: number;
 slots: readonly [number, number, number];
}
export function denseQuantMatvecParams(
 rows: number,
 cols: number,
 opts: { rowOffset?: number; outOffset?: number; softcap?: number; inputSplit?: DenseQuantInputSplit } = {},
): ArrayBuffer {
 validateDenseShape(rows, cols);
 const rowOffset = opts.rowOffset ?? 0;
 const outOffset = opts.outOffset ?? 0;
 const softcap = opts.softcap ?? 0.0;
 rowSpan(rowOffset, rows, cols);
 u32(outOffset, "output offset");
 if (outOffset + rows > 0x100000000) throw new RangeError("Output span exceeds u32");
 if (!Number.isFinite(Math.fround(softcap)) || softcap < 0 || (softcap > 0 && Math.fround(softcap) === 0)) throw new RangeError("softcap must be representable as nonnegative f32");
 let split0 = 0;
 let split1 = 0;
 let slots = 0;
 if (opts.inputSplit) {
  ({ split0, split1 } = opts.inputSplit);
  if (!Number.isSafeInteger(split0) || !Number.isSafeInteger(split1) || split0 < 0 || split0 > split1 || split1 > rows) {
   throw new RangeError("inputSplit requires 0 <= split0 <= split1 <= rows");
  }
  if (split0 % 16 !== 0 || split1 % 16 !== 0) throw new RangeError("inputSplit boundaries must be multiples of 16 rows");
  if (opts.inputSplit.slots.length !== 3) throw new RangeError("inputSplit.slots must have exactly 3 entries");
  opts.inputSplit.slots.forEach((slot, i) => {
   if (!Number.isInteger(slot) || slot < 0 || slot > 3) throw new RangeError("inputSplit slots must be integers in 0..3");
   slots |= slot << (2 * i);
  });
 }
 const ab = new ArrayBuffer(32);
 new Uint32Array(ab, 0, 4).set([rows, cols, rowOffset, outOffset]);
 new Float32Array(ab, 16, 1)[0] = softcap;
 new Uint32Array(ab, 20, 3).set([split0, split1, slots]);
 return ab;
}
export function denseQuantRowsPerWorkgroup(rowsPerSubgroup: DenseQuantRowsPerSubgroup = DENSE_QUANT_DEFAULT_ROWS_PER_SG): number {
 if (rowsPerSubgroup !== 2 && rowsPerSubgroup !== 4) throw new RangeError("rowsPerSubgroup must be 2 or 4");
 return DENSE_QUANT_SUBGROUPS * rowsPerSubgroup;
}
export function denseQuantMatvecWorkgroups(
 rows: number,
 rowsPerSubgroup: DenseQuantRowsPerSubgroup = DENSE_QUANT_DEFAULT_ROWS_PER_SG,
): number {
 u32(rows, "rows", 1);
 const groups = Math.ceil(rows / denseQuantRowsPerWorkgroup(rowsPerSubgroup));
 if (groups > 65535) throw new RangeError("Matvec dispatch exceeds WebGPU grid limits");
 return groups;
}
const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);
function f32ToF16Bits(val: number): number {
 _f32[0] = val;
 const x = _u32[0]!;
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
function f16BitsToF32(bits: number): number {
 const sign = bits & 0x8000 ? -1 : 1;
 const exp = (bits >>> 10) & 0x1f;
 const mant = bits & 0x3ff;
 if (exp === 0) return sign * Math.pow(2, -14) * (mant / 1024);
 if (exp === 31) return mant ? NaN : sign * Infinity;
 return sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
}
// 1. On-the-Fly GPU BF16 -> Q8_G64 & Q6_G64 Quantizer WGSL
const quantizerBody = (meta: string) => `@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
 let localRow = wg.z * ${DENSE_QUANT_QUANT_TILE_Y}u + wg.y;
 if (localRow >= p.rows) { return; }
 let g = wg.x;
 let groupsPerRow = p.cols >> 6u;
 let srcRow = p.srcRowOffset + localRow;
 let dstRow = p.dstRowOffset + localRow;
 let col = g * 64u + tid;
 let elemIdx = srcRow * p.cols + col;
 let pk = SrcBf16[elemIdx >> 1u];
 let v = select(bitcast<f32>(pk << 16u), bitcast<f32>(pk & 0xffff0000u), (elemIdx & 1u) != 0u);
 sh_min[tid] = v;
 sh_max[tid] = v;
 workgroupBarrier();
 for (var st = 32u; st > 0u; st >>= 1u) {
  if (tid < st) {
   sh_min[tid] = min(sh_min[tid], sh_min[tid + st]);
   sh_max[tid] = max(sh_max[tid], sh_max[tid + st]);
  }
  workgroupBarrier();
 }
 if (tid == 0u) {
  let lo = sh_min[0];
  let span = sh_max[0] - lo;
  let packed = pack2x16float(vec2<f32>(span, lo));
  sh_meta = packed;
  QuantMeta[dstRow * groupsPerRow + g] = packed;
 }
 workgroupBarrier();
 let sb = unpack2x16float(sh_meta);
 let norm = clamp(select(0.0, (v - sb.y) / sb.x, sb.x > 0.0), 0.0, 1.0);
`.replaceAll("QuantMeta", meta);
export const QUANTIZE_BF16_TO_Q8_G64_WGSL = /* wgsl */ `
struct QuantParams { rows: u32, cols: u32, srcRowOffset: u32, dstRowOffset: u32 }
@group(0) @binding(0) var<uniform> p: QuantParams;
@group(0) @binding(1) var<storage, read> SrcBf16: array<u32>;
@group(0) @binding(2) var<storage, read_write> Q8Data: array<u32>;
@group(0) @binding(3) var<storage, read_write> Q8Meta: array<u32>;
var<workgroup> sh_min: array<f32, 64>;
var<workgroup> sh_max: array<f32, 64>;
var<workgroup> sh_q: array<u32, 64>;
var<workgroup> sh_meta: u32;
${quantizerBody("Q8Meta")} sh_q[tid] = u32(floor(norm * 255.0 + 0.5));
 workgroupBarrier();
 if (tid < 16u) {
  let b = tid * 4u;
  let word = sh_q[b] | (sh_q[b + 1u] << 8u) | (sh_q[b + 2u] << 16u) | (sh_q[b + 3u] << 24u);
  Q8Data[(dstRow * groupsPerRow + g) * 16u + tid] = word;
 }
}`;
export const QUANTIZE_BF16_TO_Q6_G64_WGSL = /* wgsl */ `
struct QuantParams { rows: u32, cols: u32, srcRowOffset: u32, dstRowOffset: u32 }
@group(0) @binding(0) var<uniform> p: QuantParams;
@group(0) @binding(1) var<storage, read> SrcBf16: array<u32>;
@group(0) @binding(2) var<storage, read_write> Q6Lo4: array<u32>;
@group(0) @binding(3) var<storage, read_write> Q6Hi2: array<u32>;
@group(0) @binding(4) var<storage, read_write> Q6Meta: array<u32>;
var<workgroup> sh_min: array<f32, 64>;
var<workgroup> sh_max: array<f32, 64>;
var<workgroup> sh_q: array<u32, 64>;
var<workgroup> sh_meta: u32;
${quantizerBody("Q6Meta")} sh_q[tid] = u32(floor(norm * 63.0 + 0.5));
 workgroupBarrier();
 let grpIdx = dstRow * groupsPerRow + g;
 if (tid < 8u) {
  let base = tid * 8u;
  var loWord = 0u;
  for (var b = 0u; b < 4u; b++) {
   let loA = sh_q[base + b] & 15u;
   let loB = sh_q[base + b + 4u] & 15u;
   loWord |= (loA | (loB << 4u)) << (b * 8u);
  }
  Q6Lo4[grpIdx * 8u + tid] = loWord;
 }
 if (tid < 4u) {
  let base = tid * 16u;
  var hiWord = 0u;
  for (var b = 0u; b < 4u; b++) {
   let h0 = (sh_q[base + b] >> 4u) & 3u;
   let h4 = (sh_q[base + b + 4u] >> 4u) & 3u;
   let h8 = (sh_q[base + b + 8u] >> 4u) & 3u;
   let h12 = (sh_q[base + b + 12u] >> 4u) & 3u;
   hiWord |= (h8 | (h12 << 2u) | (h0 << 4u) | (h4 << 6u)) << (b * 8u);
  }
  Q6Hi2[grpIdx * 4u + tid] = hiWord;
 }
}`;
/** BF16 -> Q4_G64: per 64-weight group f16 (span, min) and 4-bit codes in the Q6 lo4 layout (no hi2 plane). */
export const QUANTIZE_BF16_TO_Q4_G64_WGSL = /* wgsl */ `
struct QuantParams { rows: u32, cols: u32, srcRowOffset: u32, dstRowOffset: u32 }
@group(0) @binding(0) var<uniform> p: QuantParams;
@group(0) @binding(1) var<storage, read> SrcBf16: array<u32>;
@group(0) @binding(2) var<storage, read_write> Q4Lo4: array<u32>;
@group(0) @binding(3) var<storage, read_write> Q4Meta: array<u32>;
var<workgroup> sh_min: array<f32, 64>;
var<workgroup> sh_max: array<f32, 64>;
var<workgroup> sh_q: array<u32, 64>;
var<workgroup> sh_meta: u32;
${quantizerBody("Q4Meta")} sh_q[tid] = u32(floor(norm * 15.0 + 0.5));
 workgroupBarrier();
 let grpIdx = dstRow * groupsPerRow + g;
 if (tid < 8u) {
  let base = tid * 8u;
  var loWord = 0u;
  for (var b = 0u; b < 4u; b++) {
   loWord |= (sh_q[base + b] | (sh_q[base + b + 4u] << 4u)) << (b * 8u);
  }
  Q4Lo4[grpIdx * 8u + tid] = loWord;
 }
}`;
// 2. Coalesced Row-Sliced Q8_G64 & Q6_G64 MatVec WGSL (subgroup + workgroup)
function makeEpilogueWrite(epilogue: Bf16Epilogue, rIdx: number, valExpr: string, outBase = "p.outOffset"): string {
 const outIdx = `${outBase} + r${rIdx}`;
 if (epilogue === "add") {
  return `if (r${rIdx} < p.rows) { Y[${outIdx}] = Y[${outIdx}] + ${valExpr}; }`;
 }
 if (epilogue === "softcap") {
  return `if (r${rIdx} < p.rows) {
   let v = ${valExpr};
   Y[${outIdx}] = select(v, p.softcap * tanh(clamp(v / p.softcap, -20.0, 20.0)), p.softcap > 0.0);
  }`;
 }
 return `if (r${rIdx} < p.rows) { Y[${outIdx}] = ${valExpr}; }`;
}
function makeSubgroupOrWgReduce(
 epilogue: Bf16Epilogue,
 rowsPerSg: DenseQuantRowsPerSubgroup,
 useSubgroups: boolean,
 acc = "acc",
 outBase = "p.outOffset",
): { wgDecl: string; reduceCode: string } {
 const idxs = rowsPerSg === 2 ? [0, 1] : [0, 1, 2, 3];
 const workgroup = {
  wgDecl: "var<workgroup> wgRed: array<f32, 128>;",
  reduceCode: ` let sb = sg * 32u;
${idxs
 .map(
  (i) => ` wgRed[sb + lane] = ${acc}${i};
 workgroupBarrier();
 if (lane < 16u) { wgRed[sb + lane] += wgRed[sb + lane + 16u]; } workgroupBarrier();
 if (lane < 8u) { wgRed[sb + lane] += wgRed[sb + lane + 8u]; } workgroupBarrier();
 if (lane < 4u) { wgRed[sb + lane] += wgRed[sb + lane + 4u]; } workgroupBarrier();
 if (lane < 2u) { wgRed[sb + lane] += wgRed[sb + lane + 2u]; } workgroupBarrier();
 if (lane == 0u) { ${makeEpilogueWrite(epilogue, i, "wgRed[sb] + wgRed[sb + 1u]", outBase)} }
 workgroupBarrier();`,
 )
 .join("\n")}`,
 };
 if (!useSubgroups) return workgroup;
 const subgroup = idxs
  .map(
   (i) => ` let s${i} = subgroupAdd(${acc}${i});
 if (lane == 0u) { ${makeEpilogueWrite(epilogue, i, `s${i}`, outBase)} }`,
  )
  .join("\n");
 return {
  wgDecl: workgroup.wgDecl,
  reduceCode: ` if (full_rows) {
${subgroup}
 } else {
${workgroup.reduceCode}
 }`,
 };
}
const DENSE_QUANT_SG_HEADER = "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n";
function denseQuantMainEntry(useSubgroups: boolean): string {
 return useSubgroups
  ? "fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_id) sg_id: u32, @builtin(subgroup_invocation_id) sg_lane: u32, @builtin(subgroup_size) sg_size: u32, @builtin(num_subgroups) sg_count: u32) {\n let full_rows = sg_size == 32u && sg_count == 4u;\n let sg = select(lid.y, sg_id, full_rows);\n let lane = select(lid.x, sg_lane, full_rows);"
  : "fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {\n let lane = lid.x;\n let sg = lid.y;";
}
export function q8MatvecWGSL(
 epilogue: Bf16Epilogue = "none",
 useSubgroups = true,
 rowsPerSg: DenseQuantRowsPerSubgroup = DENSE_QUANT_DEFAULT_Q8_ROWS_PER_SG,
 load: DenseQuantLoad = DENSE_QUANT_DEFAULT_Q8_LOAD,
): string {
 denseQuantRowsPerWorkgroup(rowsPerSg);
 if (load !== "vec2" && load !== "vec4") throw new RangeError("Unknown Q8 load width");
 // useSubgroups is only safe when hardware subgroups are locked at 32 lanes and subgroup_id is available.
 const sgHeader = useSubgroups ? DENSE_QUANT_SG_HEADER : "";
 const mainEntry = denseQuantMainEntry(useSubgroups);
 const { wgDecl, reduceCode } = makeSubgroupOrWgReduce(epilogue, rowsPerSg, useSubgroups);
 const rowsPerWg = DENSE_QUANT_SUBGROUPS * rowsPerSg;
 const idxs = rowsPerSg === 2 ? [0, 1] : [0, 1, 2, 3];
 const rowDecls = idxs.map((i) => ` let r${i} = rowBase + ${i}u;`).join("\n");
 const wrDecls = idxs.map((i) => ` let wr${i} = p.rowOffset + min(r${i}, maxLocal);`).join("\n");
 const baseDecls = idxs
  .map((i) => ` let d${i} = wr${i} * chunksPerRow;\n let m${i} = wr${i} * groupsPerRow;`)
  .join("\n");
 const accDecls = idxs.map((i) => ` var acc${i} = 0.0;`).join("\n");
 if (load === "vec2") {
  const loopBody = idxs
   .map(
    (i) => `  let sb${i} = unpack2x16float(Q8Meta[m${i} + grp]);
  acc${i} += sb${i}.x * q8Dot8(Q8Data[d${i} + idx], x0, x1) + sb${i}.y * xsum;`,
   )
   .join("\n");
  return /* wgsl */ `${sgHeader}struct MatvecParams {
 rows: u32, cols: u32, rowOffset: u32, outOffset: u32,
 softcap: f32, xSplit0: u32, xSplit1: u32, xSlots: u32,
}
@group(0) @binding(0) var<uniform> p: MatvecParams;
@group(0) @binding(1) var<storage, read> Q8Data: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q8Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
${wgDecl}
fn q8Dot8(w: vec2<u32>, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
 return dot(unpack4x8unorm(w.x), x0) + dot(unpack4x8unorm(w.y), x1);
}
@compute @workgroup_size(32, 4, 1)
${mainEntry}
 let rowBase = wg.x * ${rowsPerWg}u + sg * ${rowsPerSg}u;
 // Fused multi-input projections: rows [0, xSplit0) read input slot (xSlots & 3), [xSplit0, xSplit1) slot
 // ((xSlots >> 2) & 3), the rest slot ((xSlots >> 4) & 3); slot s starts at X[s * cols/4]. All zero = one input.
 let xRegion = select(select(2u, 1u, rowBase < p.xSplit1), 0u, rowBase < p.xSplit0);
 let xBase = ((p.xSlots >> (xRegion * 2u)) & 3u) * (p.cols >> 2u);
${rowDecls}
 let maxLocal = p.rows - 1u;
${wrDecls}
 let chunksPerRow = p.cols >> 3u; // 8 weights per vec2<u32>
 let groupsPerRow = p.cols >> 6u; // 64 weights per group
${baseDecls}
${accDecls}
 for (var idx = lane; idx < chunksPerRow; idx += 32u) {
  let xb = xBase + (idx << 1u);
  let x0 = X[xb];
  let x1 = X[xb + 1u];
  let xsum = dot(x0 + x1, vec4<f32>(1.0));
  let grp = idx >> 3u;
${loopBody}
 }
${reduceCode}
}`;
 }
 const loopBody = idxs
  .map(
   (i) => `  let sb${i} = unpack2x16float(Q8Meta[m${i} + grp]);
  acc${i} += sb${i}.x * q8Dot16(Q8Data[d${i} + idx], x0, x1, x2, x3) + sb${i}.y * xsum;`,
  )
  .join("\n");
 return /* wgsl */ `${sgHeader}struct MatvecParams {
 rows: u32, cols: u32, rowOffset: u32, outOffset: u32,
 softcap: f32, xSplit0: u32, xSplit1: u32, xSlots: u32,
}
@group(0) @binding(0) var<uniform> p: MatvecParams;
@group(0) @binding(1) var<storage, read> Q8Data: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> Q8Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
${wgDecl}
fn q8Dot16(w: vec4<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
 return dot(unpack4x8unorm(w.x), x0)
  + dot(unpack4x8unorm(w.y), x1)
  + dot(unpack4x8unorm(w.z), x2)
  + dot(unpack4x8unorm(w.w), x3);
}
@compute @workgroup_size(32, 4, 1)
${mainEntry}
 let rowBase = wg.x * ${rowsPerWg}u + sg * ${rowsPerSg}u;
 // Fused multi-input projections: rows [0, xSplit0) read input slot (xSlots & 3), [xSplit0, xSplit1) slot
 // ((xSlots >> 2) & 3), the rest slot ((xSlots >> 4) & 3); slot s starts at X[s * cols/4]. All zero = one input.
 let xRegion = select(select(2u, 1u, rowBase < p.xSplit1), 0u, rowBase < p.xSplit0);
 let xBase = ((p.xSlots >> (xRegion * 2u)) & 3u) * (p.cols >> 2u);
${rowDecls}
 let maxLocal = p.rows - 1u;
${wrDecls}
 let chunksPerRow = p.cols >> 4u; // 16 weights per vec4<u32>
 let groupsPerRow = p.cols >> 6u; // 64 weights per group
${baseDecls}
${accDecls}
 for (var idx = lane; idx < chunksPerRow; idx += 32u) {
  let xb = xBase + (idx << 2u);
  let x0 = X[xb];
  let x1 = X[xb + 1u];
  let x2 = X[xb + 2u];
  let x3 = X[xb + 3u];
  let xsum = dot((x0 + x1) + (x2 + x3), vec4<f32>(1.0));
  let grp = idx >> 2u;
${loopBody}
 }
${reduceCode}
}`;
}
export function q6MatvecWGSL(
 epilogue: Bf16Epilogue = "none",
 useSubgroups = true,
 rowsPerSg: DenseQuantRowsPerSubgroup = DENSE_QUANT_DEFAULT_ROWS_PER_SG,
): string {
 denseQuantRowsPerWorkgroup(rowsPerSg);
 const sgHeader = useSubgroups ? DENSE_QUANT_SG_HEADER : "";
 const mainEntry = denseQuantMainEntry(useSubgroups);
 const { wgDecl, reduceCode } = makeSubgroupOrWgReduce(epilogue, rowsPerSg, useSubgroups);
 const rowsPerWg = DENSE_QUANT_SUBGROUPS * rowsPerSg;
 const idxs = rowsPerSg === 2 ? [0, 1] : [0, 1, 2, 3];
 const rowDecls = idxs.map((i) => ` let r${i} = rowBase + ${i}u;`).join("\n");
 const wrDecls = idxs.map((i) => ` let wr${i} = p.rowOffset + min(r${i}, maxLocal);`).join("\n");
 const baseDecls = idxs
  .map((i) => ` let c${i} = wr${i} * chunksPerRow;\n let m${i} = wr${i} * groupsPerRow;`)
  .join("\n");
 const accDecls = idxs.map((i) => ` var acc${i} = 0.0;`).join("\n");
 const loopBody = idxs
  .map(
   (i) => `  let sb${i} = unpack2x16float(Q6Meta[m${i} + grp]);
  acc${i} += (sb${i}.x * SCALE63) * q6Dot16(Q6Lo4[c${i} + idx], Q6Hi2[c${i} + idx], x0, x1, x2, x3) + sb${i}.y * xsum;`,
  )
  .join("\n");
 return /* wgsl */ `${sgHeader}const SCALE63: f32 = 4.0476190476190474; // 255.0 / 63.0 (undoes unpack4x8unorm / 255)
struct MatvecParams {
 rows: u32, cols: u32, rowOffset: u32, outOffset: u32,
 softcap: f32, xSplit0: u32, xSplit1: u32, xSlots: u32,
}
@group(0) @binding(0) var<uniform> p: MatvecParams;
@group(0) @binding(1) var<storage, read> Q6Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q6Hi2: array<u32>;
@group(0) @binding(3) var<storage, read> Q6Meta: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
${wgDecl}
fn q6Dot16(lo: vec2<u32>, hiW: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
 let b0 = (lo.x & 0x0f0f0f0fu) | (hiW & 0x30303030u);
 let b1 = ((lo.x >> 4u) & 0x0f0f0f0fu) | ((hiW >> 2u) & 0x30303030u);
 let b2 = (lo.y & 0x0f0f0f0fu) | ((hiW << 4u) & 0x30303030u);
 let b3 = ((lo.y >> 4u) & 0x0f0f0f0fu) | ((hiW << 2u) & 0x30303030u);
 return dot(unpack4x8unorm(b0), x0)
  + dot(unpack4x8unorm(b1), x1)
  + dot(unpack4x8unorm(b2), x2)
  + dot(unpack4x8unorm(b3), x3);
}
@compute @workgroup_size(32, 4, 1)
${mainEntry}
 let rowBase = wg.x * ${rowsPerWg}u + sg * ${rowsPerSg}u;
 // Fused multi-input projections: rows [0, xSplit0) read input slot (xSlots & 3), [xSplit0, xSplit1) slot
 // ((xSlots >> 2) & 3), the rest slot ((xSlots >> 4) & 3); slot s starts at X[s * cols/4]. All zero = one input.
 let xRegion = select(select(2u, 1u, rowBase < p.xSplit1), 0u, rowBase < p.xSplit0);
 let xBase = ((p.xSlots >> (xRegion * 2u)) & 3u) * (p.cols >> 2u);
${rowDecls}
 let maxLocal = p.rows - 1u;
${wrDecls}
 let chunksPerRow = p.cols >> 4u; // 16 weights per (vec2<u32> lo4 + u32 hi2)
 let groupsPerRow = p.cols >> 6u; // 64 weights per group
${baseDecls}
${accDecls}
 for (var idx = lane; idx < chunksPerRow; idx += 32u) {
  let xb = xBase + (idx << 2u);
  let x0 = X[xb];
  let x1 = X[xb + 1u];
  let x2 = X[xb + 2u];
  let x3 = X[xb + 3u];
  let xsum = dot((x0 + x1) + (x2 + x3), vec4<f32>(1.0));
  let grp = idx >> 2u;
${loopBody}
 }
${reduceCode}
}`;
}
/** Q4_G64 matvec: the 6-bit kernel without its hi2 plane (4.5 bits per weight including group metadata). */
export function q4MatvecWGSL(
 epilogue: Bf16Epilogue = "none",
 useSubgroups = true,
 rowsPerSg: DenseQuantRowsPerSubgroup = DENSE_QUANT_DEFAULT_ROWS_PER_SG,
): string {
 denseQuantRowsPerWorkgroup(rowsPerSg);
 const sgHeader = useSubgroups ? DENSE_QUANT_SG_HEADER : "";
 const mainEntry = denseQuantMainEntry(useSubgroups);
 const { wgDecl, reduceCode } = makeSubgroupOrWgReduce(epilogue, rowsPerSg, useSubgroups);
 const rowsPerWg = DENSE_QUANT_SUBGROUPS * rowsPerSg;
 const idxs = rowsPerSg === 2 ? [0, 1] : [0, 1, 2, 3];
 const rowDecls = idxs.map((i) => ` let r${i} = rowBase + ${i}u;`).join("\n");
 const wrDecls = idxs.map((i) => ` let wr${i} = p.rowOffset + min(r${i}, maxLocal);`).join("\n");
 const baseDecls = idxs
  .map((i) => ` let c${i} = wr${i} * chunksPerRow;\n let m${i} = wr${i} * groupsPerRow;`)
  .join("\n");
 const accDecls = idxs.map((i) => ` var acc${i} = 0.0;`).join("\n");
 const loopBody = idxs
  .map(
   (i) => `  let sb${i} = unpack2x16float(Q4Meta[m${i} + grp]);
  acc${i} += (sb${i}.x * SCALE15) * q4Dot16(Q4Lo4[c${i} + idx], x0, x1, x2, x3) + sb${i}.y * xsum;`,
  )
  .join("\n");
 return /* wgsl */ `${sgHeader}const SCALE15: f32 = 17.0; // 255.0 / 15.0 (undoes unpack4x8unorm / 255)
struct MatvecParams {
 rows: u32, cols: u32, rowOffset: u32, outOffset: u32,
 softcap: f32, xSplit0: u32, xSplit1: u32, xSlots: u32,
}
@group(0) @binding(0) var<uniform> p: MatvecParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
${wgDecl}
fn q4Dot16(lo: vec2<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
 let b0 = lo.x & 0x0f0f0f0fu;
 let b1 = (lo.x >> 4u) & 0x0f0f0f0fu;
 let b2 = lo.y & 0x0f0f0f0fu;
 let b3 = (lo.y >> 4u) & 0x0f0f0f0fu;
 return dot(unpack4x8unorm(b0), x0)
  + dot(unpack4x8unorm(b1), x1)
  + dot(unpack4x8unorm(b2), x2)
  + dot(unpack4x8unorm(b3), x3);
}
@compute @workgroup_size(32, 4, 1)
${mainEntry}
 let rowBase = wg.x * ${rowsPerWg}u + sg * ${rowsPerSg}u;
 // Fused multi-input projections: rows [0, xSplit0) read input slot (xSlots & 3), [xSplit0, xSplit1) slot
 // ((xSlots >> 2) & 3), the rest slot ((xSlots >> 4) & 3); slot s starts at X[s * cols/4]. All zero = one input.
 let xRegion = select(select(2u, 1u, rowBase < p.xSplit1), 0u, rowBase < p.xSplit0);
 let xBase = ((p.xSlots >> (xRegion * 2u)) & 3u) * (p.cols >> 2u);
${rowDecls}
 let maxLocal = p.rows - 1u;
${wrDecls}
 let chunksPerRow = p.cols >> 4u; // 16 weights per vec2<u32> lo4
 let groupsPerRow = p.cols >> 6u; // 64 weights per group
${baseDecls}
${accDecls}
 for (var idx = lane; idx < chunksPerRow; idx += 32u) {
  let xb = xBase + (idx << 2u);
  let x0 = X[xb];
  let x1 = X[xb + 1u];
  let x2 = X[xb + 2u];
  let x3 = X[xb + 3u];
  let xsum = dot((x0 + x1) + (x2 + x3), vec4<f32>(1.0));
  let grp = idx >> 2u;
${loopBody}
 }
${reduceCode}
}`;
}
/**
 * Most input rows one `q4MatvecRowsWGSL` dispatch takes. Each thread keeps inputs x rowsPerSg accumulators. On
 * Apple GPUs (rowsPerSg 4) 3 or more inputs spill registers: one 200k x 2304 head pass took 2.3 ms for 1 row,
 * 3.5 ms for 2, 6.9 ms for 3 and 13.3 ms for 4 on a 16 GB M2 Pro (#23445). Callers split longer batches into
 * passes of at most 2 rows.
 */
export const Q4_MATVEC_MAX_INPUTS = 2;
/** Uniform params for one `q4MatvecRowsWGSL` pass: its input rows start at row `inputOffset` of X. */
export function q4MatvecRowsParams(
 rows: number,
 cols: number,
 opts: { rowOffset?: number; outOffset?: number; softcap?: number; inputOffset?: number } = {},
): ArrayBuffer {
 const { inputOffset = 0, ...base } = opts;
 const ab = denseQuantMatvecParams(rows, cols, base);
 u32(inputOffset, "input offset");
 if ((inputOffset + Q4_MATVEC_MAX_INPUTS) * (cols / 4) > 0x100000000) throw new RangeError("Input span exceeds u32");
 if ((base.outOffset ?? 0) + Q4_MATVEC_MAX_INPUTS * rows > 0x100000000) throw new RangeError("Output span exceeds u32");
 new Uint32Array(ab, 20, 1)[0] = inputOffset;
 return ab;
}
/**
 * Q4_G64 matvec over `inputs` input rows in one pass, reading each weight once. The pass reads X rows
 * `p.inputOffset ..< p.inputOffset + inputs` (X is [*, cols]) and writes Y as [inputs, rows] from `p.outOffset`.
 * Every output row uses the same arithmetic as `q4MatvecWGSL`, so results should match it bit for bit.
 * Params come from `q4MatvecRowsParams`; the fused multi-input split is not supported.
 */
export function q4MatvecRowsWGSL(
 epilogue: Bf16Epilogue,
 useSubgroups: boolean,
 rowsPerSg: DenseQuantRowsPerSubgroup,
 inputs: number,
): string {
 if (!Number.isInteger(inputs) || inputs < 1 || inputs > Q4_MATVEC_MAX_INPUTS) {
  throw new RangeError(`inputs must be an integer in 1..${Q4_MATVEC_MAX_INPUTS}`);
 }
 denseQuantRowsPerWorkgroup(rowsPerSg);
 const sgHeader = useSubgroups ? DENSE_QUANT_SG_HEADER : "";
 const mainEntry = denseQuantMainEntry(useSubgroups);
 const rowsPerWg = DENSE_QUANT_SUBGROUPS * rowsPerSg;
 const idxs = rowsPerSg === 2 ? [0, 1] : [0, 1, 2, 3];
 const ts = Array.from({ length: inputs }, (_, t) => t);
 const rowDecls = idxs.map((i) => ` let r${i} = rowBase + ${i}u;`).join("\n");
 const wrDecls = idxs.map((i) => ` let wr${i} = p.rowOffset + min(r${i}, maxLocal);`).join("\n");
 const baseDecls = idxs
  .map((i) => ` let c${i} = wr${i} * chunksPerRow;\n let m${i} = wr${i} * groupsPerRow;`)
  .join("\n");
 const accDecls = ts.map((t) => idxs.map((i) => ` var acc${t}_${i} = 0.0;`).join("\n")).join("\n");
 const weightLoads = idxs
  .map((i) => `  let w${i} = Q4Lo4[c${i} + idx];\n  let sb${i} = unpack2x16float(Q4Meta[m${i} + grp]);`)
  .join("\n");
 const perInput = ts
  .map(
   (t) => `  {
   let xb = (p.inputOffset + ${t}u) * cols4 + (idx << 2u);
   let x0 = X[xb];
   let x1 = X[xb + 1u];
   let x2 = X[xb + 2u];
   let x3 = X[xb + 3u];
   let xsum = dot((x0 + x1) + (x2 + x3), vec4<f32>(1.0));
${idxs.map((i) => `   acc${t}_${i} += (sb${i}.x * SCALE15) * q4Dot16(w${i}, x0, x1, x2, x3) + sb${i}.y * xsum;`).join("\n")}
  }`,
  )
  .join("\n");
 const reduces = ts
  .map((t) => {
   const { reduceCode } = makeSubgroupOrWgReduce(epilogue, rowsPerSg, useSubgroups, `acc${t}_`, `p.outOffset + ${t}u * p.rows`);
   return ` {\n${reduceCode}\n }`;
  })
  .join("\n");
 const { wgDecl } = makeSubgroupOrWgReduce(epilogue, rowsPerSg, useSubgroups);
 return /* wgsl */ `${sgHeader}const SCALE15: f32 = 17.0; // 255.0 / 15.0 (undoes unpack4x8unorm / 255)
struct MatvecParams {
 rows: u32, cols: u32, rowOffset: u32, outOffset: u32,
 softcap: f32, inputOffset: u32, _pad0: u32, _pad1: u32,
}
@group(0) @binding(0) var<uniform> p: MatvecParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
${wgDecl}
fn q4Dot16(lo: vec2<u32>, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
 let b0 = lo.x & 0x0f0f0f0fu;
 let b1 = (lo.x >> 4u) & 0x0f0f0f0fu;
 let b2 = lo.y & 0x0f0f0f0fu;
 let b3 = (lo.y >> 4u) & 0x0f0f0f0fu;
 return dot(unpack4x8unorm(b0), x0)
  + dot(unpack4x8unorm(b1), x1)
  + dot(unpack4x8unorm(b2), x2)
  + dot(unpack4x8unorm(b3), x3);
}
@compute @workgroup_size(32, 4, 1)
${mainEntry}
 let rowBase = wg.x * ${rowsPerWg}u + sg * ${rowsPerSg}u;
${rowDecls}
 let maxLocal = p.rows - 1u;
${wrDecls}
 let chunksPerRow = p.cols >> 4u; // 16 weights per vec2<u32> lo4
 let groupsPerRow = p.cols >> 6u; // 64 weights per group
 let cols4 = p.cols >> 2u;
${baseDecls}
${accDecls}
 for (var idx = lane; idx < chunksPerRow; idx += 32u) {
  let grp = idx >> 2u;
${weightLoads}
${perInput}
 }
${reduces}
}`;
}
/** Most input rows one `q4MatvecRowsShXWGSL` dispatch takes (single weight pass for up to 8 rows). */
export const Q4_MATVEC_SHX_MAX_INPUTS = 8;
/** Output rows computed per workgroup by `q4MatvecRowsShXWGSL` (`L=2` wg256, `G=2` for f16 / `G=1` for f32; 128 rows/WG). */
export const Q4_MATVEC_SHX_ROWS_PER_WG = 128;
/** Dispatch workgroupsX for `q4MatvecRowsShXWGSL` (128 output rows per workgroup). */
export function q4MatvecRowsShXWorkgroups(rows: number): number {
 u32(rows, "rows", 1);
 const groups = Math.ceil(rows / Q4_MATVEC_SHX_ROWS_PER_WG);
 if (groups > 65535) throw new RangeError("Matvec dispatch exceeds WebGPU grid limits");
 return groups;
}
/** Uniform params for one `q4MatvecRowsShXWGSL` pass: shares the 32-byte `q4MatvecRowsParams` layout. */
export function q4MatvecRowsShXParams(
 rows: number,
 cols: number,
 opts: { rowOffset?: number; outOffset?: number; softcap?: number; inputOffset?: number; inputs?: number } = {},
): ArrayBuffer {
 const { inputOffset = 0, inputs = Q4_MATVEC_SHX_MAX_INPUTS, ...base } = opts;
 if (!Number.isInteger(inputs) || inputs < 1 || inputs > Q4_MATVEC_SHX_MAX_INPUTS) {
  throw new RangeError(`inputs must be an integer in 1..${Q4_MATVEC_SHX_MAX_INPUTS}`);
 }
 const ab = denseQuantMatvecParams(rows, cols, base);
 u32(inputOffset, "input offset");
 if ((inputOffset + inputs) * (cols / 4) > 0x100000000) throw new RangeError("Input span exceeds u32");
 if ((base.outOffset ?? 0) + inputs * rows > 0x100000000) throw new RangeError("Output span exceeds u32");
 new Uint32Array(ab, 20, 1)[0] = inputOffset;
 return ab;
}
/**
 * Shared-X multi-row Q4_G64 matvec (128 output rows/WG, 1..8 input rows in one weight pass).
 * Loads 1..8 input rows into workgroup SRAM, unpacks each Q4 weight group once, and amortizes
 * shared-X loads across 128 output rows (`L=2`, `WG=256`) for cold-DRAM vocabulary unembed.
 * When `useF16` is true, uses `G=2` groups/barrier (128 cols/barrier, 1-wave `shX` load
 * `inputs * 32 <= 256`, 3.06 KiB smem) and exact 0-ULP IEEE-754 f16 bitcast nibble unpack
 * (`bitcast<vec2<f16>>(((w<<1)&0x001e001e)|0x44004400) - 4.05859375h = (q - 7.5)/128`,
 * max 16-term half-group sum <= 61,410 < 65,504 for clamped `|x| <= 65504`, overflow-free);
 * `useF16=false` stays pure FP32 (`L=2`, `G=1`, `@workgroup_size(256, 1, 1)`).
 * Includes a portable WGSL §15.5 workgroup reduction fallback whenever runtime subgroups are non-uniform or < 16 lanes.
 * Dispatch: `(q4MatvecRowsShXWorkgroups(rows), 1, 1)` with `q4MatvecRowsShXParams`.
 */
export function q4MatvecRowsShXWGSL(
 epilogue: Bf16Epilogue,
 useSubgroups: boolean,
 useF16: boolean,
 inputs: number,
): string {
 if (!Number.isInteger(inputs) || inputs < 1 || inputs > Q4_MATVEC_SHX_MAX_INPUTS) {
  throw new RangeError(`inputs must be an integer in 1..${Q4_MATVEC_SHX_MAX_INPUTS}`);
 }
 if (epilogue !== "none" && epilogue !== "add" && epilogue !== "softcap") {
  throw new RangeError(`Unknown epilogue: ${String(epilogue)}`);
 }
 const ts = Array.from({ length: inputs }, (_, t) => t);
 const writeVal = (t: number, valExpr: string) => {
  const outIdx = `p.outOffset + ${t}u * p.rows + row`;
  if (epilogue === "add") return `Y[${outIdx}] = Y[${outIdx}] + ${valExpr};`;
  if (epilogue === "softcap") {
   return `let v = ${valExpr}; let scDen = select(1.0, p.softcap, p.softcap > 0.0); Y[${outIdx}] = select(v, p.softcap * tanh(clamp(v / scDen, -20.0, 20.0)), p.softcap > 0.0);`;
  }
  return `Y[${outIdx}] = ${valExpr};`;
 };
 const lanes = 2;
 const laneShift = 1;
 const wgSize = lanes * Q4_MATVEC_SHX_ROWS_PER_WG; // 256
 if (useF16) {
  const G = 2;
  const header = `enable f16;\n${useSubgroups ? DENSE_QUANT_SG_HEADER : ""}`;
  const mainParams = useSubgroups
   ? "@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32"
   : "@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>";
  const xSumWgFallback = `   shRed[tid] = xSumPart;
   workgroupBarrier();
   if (loadK16 < 8u) { shRed[tid] += shRed[tid + 8u]; }
   workgroupBarrier();
   if (loadK16 < 4u) { shRed[tid] += shRed[tid + 4u]; }
   workgroupBarrier();
   if (loadK16 < 2u) { shRed[tid] += shRed[tid + 2u]; }
   workgroupBarrier();
   if (loadB < ${inputs}u && loadK16 == 0u) { shXSum[tid >> 4u] = shRed[tid] + shRed[tid + 1u]; }
   workgroupBarrier();`;
  const xSumSgStage = `   xSumPart += subgroupShuffleXor(xSumPart, 8u);
   xSumPart += subgroupShuffleXor(xSumPart, 4u);
   xSumPart += subgroupShuffleXor(xSumPart, 2u);
   xSumPart += subgroupShuffleXor(xSumPart, 1u);
   if (loadB < ${inputs}u && loadK16 == 0u) { shXSum[tid >> 4u] = xSumPart; }
   workgroupBarrier();`;
  const unpackHalf = (gi: number, sOff: number) => `   {
    let w = Q4Lo4[wb + ${sOff}u];
    let p0a = bitcast<vec2<f16>>(((w.x << 1u) & 0x001e001eu) | 0x44004400u) - cBias2;
    let p0b = bitcast<vec2<f16>>(((w.x >> 7u) & 0x001e001eu) | 0x44004400u) - cBias2;
    let u0 = vec4<f16>(p0a.x, p0b.x, p0a.y, p0b.y);
    let p1a = bitcast<vec2<f16>>(((w.x >> 3u) & 0x001e001eu) | 0x44004400u) - cBias2;
    let p1b = bitcast<vec2<f16>>(((w.x >> 11u) & 0x001e001eu) | 0x44004400u) - cBias2;
    let u1 = vec4<f16>(p1a.x, p1b.x, p1a.y, p1b.y);
    let p2a = bitcast<vec2<f16>>(((w.y << 1u) & 0x001e001eu) | 0x44004400u) - cBias2;
    let p2b = bitcast<vec2<f16>>(((w.y >> 7u) & 0x001e001eu) | 0x44004400u) - cBias2;
    let u2 = vec4<f16>(p2a.x, p2b.x, p2a.y, p2b.y);
    let p3a = bitcast<vec2<f16>>(((w.y >> 3u) & 0x001e001eu) | 0x44004400u) - cBias2;
    let p3b = bitcast<vec2<f16>>(((w.y >> 11u) & 0x001e001eu) | 0x44004400u) - cBias2;
    let u3 = vec4<f16>(p3a.x, p3b.x, p3a.y, p3b.y);
${ts.map((t) => `    { let xb = ${t * G * 16 + gi * 16 + sOff * 4}u + lane4; let d0 = dot(u0, shX[xb]) + dot(u1, shX[xb + 1u]); let d1 = dot(u2, shX[xb + 2u]) + dot(u3, shX[xb + 3u]); acc${t} += sc * f32(d0 + d1); }`).join("\n")}
   }`;
  const emitGroupStep = (gi: number) => {
   const gExpr = gi === 0 ? "g0" : "g0 + 1u";
   const body = `   let g = ${gExpr};
   let sb = unpack2x16float(Q4Meta[mRowBase + g]);
   let sc = sb.x * (128.0 / 15.0);
   let mid = sb.y + sb.x * 0.5;
   let wb = wRowBase + g * 4u + lane;
${unpackHalf(gi, 0)}
${unpackHalf(gi, 2)}
   if (lane == 0u) {
${ts.map((t) => `    acc${t} += mid * shXSum[${t * G + gi}u];`).join("\n")}
   }`;
   return gi === 0 ? `  {\n${body}\n  }` : `  if (g0 + 1u < groupsPerRow) {\n${body}\n  }`;
  };
  const accDecls = ts.map((t) => ` var acc${t} = 0.0;`).join("\n");
  const dotStage = `${emitGroupStep(0)}\n${emitGroupStep(1)}`;
  const emitStoreStage = (fastSgPath: boolean) =>
   ts
    .map((t) => {
     if (fastSgPath) {
      return ` {
  let s = acc${t} + subgroupShuffleXor(acc${t}, 1u);
  if (lane == 0u && valid) { ${writeVal(t, "s")} }
 }`;
     }
     return ` {
  shRed[tid] = acc${t};
  workgroupBarrier();
  if (lane == 0u && valid) {
   let s = shRed[tid] + shRed[tid + 1u];
   ${writeVal(t, "s")}
  }
  workgroupBarrier();
 }`;
    })
    .join("\n");
  const emitBranch = (fastSgPath: boolean) => ` let tid = ${fastSgPath ? "sgId * sgSize + sgLane" : "lid.x"};
 let lane = tid & 1u;
 let lane4 = lane * 4u;
 let rowInWg = tid >> ${laneShift}u;
 let loadB = tid >> 5u;
 let loadK = tid & 31u;
 let loadK16 = tid & 15u;
 let row = wg.x * ${Q4_MATVEC_SHX_ROWS_PER_WG}u + rowInWg;
 let valid = row < p.rows;
 let rc = p.rowOffset + min(row, p.rows - 1u);
 let mRowBase = rc * groupsPerRow;
 let wRowBase = rc * (groupsPerRow * 4u);
${accDecls}
 for (var g0 = 0u; g0 < groupsPerRow; g0 += ${G}u) {
  var xSumPart = 0.0;
  if (loadB < ${inputs}u) {
   let colV = g0 * 16u + loadK;
   var xc = vec4<f32>(0.0);
   if (colV < cols4) {
    xc = clamp(X[(p.inputOffset + loadB) * cols4 + colV], vec4<f32>(-65504.0), vec4<f32>(65504.0));
   }
   shX[tid] = vec4<f16>(xc);
   xSumPart = (xc.x + xc.y) + (xc.z + xc.w);
  }
${fastSgPath ? xSumSgStage : xSumWgFallback}
${dotStage}
  workgroupBarrier();
 }
${emitStoreStage(fastSgPath)}`;
  const body = useSubgroups
   ? ` let fullSg = sgSize >= 16u && (sgSize & (sgSize - 1u)) == 0u && sgSize * sgCount == ${wgSize}u;
 if (fullSg) {
${emitBranch(true)}
 } else {
${emitBranch(false)}
 }`
   : emitBranch(false);
  return /* wgsl */ `${header}struct MatvecParams {
 rows: u32, cols: u32, rowOffset: u32, outOffset: u32,
 softcap: f32, inputOffset: u32, _pad0: u32, _pad1: u32,
}
@group(0) @binding(0) var<uniform> p: MatvecParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> shX: array<vec4<f16>, ${inputs * G * 16}>;
var<workgroup> shXSum: array<f32, ${inputs * G}>;
var<workgroup> shRed: array<f32, ${wgSize}>;
@compute @workgroup_size(${wgSize}, 1, 1)
fn main(${mainParams}) {
 if (p.rows == 0u || p.cols == 0u) { return; }
 let groupsPerRow = p.cols >> 6u;
 let cols4 = p.cols >> 2u;
 let cBias2 = vec2<f16>(4.05859375h);
${body}
}`;
 }
 const shType = "vec4<f32>";
 const header = useSubgroups ? DENSE_QUANT_SG_HEADER : "";
 const mainParams = useSubgroups
  ? "@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32"
  : "@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>";
 const tidSetup = useSubgroups
  ? ` let fullSg = sgSize >= 16u && (sgSize & (sgSize - 1u)) == 0u && sgSize * sgCount == ${wgSize}u;
 let tid = select(lid.x, sgId * sgSize + sgLane, fullSg);`
  : ` let tid = lid.x;`;
 const loadX = `  var xSumPart = 0.0;
  if (loadB < ${inputs}u) {
   let xv = X[(p.inputOffset + loadB) * cols4 + g * 16u + loadK];
   shX[tid] = xv;
   xSumPart = (xv.x + xv.y) + (xv.z + xv.w);
  }`;
 const xSumWgFallback = `   shRed[tid] = xSumPart;
   workgroupBarrier();
   if (loadK < 8u) { shRed[tid] += shRed[tid + 8u]; }
   workgroupBarrier();
   if (loadK < 4u) { shRed[tid] += shRed[tid + 4u]; }
   workgroupBarrier();
   if (loadK < 2u) { shRed[tid] += shRed[tid + 2u]; }
   workgroupBarrier();
   if (loadB < ${inputs}u && loadK == 0u) { shXSum[loadB] = shRed[tid] + shRed[tid + 1u]; }
   workgroupBarrier();`;
 const xSumStage = useSubgroups
  ? `  if (fullSg) {
   xSumPart += subgroupShuffleXor(xSumPart, 8u);
   xSumPart += subgroupShuffleXor(xSumPart, 4u);
   xSumPart += subgroupShuffleXor(xSumPart, 2u);
   xSumPart += subgroupShuffleXor(xSumPart, 1u);
   if (loadB < ${inputs}u && loadK == 0u) { shXSum[loadB] = xSumPart; }
   workgroupBarrier();
  } else {
${xSumWgFallback}
  }`
  : xSumWgFallback;
 const f32Half = (sOff: number) => `  {
   let w = Q4Lo4[wRowBase + g * 4u + lane + ${sOff}u];
   let u0 = unpack4x8unorm(w.x & 0x0f0f0f0fu);
   let u1 = unpack4x8unorm((w.x >> 4u) & 0x0f0f0f0fu);
   let u2 = unpack4x8unorm(w.y & 0x0f0f0f0fu);
   let u3 = unpack4x8unorm((w.y >> 4u) & 0x0f0f0f0fu);
   let xk = lane * 4u + ${sOff * 4}u;
${ts.map((t) => `   { let xb = ${t * 16}u + xk; acc${t} += sc * (dot(u0, shX[xb]) + dot(u1, shX[xb + 1u]) + dot(u2, shX[xb + 2u]) + dot(u3, shX[xb + 3u])); }`).join("\n")}
  }`;
 const dotBody = `  let sb = unpack2x16float(Q4Meta[mRowBase + g]);
  let sc = sb.x * 17.0;
${f32Half(0)}
${f32Half(2)}
  if (lane == 0u) {
${ts.map((t) => `   acc${t} += sb.y * shXSum[${t}u];`).join("\n")}
  }`;
 const storeStage = ts
  .map((t) => {
   const wgPart = epilogue === "add"
    ? `  shRed[tid] = acc${t};
  workgroupBarrier();
  if (lane == 0u) { shRed[tid] += shRed[tid + 1u]; }
  workgroupBarrier();
  if (lane == 0u && valid) { ${writeVal(t, "shRed[tid]")} }
  workgroupBarrier();`
    : `  shRed[tid] = acc${t};
  workgroupBarrier();
  if (lane == 0u && valid) { ${writeVal(t, "shRed[tid] + shRed[tid + 1u]")} }
  workgroupBarrier();`;
   if (!useSubgroups) return ` {
${wgPart}
 }`;
   return ` if (fullSg) {
  let s = acc${t} + subgroupShuffleXor(acc${t}, 1u);
  if (lane == 0u && valid) { ${writeVal(t, "s")} }
 } else {
${wgPart}
 }`;
  })
  .join("\n");
 return /* wgsl */ `${header}struct MatvecParams {
 rows: u32, cols: u32, rowOffset: u32, outOffset: u32,
 softcap: f32, inputOffset: u32, _pad0: u32, _pad1: u32,
}
@group(0) @binding(0) var<uniform> p: MatvecParams;
@group(0) @binding(1) var<storage, read> Q4Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Q4Meta: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
var<workgroup> shX: array<${shType}, 128>;
var<workgroup> shXSum: array<f32, ${inputs}>;
var<workgroup> shRed: array<f32, ${wgSize}>;
@compute @workgroup_size(${wgSize}, 1, 1)
fn main(${mainParams}) {
 if (p.rows == 0u || p.cols == 0u) { return; }
${tidSetup}
 let lane = tid & 1u;
 let rowInWg = tid >> ${laneShift}u;
 let loadB = tid >> 4u;
 let loadK = tid & 15u;
 let row = wg.x * ${Q4_MATVEC_SHX_ROWS_PER_WG}u + rowInWg;
 let valid = row < p.rows;
 let rc = p.rowOffset + min(row, p.rows - 1u);
 let groupsPerRow = p.cols >> 6u;
 let cols4 = p.cols >> 2u;
 let mRowBase = rc * groupsPerRow;
 let wRowBase = rc * (groupsPerRow * 4u);

${ts.map((t) => ` var acc${t} = 0.0;`).join("\n")}
 for (var g = 0u; g < groupsPerRow; g++) {
${loadX}
${xSumStage}
${dotBody}
  workgroupBarrier();
 }
${storeStage}
}`;
}
export interface InklingDenseQuantPipelines {
 reduce: "subgroup" | "workgroup";
 rowsPerSubgroup: DenseQuantRowsPerSubgroup;
 q8RowsPerSubgroup: DenseQuantRowsPerSubgroup;
 q6RowsPerSubgroup: DenseQuantRowsPerSubgroup;
 q4RowsPerSubgroup: DenseQuantRowsPerSubgroup;
 q8Load: DenseQuantLoad;
 quantizeQ8: GPUComputePipeline;
 quantizeQ6: GPUComputePipeline;
 quantizeQ4: GPUComputePipeline;
 q8Matvec: GPUComputePipeline;
 q8MatvecAdd: GPUComputePipeline;
 q8MatvecSoftcap: GPUComputePipeline;
 q6Matvec: GPUComputePipeline;
 q6MatvecAdd: GPUComputePipeline;
 q6MatvecSoftcap: GPUComputePipeline;
 q4Matvec: GPUComputePipeline;
 q4MatvecAdd: GPUComputePipeline;
 q4MatvecSoftcap: GPUComputePipeline;
 /** Softcap `q4MatvecRowsWGSL` for `inputs` rows (1..Q4_MATVEC_MAX_INPUTS), compiled on first call per count. */
 q4MatvecRowsSoftcap(inputs: number): GPUComputePipeline;
 /** Active precision of `q4MatvecRowsShXSoftcap`: `"f16"` when `shader-f16` is enabled (unless forced to f32), else `"f32"`. */
 q4RowsShXMode: "f16" | "f32";
 /** Softcap shared-X `q4MatvecRowsShXWGSL` for `inputs` rows (1..Q4_MATVEC_SHX_MAX_INPUTS), compiled lazily per count. */
 q4MatvecRowsShXSoftcap(inputs: number): GPUComputePipeline;
}
export function createInklingDenseQuantPipelines(
 device: GPUDevice,
 opts: {
  forceWorkgroup?: boolean;
  rowsPerSubgroup?: DenseQuantRowsPerSubgroup;
  q8RowsPerSubgroup?: DenseQuantRowsPerSubgroup;
  q6RowsPerSubgroup?: DenseQuantRowsPerSubgroup;
  q4RowsPerSubgroup?: DenseQuantRowsPerSubgroup;
  q8Load?: DenseQuantLoad;
  /** Force the pure-FP32 `q4MatvecRowsShXWGSL` path even when `shader-f16` is supported (default false). */
  forceF32ShX?: boolean;
  /** Defer per-pipeline shader compilation until first property access (default false). */
  lazy?: boolean;
 } = {},
): InklingDenseQuantPipelines {
 // Each quantized row is split across 32 lanes and reduced with subgroupAdd. That matches
 // only when hardware subgroups are locked at 32 lanes and subgroup_id names the group:
 // 16-lane subgroups drop half the dot, 64-lane subgroups add two row groups together, and
 // interleaved mappings mix rows. Every other adapter stays on the workgroup sum.
 const sgInfo = (
  device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number; subgroupMaxSize?: number } }
 ).adapterInfo;
 const useSubgroups =
  !opts.forceWorkgroup &&
  device.features.has("subgroups") &&
  (globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false) &&
  sgInfo?.subgroupMinSize === 32 &&
  sgInfo?.subgroupMaxSize === 32;
 const q8Rows = opts.q8RowsPerSubgroup ?? opts.rowsPerSubgroup ?? DENSE_QUANT_DEFAULT_Q8_ROWS_PER_SG;
 const q6Rows = opts.q6RowsPerSubgroup ?? opts.rowsPerSubgroup ?? DENSE_QUANT_DEFAULT_Q6_ROWS_PER_SG;
 const q4Rows = opts.q4RowsPerSubgroup ?? opts.rowsPerSubgroup ?? DENSE_QUANT_DEFAULT_Q4_ROWS_PER_SG;
 const q8Load = opts.q8Load ?? DENSE_QUANT_DEFAULT_Q8_LOAD;
 const make = (label: string, code: string) =>
  device.createComputePipeline({
   label,
   layout: "auto",
   compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
  });
 const shXUseSubgroups =
  !opts.forceWorkgroup &&
  device.features.has("subgroups") &&
  (globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id") ?? false);
 const q4RowsShXMode: "f16" | "f32" = !opts.forceF32ShX && device.features.has("shader-f16") ? "f16" : "f32";
 const out = {
  reduce: useSubgroups ? "subgroup" : "workgroup",
  rowsPerSubgroup: q6Rows,
  q8RowsPerSubgroup: q8Rows,
  q6RowsPerSubgroup: q6Rows,
  q4RowsPerSubgroup: q4Rows,
  q8Load,
  q4RowsShXMode,
 } as InklingDenseQuantPipelines;
 const lazy = opts.lazy === true;
 const bind = (key: keyof InklingDenseQuantPipelines, create: () => GPUComputePipeline) => {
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
 bind("quantizeQ8", () => make("quantize_bf16_to_q8_g64", QUANTIZE_BF16_TO_Q8_G64_WGSL));
 bind("quantizeQ6", () => make("quantize_bf16_to_q6_g64", QUANTIZE_BF16_TO_Q6_G64_WGSL));
 bind("quantizeQ4", () => make("quantize_bf16_to_q4_g64", QUANTIZE_BF16_TO_Q4_G64_WGSL));
 bind("q8Matvec", () => make(`q8_g64_matvec_${q8Load}_r${q8Rows}`, q8MatvecWGSL("none", useSubgroups, q8Rows, q8Load)));
 bind("q8MatvecAdd", () => make(`q8_g64_matvec_add_${q8Load}_r${q8Rows}`, q8MatvecWGSL("add", useSubgroups, q8Rows, q8Load)));
 bind("q8MatvecSoftcap", () =>
  make(`q8_g64_matvec_softcap_${q8Load}_r${q8Rows}`, q8MatvecWGSL("softcap", useSubgroups, q8Rows, q8Load)),
 );
 bind("q6Matvec", () => make(`q6_g64_matvec_r${q6Rows}`, q6MatvecWGSL("none", useSubgroups, q6Rows)));
 bind("q6MatvecAdd", () => make(`q6_g64_matvec_add_r${q6Rows}`, q6MatvecWGSL("add", useSubgroups, q6Rows)));
 bind("q6MatvecSoftcap", () => make(`q6_g64_matvec_softcap_r${q6Rows}`, q6MatvecWGSL("softcap", useSubgroups, q6Rows)));
 bind("q4Matvec", () => make(`q4_g64_matvec_r${q4Rows}`, q4MatvecWGSL("none", useSubgroups, q4Rows)));
 bind("q4MatvecAdd", () => make(`q4_g64_matvec_add_r${q4Rows}`, q4MatvecWGSL("add", useSubgroups, q4Rows)));
 bind("q4MatvecSoftcap", () => make(`q4_g64_matvec_softcap_r${q4Rows}`, q4MatvecWGSL("softcap", useSubgroups, q4Rows)));
 const rowsSoftcap = new Map<number, GPUComputePipeline>();
 out.q4MatvecRowsSoftcap = (inputs: number) => {
  let pipe = rowsSoftcap.get(inputs);
  if (!pipe) {
   pipe = make(`q4_g64_matvec_rows${inputs}_softcap_r${q4Rows}`, q4MatvecRowsWGSL("softcap", useSubgroups, q4Rows, inputs));
   rowsSoftcap.set(inputs, pipe);
  }
  return pipe;
 };
 const rowsShXSoftcap = new Map<number, GPUComputePipeline>();
 out.q4MatvecRowsShXSoftcap = (inputs: number) => {
  let pipe = rowsShXSoftcap.get(inputs);
  if (!pipe) {
   pipe = make(
    `q4_g64_matvec_rows${inputs}_shx_${q4RowsShXMode}_softcap`,
    q4MatvecRowsShXWGSL("softcap", shXUseSubgroups, q4RowsShXMode === "f16", inputs),
   );
   rowsShXSoftcap.set(inputs, pipe);
  }
  return pipe;
 };
 return out;
}
// 3. Exact Bit-Matching CPU References (Quantize + Dequantize + Row-Sliced MatVec)
export interface Q8G64CpuTensor {
 rows: number;
 cols: number;
 data: Uint32Array; // [rows * (cols / 4)]
 meta: Uint32Array; // [rows * (cols / 64)]
}
export interface Q6G64CpuTensor {
 rows: number;
 cols: number;
 lo4: Uint32Array; // [rows * (cols / 8)]
 hi2: Uint32Array; // [rows * (cols / 16)]
 meta: Uint32Array; // [rows * (cols / 64)]
}
export interface Q4G64CpuTensor {
 rows: number;
 cols: number;
 lo4: Uint32Array; // [rows * (cols / 8)], same layout as Q6 lo4
 meta: Uint32Array; // [rows * (cols / 64)]
}
function decodeBf16Element(srcU32: Uint32Array, elemIdx: number): number {
 const w = srcU32[elemIdx >>> 1]!;
 const bits = (elemIdx & 1) === 0 ? w & 0xffff : (w >>> 16) & 0xffff;
 return bf16BitsToFloat(bits);
}
export function quantizeBf16ToQ8G64Cpu(srcBf16U32: Uint32Array, rows: number, cols: number): Q8G64CpuTensor {
 validateDenseShape(rows, cols);
 if (srcBf16U32.length < (rows * cols) / 2) throw new RangeError("srcBf16U32 shorter than rows * cols / 2");
 const groupsPerRow = cols / DENSE_QUANT_GROUP;
 const data = new Uint32Array((rows * cols) / 4);
 const meta = new Uint32Array(rows * groupsPerRow);
 const codes = new Uint32Array(DENSE_QUANT_GROUP);
 for (let r = 0; r < rows; r++) {
  for (let g = 0; g < groupsPerRow; g++) {
   let lo = Infinity;
   let hi = -Infinity;
   const base = r * cols + g * DENSE_QUANT_GROUP;
   for (let t = 0; t < DENSE_QUANT_GROUP; t++) {
    const v = decodeBf16Element(srcBf16U32, base + t);
    if (v < lo) lo = v;
    if (v > hi) hi = v;
   }
   const spanBits = f32ToF16Bits(Math.fround(hi - lo));
   const loBits = f32ToF16Bits(lo);
   const packed = (spanBits | (loBits << 16)) >>> 0;
   const grpIdx = r * groupsPerRow + g;
   meta[grpIdx] = packed;
   const spanF16 = f16BitsToF32(spanBits);
   const loF16 = f16BitsToF32(loBits);
   for (let t = 0; t < DENSE_QUANT_GROUP; t++) {
    const v = decodeBf16Element(srcBf16U32, base + t);
    const raw = spanF16 > 0 ? Math.fround(Math.fround(v - loF16) / spanF16) : 0;
    const norm = Math.max(0, Math.min(1, raw));
    codes[t] = Math.floor(Math.fround(Math.fround(norm * 255) + 0.5));
   }
   for (let w = 0; w < 16; w++) {
    const b = w * 4;
    data[grpIdx * 16 + w] = (codes[b]! | (codes[b + 1]! << 8) | (codes[b + 2]! << 16) | (codes[b + 3]! << 24)) >>> 0;
   }
  }
 }
 return { rows, cols, data, meta };
}
export function quantizeBf16ToQ6G64Cpu(srcBf16U32: Uint32Array, rows: number, cols: number): Q6G64CpuTensor {
 validateDenseShape(rows, cols);
 if (srcBf16U32.length < (rows * cols) / 2) throw new RangeError("srcBf16U32 shorter than rows * cols / 2");
 const groupsPerRow = cols / DENSE_QUANT_GROUP;
 const lo4 = new Uint32Array((rows * cols) / 8);
 const hi2 = new Uint32Array((rows * cols) / 16);
 const meta = new Uint32Array(rows * groupsPerRow);
 const codes = new Uint32Array(DENSE_QUANT_GROUP);
 for (let r = 0; r < rows; r++) {
  for (let g = 0; g < groupsPerRow; g++) {
   let lo = Infinity;
   let hi = -Infinity;
   const base = r * cols + g * DENSE_QUANT_GROUP;
   for (let t = 0; t < DENSE_QUANT_GROUP; t++) {
    const v = decodeBf16Element(srcBf16U32, base + t);
    if (v < lo) lo = v;
    if (v > hi) hi = v;
   }
   const spanBits = f32ToF16Bits(Math.fround(hi - lo));
   const loBits = f32ToF16Bits(lo);
   const packed = (spanBits | (loBits << 16)) >>> 0;
   const grpIdx = r * groupsPerRow + g;
   meta[grpIdx] = packed;
   const spanF16 = f16BitsToF32(spanBits);
   const loF16 = f16BitsToF32(loBits);
   for (let t = 0; t < DENSE_QUANT_GROUP; t++) {
    const v = decodeBf16Element(srcBf16U32, base + t);
    const raw = spanF16 > 0 ? Math.fround(Math.fround(v - loF16) / spanF16) : 0;
    const norm = Math.max(0, Math.min(1, raw));
    codes[t] = Math.floor(Math.fround(Math.fround(norm * 63) + 0.5));
   }
   for (let w = 0; w < 8; w++) {
    const b0 = w * 8;
    let loWord = 0;
    for (let b = 0; b < 4; b++) {
     const loA = codes[b0 + b]! & 15;
     const loB = codes[b0 + b + 4]! & 15;
     loWord |= (loA | (loB << 4)) << (b * 8);
    }
    lo4[grpIdx * 8 + w] = loWord >>> 0;
   }
   for (let w = 0; w < 4; w++) {
    const b0 = w * 16;
    let hiWord = 0;
    for (let b = 0; b < 4; b++) {
     const h0 = (codes[b0 + b]! >>> 4) & 3;
     const h4 = (codes[b0 + b + 4]! >>> 4) & 3;
     const h8 = (codes[b0 + b + 8]! >>> 4) & 3;
     const h12 = (codes[b0 + b + 12]! >>> 4) & 3;
     hiWord |= (h8 | (h12 << 2) | (h0 << 4) | (h4 << 6)) << (b * 8);
    }
    hi2[grpIdx * 4 + w] = hiWord >>> 0;
   }
  }
 }
 return { rows, cols, lo4, hi2, meta };
}
export function quantizeBf16ToQ4G64Cpu(srcBf16U32: Uint32Array, rows: number, cols: number): Q4G64CpuTensor {
 validateDenseShape(rows, cols);
 if (srcBf16U32.length < (rows * cols) / 2) throw new RangeError("srcBf16U32 shorter than rows * cols / 2");
 const groupsPerRow = cols / DENSE_QUANT_GROUP;
 const lo4 = new Uint32Array((rows * cols) / 8);
 const meta = new Uint32Array(rows * groupsPerRow);
 const codes = new Uint32Array(DENSE_QUANT_GROUP);
 for (let r = 0; r < rows; r++) {
  for (let g = 0; g < groupsPerRow; g++) {
   let lo = Infinity;
   let hi = -Infinity;
   const base = r * cols + g * DENSE_QUANT_GROUP;
   for (let t = 0; t < DENSE_QUANT_GROUP; t++) {
    const v = decodeBf16Element(srcBf16U32, base + t);
    if (v < lo) lo = v;
    if (v > hi) hi = v;
   }
   const spanBits = f32ToF16Bits(Math.fround(hi - lo));
   const loBits = f32ToF16Bits(lo);
   const grpIdx = r * groupsPerRow + g;
   meta[grpIdx] = (spanBits | (loBits << 16)) >>> 0;
   const spanF16 = f16BitsToF32(spanBits);
   const loF16 = f16BitsToF32(loBits);
   for (let t = 0; t < DENSE_QUANT_GROUP; t++) {
    const v = decodeBf16Element(srcBf16U32, base + t);
    const raw = spanF16 > 0 ? Math.fround(Math.fround(v - loF16) / spanF16) : 0;
    const norm = Math.max(0, Math.min(1, raw));
    codes[t] = Math.floor(Math.fround(Math.fround(norm * 15) + 0.5));
   }
   for (let w = 0; w < 8; w++) {
    const b0 = w * 8;
    let loWord = 0;
    for (let b = 0; b < 4; b++) loWord |= (codes[b0 + b]! | (codes[b0 + b + 4]! << 4)) << (b * 8);
    lo4[grpIdx * 8 + w] = loWord >>> 0;
   }
  }
 }
 return { rows, cols, lo4, meta };
}
/** Element (r, c) of a Q4_G64 tensor: lo4 word w of a group holds elements w*8 + b (low nibble) and w*8 + b + 4. */
function q4Code(t: Q4G64CpuTensor, grpIdx: number, t64: number): number {
 const w = t64 >>> 3;
 const within = t64 & 7;
 const byte = within & 3;
 const word = t.lo4[grpIdx * 8 + w]!;
 return (word >>> (byte * 8 + (within >= 4 ? 4 : 0))) & 15;
}
function validateQ4Tensor(t: Q4G64CpuTensor): number {
 validateDenseShape(t.rows, t.cols);
 const groupsPerRow = t.cols / DENSE_QUANT_GROUP;
 if (t.lo4.length < (t.rows * t.cols) / 8) throw new RangeError("Q4 lo4 buffer shorter than rows * cols / 8");
 if (t.meta.length < t.rows * groupsPerRow) throw new RangeError("Q4 meta buffer shorter than rows * groupsPerRow");
 return groupsPerRow;
}
function validateQ8Tensor(t: Q8G64CpuTensor): number {
 validateDenseShape(t.rows, t.cols);
 const groupsPerRow = t.cols / DENSE_QUANT_GROUP;
 if (t.data.length < (t.rows * t.cols) / 4) throw new RangeError("Q8 data buffer shorter than rows * cols / 4");
 if (t.meta.length < t.rows * groupsPerRow) throw new RangeError("Q8 meta buffer shorter than rows * groupsPerRow");
 return groupsPerRow;
}
function validateQ6Tensor(t: Q6G64CpuTensor): number {
 validateDenseShape(t.rows, t.cols);
 const groupsPerRow = t.cols / DENSE_QUANT_GROUP;
 if (t.lo4.length < (t.rows * t.cols) / 8) throw new RangeError("Q6 lo4 buffer shorter than rows * cols / 8");
 if (t.hi2.length < (t.rows * t.cols) / 16) throw new RangeError("Q6 hi2 buffer shorter than rows * cols / 16");
 if (t.meta.length < t.rows * groupsPerRow) throw new RangeError("Q6 meta buffer shorter than rows * groupsPerRow");
 return groupsPerRow;
}
export function dequantizeQ4G64Cpu(t: Q4G64CpuTensor): Float32Array {
 const groupsPerRow = validateQ4Tensor(t);
 const out = new Float32Array(t.rows * t.cols);
 for (let r = 0; r < t.rows; r++) {
  for (let g = 0; g < groupsPerRow; g++) {
   const grpIdx = r * groupsPerRow + g;
   const packed = t.meta[grpIdx]!;
   const scale = f16BitsToF32(packed & 0xffff) / 15;
   const lo = f16BitsToF32(packed >>> 16);
   const rowCol = r * t.cols + g * DENSE_QUANT_GROUP;
   for (let e = 0; e < DENSE_QUANT_GROUP; e++) out[rowCol + e] = q4Code(t, grpIdx, e) * scale + lo;
  }
 }
 return out;
}
export function referenceQ4G64Matvec(
 t: Q4G64CpuTensor,
 x: Float32Array,
 opts: { rowOffset?: number; rows?: number; epilogue?: Bf16Epilogue; residual?: Float32Array; softcap?: number } = {},
): Float32Array {
 const rowOffset = opts.rowOffset ?? 0;
 const rows = opts.rows ?? t.rows - rowOffset;
 const epilogue = opts.epilogue ?? "none";
 const softcap = opts.softcap ?? 0;
 const groupsPerRow = validateQ4Tensor(t);
 validateMatvecSlice(t.rows, t.cols, x, rowOffset, rows, epilogue, opts.residual, softcap);
 const out = new Float32Array(rows);
 for (let lr = 0; lr < rows; lr++) {
  const r = rowOffset + lr;
  let acc = 0;
  for (let g = 0; g < groupsPerRow; g++) {
   const grpIdx = r * groupsPerRow + g;
   const packed = t.meta[grpIdx]!;
   const scale = f16BitsToF32(packed & 0xffff) / 15;
   const lo = f16BitsToF32(packed >>> 16);
   const colBase = g * DENSE_QUANT_GROUP;
   for (let e = 0; e < DENSE_QUANT_GROUP; e++) acc += (q4Code(t, grpIdx, e) * scale + lo) * x[colBase + e]!;
  }
  if (epilogue === "add" && opts.residual) acc += opts.residual[lr]!;
  else if (epilogue === "softcap" && softcap > 0) {
   acc = softcap * Math.tanh(Math.max(-20, Math.min(20, acc / softcap)));
  }
  out[lr] = acc;
 }
 return out;
}
export function dequantizeQ8G64Cpu(t: Q8G64CpuTensor): Float32Array {
 const groupsPerRow = validateQ8Tensor(t);
 const out = new Float32Array(t.rows * t.cols);
 for (let r = 0; r < t.rows; r++) {
  for (let g = 0; g < groupsPerRow; g++) {
   const grpIdx = r * groupsPerRow + g;
   const packed = t.meta[grpIdx]!;
   const scale = f16BitsToF32(packed & 0xffff) / 255;
   const lo = f16BitsToF32(packed >>> 16);
   const rowCol = r * t.cols + g * DENSE_QUANT_GROUP;
   for (let w = 0; w < 16; w++) {
    const word = t.data[grpIdx * 16 + w]!;
    const base = rowCol + w * 4;
    out[base] = (word & 255) * scale + lo;
    out[base + 1] = ((word >>> 8) & 255) * scale + lo;
    out[base + 2] = ((word >>> 16) & 255) * scale + lo;
    out[base + 3] = ((word >>> 24) & 255) * scale + lo;
   }
  }
 }
 return out;
}
export function dequantizeQ6G64Cpu(t: Q6G64CpuTensor): Float32Array {
 const groupsPerRow = validateQ6Tensor(t);
 const out = new Float32Array(t.rows * t.cols);
 for (let r = 0; r < t.rows; r++) {
  for (let g = 0; g < groupsPerRow; g++) {
   const grpIdx = r * groupsPerRow + g;
   const packed = t.meta[grpIdx]!;
   const scale = f16BitsToF32(packed & 0xffff) / 63;
   const lo = f16BitsToF32(packed >>> 16);
   const rowCol = r * t.cols + g * DENSE_QUANT_GROUP;
   for (let chunk = 0; chunk < 4; chunk++) {
    const lo0 = t.lo4[grpIdx * 8 + chunk * 2]!;
    const lo1 = t.lo4[grpIdx * 8 + chunk * 2 + 1]!;
    const hiW = t.hi2[grpIdx * 4 + chunk]!;
    const b0 = ((lo0 & 0x0f0f0f0f) | (hiW & 0x30303030)) >>> 0;
    const b1 = (((lo0 >>> 4) & 0x0f0f0f0f) | ((hiW >>> 2) & 0x30303030)) >>> 0;
    const b2 = ((lo1 & 0x0f0f0f0f) | ((hiW << 4) & 0x30303030)) >>> 0;
    const b3 = (((lo1 >>> 4) & 0x0f0f0f0f) | ((hiW << 2) & 0x30303030)) >>> 0;
    const base = rowCol + chunk * 16;
    for (let b = 0; b < 4; b++) {
     const sh = b * 8;
     out[base + b] = ((b0 >>> sh) & 63) * scale + lo;
     out[base + b + 4] = ((b1 >>> sh) & 63) * scale + lo;
     out[base + b + 8] = ((b2 >>> sh) & 63) * scale + lo;
     out[base + b + 12] = ((b3 >>> sh) & 63) * scale + lo;
    }
   }
  }
 }
 return out;
}
function validateMatvecSlice(
 tRows: number,
 tCols: number,
 x: Float32Array,
 rowOffset: number,
 rows: number,
 epilogue: Bf16Epilogue,
 residual?: Float32Array,
 softcap = 0,
): void {
 if (!Number.isInteger(rowOffset) || rowOffset < 0 || !Number.isInteger(rows) || rows < 1 || rowOffset + rows > tRows) {
  throw new RangeError(`slice [${rowOffset}, ${rowOffset + rows}) out of bounds for rows=${tRows}`);
 }
 if (x.length < tCols) throw new RangeError(`x.length (${x.length}) < cols (${tCols})`);
 if (epilogue === "add" && (!residual || residual.length < rows)) {
  throw new RangeError("residual must be provided with length >= rows for epilogue='add'");
 }
 const sc = Math.fround(softcap);
 if (!Number.isFinite(sc) || sc < 0 || (softcap > 0 && sc === 0)) {
  throw new RangeError("softcap must be representable as nonnegative f32");
 }
}
export function referenceQ8G64Matvec(
 t: Q8G64CpuTensor,
 x: Float32Array,
 opts: { rowOffset?: number; rows?: number; epilogue?: Bf16Epilogue; residual?: Float32Array; softcap?: number } = {},
): Float32Array {
 const rowOffset = opts.rowOffset ?? 0;
 const rows = opts.rows ?? t.rows - rowOffset;
 const epilogue = opts.epilogue ?? "none";
 const softcap = opts.softcap ?? 0;
 const groupsPerRow = validateQ8Tensor(t);
 validateMatvecSlice(t.rows, t.cols, x, rowOffset, rows, epilogue, opts.residual, softcap);
 const out = new Float32Array(rows);
 for (let lr = 0; lr < rows; lr++) {
  const r = rowOffset + lr;
  let acc = 0;
  for (let g = 0; g < groupsPerRow; g++) {
   const grpIdx = r * groupsPerRow + g;
   const packed = t.meta[grpIdx]!;
   const scale = f16BitsToF32(packed & 0xffff) / 255;
   const lo = f16BitsToF32(packed >>> 16);
   const colBase = g * DENSE_QUANT_GROUP;
   for (let w = 0; w < 16; w++) {
    const word = t.data[grpIdx * 16 + w]!;
    const c = colBase + w * 4;
    acc += ((word & 255) * scale + lo) * x[c]!;
    acc += (((word >>> 8) & 255) * scale + lo) * x[c + 1]!;
    acc += (((word >>> 16) & 255) * scale + lo) * x[c + 2]!;
    acc += (((word >>> 24) & 255) * scale + lo) * x[c + 3]!;
   }
  }
  if (epilogue === "add" && opts.residual) acc += opts.residual[lr]!;
  else if (epilogue === "softcap" && softcap > 0) {
   acc = softcap * Math.tanh(Math.max(-20, Math.min(20, acc / softcap)));
  }
  out[lr] = acc;
 }
 return out;
}
export function referenceQ6G64Matvec(
 t: Q6G64CpuTensor,
 x: Float32Array,
 opts: { rowOffset?: number; rows?: number; epilogue?: Bf16Epilogue; residual?: Float32Array; softcap?: number } = {},
): Float32Array {
 const rowOffset = opts.rowOffset ?? 0;
 const rows = opts.rows ?? t.rows - rowOffset;
 const epilogue = opts.epilogue ?? "none";
 const softcap = opts.softcap ?? 0;
 const groupsPerRow = validateQ6Tensor(t);
 validateMatvecSlice(t.rows, t.cols, x, rowOffset, rows, epilogue, opts.residual, softcap);
 const out = new Float32Array(rows);
 for (let lr = 0; lr < rows; lr++) {
  const r = rowOffset + lr;
  let acc = 0;
  for (let g = 0; g < groupsPerRow; g++) {
   const grpIdx = r * groupsPerRow + g;
   const packed = t.meta[grpIdx]!;
   const scale = f16BitsToF32(packed & 0xffff) / 63;
   const lo = f16BitsToF32(packed >>> 16);
   const colBase = g * DENSE_QUANT_GROUP;
   for (let chunk = 0; chunk < 4; chunk++) {
    const lo0 = t.lo4[grpIdx * 8 + chunk * 2]!;
    const lo1 = t.lo4[grpIdx * 8 + chunk * 2 + 1]!;
    const hiW = t.hi2[grpIdx * 4 + chunk]!;
    const b0 = ((lo0 & 0x0f0f0f0f) | (hiW & 0x30303030)) >>> 0;
    const b1 = (((lo0 >>> 4) & 0x0f0f0f0f) | ((hiW >>> 2) & 0x30303030)) >>> 0;
    const b2 = ((lo1 & 0x0f0f0f0f) | ((hiW << 4) & 0x30303030)) >>> 0;
    const b3 = (((lo1 >>> 4) & 0x0f0f0f0f) | ((hiW << 2) & 0x30303030)) >>> 0;
    const c = colBase + chunk * 16;
    for (let b = 0; b < 4; b++) {
     const sh = b * 8;
     acc += (((b0 >>> sh) & 63) * scale + lo) * x[c + b]!;
     acc += (((b1 >>> sh) & 63) * scale + lo) * x[c + b + 4]!;
     acc += (((b2 >>> sh) & 63) * scale + lo) * x[c + b + 8]!;
     acc += (((b3 >>> sh) & 63) * scale + lo) * x[c + b + 12]!;
    }
   }
  }
  if (epilogue === "add" && opts.residual) acc += opts.residual[lr]!;
  else if (epilogue === "softcap" && softcap > 0) {
   acc = softcap * Math.tanh(Math.max(-20, Math.min(20, acc / softcap)));
  }
  out[lr] = acc;
 }
 return out;
}
