/**
 * Optional approximate Q4_G64 output head. Each 224-byte preview stores 11 columns in 8 bits and
 * 1,664 signs after rotating the remaining values in 2,304 dimensions. A margin of seven error estimates
 * (RaBitQ, arXiv 2405.12497) filters candidates before the exact Q4 kernel scores them.
 *
 * The cutoff is statistical. For example, a hidden vector aligned with the 640 omitted rotated
 * coordinates can make the filter drop the true winner. Use the full scan for exact selection.
 */
import {
	Q4_MATVEC_SHX_MAX_INPUTS,
	Q4_MATVEC_SHX_ROWS_PER_WG,
	denseQuantMatvecParams,
	q4MatvecRowsShXParams,
	q4MatvecRowsShXWGSL,
	q4MatvecWGSL,
	type DenseQuantRowsPerSubgroup,
} from "./inkling-dense-quant.ts";
import { sampleParamsWGSL } from "./inkling-sampling.ts";

/** The rotation below is built for this width (9 x 256). */
const COLS = 2304;
const KEPT_COLUMNS = [1896, 1449, 1665, 1219, 940, 2230, 479, 293, 2074, 989, 503];
/** Sign bits kept of the 2,304 rotated values, in vec4<u32> words, plus one word for the rest of the preview. */
const CODE_WORDS = 13;
const BITS = CODE_WORDS * 128;
const ROW_WORDS = CODE_WORDS + 1;
/** Rows interleaved in the table, so neighbouring lanes read neighbouring words. */
const LANES = 32;
const MARGIN = 7;
const MIN_F16 = "6.2e-5";
/** The scan keeps its best rows as a 14-bit score above an 18-bit row id. */
const ID_BITS = 18;
const ID_MASK = `${2 ** ID_BITS - 1}u`;

/**
 * Takes the kept columns out of `input` and rotates the rest into `x`: three rounds of random signs, a 256-point
 * Walsh-Hadamard transform and a 9-point reflection. Needs 256 lanes; `input(chunk)` returns 16 values.
 */
const ROTATE_WGSL = /* wgsl */ `
var<workgroup> x: array<f32, ${COLS}>;
var<workgroup> s: array<vec4<f32>, 256>;
var<workgroup> kept: array<f32, 12>;

fn random_bits(v: u32) -> u32 {
	let a = v * 747796405u + 2891336453u;
	let b = ((a >> ((a >> 28u) + 4u)) ^ a) * 277803737u;
	return (b >> 22u) ^ b;
}
/** 16 values: random signs when round < 3, then an orthonormal transform, to x[base + i * stride]. */
fn transform16(v0: array<vec4<f32>, 4>, base: u32, stride: u32, round: u32) {
	var v = v0;
	if (round < 3u) {
		let flips = random_bits(round * ${COLS / 16}u + (base >> 4u));
		for (var i = 0u; i < 4u; i++) {
			v[i] = select(v[i], -v[i], ((vec4<u32>(flips) >> (vec4<u32>(0u, 1u, 2u, 3u) + i * 4u)) & vec4<u32>(1u)) == vec4<u32>(1u));
		}
	}
	let a = v[0] + v[1];
	let b = v[0] - v[1];
	let c = v[2] + v[3];
	let d = v[2] - v[3];
	v = array<vec4<f32>, 4>(a + c, b + d, a - c, b - d);
	for (var i = 0u; i < 4u; i++) {
		let t = v[i].xxzz + v[i].yyww * vec4<f32>(1.0, -1.0, 1.0, -1.0);
		let u = 0.25 * (t.xyxy + t.zwzw * vec4<f32>(1.0, 1.0, -1.0, -1.0));
		for (var j = 0u; j < 4u; j++) { x[base + (i * 4u + j) * stride] = u[j]; }
	}
}
fn load16(base: u32, stride: u32) -> array<vec4<f32>, 4> {
	var v: array<vec4<f32>, 4>;
	for (var i = 0u; i < 16u; i++) { v[i >> 2u][i & 3u] = x[base + i * stride]; }
	return v;
}
fn split_and_rotate(lid: u32) -> array<vec4<f32>, 3> {
	if (lid < ${COLS / 16}u) {
		var v = input(lid);
${KEPT_COLUMNS.map((c, i) => `		if (lid == ${c >> 4}u) { kept[${i}] = v[${(c >> 2) & 3}][${c & 3}]; v[${(c >> 2) & 3}][${c & 3}] = 0.0; }`).join("\n")}
		transform16(v, lid * 16u, 1u, 0u);
	}
	for (var round = 1u; round <= 3u; round++) {
		workgroupBarrier();
		if (lid < ${COLS / 16}u) {
			let base = (lid >> 4u) * 256u + (lid & 15u);
			transform16(load16(base, 16u), base, 16u, 3u);
		}
		workgroupBarrier();
		var v: array<f32, 9>;
		var sum = 0.0;
		for (var b = 0u; b < 9u; b++) { v[b] = x[b * 256u + lid]; sum += v[b]; }
		for (var b = 0u; b < 9u; b++) { x[b * 256u + lid] = v[b] - sum * (2.0 / 9.0); }
		workgroupBarrier();
		if (round < 3u && lid < ${COLS / 16}u) { transform16(load16(lid * 16u, 1u), lid * 16u, 1u, round); }
	}
	return array<vec4<f32>, 3>(
		vec4<f32>(kept[0], kept[1], kept[2], kept[3]),
		vec4<f32>(kept[4], kept[5], kept[6], kept[7]),
		vec4<f32>(kept[8], kept[9], kept[10], 0.0),
	);
}
/** Sum of every lane's s[lid], in two steps. */
fn sum_s(lid: u32) -> vec4<f32> {
	workgroupBarrier();
	if (lid < 16u) {
		var t = vec4<f32>(0.0);
		for (var i = 0u; i < 16u; i++) { t += s[lid + i * 16u]; }
		s[lid] = t;
	}
	workgroupBarrier();
	var t = vec4<f32>(0.0);
	for (var i = 0u; i < 16u; i++) { t += s[i]; }
	return t;
}`;

/** One workgroup builds the preview of one row from its Q4 weights. */
const buildWGSL = (rows: number) => /* wgsl */ `
@group(0) @binding(0) var<uniform> firstRow: vec4<u32>;
@group(0) @binding(1) var<storage, read> Lo4: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Meta: array<u32>;
@group(0) @binding(3) var<storage, read_write> Table: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> Bad: atomic<u32>;
var<private> row: u32;
fn input(chunk: u32) -> array<vec4<f32>, 4> {
	let q = Lo4[row * ${COLS / 16}u + chunk];
	let sb = unpack2x16float(Meta[row * ${COLS / 64}u + (chunk >> 2u)]);
	let b = array<u32, 4>(q.x & 0x0f0f0f0fu, (q.x >> 4u) & 0x0f0f0f0fu, q.y & 0x0f0f0f0fu, (q.y >> 4u) & 0x0f0f0f0fu);
	var v: array<vec4<f32>, 4>;
	for (var i = 0u; i < 4u; i++) { v[i] = unpack4x8unorm(b[i]) * (17.0 * sb.x) + sb.y; }
	return v;
}
${ROTATE_WGSL}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	let r = firstRow.x + wg.x;
	if (r >= ${rows}u) { return; }
	row = r;
	let z = split_and_rotate(lid);
	var n = vec2<f32>(0.0);
	for (var j = lid; j < ${COLS}u; j += 256u) { n += vec2<f32>(select(0.0, abs(x[j]), j < ${BITS}u), x[j] * x[j]); }
	s[lid] = vec4<f32>(n, 0.0, 0.0);
	let t = sum_s(lid);
	let at = (r / ${LANES}u) * ${ROW_WORDS * LANES}u + r % ${LANES}u;
	if (lid < ${CODE_WORDS}u) {
		var w = vec4<u32>(0u);
		for (var i = 0u; i < 128u; i++) { w[i >> 5u] |= select(0u, 1u, x[lid * 128u + i] < 0.0) << (i & 31u); }
		Table[at + lid * ${LANES}u] = w;
	}
	if (lid == ${CODE_WORDS}u) {
		// Scale and relative error size of the sign estimate; an all-zero row keeps scale 0.
		var scale = 0.0;
		var ratio = 0.5;
		if (t.x > 0.0) {
			scale = t.y / t.x;
			ratio = sqrt((1.0 - min(1.0, t.x * t.x / (${BITS}.0 * t.y))) * ${BITS}.0 / ${COLS - 1}.0);
		}
		// Both factors stay above ${MIN_F16}, the smallest 16-bit float every GPU keeps.
		if (!(ratio <= 0.75) || (t.x > 0.0 && scale < ${MIN_F16})) { atomicAdd(&Bad, 1u); }
		let m = max(max(abs(z[0]), abs(z[1])), abs(z[2]));
		let f = pack2x16float(vec2<f32>(scale, max(max(max(m.x, m.y), max(m.z, m.w)) / 126.0, ${MIN_F16})));
		let unit = unpack2x16float(f).y * 127.0;
		let ratioByte = min(255u, u32(ceil(max(0.0, ratio - 0.5) * 1020.0)));
		Table[at + ${CODE_WORDS * LANES}u] = vec4<u32>(pack4x8snorm(z[0] / unit), pack4x8snorm(z[1] / unit),
			(pack4x8snorm(z[2] / unit) & 0x00ffffffu) | (ratioByte << 24u), f);
	}
}`;

/** One hidden vector as the scan reads it: rotated values as a sign plane and four magnitude planes. */
const QUERY_WGSL = /* wgsl */ `
struct Query {
	planes: array<array<vec4<u32>, ${CODE_WORDS}>, 5>,
	z: array<vec4<f32>, 3>, // kept columns
	k: vec4<f32>, // magnitude unit, ${MARGIN} x error size, sum of magnitudes, half the sum of |z|
}`;
const QUERY_BYTES = CODE_WORDS * 80 + 64;
const QUERY_U32S = QUERY_BYTES / 4;
const MAX_BATCH = Q4_MATVEC_SHX_MAX_INPUTS; // 8

/** Indirect workgroup counts and row count of the second step, and the scan's 16 best rows (on a 256-byte binding offset). */
const STATE_WGSL = /* wgsl */ `
struct State { groups: atomic<u32>, gy: u32, gz: u32, count: atomic<u32>, _pad: array<vec4<u32>, 15>, best: array<atomic<u32>, 16> }`;
const STATE_BYTES = 320;
const STATE_BEST_OFFSET = 256;

/** Batched state for up to 8 rows: 16 best seed rows per batch slot (128 u32s at 256-byte binding offset). */
const BATCH_STATE_WGSL = /* wgsl */ `
struct BatchState { groups: atomic<u32>, gy: u32, gz: u32, count: atomic<u32>, _pad: array<vec4<u32>, 15>, best: array<atomic<u32>, ${MAX_BATCH * 16}> }`;
const BATCH_STATE_BYTES = 256 + MAX_BATCH * 16 * 4; // 768 B
const BATCH_FIRST_STRIDE = MAX_BATCH * 16; // 128

const RAW_HIST_BINS = 64;
const RAW_HIST_WGSL = /* wgsl */ `
struct RawHist {
	maxBits: array<atomic<u32>, ${MAX_BATCH}>,
	cutoff: array<f32, ${MAX_BATCH}>,
	bins: array<atomic<u32>, ${MAX_BATCH * RAW_HIST_BINS}>,
}`;
const RAW_HIST_BYTES = MAX_BATCH * 4 + MAX_BATCH * 4 + MAX_BATCH * RAW_HIST_BINS * 4; // 2112 B

const ORDERED_F32_WGSL = /* wgsl */ `
fn f32ToOrdered(v: f32) -> u32 {
	let u = bitcast<u32>(v);
	let mask = select(0x80000000u, 0xffffffffu, (u & 0x80000000u) != 0u);
	return u ^ mask;
}
fn orderedToF32(u: u32) -> f32 {
	let mask = select(0x80000000u, 0xffffffffu, (u & 0x80000000u) == 0u);
	return bitcast<f32>(u ^ mask);
}`;

/** Rounds the rotated hidden vector and resets the per-token state. */
const HIDDEN_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> Hidden: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> Q: array<u32>; // struct Query, word by word
${STATE_WGSL}
@group(0) @binding(2) var<storage, read_write> St: State;
fn input(chunk: u32) -> array<vec4<f32>, 4> {
	return array<vec4<f32>, 4>(Hidden[chunk * 4u], Hidden[chunk * 4u + 1u], Hidden[chunk * 4u + 2u], Hidden[chunk * 4u + 3u]);
}
${ROTATE_WGSL}
var<workgroup> top: array<f32, 16>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
	let z = split_and_rotate(lid);
	var largest = 0.0;
	var n2 = 0.0;
	for (var j = lid; j < ${COLS}u; j += 256u) { largest = max(largest, abs(x[j])); n2 += x[j] * x[j]; }
	s[lid] = vec4<f32>(largest, n2, 0.0, 0.0);
	workgroupBarrier();
	if (lid < 16u) {
		var m = 0.0;
		for (var i = 0u; i < 16u; i++) { m = max(m, s[lid * 16u + i].x); }
		top[lid] = m;
	}
	let norm2 = sum_s(lid).y;
	largest = 0.0;
	for (var i = 0u; i < 16u; i++) { largest = max(largest, top[i]); }
	let unit = max(largest / 15.0, 1e-30);
	s[lid] = vec4<f32>(0.0);
	if (lid < ${BITS / 32}u) {
		var w = array<u32, 5>();
		var sum = 0u;
		var err = 0.0;
		for (var i = 0u; i < 32u; i++) {
			let v = x[lid * 32u + i];
			let m = min(15u, u32(round(abs(v) / unit)));
			let d = abs(v) - f32(m) * unit;
			w[0] |= select(0u, 1u, v < 0.0) << i;
			for (var b = 0u; b < 4u; b++) { w[b + 1u] |= ((m >> b) & 1u) << i; }
			sum += m;
			err += d * d;
		}
		for (var r = 0u; r < 5u; r++) { Q[r * ${BITS / 32}u + lid] = w[r]; }
		s[lid] = vec4<f32>(f32(sum), err, 0.0, 0.0);
	}
	let e = sum_s(lid);
	if (lid < 16u) { atomicStore(&St.best[lid], 0u); }
	if (lid == 0u) {
		let one = vec4<f32>(1.0);
		// Rounding error of the hidden vector counts as extra length (x 4: more than any sign code can amplify it).
		let k = vec4<f32>(unit, ${MARGIN}.0 * sqrt(norm2 + 4.0 * e.y), e.x, 0.5 * (dot(abs(z[0]), one) + dot(abs(z[1]), one) + dot(abs(z[2]), one)));
		for (var i = 0u; i < 12u; i++) { Q[${CODE_WORDS * 20}u + i] = bitcast<u32>(z[i >> 2u][i & 3u] * 127.0); }
		for (var i = 0u; i < 4u; i++) { Q[${CODE_WORDS * 20 + 12}u + i] = bitcast<u32>(k[i]); }
		atomicStore(&St.groups, 0u);
		St.gy = 1u;
		St.gz = 1u;
		atomicStore(&St.count, 0u);
	}
}`;

const noise = (sampled: boolean, row: string) => (sampled ? ` + sp.temperature * smpl_gumbel(smpl_row_key(sp.seed, sp.basePos), ${row})` : "");
const sampleBinding = (sampled: boolean) => (sampled ? sampleParamsWGSL(5) : "");

/** Estimated cutoff for each word, and the best estimate in each sixteenth of the table. One lane per row. */
const scanWGSL = (rows: number, softcap: number, sampled: boolean) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> Table: array<vec4<u32>>;
${QUERY_WGSL}
@group(0) @binding(1) var<uniform> q: Query;
@group(0) @binding(2) var<storage, read_write> Bound: array<f32>;
${STATE_WGSL}
@group(0) @binding(3) var<storage, read_write> St: State;
${sampleBinding(sampled)}
var<workgroup> best: atomic<u32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	let row = wg.x * 256u + lid;
	let at = (row / ${LANES}u) * ${ROW_WORDS * LANES}u + row % ${LANES}u;
	// Magnitudes whose signs disagree: the sum of sign(row) x hidden is total - 2 x disagreeing.
	var off = vec4<u32>(0u);
	for (var w = 0u; w < ${CODE_WORDS}u; w++) {
		let d = Table[at + w * ${LANES}u] ^ q.planes[0][w];
		off += countOneBits(d & q.planes[1][w]) + (countOneBits(d & q.planes[2][w]) << vec4<u32>(1u))
			+ (countOneBits(d & q.planes[3][w]) << vec4<u32>(2u)) + (countOneBits(d & q.planes[4][w]) << vec4<u32>(3u));
	}
	let t = Table[at + ${CODE_WORDS * LANES}u];
	let f = unpack2x16float(t.w);
	let ratio = 0.5 + f32(t.z >> 24u) * (1.0 / 1020.0);
	let along = dot(unpack4x8snorm(t.x), q.z[0]) + dot(unpack4x8snorm(t.y), q.z[1]) + dot(unpack4x8snorm(t.z).xyz, q.z[2].xyz);
	let estimate = f.x * q.k.x * (q.k.z - 2.0 * f32(off.x + off.y + off.z + off.w)) + f.y * along;
	// The last two terms cover the 16-bit scale and float rounding.
	let bound = estimate + f.x * ratio * q.k.y + f.y * q.k.w + 0.001 * abs(estimate) + 0.05;
	if (row < ${rows}u) {
		let v = ${softcap}.0 * tanh(clamp(vec2<f32>(estimate, bound) / ${softcap}.0, vec2<f32>(-20.0), vec2<f32>(20.0)))${noise(sampled, "row")};
		Bound[row] = v.y + 1e-4; // GPU tanh is not monotonic to the last bit where scores saturate
		atomicMax(&best, (u32(clamp((v.x + 64.0) * 128.0, 0.0, 16383.0)) << ${ID_BITS}u) | row);
	}
	workgroupBarrier();
	if (lid == 0u) { atomicMax(&St.best[wg.x & 15u], atomicLoad(&best)); }
}`;

/** The engine's own Q4 kernel, reading its row numbers from a list. Same arithmetic per row, so the same score bits. */
function listedRowsWGSL(useSubgroups: boolean, rowsPerSg: DenseQuantRowsPerSubgroup): string {
	const replace = (text: string, from: string, to: string) => {
		if (text.split(from).length !== 2) throw new Error(`head preview: Q4 kernel text changed at "${from}"`);
		return text.replace(from, to);
	};
	const output = "@group(0) @binding(4) var<storage, read_write> Y: array<f32>;";
	let t = replace(q4MatvecWGSL("softcap", useSubgroups, rowsPerSg), output, `${output}\n@group(0) @binding(5) var<storage, read> List: array<u32>;`);
	for (let i = 0; i < rowsPerSg; i++) t = replace(t, `p.rowOffset + min(r${i}, maxLocal);`, `List[min(r${i}, maxLocal)] & ${ID_MASK};`);
	return t;
}

/** Lists every row whose estimated cutoff reaches the best exact score among the 16 rows scored first. */
const filterWGSL = (rows: number, rowsPerGroup: number, sampled: boolean) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> FirstScores: array<f32>;
@group(0) @binding(1) var<storage, read> Bound: array<f32>;
@group(0) @binding(2) var<storage, read_write> List: array<u32>;
${STATE_WGSL}
@group(0) @binding(3) var<storage, read_write> St: State;
${sampleBinding(sampled)}
var<workgroup> first: vec2<u32>; // best exact score so far (f32 bits) and its row
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	if (lid == 0u) {
		var best = -1e30;
		var bestRow = atomicLoad(&St.best[0]) & ${ID_MASK};
		for (var i = 0u; i < 16u; i++) {
			let row = atomicLoad(&St.best[i]) & ${ID_MASK};
			let v = FirstScores[i]${noise(sampled, "row")};
			if (v > best) { best = v; bestRow = row; }
		}
		first = vec2<u32>(bitcast<u32>(best), bestRow);
	}
	let have = workgroupUniformLoad(&first);
	var found = vec4<u32>(0u);
	var n = 0u;
	for (var row = wg.x * 1024u + lid; row < min(${rows}u, (wg.x + 1u) * 1024u); row += 256u) {
		// Written so that a NaN bound keeps its row.
		if (!(Bound[row] < bitcast<f32>(have.x)) || row == have.y) { found[n] = row; n++; }
	}
	if (n > 0u) {
		let at = atomicAdd(&St.count, n);
		for (var i = 0u; i < n; i++) { List[at + i] = found[i]; }
		atomicMax(&St.groups, (at + n - 1u) / ${rowsPerGroup}u + 1u);
	}
}`;

/** Highest exact score, lowest word id on a tie: the rule of the full scan. */
const pickWGSL = (rows: number, sampled: boolean) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> Scores: array<f32>;
@group(0) @binding(1) var<storage, read> List: array<u32>;
@group(0) @binding(2) var<storage, read> St: vec4<u32>;
@group(0) @binding(3) var<storage, read_write> Token: array<u32>;
${sampleBinding(sampled)}
var<workgroup> sv: array<f32, 256>;
var<workgroup> si: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
	var negativeInfinityBits = 0xff800000u;
	var bestV = bitcast<f32>(negativeInfinityBits);
	var bestI = ${rows}u;
	for (var i = lid; i < St.w; i += 256u) {
		let row = List[i];
		let v = Scores[i]${noise(sampled, "row")};
		if (v > bestV || (v == bestV && row < bestI)) { bestV = v; bestI = row; }
	}
	sv[lid] = bestV;
	si[lid] = bestI;
	workgroupBarrier();
	for (var st = 128u; st > 0u; st >>= 1u) {
		if (lid < st && (sv[lid + st] > sv[lid] || (sv[lid + st] == sv[lid] && si[lid + st] < si[lid]))) {
			sv[lid] = sv[lid + st];
			si[lid] = si[lid + st];
		}
		workgroupBarrier();
	}
	if (lid == 0u) { Token[0] = si[0]; }
}`;

/** Batched hidden rotation for B <= 8 rows (`dispatchWorkgroups(B)`), also resets `BatchState`. */
const HIDDEN_BATCH_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> Hidden: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> Q: array<u32>; // array<Query, 8>, word by word
${BATCH_STATE_WGSL}
@group(0) @binding(2) var<storage, read_write> St: BatchState;
var<private> rowBase: u32;
fn input(chunk: u32) -> array<vec4<f32>, 4> {
	let o = rowBase + chunk * 4u;
	return array<vec4<f32>, 4>(Hidden[o], Hidden[o + 1u], Hidden[o + 2u], Hidden[o + 3u]);
}
${ROTATE_WGSL}
var<workgroup> top: array<f32, 16>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	let b = wg.x;
	rowBase = b * ${COLS / 4}u;
	let z = split_and_rotate(lid);
	var largest = 0.0;
	var n2 = 0.0;
	for (var j = lid; j < ${COLS}u; j += 256u) { largest = max(largest, abs(x[j])); n2 += x[j] * x[j]; }
	s[lid] = vec4<f32>(largest, n2, 0.0, 0.0);
	workgroupBarrier();
	if (lid < 16u) {
		var m = 0.0;
		for (var i = 0u; i < 16u; i++) { m = max(m, s[lid * 16u + i].x); }
		top[lid] = m;
	}
	let norm2 = sum_s(lid).y;
	largest = 0.0;
	for (var i = 0u; i < 16u; i++) { largest = max(largest, top[i]); }
	let unit = max(largest / 15.0, 1e-30);
	s[lid] = vec4<f32>(0.0);
	let qBase = b * ${QUERY_U32S}u;
	if (lid < ${BITS / 32}u) {
		var w = array<u32, 5>();
		var sum = 0u;
		var err = 0.0;
		for (var i = 0u; i < 32u; i++) {
			let v = x[lid * 32u + i];
			let m = min(15u, u32(round(abs(v) / unit)));
			let d = abs(v) - f32(m) * unit;
			w[0] |= select(0u, 1u, v < 0.0) << i;
			for (var bit = 0u; bit < 4u; bit++) { w[bit + 1u] |= ((m >> bit) & 1u) << i; }
			sum += m;
			err += d * d;
		}
		for (var r = 0u; r < 5u; r++) { Q[qBase + r * ${BITS / 32}u + lid] = w[r]; }
		s[lid] = vec4<f32>(f32(sum), err, 0.0, 0.0);
	}
	let e = sum_s(lid);
	if (b == 0u && lid < ${MAX_BATCH * 16}u) { atomicStore(&St.best[lid], 0u); }
	if (lid == 0u) {
		let one = vec4<f32>(1.0);
		let k = vec4<f32>(unit, ${MARGIN}.0 * sqrt(norm2 + 4.0 * e.y), e.x, 0.5 * (dot(abs(z[0]), one) + dot(abs(z[1]), one) + dot(abs(z[2]), one)));
		for (var i = 0u; i < 12u; i++) { Q[qBase + ${CODE_WORDS * 20}u + i] = bitcast<u32>(z[i >> 2u][i & 3u] * 127.0); }
		for (var i = 0u; i < 4u; i++) { Q[qBase + ${CODE_WORDS * 20 + 12}u + i] = bitcast<u32>(k[i]); }
		if (b == 0u) {
			atomicStore(&St.groups, 0u);
			St.gy = 1u;
			St.gz = 1u;
			atomicStore(&St.count, 0u);
		}
	}
}`;

/** Batched single-table-read RaBitQ scan for B rows (softcap, greedy). Reads `q[b]` directly from uniform/constant cache (`32 B` SMEM vs `12,064 B` shQ -> -8.0% at B=8 on Apple M1 with 0-ULP parity). */
function scanBatchWGSL(rows: number, softcap: number, B: number): string {
	const bs = Array.from({ length: B }, (_, i) => i);
	const useShQ = false;
	const shDecl = useShQ
		? `var<workgroup> shPlanes: array<vec4<u32>, ${B * 5 * CODE_WORDS}>;
var<workgroup> shZ: array<vec4<f32>, ${B * 3}>;
var<workgroup> shK: array<vec4<f32>, ${B}>;`
		: "";
	const shLoad = useShQ
		? `	for (var i = lid; i < ${B * 5 * CODE_WORDS}u; i += 256u) {
		let bi = i / ${5 * CODE_WORDS}u;
		let rem = i % ${5 * CODE_WORDS}u;
		shPlanes[i] = q[bi].planes[rem / ${CODE_WORDS}u][rem % ${CODE_WORDS}u];
	}
	if (lid < ${B * 3}u) { shZ[lid] = q[lid / 3u].z[lid % 3u]; }
	if (lid < ${B}u) { shK[lid] = q[lid].k; atomicStore(&best[lid], 0u); }
	workgroupBarrier();`
		: `	if (lid < ${B}u) { atomicStore(&best[lid], 0u); }
	workgroupBarrier();`;
	const planeExpr = (b: number, p: number) =>
		useShQ ? `shPlanes[${(b * 5 + p) * CODE_WORDS}u + w]` : `q[${b}].planes[${p}][w]`;
	const zExpr = (b: number, i: number) => (useShQ ? `shZ[${b * 3 + i}u]` : `q[${b}].z[${i}]`);
	const kExpr = (b: number) => (useShQ ? `shK[${b}u]` : `q[${b}].k`);
	return /* wgsl */ `
@group(0) @binding(0) var<storage, read> Table: array<vec4<u32>>;
${QUERY_WGSL}
@group(0) @binding(1) var<uniform> q: array<Query, ${MAX_BATCH}>;
@group(0) @binding(2) var<storage, read_write> Bound: array<f32>;
${BATCH_STATE_WGSL}
@group(0) @binding(3) var<storage, read_write> St: BatchState;
var<workgroup> best: array<atomic<u32>, ${B}>;
${shDecl}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
${shLoad}
	let row = wg.x * 256u + lid;
	let safeRow = min(row, ${rows - 1}u);
	let at = (safeRow / ${LANES}u) * ${ROW_WORDS * LANES}u + safeRow % ${LANES}u;
${bs.map((b) => `	var off${b} = vec4<u32>(0u);`).join("\n")}
	for (var w = 0u; w < ${CODE_WORDS}u; w++) {
		let tv = Table[at + w * ${LANES}u];
${bs
	.map(
		(b) => `		{
			let d = tv ^ ${planeExpr(b, 0)};
			off${b} += countOneBits(d & ${planeExpr(b, 1)}) + (countOneBits(d & ${planeExpr(b, 2)}) << vec4<u32>(1u))
				+ (countOneBits(d & ${planeExpr(b, 3)}) << vec4<u32>(2u)) + (countOneBits(d & ${planeExpr(b, 4)}) << vec4<u32>(3u));
		}`,
	)
	.join("\n")}
	}
	let t = Table[at + ${CODE_WORDS * LANES}u];
	let f = unpack2x16float(t.w);
	let ratio = 0.5 + f32(t.z >> 24u) * (1.0 / 1020.0);
	let t0 = unpack4x8snorm(t.x);
	let t1 = unpack4x8snorm(t.y);
	let t2 = unpack4x8snorm(t.z).xyz;
	if (row < ${rows}u) {
${bs
	.map(
		(b) => `		{
			let qk = ${kExpr(b)};
			let along = dot(t0, ${zExpr(b, 0)}) + dot(t1, ${zExpr(b, 1)}) + dot(t2, ${zExpr(b, 2)}.xyz);
			let estimate = f.x * qk.x * (qk.z - 2.0 * f32(off${b}.x + off${b}.y + off${b}.z + off${b}.w)) + f.y * along;
			let bound = estimate + f.x * ratio * qk.y + f.y * qk.w + 0.001 * abs(estimate) + 0.05;
			let v = ${softcap}.0 * tanh(clamp(vec2<f32>(estimate, bound) / ${softcap}.0, vec2<f32>(-20.0), vec2<f32>(20.0)));
			Bound[${b * rows}u + row] = v.y + 1e-4;
			atomicMax(&best[${b}], (u32(clamp((v.x + 64.0) * 128.0, 0.0, 16383.0)) << ${ID_BITS}u) | row);
		}`,
	)
	.join("\n")}
	}
	workgroupBarrier();
	if (lid < ${B}u) { atomicMax(&St.best[lid * 16u + (wg.x & 15u)], atomicLoad(&best[lid])); }
}`;
}

/**
 * Multi-row Q4_G64 shared-X kernel reading row IDs from `List` (`p.rowOffset` holds `maxVocabRow = rows - 1`,
 * `p.rows` holds output row stride). When `indirectCount` is true, reads list length from `St.w`; otherwise `p._pad0`.
 * Matches `q4MatvecRowsShXWGSL` arithmetic 0-ULP bit-for-bit, preserving its WGSL 15.5 subgroup/workgroup fallback.
 */
function listedRowsShXWGSL(
	epilogue: "none" | "softcap",
	useSubgroups: boolean,
	useF16: boolean,
	inputs: number,
	indirectCount: boolean,
): string {
	const base = q4MatvecRowsShXWGSL(epilogue, useSubgroups, useF16, inputs);
	const replaceOnce = (text: string, from: string, to: string) => {
		if (text.split(from).length !== 2) throw new Error(`head preview batch: Q4 shX kernel text changed at "${from}"`);
		return text.replace(from, to);
	};
	const outputDecl = "@group(0) @binding(4) var<storage, read_write> Y: array<f32>;";
	const extraBindings = indirectCount
		? `${outputDecl}\n@group(0) @binding(5) var<storage, read> List: array<u32>;\n@group(0) @binding(6) var<storage, read> St: vec4<u32>;`
		: `${outputDecl}\n@group(0) @binding(5) var<storage, read> List: array<u32>;`;
	let t = replaceOnce(base, outputDecl, extraBindings);
	const guard = " if (p.rows == 0u || p.cols == 0u) { return; }";
	const listGuard = `${guard}\n let listN = min(${indirectCount ? "St.w" : "p._pad0"}, p.rows);\n if (listN == 0u) { return; }`;
	t = replaceOnce(t, guard, listGuard);
	const rowSel = " let valid = row < p.rows;\n let rc = p.rowOffset + min(row, p.rows - 1u);";
	const parts = t.split(rowSel);
	const expected = useF16 && useSubgroups ? 2 : 1;
	if (parts.length !== expected + 1) {
		throw new Error(`head preview batch: expected ${expected} row selectors in Q4 shX kernel, found ${parts.length - 1}`);
	}
	return parts.join(` let valid = row < listN;\n let rc = min(List[min(row, listN - 1u)] & ${ID_MASK}, p.rowOffset);`);
}

function listedRowsShXParams(
	outStride: number,
	cols: number,
	maxVocabRow: number,
	softcap: number,
	inputs: number,
	listCount: number,
): ArrayBuffer {
	const ab = q4MatvecRowsShXParams(outStride, cols, { rowOffset: maxVocabRow, softcap, inputs });
	new Uint32Array(ab, 24, 1)[0] = listCount;
	return ab;
}

/** Union survivor filter across B rows: keeps each row once if ANY slot's upper bound reaches its best exact seed. */
function filterUnionBatchWGSL(rows: number, B: number): string {
	const seedCount = B * 16;
	return /* wgsl */ `
@group(0) @binding(0) var<storage, read> FirstScores: array<f32>;
@group(0) @binding(1) var<storage, read> Bound: array<f32>;
@group(0) @binding(2) var<storage, read_write> List: array<u32>;
${BATCH_STATE_WGSL}
@group(0) @binding(3) var<storage, read_write> St: BatchState;
var<workgroup> shThresh: array<f32, ${B}>;
var<workgroup> shBestRow: array<u32, ${B}>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	if (lid < ${B}u) {
		var best = -3.4028234663852886e38;
		var bestRow = atomicLoad(&St.best[lid * 16u]) & ${ID_MASK};
		let rowOff = lid * ${BATCH_FIRST_STRIDE}u;
		for (var i = 0u; i < ${seedCount}u; i++) {
			let v = FirstScores[rowOff + i];
			if (v > best) { best = v; bestRow = atomicLoad(&St.best[i]) & ${ID_MASK}; }
		}
		shThresh[lid] = best;
		shBestRow[lid] = bestRow;
	}
	workgroupBarrier();
	var found = vec4<u32>(0u);
	var n = 0u;
	let hi = min(${rows}u, (wg.x + 1u) * 1024u);
	for (var row = wg.x * 1024u + lid; row < hi; row += 256u) {
		var keep = false;
		for (var b = 0u; b < ${B}u; b++) {
			if (!(Bound[b * ${rows}u + row] < shThresh[b]) || row == shBestRow[b]) { keep = true; break; }
		}
		if (keep) { found[n] = row; n++; }
	}
	if (n > 0u) {
		let at = atomicAdd(&St.count, n);
		for (var i = 0u; i < n; i++) { List[at + i] = found[i]; }
		atomicMax(&St.groups, (at + n - 1u) / ${Q4_MATVEC_SHX_ROWS_PER_WG}u + 1u);
	}
}`;
}

/** Per-batch-row exact argmax over union survivors (`dispatchWorkgroups(B)`). Tie-breaks to lowest row id. */
const pickBatchWGSL = (rows: number) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> Scores: array<f32>;
@group(0) @binding(1) var<storage, read> List: array<u32>;
@group(0) @binding(2) var<storage, read> St: vec4<u32>;
@group(0) @binding(3) var<storage, read_write> Picks: array<u32>;
var<workgroup> sv: array<f32, 256>;
var<workgroup> si: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	let b = wg.x;
	let base = b * ${rows}u;
	let count = min(St.w, ${rows}u);
	var negativeInfinityBits = 0xff800000u;
	var bestV = bitcast<f32>(negativeInfinityBits);
	var bestI = ${rows}u;
	for (var i = lid; i < count; i += 256u) {
		let row = List[i];
		let v = Scores[base + i];
		if (v > bestV || (v == bestV && row < bestI)) { bestV = v; bestI = row; }
	}
	sv[lid] = bestV;
	si[lid] = bestI;
	workgroupBarrier();
	for (var st = 128u; st > 0u; st >>= 1u) {
		if (lid < st && (sv[lid + st] > sv[lid] || (sv[lid + st] == sv[lid] && si[lid + st] < si[lid]))) {
			sv[lid] = sv[lid + st];
			si[lid] = si[lid + st];
		}
		workgroupBarrier();
	}
	if (lid == 0u) { Picks[b] = si[0]; }
}`;

/** Batched hidden rotation for raw top-K drafter preview (`dispatchWorkgroups(B)`), also resets `RawHist` + `State`. */
const HIDDEN_RAW_BATCH_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> Hidden: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> Q: array<u32>;
${RAW_HIST_WGSL}
@group(0) @binding(2) var<storage, read_write> Hist: RawHist;
struct IndirectState { groups: atomic<u32>, gy: u32, gz: u32, count: atomic<u32> }
@group(0) @binding(3) var<storage, read_write> St: IndirectState;
var<private> rowBase: u32;
fn input(chunk: u32) -> array<vec4<f32>, 4> {
	let o = rowBase + chunk * 4u;
	return array<vec4<f32>, 4>(Hidden[o], Hidden[o + 1u], Hidden[o + 2u], Hidden[o + 3u]);
}
${ROTATE_WGSL}
var<workgroup> top: array<f32, 16>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	let b = wg.x;
	rowBase = b * ${COLS / 4}u;
	let z = split_and_rotate(lid);
	var largest = 0.0;
	var n2 = 0.0;
	for (var j = lid; j < ${COLS}u; j += 256u) { largest = max(largest, abs(x[j])); n2 += x[j] * x[j]; }
	s[lid] = vec4<f32>(largest, n2, 0.0, 0.0);
	workgroupBarrier();
	if (lid < 16u) {
		var m = 0.0;
		for (var i = 0u; i < 16u; i++) { m = max(m, s[lid * 16u + i].x); }
		top[lid] = m;
	}
	let norm2 = sum_s(lid).y;
	largest = 0.0;
	for (var i = 0u; i < 16u; i++) { largest = max(largest, top[i]); }
	let unit = max(largest / 15.0, 1e-30);
	s[lid] = vec4<f32>(0.0);
	let qBase = b * ${QUERY_U32S}u;
	if (lid < ${BITS / 32}u) {
		var w = array<u32, 5>();
		var sum = 0u;
		var err = 0.0;
		for (var i = 0u; i < 32u; i++) {
			let v = x[lid * 32u + i];
			let m = min(15u, u32(round(abs(v) / unit)));
			let d = abs(v) - f32(m) * unit;
			w[0] |= select(0u, 1u, v < 0.0) << i;
			for (var bit = 0u; bit < 4u; bit++) { w[bit + 1u] |= ((m >> bit) & 1u) << i; }
			sum += m;
			err += d * d;
		}
		for (var r = 0u; r < 5u; r++) { Q[qBase + r * ${BITS / 32}u + lid] = w[r]; }
		s[lid] = vec4<f32>(f32(sum), err, 0.0, 0.0);
	}
	let e = sum_s(lid);
	if (b == 0u) {
		if (lid < ${MAX_BATCH}u) { atomicStore(&Hist.maxBits[lid], 0u); }
		for (var i = lid; i < ${MAX_BATCH * RAW_HIST_BINS}u; i += 256u) { atomicStore(&Hist.bins[i], 0u); }
	}
	if (lid == 0u) {
		let one = vec4<f32>(1.0);
		let k = vec4<f32>(unit, ${MARGIN}.0 * sqrt(norm2 + 4.0 * e.y), e.x, 0.5 * (dot(abs(z[0]), one) + dot(abs(z[1]), one) + dot(abs(z[2]), one)));
		for (var i = 0u; i < 12u; i++) { Q[qBase + ${CODE_WORDS * 20}u + i] = bitcast<u32>(z[i >> 2u][i & 3u] * 127.0); }
		for (var i = 0u; i < 4u; i++) { Q[qBase + ${CODE_WORDS * 20 + 12}u + i] = bitcast<u32>(k[i]); }
		if (b == 0u) {
			atomicStore(&St.groups, 0u);
			St.gy = 1u;
			St.gz = 1u;
			atomicStore(&St.count, 0u);
		}
	}
}`;

/** Batched single-table-read raw RaBitQ estimate scan (no softcap) for DFlash2 drafter top-16 filtering (`32 B` SMEM -> -9.4% at B=7 on Apple M1 with 0-ULP parity). */
function scanBatchRawWGSL(rows: number, stride: number, B: number): string {
	const bs = Array.from({ length: B }, (_, i) => i);
	const useShQ = false;
	const shDecl = useShQ
		? `var<workgroup> shPlanes: array<vec4<u32>, ${B * 5 * CODE_WORDS}>;
var<workgroup> shZ: array<vec4<f32>, ${B * 3}>;
var<workgroup> shK: array<vec4<f32>, ${B}>;`
		: "";
	const shLoad = useShQ
		? `	for (var i = lid; i < ${B * 5 * CODE_WORDS}u; i += 256u) {
		let bi = i / ${5 * CODE_WORDS}u;
		let rem = i % ${5 * CODE_WORDS}u;
		shPlanes[i] = q[bi].planes[rem / ${CODE_WORDS}u][rem % ${CODE_WORDS}u];
	}
	if (lid < ${B * 3}u) { shZ[lid] = q[lid / 3u].z[lid % 3u]; }
	if (lid < ${B}u) { shK[lid] = q[lid].k; atomicStore(&wgMax[lid], 0u); }
	workgroupBarrier();`
		: `	if (lid < ${B}u) { atomicStore(&wgMax[lid], 0u); }
	workgroupBarrier();`;
	const planeExpr = (b: number, p: number) =>
		useShQ ? `shPlanes[${(b * 5 + p) * CODE_WORDS}u + w]` : `q[${b}].planes[${p}][w]`;
	const zExpr = (b: number, i: number) => (useShQ ? `shZ[${b * 3 + i}u]` : `q[${b}].z[${i}]`);
	const kExpr = (b: number) => (useShQ ? `shK[${b}u]` : `q[${b}].k`);
	return /* wgsl */ `
@group(0) @binding(0) var<storage, read> Table: array<vec4<u32>>;
${QUERY_WGSL}
@group(0) @binding(1) var<uniform> q: array<Query, ${MAX_BATCH}>;
@group(0) @binding(2) var<storage, read_write> Est: array<f32>;
${RAW_HIST_WGSL}
@group(0) @binding(3) var<storage, read_write> Hist: RawHist;
${ORDERED_F32_WGSL}
var<workgroup> wgMax: array<atomic<u32>, ${B}>;
${shDecl}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
${shLoad}
	let row = wg.x * 256u + lid;
	let safeRow = min(row, ${rows - 1}u);
	let at = (safeRow / ${LANES}u) * ${ROW_WORDS * LANES}u + safeRow % ${LANES}u;
${bs.map((b) => `	var off${b} = vec4<u32>(0u);`).join("\n")}
	for (var w = 0u; w < ${CODE_WORDS}u; w++) {
		let tv = Table[at + w * ${LANES}u];
${bs
	.map(
		(b) => `		{
			let d = tv ^ ${planeExpr(b, 0)};
			off${b} += countOneBits(d & ${planeExpr(b, 1)}) + (countOneBits(d & ${planeExpr(b, 2)}) << vec4<u32>(1u))
				+ (countOneBits(d & ${planeExpr(b, 3)}) << vec4<u32>(2u)) + (countOneBits(d & ${planeExpr(b, 4)}) << vec4<u32>(3u));
		}`,
	)
	.join("\n")}
	}
	let t = Table[at + ${CODE_WORDS * LANES}u];
	let f = unpack2x16float(t.w);
	let t0 = unpack4x8snorm(t.x);
	let t1 = unpack4x8snorm(t.y);
	let t2 = unpack4x8snorm(t.z).xyz;
	if (row < ${rows}u) {
${bs
	.map(
		(b) => `		{
			let qk = ${kExpr(b)};
			let along = dot(t0, ${zExpr(b, 0)}) + dot(t1, ${zExpr(b, 1)}) + dot(t2, ${zExpr(b, 2)}.xyz);
			let estimate = f.x * qk.x * (qk.z - 2.0 * f32(off${b}.x + off${b}.y + off${b}.z + off${b}.w)) + f.y * along;
			Est[${b * stride}u + row] = estimate;
			let finiteEst = select(-3.4028234663852886e38, estimate, estimate == estimate);
			atomicMax(&wgMax[${b}], f32ToOrdered(finiteEst));
		}`,
	)
	.join("\n")}
	}
	workgroupBarrier();
	if (lid < ${B}u) { atomicMax(&Hist.maxBits[lid], atomicLoad(&wgMax[lid])); }
}`;
}

// Scale-invariant tail bin width: 0.20 * rms(h) per bin (63 bins cover ~12.6 * rms(h) below maxEst).
const RAW_HIST_SIGMA_STEP = 0.2 / (MARGIN * Math.sqrt(COLS));

/** Scale-invariant relative tail histogram of (maxEst - Est) / (0.15 * sigma) across B slots. */
function relHistBatchWGSL(rows: number, stride: number, B: number): string {
	return /* wgsl */ `
@group(0) @binding(0) var<storage, read> Est: array<f32>;
${QUERY_WGSL}
@group(0) @binding(1) var<uniform> q: array<Query, ${MAX_BATCH}>;
${RAW_HIST_WGSL}
@group(0) @binding(2) var<storage, read_write> Hist: RawHist;
${ORDERED_F32_WGSL}
var<workgroup> wgHist: array<atomic<u32>, ${B * RAW_HIST_BINS}>;
var<workgroup> shMax: array<f32, ${B}>;
var<workgroup> shInvStep: array<f32, ${B}>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	for (var i = lid; i < ${B * RAW_HIST_BINS}u; i += 256u) { atomicStore(&wgHist[i], 0u); }
	if (lid < ${B}u) {
		shMax[lid] = orderedToF32(atomicLoad(&Hist.maxBits[lid]));
		shInvStep[lid] = 1.0 / max(q[lid].k.y * ${RAW_HIST_SIGMA_STEP}, 1e-6);
	}
	workgroupBarrier();
	let hi = min(${rows}u, (wg.x + 1u) * 1024u);
	for (var row = wg.x * 1024u + lid; row < hi; row += 256u) {
		for (var b = 0u; b < ${B}u; b++) {
			let gap = max(0.0, shMax[b] - Est[b * ${stride}u + row]);
			let bin = u32(gap * shInvStep[b]);
			if (bin < ${RAW_HIST_BINS - 1}u) { atomicAdd(&wgHist[b * ${RAW_HIST_BINS}u + bin], 1u); }
		}
	}
	workgroupBarrier();
	for (var i = lid; i < ${B * RAW_HIST_BINS}u; i += 256u) {
		let c = atomicLoad(&wgHist[i]);
		if (c > 0u) { atomicAdd(&Hist.bins[i], c); }
	}
}`;
}

/** Picks per-slot estimate cutoff reaching >= kTarget rows from the 64-bin relative histogram (`dispatchWorkgroups(B)`). */
function pickCutoffBatchWGSL(kTarget: number): string {
	return /* wgsl */ `
${QUERY_WGSL}
@group(0) @binding(0) var<uniform> q: array<Query, ${MAX_BATCH}>;
${RAW_HIST_WGSL}
@group(0) @binding(1) var<storage, read_write> Hist: RawHist;
${ORDERED_F32_WGSL}
@compute @workgroup_size(1)
fn main(@builtin(workgroup_id) wg: vec3<u32>) {
	let b = wg.x;
	let maxEst = orderedToF32(atomicLoad(&Hist.maxBits[b]));
	let step = max(q[b].k.y * ${RAW_HIST_SIGMA_STEP}, 1e-6);
	var cum = 0u;
	var cut = -3.4028234663852886e38;
	for (var bin = 0u; bin < ${RAW_HIST_BINS - 1}u; bin++) {
		cum += atomicLoad(&Hist.bins[b * ${RAW_HIST_BINS}u + bin]);
		if (cum >= ${kTarget}u) {
			cut = maxEst - f32(bin + 1u) * step;
			break;
		}
	}
	Hist.cutoff[b] = cut;
}`;
}

/** Union survivor filter for raw drafter top-K: keeps each row once if ANY slot satisfies `!(Est < cutoff[b])`. */
function filterUnionRawWGSL(rows: number, stride: number, B: number): string {
	return /* wgsl */ `
@group(0) @binding(0) var<storage, read> Est: array<f32>;
${RAW_HIST_WGSL}
@group(0) @binding(1) var<storage, read_write> Hist: RawHist;
@group(0) @binding(2) var<storage, read_write> List: array<u32>;
struct IndirectState { groups: atomic<u32>, gy: u32, gz: u32, count: atomic<u32> }
@group(0) @binding(3) var<storage, read_write> St: IndirectState;
var<workgroup> shCut: array<f32, ${B}>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	if (lid < ${B}u) { shCut[lid] = Hist.cutoff[lid]; }
	workgroupBarrier();
	var found = vec4<u32>(0u);
	var n = 0u;
	let hi = min(${rows}u, (wg.x + 1u) * 1024u);
	for (var row = wg.x * 1024u + lid; row < hi; row += 256u) {
		var keep = false;
		for (var b = 0u; b < ${B}u; b++) {
			if (!(Est[b * ${stride}u + row] < shCut[b])) { keep = true; break; }
		}
		if (keep) { found[n] = row; n++; }
	}
	if (n > 0u) {
		let at = atomicAdd(&St.count, n);
		for (var i = 0u; i < n; i++) { List[at + i] = found[i]; }
		atomicMax(&St.groups, (at + n - 1u) / ${Q4_MATVEC_SHX_ROWS_PER_WG}u + 1u);
	}
}`;
}

/** Exact top-16 over union survivors using strict total order (val desc, id asc), works for any St.w <= rows. */
const pickTop16IndirectWGSL = (rows: number, stride: number) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> Logits: array<f32>;
@group(0) @binding(1) var<storage, read> List: array<u32>;
@group(0) @binding(2) var<storage, read> St: vec4<u32>;
@group(0) @binding(3) var<storage, read_write> CandV: array<f32>;
@group(0) @binding(4) var<storage, read_write> CandI: array<u32>;
var<workgroup> shV: array<f32, 256>;
var<workgroup> shI: array<u32, 256>;
var<workgroup> outV: array<f32, 16>;
var<workgroup> outI: array<u32, 16>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
	let slot = wg.x;
	let base = slot * ${stride}u;
	let count = min(St.w, ${rows}u);
	var hasPrev = false;
	var prevV = 0.0;
	var prevI = 0u;
	for (var round = 0u; round < 16u; round++) {
		var bestV = -3.4028234663852886e38;
		var bestI = 0xffffffffu;
		for (var i = lid; i < count; i += 256u) {
			let id = List[i];
			let v = Logits[base + i];
			let ok = !hasPrev || (v < prevV || (v == prevV && id > prevI));
			if (ok && (v > bestV || (v == bestV && id < bestI))) { bestV = v; bestI = id; }
		}
		shV[lid] = bestV;
		shI[lid] = bestI;
		workgroupBarrier();
		for (var st = 128u; st > 0u; st >>= 1u) {
			if (lid < st) {
				let ov = shV[lid + st];
				let oi = shI[lid + st];
				if (ov > shV[lid] || (ov == shV[lid] && oi < shI[lid])) { shV[lid] = ov; shI[lid] = oi; }
			}
			workgroupBarrier();
		}
		let winV = shV[0];
		let winI = shI[0];
		if (lid == 0u) { outV[round] = winV; outI[round] = winI; }
		hasPrev = true;
		prevV = winV;
		prevI = winI;
		workgroupBarrier();
	}
	if (lid < 16u) {
		let absent = outI[lid] == 0xffffffffu;
		let fallback = select(outI[0], 0u, outI[0] == 0xffffffffu);
		CandV[slot * 16u + lid] = select(outV[lid], outV[0], absent);
		CandI[slot * 16u + lid] = select(outI[lid], fallback, absent);
	}
}`;

export interface InklingHeadPreviewOptions {
	rows: number;
	cols: number;
	softcap: number;
	/** Q4_G64 planes of the head. */
	lo4: GPUBuffer;
	meta: GPUBuffer;
	/** Final hidden vector (input), one f32 per row (scratch), chosen token (output). */
	hidden: GPUBuffer;
	scores: GPUBuffer;
	token: GPUBuffer;
	/** Shape of the engine's own Q4 kernel. */
	useSubgroups: boolean;
	rowsPerSubgroup: DenseQuantRowsPerSubgroup;
	/** Optional override for f16 shX exact-row rescoring (defaults to `device.features.has("shader-f16")`). */
	useF16?: boolean;
}

type Step = { pipe: GPUComputePipeline; bind: GPUBindGroup; groups: number | null };

interface BatchPipesForWidth {
	scan: GPUComputePipeline;
	exactFirst: GPUComputePipeline;
	filter: GPUComputePipeline;
	exactUnion: GPUComputePipeline;
	firstParams: GPUBuffer;
	unionParams: GPUBuffer;
}

export class InklingHeadPreview {
	static readonly DISPATCHES = 6;
	static readonly MAX_BATCH = MAX_BATCH;
	/** The engine frees these with its own buffers. */
	readonly buffers: GPUBuffer[] = [];
	private readonly table: GPUBuffer;
	private readonly query: GPUBuffer;
	private readonly list: GPUBuffer;
	private readonly state: GPUBuffer;
	private readonly firstScores: GPUBuffer;
	private readonly firstParams: GPUBuffer;
	private readonly listParams: GPUBuffer;
	private readonly useF16: boolean;
	private greedy: Step[] = [];
	private sampled: Step[] | null = null;
	// Lazily allocated batched verify resources (only ~13.7 KiB total; reuses `table` and `list`).
	private batchQueries: GPUBuffer | null = null;
	private batchState: GPUBuffer | null = null;
	private batchFirstScores: GPUBuffer | null = null;
	private batchHiddenPipe: GPUComputePipeline | null = null;
	private batchPickPipe: GPUComputePipeline | null = null;
	private readonly batchPipes = new Map<number, BatchPipesForWidth>();
	private readonly batchBindCache = new Map<string, Step[]>();
	private readonly bufIds = new WeakMap<GPUBuffer, number>();
	private nextBufId = 1;
	private destroyed = false;

	private constructor(private readonly device: GPUDevice, private readonly o: InklingHeadPreviewOptions) {
		this.useF16 = o.useF16 ?? device.features.has("shader-f16");
		this.table = this.buffer(Math.ceil(o.rows / LANES) * LANES * ROW_WORDS * 16);
		this.query = this.buffer(QUERY_BYTES, GPUBufferUsage.UNIFORM);
		this.list = this.buffer(o.rows * 4);
		this.state = this.buffer(STATE_BYTES, GPUBufferUsage.INDIRECT);
		this.firstScores = this.buffer(64);
		this.firstParams = this.buffer(32, GPUBufferUsage.UNIFORM);
		this.listParams = this.buffer(32, GPUBufferUsage.UNIFORM);
		device.queue.writeBuffer(this.firstParams, 0, denseQuantMatvecParams(16, COLS, { softcap: o.softcap }));
		device.queue.writeBuffer(this.listParams, 0, denseQuantMatvecParams(o.rows, COLS, { softcap: o.softcap }));
	}

	/** Shared 42.74 MiB RaBitQ preview table (borrowable by drafters with zero VRAM duplication). */
	get tableBuffer(): GPUBuffer {
		return this.table;
	}

	get rows(): number {
		return this.o.rows;
	}

	get cols(): number {
		return this.o.cols;
	}

	/** Builds the previews. `null` when this head or GPU cannot use them: the engine then keeps scoring every row. */
	static async create(device: GPUDevice, o: InklingHeadPreviewOptions): Promise<InklingHeadPreview | null> {
		if (o.cols !== COLS || o.rows < 1 || o.rows > 2 ** ID_BITS || !Number.isInteger(o.softcap) || o.softcap < 1) return null;
		device.pushErrorScope("out-of-memory");
		const preview = new InklingHeadPreview(device, o);
		const allocated = device.popErrorScope();
		try {
			const outOfMemory = await allocated;
			if (outOfMemory) throw outOfMemory;
			const [hidden, exact] = await Promise.all([
				preview.compile("hidden", HIDDEN_WGSL),
				preview.compile("exact", listedRowsWGSL(o.useSubgroups, o.rowsPerSubgroup)),
			]);
			preview.greedy = await preview.steps(hidden, exact, null);
			if (await preview.buildTable()) {
				await preview.prewarmBatch([2, 3, 4, 5, 6, 7, 8]);
				return preview;
			}
		} catch (error) {
			console.warn("Inkling head preview is off:", error);
		}
		preview.destroy();
		return null;
	}

	/** Compiles the sampled kernels on first use. `params` is the engine's `SampleParams` uniform. */
	async enableSampling(params: GPUBuffer): Promise<void> {
		try {
			this.sampled ??= await this.steps(this.greedy[0]!.pipe, this.greedy[2]!.pipe, params);
		} catch (error) {
			console.warn("Inkling head preview is off for sampled turns:", error);
		}
	}

	/** False when sampled kernels are missing: score every row instead. */
	ready(sampled: boolean): boolean {
		return !sampled || this.sampled !== null;
	}

	/** Pre-compiles batched verify pipelines asynchronously at boot so decode incurs zero mid-run Metal compile stalls. */
	async prewarmBatch(widths: readonly number[]): Promise<void> {
		if (this.destroyed) throw new Error("InklingHeadPreview has been destroyed");
		await this.ensureBatchResourcesAsync();
		if (this.destroyed) return;
		const { rows, softcap, useSubgroups } = this.o;
		const unique = [...new Set(widths.filter((B) => Number.isInteger(B) && B >= 1 && B <= MAX_BATCH && !this.batchPipes.has(B)))];
		await Promise.all(
			unique.map(async (B) => {
				const [scan, exactFirst, filter, exactUnion] = await Promise.all([
					this.compile(`scan_b${B}`, scanBatchWGSL(rows, softcap, B)),
					this.compile(`exact_first_b${B}`, listedRowsShXWGSL("softcap", useSubgroups, this.useF16, B, false)),
					this.compile(`filter_b${B}`, filterUnionBatchWGSL(rows, B)),
					this.compile(`exact_union_b${B}`, listedRowsShXWGSL("softcap", useSubgroups, this.useF16, B, true)),
				]);
				if (this.destroyed || this.batchPipes.has(B)) return;
				const firstParams = this.buffer(32, GPUBufferUsage.UNIFORM);
				const unionParams = this.buffer(32, GPUBufferUsage.UNIFORM);
				this.device.queue.writeBuffer(firstParams, 0, listedRowsShXParams(BATCH_FIRST_STRIDE, COLS, rows - 1, softcap, B, B * 16));
				this.device.queue.writeBuffer(unionParams, 0, listedRowsShXParams(rows, COLS, rows - 1, softcap, B, rows));
				this.batchPipes.set(B, { scan, exactFirst, filter, exactUnion, firstParams, unionParams });
			}),
		);
	}

	/** Hidden vector -> token. `scores` holds bounds, then listed rows only: never read it as logits afterwards. */
	encode(pass: GPUComputePassEncoder, sampled: boolean): void {
		for (const { pipe, bind, groups } of sampled ? this.sampled! : this.greedy) {
			pass.setPipeline(pipe);
			pass.setBindGroup(0, bind);
			if (groups === null) pass.dispatchWorkgroupsIndirect(this.state, 0);
			else pass.dispatchWorkgroups(groups);
		}
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		for (const b of this.buffers.splice(0)) b.destroy();
		this.batchBindCache.clear();
		this.batchPipes.clear();
	}

	/**
	 * Batched greedy head preview for `B` (`1..8`) hidden rows in a single table scan + single indirect exact Q4 pass.
	 * `hidden` holds `[B, 2304]` f32, `scratch` holds at least `B * rows * 4` bytes (used for bounds, then union exact scores),
	 * and `picks` receives `B` winning token ids (`u32`). Exact 0-ULP Q4 score bits vs `q4MatvecRowsShXWGSL`.
	 */
	encodeBatch(pass: GPUComputePassEncoder, B: number, hidden: GPUBuffer, scratch: GPUBuffer, picks: GPUBuffer): void {
		if (this.destroyed) throw new Error("InklingHeadPreview has been destroyed");
		if (!Number.isInteger(B) || B < 1 || B > MAX_BATCH) {
			throw new RangeError(`InklingHeadPreview.encodeBatch: B (${B}) must be an integer in 1..${MAX_BATCH}`);
		}
		if (hidden.size < B * COLS * 4) {
			throw new RangeError(`InklingHeadPreview.encodeBatch: hidden (${hidden.size} B) smaller than ${B * COLS * 4} B`);
		}
		if (scratch.size < B * this.o.rows * 4) {
			throw new RangeError(`InklingHeadPreview.encodeBatch: scratch (${scratch.size} B) smaller than ${B * this.o.rows * 4} B`);
		}
		if (picks.size < B * 4) {
			throw new RangeError(`InklingHeadPreview.encodeBatch: picks (${picks.size} B) smaller than ${B * 4} B`);
		}
		const steps = this.getBatchSteps(B, hidden, scratch, picks);
		const st = this.batchState!;
		for (const { pipe, bind, groups } of steps) {
			pass.setPipeline(pipe);
			pass.setBindGroup(0, bind);
			if (groups === null) pass.dispatchWorkgroupsIndirect(st, 0);
			else pass.dispatchWorkgroups(groups);
		}
	}

	private bufId(b: GPUBuffer): number {
		let id = this.bufIds.get(b);
		if (id === undefined) {
			id = this.nextBufId++;
			this.bufIds.set(b, id);
		}
		return id;
	}

	private compileSync(name: string, code: string): GPUComputePipeline {
		const label = `inkling_head_preview_${name}`;
		return this.device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: this.device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	}

	private ensureBatchResources(): void {
		if (this.batchQueries) return;
		this.batchQueries = this.buffer(MAX_BATCH * QUERY_BYTES, GPUBufferUsage.UNIFORM);
		this.batchState = this.buffer(BATCH_STATE_BYTES, GPUBufferUsage.INDIRECT);
		this.batchFirstScores = this.buffer(MAX_BATCH * BATCH_FIRST_STRIDE * 4);
		this.batchHiddenPipe = this.compileSync("hidden_batch", HIDDEN_BATCH_WGSL);
		this.batchPickPipe = this.compileSync("pick_batch", pickBatchWGSL(this.o.rows));
	}

	private async ensureBatchResourcesAsync(): Promise<void> {
		if (this.batchQueries) return;
		const [hiddenPipe, pickPipe] = await Promise.all([
			this.compile("hidden_batch", HIDDEN_BATCH_WGSL),
			this.compile("pick_batch", pickBatchWGSL(this.o.rows)),
		]);
		if (this.destroyed || this.batchQueries) return;
		this.batchQueries = this.buffer(MAX_BATCH * QUERY_BYTES, GPUBufferUsage.UNIFORM);
		this.batchState = this.buffer(BATCH_STATE_BYTES, GPUBufferUsage.INDIRECT);
		this.batchFirstScores = this.buffer(MAX_BATCH * BATCH_FIRST_STRIDE * 4);
		this.batchHiddenPipe = hiddenPipe;
		this.batchPickPipe = pickPipe;
	}

	private getBatchPipes(B: number): BatchPipesForWidth {
		let p = this.batchPipes.get(B);
		if (p) return p;
		this.ensureBatchResources();
		const { rows, softcap, useSubgroups } = this.o;
		const firstParams = this.buffer(32, GPUBufferUsage.UNIFORM);
		const unionParams = this.buffer(32, GPUBufferUsage.UNIFORM);
		this.device.queue.writeBuffer(firstParams, 0, listedRowsShXParams(BATCH_FIRST_STRIDE, COLS, rows - 1, softcap, B, B * 16));
		this.device.queue.writeBuffer(unionParams, 0, listedRowsShXParams(rows, COLS, rows - 1, softcap, B, rows));
		p = {
			scan: this.compileSync(`scan_b${B}`, scanBatchWGSL(rows, softcap, B)),
			exactFirst: this.compileSync(`exact_first_b${B}`, listedRowsShXWGSL("softcap", useSubgroups, this.useF16, B, false)),
			filter: this.compileSync(`filter_b${B}`, filterUnionBatchWGSL(rows, B)),
			exactUnion: this.compileSync(`exact_union_b${B}`, listedRowsShXWGSL("softcap", useSubgroups, this.useF16, B, true)),
			firstParams,
			unionParams,
		};
		this.batchPipes.set(B, p);
		return p;
	}

	private getBatchSteps(B: number, hidden: GPUBuffer, scratch: GPUBuffer, picks: GPUBuffer): Step[] {
		const key = `${B}:${this.bufId(hidden)}:${this.bufId(scratch)}:${this.bufId(picks)}`;
		const cached = this.batchBindCache.get(key);
		if (cached) return cached;
		const p = this.getBatchPipes(B);
		const { o, table, list } = this;
		const { rows, lo4, meta } = o;
		const bq = this.batchQueries!;
		const bs = this.batchState!;
		const bfs = this.batchFirstScores!;
		const firstList = { buffer: bs, offset: STATE_BEST_OFFSET, size: MAX_BATCH * 16 * 4 };
		const stHead = { buffer: bs, offset: 0, size: 16 };
		const steps: Step[] = [
			{ pipe: this.batchHiddenPipe!, bind: this.bind(this.batchHiddenPipe!, [[0, hidden], [1, bq], [2, bs]]), groups: B },
			{ pipe: p.scan, bind: this.bind(p.scan, [[0, table], [1, bq], [2, scratch], [3, bs]]), groups: Math.ceil(rows / 256) },
			{ pipe: p.exactFirst, bind: this.bind(p.exactFirst, [[0, p.firstParams], [1, lo4], [2, meta], [3, hidden], [4, bfs], [5, firstList]]), groups: Math.ceil((B * 16) / Q4_MATVEC_SHX_ROWS_PER_WG) },
			{ pipe: p.filter, bind: this.bind(p.filter, [[0, bfs], [1, scratch], [2, list], [3, bs]]), groups: Math.ceil(rows / 1024) },
			{ pipe: p.exactUnion, bind: this.bind(p.exactUnion, [[0, p.unionParams], [1, lo4], [2, meta], [3, hidden], [4, scratch], [5, list], [6, stHead]]), groups: null },
			{ pipe: this.batchPickPipe!, bind: this.bind(this.batchPickPipe!, [[0, scratch], [1, list], [2, stHead], [3, picks]]), groups: B },
		];
		if (this.batchBindCache.size >= 32) {
			const oldest = this.batchBindCache.keys().next().value;
			if (oldest !== undefined) this.batchBindCache.delete(oldest);
		}
		this.batchBindCache.set(key, steps);
		return steps;
	}

	private buffer(size: number, usage = 0): GPUBuffer {
		const b = this.device.createBuffer({ size: Math.ceil(size / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | usage });
		this.buffers.push(b);
		return b;
	}

	private bind(pipe: GPUComputePipeline, entries: [number, GPUBuffer | GPUBufferBinding][]): GPUBindGroup {
		return this.device.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: entries.map(([binding, b]) => ({ binding, resource: "buffer" in b ? b : { buffer: b } })),
		});
	}

	private compile(name: string, code: string): Promise<GPUComputePipeline> {
		const label = `inkling_head_preview_${name}`;
		return this.device.createComputePipelineAsync({ label, layout: "auto", compute: { module: this.device.createShaderModule({ label, code }), entryPoint: "main" } });
	}

	private async steps(encodeHidden: GPUComputePipeline, exact: GPUComputePipeline, sampling: GPUBuffer | null): Promise<Step[]> {
		const { o, table, query, list, state, firstScores } = this;
		const { rows, softcap, lo4, meta, hidden, scores, token } = o;
		const s = sampling !== null;
		const suffix = s ? "_sampled" : "";
		const rowsPerGroup = 4 * o.rowsPerSubgroup;
		const [scan, filter, pick] = await Promise.all([
			this.compile(`scan${suffix}`, scanWGSL(rows, softcap, s)),
			this.compile(`filter${suffix}`, filterWGSL(rows, rowsPerGroup, s)),
			this.compile(`pick${suffix}`, pickWGSL(rows, s)),
		]);
		const noiseEntry: [number, GPUBuffer][] = sampling ? [[5, sampling]] : [];
		const exactRows = (params: GPUBuffer, out: GPUBuffer, rowList: GPUBuffer | GPUBufferBinding) =>
			this.bind(exact, [[0, params], [1, lo4], [2, meta], [3, hidden], [4, out], [5, rowList]]);
		const first = { buffer: state, offset: STATE_BEST_OFFSET, size: 64 };
		return [
			{ pipe: encodeHidden, bind: this.bind(encodeHidden, [[0, hidden], [1, query], [2, state]]), groups: 1 },
			{ pipe: scan, bind: this.bind(scan, [[0, table], [1, query], [2, scores], [3, state], ...noiseEntry]), groups: Math.ceil(rows / 256) },
			{ pipe: exact, bind: exactRows(this.firstParams, firstScores, first), groups: 16 / rowsPerGroup },
			{ pipe: filter, bind: this.bind(filter, [[0, firstScores], [1, scores], [2, list], [3, state], ...noiseEntry]), groups: Math.ceil(rows / 1024) },
			{ pipe: exact, bind: exactRows(this.listParams, scores, list), groups: null },
			{ pipe: pick, bind: this.bind(pick, [[0, scores], [1, list], [2, state], [3, token], ...noiseEntry]), groups: 1 },
		];
	}

	private static readonly ERROR_SCOPES: readonly GPUErrorFilter[] = ["validation", "internal", "out-of-memory"];

	private static isValidStorageBinding(
		device: GPUDevice,
		binding: GPUBuffer | GPUBufferBinding,
		minBytes: number,
	): boolean {
		const isBinding = typeof binding === "object" && binding !== null && "buffer" in binding;
		const buffer = isBinding ? binding.buffer : binding;
		if (!buffer || typeof buffer.size !== "number" || !Number.isSafeInteger(buffer.size) || buffer.size < 0) {
			return false;
		}
		if ((buffer.usage & GPUBufferUsage.STORAGE) === 0) return false;
		const offset = isBinding ? (binding.offset ?? 0) : 0;
		if (typeof offset !== "number" || !Number.isSafeInteger(offset) || offset < 0 || offset > buffer.size) {
			return false;
		}
		const align =
			typeof device.limits?.minStorageBufferOffsetAlignment === "number" &&
			Number.isSafeInteger(device.limits.minStorageBufferOffsetAlignment) &&
			device.limits.minStorageBufferOffsetAlignment > 0
				? device.limits.minStorageBufferOffsetAlignment
				: 4;
		if (offset % align !== 0) return false;
		const explicitSize = isBinding ? binding.size : undefined;
		if (explicitSize !== undefined) {
			if (
				typeof explicitSize !== "number" ||
				!Number.isSafeInteger(explicitSize) ||
				explicitSize < 0 ||
				offset + explicitSize > buffer.size
			) {
				return false;
			}
			return explicitSize >= minBytes;
		}
		return buffer.size - offset >= minBytes;
	}

	/**
	 * Builds ONLY the shared 42.74 MiB RaBitQ preview table (without compiling or allocating target shortlist
	 * pipelines/scratch), for `"table-only"` callers that keep 100% exact target Q4 verify while letting a
	 * speculative drafter (e.g. DFlash 2 `InklingHeadPreviewTopK`) borrow the table at +0 B VRAM.
	 */
	static async buildTableOnly(
		device: GPUDevice,
		o: { rows: number; cols: number; lo4: GPUBuffer | GPUBufferBinding; meta: GPUBuffer | GPUBufferBinding },
	): Promise<GPUBuffer | null> {
		if (o.cols !== COLS || !Number.isInteger(o.rows) || o.rows < 1 || o.rows > 2 ** ID_BITS) return null;
		const minLo4Bytes = o.rows * (COLS / 2);
		const minMetaBytes = o.rows * (COLS / 64) * 4;
		if (
			!InklingHeadPreview.isValidStorageBinding(device, o.lo4, minLo4Bytes) ||
			!InklingHeadPreview.isValidStorageBinding(device, o.meta, minMetaBytes)
		) {
			return null;
		}
		const size = Math.ceil((Math.ceil(o.rows / LANES) * LANES * ROW_WORDS * 16) / 16) * 16;
		let table: GPUBuffer | null = null;
		let allocScopes: Promise<GPUError | null>[] = [];
		let pushed = 0;
		try {
			try {
				for (const filter of InklingHeadPreview.ERROR_SCOPES) {
					device.pushErrorScope(filter);
					pushed++;
				}
				table = device.createBuffer({
					label: "inkling_head_preview_table_only",
					size,
					usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
				});
			} finally {
				while (pushed > 0) {
					allocScopes.push(device.popErrorScope());
					pushed--;
				}
			}
			const allocErrors = await Promise.all(allocScopes);
			if (allocErrors.some((err) => err !== null)) {
				throw allocErrors.find((err) => err !== null);
			}
			const ok = await InklingHeadPreview.populateTable(device, o.rows, o.lo4, o.meta, table);
			if (ok) return table;
		} catch (error) {
			console.warn("Inkling head preview table-only build failed:", error);
		}
		table?.destroy();
		return null;
	}

	/** False when a row's scale or error size does not fit the table (none in this model). Short submits keep slow GPUs responsive. */
	private static async populateTable(
		device: GPUDevice,
		rows: number,
		lo4: GPUBuffer | GPUBufferBinding,
		meta: GPUBuffer | GPUBufferBinding,
		table: GPUBuffer,
	): Promise<boolean> {
		const minLo4Bytes = rows * (COLS / 2);
		const minMetaBytes = rows * (COLS / 64) * 4;
		const minTableBytes = Math.ceil((Math.ceil(rows / LANES) * LANES * ROW_WORDS * 16) / 16) * 16;
		if (
			!InklingHeadPreview.isValidStorageBinding(device, lo4, minLo4Bytes) ||
			!InklingHeadPreview.isValidStorageBinding(device, meta, minMetaBytes) ||
			!InklingHeadPreview.isValidStorageBinding(device, table, minTableBytes)
		) {
			return false;
		}
		const label = "inkling_head_preview_build";
		const pipe = await device.createComputePipelineAsync({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code: buildWGSL(rows) }), entryPoint: "main" },
		});
		const scratch: GPUBuffer[] = [];
		const mk = (desc: GPUBufferDescriptor): GPUBuffer => {
			const b = device.createBuffer(desc);
			scratch.push(b);
			return b;
		};
		let read: GPUBuffer | null = null;
		try {
			const submitScopes: Promise<GPUError | null>[] = [];
			let pushed = 0;
			try {
				for (const filter of InklingHeadPreview.ERROR_SCOPES) {
					device.pushErrorScope(filter);
					pushed++;
				}
				const firstRow = mk({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
				const bad = mk({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
				read = mk({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
				const toRes = (b: GPUBuffer | GPUBufferBinding) => ("buffer" in b ? b : { buffer: b });
				const bind = device.createBindGroup({
					layout: pipe.getBindGroupLayout(0),
					entries: [
						{ binding: 0, resource: { buffer: firstRow } },
						{ binding: 1, resource: toRes(lo4) },
						{ binding: 2, resource: toRes(meta) },
						{ binding: 3, resource: { buffer: table } },
						{ binding: 4, resource: { buffer: bad } },
					],
				});
				const step = 8192;
				for (let row = 0; row < rows; row += step) {
					device.queue.writeBuffer(firstRow, 0, new Uint32Array([row, 0, 0, 0]));
					const enc = device.createCommandEncoder({ label: "head_preview_table" });
					const pass = enc.beginComputePass();
					pass.setPipeline(pipe);
					pass.setBindGroup(0, bind);
					pass.dispatchWorkgroups(Math.min(step, rows - row));
					pass.end();
					if (row + step >= rows) enc.copyBufferToBuffer(bad, 0, read, 0, 4);
					device.queue.submit([enc.finish()]);
				}
			} finally {
				while (pushed > 0) {
					submitScopes.push(device.popErrorScope());
					pushed--;
				}
			}
			const scopeErrors = await Promise.all(submitScopes);
			if (scopeErrors.some((err) => err !== null) || !read) {
				return false;
			}
			await read.mapAsync(GPUMapMode.READ);
			try {
				return new Uint32Array(read.getMappedRange())[0] === 0;
			} finally {
				read.unmap();
			}
		} finally {
			for (const b of scratch) {
				try {
					b.destroy();
				} catch {
					// Ignore secondary cleanup error so every scratch buffer is attempted.
				}
			}
		}
	}

	/** False when a row's scale or error size does not fit the table (none in this model). Short submits keep slow GPUs responsive. */
	private buildTable(): Promise<boolean> {
		return InklingHeadPreview.populateTable(this.device, this.o.rows, this.o.lo4, this.o.meta, this.table);
	}
}

export interface InklingHeadPreviewTopKOptions {
	rows: number;
	stride: number;
	cols: number;
	/** Borrowed RaBitQ preview table from the target's `InklingHeadPreview.tableBuffer` (zero VRAM duplication). */
	table: GPUBuffer;
	/** Borrowed Q4_G64 unembed slices (no softcap). */
	lo4: GPUBuffer | GPUBufferBinding;
	meta: GPUBuffer | GPUBufferBinding;
	/** Input hidden rows `[B, 2304]`, scratch `[B, stride]` f32 (aliases drafter `logitsBuf`), and top-16 outputs `[B, 16]`. */
	hidden: GPUBuffer;
	logits: GPUBuffer;
	candV: GPUBuffer;
	candI: GPUBuffer;
	useSubgroups: boolean;
	useF16?: boolean;
	/** Per-slot RaBitQ shortlist target before exact Q4 rescore (default 256 -> lossless speculative top-16 drafting, faster exact rescore). */
	kTarget?: number;
}

/**
 * Shared-table batched top-16 head preview for speculative drafters (e.g. DFlash 2).
 * Borrows the target's 42.74 MiB RaBitQ table (`0 B` table duplication), runs one single-pass batched scan +
 * scale-invariant tail histogram + overflow-proof union Q4 exact rescore + exact top-16 selection.
 * Because the target always verifies drafted tokens, speculative output quality stays 100% lossless.
 */
export class InklingHeadPreviewTopK {
	readonly buffers: GPUBuffer[] = [];
	private readonly queries: GPUBuffer;
	private readonly hist: GPUBuffer;
	private readonly state: GPUBuffer;
	private readonly list: GPUBuffer;
	private readonly hiddenPipe: GPUComputePipeline;
	private readonly cutoffPipe: GPUComputePipeline;
	private readonly pickPipe: GPUComputePipeline;
	private readonly useF16: boolean;
	private readonly kTarget: number;
	private readonly stepsByB = new Map<number, Step[]>();
	private destroyed = false;

	static tableBytes(rows: number): number {
		if (!Number.isInteger(rows) || rows < 1 || rows > 2 ** ID_BITS) {
			throw new RangeError(`InklingHeadPreviewTopK.tableBytes: invalid rows=${rows}`);
		}
		return Math.ceil(rows / LANES) * LANES * ROW_WORDS * 16;
	}

	constructor(private readonly device: GPUDevice, private readonly o: InklingHeadPreviewTopKOptions) {
		if (o.cols !== COLS || !Number.isInteger(o.rows) || o.rows < 1 || o.rows > 2 ** ID_BITS || !Number.isInteger(o.stride) || o.stride < o.rows) {
			throw new RangeError(`InklingHeadPreviewTopK: invalid shape rows=${o.rows} stride=${o.stride} cols=${o.cols}`);
		}
		const minTableBytes = InklingHeadPreviewTopK.tableBytes(o.rows);
		if (o.table.size < minTableBytes) {
			throw new RangeError(`InklingHeadPreviewTopK: table (${o.table.size} B) smaller than ${minTableBytes} B`);
		}
		if (o.kTarget !== undefined && (!Number.isInteger(o.kTarget) || o.kTarget < 1 || o.kTarget > o.rows)) {
			throw new RangeError(`InklingHeadPreviewTopK: kTarget (${o.kTarget}) must be an integer in 1..${o.rows}`);
		}
		this.useF16 = o.useF16 ?? device.features.has("shader-f16");
		this.kTarget = o.kTarget ?? Math.min(o.rows, 256);
		this.queries = this.buffer(MAX_BATCH * QUERY_BYTES, GPUBufferUsage.UNIFORM);
		this.hist = this.buffer(RAW_HIST_BYTES);
		this.state = this.buffer(16, GPUBufferUsage.INDIRECT);
		this.list = this.buffer(o.rows * 4);
		this.hiddenPipe = this.compileSync("topk_hidden", HIDDEN_RAW_BATCH_WGSL);
		this.cutoffPipe = this.compileSync(`topk_cutoff_k${this.kTarget}`, pickCutoffBatchWGSL(this.kTarget));
		this.pickPipe = this.compileSync("topk_pick16", pickTop16IndirectWGSL(o.rows, o.stride));
	}

	/** Pre-compiles pipelines asynchronously so the first draft step incurs zero sync compile latency. */
	async prewarm(widths: readonly number[]): Promise<void> {
		if (this.destroyed) throw new Error("InklingHeadPreviewTopK has been destroyed");
		const unique = [...new Set(widths.filter((B) => Number.isInteger(B) && B >= 1 && B <= MAX_BATCH && !this.stepsByB.has(B)))];
		const { rows, stride, useSubgroups } = this.o;
		await Promise.all(
			unique.map(async (B) => {
				const [scan, relHist, filter, exact] = await Promise.all([
					this.compile(`topk_scan_b${B}`, scanBatchRawWGSL(rows, stride, B)),
					this.compile(`topk_hist_b${B}`, relHistBatchWGSL(rows, stride, B)),
					this.compile(`topk_filter_b${B}`, filterUnionRawWGSL(rows, stride, B)),
					this.compile(`topk_exact_b${B}`, listedRowsShXWGSL("none", useSubgroups, this.useF16, B, true)),
				]);
				if (this.destroyed || this.stepsByB.has(B)) return;
				this.stepsByB.set(B, this.buildSteps(B, scan, relHist, filter, exact));
			}),
		);
	}

	encode(pass: GPUComputePassEncoder, B: number): void {
		if (this.destroyed) throw new Error("InklingHeadPreviewTopK has been destroyed");
		if (!Number.isInteger(B) || B < 1 || B > MAX_BATCH) {
			throw new RangeError(`InklingHeadPreviewTopK.encode: B (${B}) must be in 1..${MAX_BATCH}`);
		}
		const { o } = this;
		if (o.hidden.size < B * COLS * 4) {
			throw new RangeError(`InklingHeadPreviewTopK.encode: hidden (${o.hidden.size} B) smaller than ${B * COLS * 4} B`);
		}
		if (o.logits.size < B * o.stride * 4) {
			throw new RangeError(`InklingHeadPreviewTopK.encode: logits (${o.logits.size} B) smaller than ${B * o.stride * 4} B`);
		}
		if (o.candV.size < B * 16 * 4 || o.candI.size < B * 16 * 4) {
			throw new RangeError(`InklingHeadPreviewTopK.encode: candV/candI smaller than ${B * 16 * 4} B`);
		}
		for (const { pipe, bind, groups } of this.getSteps(B)) {
			pass.setPipeline(pipe);
			pass.setBindGroup(0, bind);
			if (groups === null) pass.dispatchWorkgroupsIndirect(this.state, 0);
			else pass.dispatchWorkgroups(groups);
		}
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		for (const b of this.buffers.splice(0)) b.destroy();
		this.stepsByB.clear();
	}

	private buffer(size: number, usage = 0): GPUBuffer {
		const b = this.device.createBuffer({ size: Math.ceil(size / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | usage });
		this.buffers.push(b);
		return b;
	}

	private bind(pipe: GPUComputePipeline, entries: [number, GPUBuffer | GPUBufferBinding][]): GPUBindGroup {
		return this.device.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: entries.map(([binding, b]) => ({ binding, resource: "buffer" in b ? b : { buffer: b } })),
		});
	}

	private compile(name: string, code: string): Promise<GPUComputePipeline> {
		const label = `inkling_head_preview_${name}`;
		return this.device.createComputePipelineAsync({
			label,
			layout: "auto",
			compute: { module: this.device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	}

	private compileSync(name: string, code: string): GPUComputePipeline {
		const label = `inkling_head_preview_${name}`;
		return this.device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: this.device.createShaderModule({ label, code }), entryPoint: "main" },
		});
	}

	private buildSteps(
		B: number,
		scan: GPUComputePipeline,
		relHist: GPUComputePipeline,
		filter: GPUComputePipeline,
		exact: GPUComputePipeline,
	): Step[] {
		const { o, queries, hist, state, list } = this;
		const { rows, stride, table, lo4, meta, hidden, logits, candV, candI } = o;
		const exactParams = this.buffer(32, GPUBufferUsage.UNIFORM);
		this.device.queue.writeBuffer(exactParams, 0, listedRowsShXParams(stride, COLS, rows - 1, 0, B, rows));
		return [
			{ pipe: this.hiddenPipe, bind: this.bind(this.hiddenPipe, [[0, hidden], [1, queries], [2, hist], [3, state]]), groups: B },
			{ pipe: scan, bind: this.bind(scan, [[0, table], [1, queries], [2, logits], [3, hist]]), groups: Math.ceil(rows / 256) },
			{ pipe: relHist, bind: this.bind(relHist, [[0, logits], [1, queries], [2, hist]]), groups: Math.ceil(rows / 1024) },
			{ pipe: this.cutoffPipe, bind: this.bind(this.cutoffPipe, [[0, queries], [1, hist]]), groups: B },
			{ pipe: filter, bind: this.bind(filter, [[0, logits], [1, hist], [2, list], [3, state]]), groups: Math.ceil(rows / 1024) },
			{ pipe: exact, bind: this.bind(exact, [[0, exactParams], [1, lo4], [2, meta], [3, hidden], [4, logits], [5, list], [6, state]]), groups: null },
			{ pipe: this.pickPipe, bind: this.bind(this.pickPipe, [[0, logits], [1, list], [2, state], [3, candV], [4, candI]]), groups: B },
		];
	}

	private getSteps(B: number): Step[] {
		const cached = this.stepsByB.get(B);
		if (cached) return cached;
		const { rows, stride, useSubgroups } = this.o;
		const scan = this.compileSync(`topk_scan_b${B}`, scanBatchRawWGSL(rows, stride, B));
		const relHist = this.compileSync(`topk_hist_b${B}`, relHistBatchWGSL(rows, stride, B));
		const filter = this.compileSync(`topk_filter_b${B}`, filterUnionRawWGSL(rows, stride, B));
		const exact = this.compileSync(`topk_exact_b${B}`, listedRowsShXWGSL("none", useSubgroups, this.useF16, B, true));
		const steps = this.buildSteps(B, scan, relHist, filter, exact);
		this.stepsByB.set(B, steps);
		return steps;
	}
}
