// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// WGSL decode kernels over Q4G64 weights (layout in q4.ts). Each kernel takes a 32-lane dot product per
// weight row; they differ in which rows they read and where the result goes (see DecodeOp):
//   xsum:          XSum[i] = Σ x[32i .. 32i+31], once per input vector (folds the affine bias out of the loop).
//   matvec:        y = W·x                      matvecAdd:  y += W·x (residual add folded in)
//   expertGateUp:  h_j = silu(Wg[e_j]·x) ⊙ (Wu[e_j]·x) for the top-k experts e_j, written side by side
//                  (gate/up as two stacks or one interleaved stack, optional softcaps, or Inkling's SiTU
//                  activation: GateUpOptions)
//   expertDown:    y += Σ_j g_j · Wd[e_j]·h_j   (each expert reads its own input h_j)
//   moe:           y = Σ_j g_j · W[e_j]·x       (one shared input; a bandwidth probe, not an FFN step)
// Expert ids and gates are read from GPU buffers, so routing needs no CPU readback. Experts with the same
// shape are stacked along rows (expert e, row n = row e·rows + n).
// A workgroup is 32 lanes × 4 row-blocks; each row-block computes R adjacent rows so one load of x feeds
// R rows. x is read through the cache (no workgroup staging), so any input width works.
// Σ_i (s·q_i + b)·x_i = s·Σ q_i·x_i + b·XSum, accumulated in f32.

export type LoadWidth = "u32" | "vec4";
export type Reduction = "subgroup" | "workgroup";

export interface MatVecVariant {
	load: LoadWidth;
	/** Rows per 32-lane row-block (1, 2 or 4). */
	rowsPerLane: 1 | 2 | 4;
	reduce: Reduction;
}

const LANES = 32;
const BLOCKS = 4;

export function rowsPerWorkgroup(v: Pick<MatVecVariant, "rowsPerLane">): number {
	return BLOCKS * v.rowsPerLane;
}

export function workgroupsFor(rows: number, v: Pick<MatVecVariant, "rowsPerLane">): number {
	return Math.ceil(rows / rowsPerWorkgroup(v));
}

const COMMON = /* wgsl */ `
struct Dims { rows: u32, vec4PerRow: u32, groupsPerRow: u32, topk: u32 }
fn dot8(w: u32, a: vec4<f32>, b: vec4<f32>) -> f32 {
	let lo = vec4<f32>(vec4<u32>(w, w >> 4u, w >> 8u, w >> 12u) & vec4<u32>(15u));
	let hi = vec4<f32>(vec4<u32>(w >> 16u, w >> 20u, w >> 24u, w >> 28u) & vec4<u32>(15u));
	return dot(lo, a) + dot(hi, b);
}`;

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

export type DecodeOp = "matvec" | "matvecAdd" | "moe" | "expertGateUp" | "expertDown";

/** Options for expertGateUp (the other ops take none). */
export interface GateUpOptions {
	/**
	 * "separate" (default): gate and up are two stacked tensors [E·inter, cols]; expert e, row n = row e·inter + n.
	 * "interleaved": one stack [E·2·inter, cols] with each expert's gate rows then its up rows (the 2.3a export);
	 * bind it as both W/SB and W2/SB2.
	 */
	layout?: "separate" | "interleaved";
	/** Softcaps: capped g = gateCap·tanh(g/gateCap), capped u = upCap·tanh(u/upCap) (0 = none). */
	gateCap?: number;
	upCap?: number;
	/**
	 * "swiglu" (default): silu(capped g) · capped u.
	 * "situ": capped g · sigmoid(g) · capped u, with the raw gate inside the sigmoid. This is the published
	 * Inkling 2 Mini activation (llama.cpp LLM_FFN_SITU: beta·tanh(g/beta)·sigmoid(g)·lb·tanh(u/lb)).
	 */
	activation?: "swiglu" | "situ";
}

/** Weight streams a kernel reads per row: [weights, scaleBias, accumulator prefix, row variable prefix]. */
const streamsOf = (op: DecodeOp) =>
	op === "expertGateUp" ? [["W", "SB", "accG", "row"], ["W2", "SB2", "accU", "rowU"]] : [["W", "SB", "acc", "row"]];

/**
 * One pass over the inputs of the rows `row0..row{R-1}` (defined by the caller), adding into the accumulators.
 * `xOff` (in vec4s) and `xsOff` select the input vector; `gate` scales each term (MoE gates).
 */
function innerLoop(v: MatVecVariant, op: DecodeOp, gate: string): string {
	const R = v.rowsPerLane;
	const streams = streamsOf(op);
	if (v.load === "vec4") {
		return /* wgsl */ `
		for (var idx = lane; idx < d.vec4PerRow; idx += ${LANES}u) {
			let xb = xOff + idx * 8u;
			let x0 = X[xb]; let x1 = X[xb + 1u]; let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
			let x4 = X[xb + 4u]; let x5 = X[xb + 5u]; let x6 = X[xb + 6u]; let x7 = X[xb + 7u];
			let xs = XSum[xsOff + idx];
			let g = idx >> 1u;
${range(R).flatMap((r) => streams.map(([w, sb, acc, row]) => /* wgsl */ `			{
				let w = ${w}[${row}${r} * d.vec4PerRow + idx];
				let sb = unpack2x16float(${sb}[${row}${r} * d.groupsPerRow + g]);
				let q = dot8(w.x, x0, x1) + dot8(w.y, x2, x3) + dot8(w.z, x4, x5) + dot8(w.w, x6, x7);
				${acc}${r} += ${gate}(sb.x * q + sb.y * xs);
			}`)).join("\n")}
		}`;
	}
	return /* wgsl */ `
		let wordsPerRow = d.vec4PerRow * 4u;
		for (var wi = lane; wi < wordsPerRow; wi += ${LANES}u) {
			let x0 = X[xOff + wi * 2u]; let x1 = X[xOff + wi * 2u + 1u];
			let xs = dot(x0, vec4<f32>(1.0)) + dot(x1, vec4<f32>(1.0));
			let g = wi >> 3u;
${range(R).flatMap((r) => streams.map(([w, sb, acc, row]) => /* wgsl */ `			{
				let sb = unpack2x16float(${sb}[${row}${r} * d.groupsPerRow + g]);
				${acc}${r} += ${gate}(sb.x * dot8(${w}[${row}${r} * wordsPerRow + wi], x0, x1) + sb.y * xs);
			}`)).join("\n")}
		}`;
}

const cap = (x: string, value = 0) => {
	// The unfused runtime supplies the cap as f32. Preserve tiny positive caps in the generated shader.
	const c = Math.fround(value);
	return c > 0 && Number.isFinite(c) ? `${c}f * tanh(clamp(${x} / ${c}f, -10.0, 10.0))` : x;
};

/** Output row outRow + r gets the reduced dot products `s` (one per stream). */
function store(op: DecodeOp, r: number, s: string[], opts: GateUpOptions): string {
	const o = `outRow + ${r}u`;
	switch (op) {
		case "matvec":
		case "moe":
			return `Y[${o}] = ${s[0]};`;
		case "matvecAdd":
		case "expertDown":
			return `Y[${o}] = Y[${o}] + ${s[0]};`;
		case "expertGateUp":
			return opts.activation === "situ"
				? `Y[${o}] = ${cap(s[0]!, opts.gateCap)} * sigmoid(${s[0]!}) * ${cap(s[1]!, opts.upCap)};`
				: `Y[${o}] = silu(${cap(s[0]!, opts.gateCap)}) * ${cap(s[1]!, opts.upCap)};`;
	}
}

/** Local-id tree. Barriers sit outside the lane test so every thread reaches them. */
function workgroupTree(v: MatVecVariant, op: DecodeOp, opts: GateUpOptions): string {
	const R = v.rowsPerLane;
	const streams = streamsOf(op);
	const slot = (i: number, r: number, ln: string) => `partial[((${i * R + r}u) * ${BLOCKS}u + block) * ${LANES}u + ${ln}]`;
	const all = (f: (i: number, r: number) => string) => range(R).flatMap((r) => streams.map((_, i) => f(i, r)));
	return /* wgsl */ `
${all((i, r) => `	${slot(i, r, "lane")} = ${streams[i]![2]}${r};`).join("\n")}
	workgroupBarrier();
	for (var stride = ${LANES / 2}u; stride > 0u; stride >>= 1u) {
		if (lane < stride) {
${all((i, r) => `			${slot(i, r, "lane")} += ${slot(i, r, "lane + stride")};`).join("\n")}
		}
		workgroupBarrier();
	}
	if (lane == 0u) {
${range(R).map((r) => `		if (outRow + ${r}u < outRows) { ${store(op, r, streams.map((_, i) => slot(i, r, "0u")), opts)} }`).join("\n")}
	}`;
}

function reduceAndStore(v: MatVecVariant, op: DecodeOp, opts: GateUpOptions): string {
	const tree = workgroupTree(v, op, opts);
	if (v.reduce !== "subgroup") return tree;
	const R = v.rowsPerLane;
	const streams = streamsOf(op);
	const fast = range(R).map((r) => /* wgsl */ `
${streams.map(([, , acc], i) => `		let s${i}_${r} = subgroupAdd(${acc}${r});`).join("\n")}
		if (lane == 0u && outRow + ${r}u < outRows) { ${store(op, r, streams.map((_, i) => `s${i}_${r}`), opts)} }`).join("");
	// fullGroups is the same for every thread when the count is not 4, and when it is 4 on a 32-wide adapter every group is full.
	return /* wgsl */ `
	if (fullGroups) {${fast}
	} else {${tree}
	}`;
}

/** `row0..row{R-1}`: this row-block's rows in the matrix that starts at row `base`; tail rows clamp their loads. */
function rowsAt(R: number, base: string): string {
	return range(R).map((r) => `let row${r} = ${base}min(outRow + ${r}u, d.rows - 1u);`).join(" ");
}

function body(v: MatVecVariant, op: DecodeOp, opts: GateUpOptions): string {
	const R = v.rowsPerLane;
	switch (op) {
		case "matvec":
		case "matvecAdd":
			return /* wgsl */ `
		let xOff = 0u; let xsOff = 0u;
		${rowsAt(R, "")}${innerLoop(v, op, "")}`;
		case "moe":
		case "expertDown":
			return /* wgsl */ `
		for (var j = 0u; j < d.topk; j++) {
			let gate = gates[j];
			${op === "expertDown" ? "let xOff = j * d.vec4PerRow * 8u; let xsOff = j * d.vec4PerRow;" : "let xOff = 0u; let xsOff = 0u;"}
			${rowsAt(R, "ids[j] * d.rows + ")}${innerLoop(v, op, "gate * ")}
		}`;
		case "expertGateUp": {
			// Output o = j·rows + n reads row n of expert ids[j]; the R rows of a block may span two experts.
			const interleaved = opts.layout === "interleaved";
			const gateRow = (r: number) => (interleaved ? `ids[o${r} / d.rows] * 2u * d.rows + o${r} % d.rows` : `ids[o${r} / d.rows] * d.rows + o${r} % d.rows`);
			return /* wgsl */ `
		let xOff = 0u; let xsOff = 0u;
${range(R).map((r) => `		let o${r} = min(outRow + ${r}u, outRows - 1u); let row${r} = ${gateRow(r)}; let rowU${r} = row${r}${interleaved ? " + d.rows" : ""};`).join("\n")}${innerLoop(v, op, "")}`;
		}
	}
}

/** Shader for one op. Bindings: 0 W, 1 SB, 2 X, 3 XSum, 4 Y, 5 Dims; experts add 6 ids (and 7 gates, or 8 W2 + 9 SB2 for the up projection). */
export function decodeWGSL(v: MatVecVariant, op: DecodeOp, opts: GateUpOptions = {}): string {
	const R = v.rowsPerLane;
	const wType = v.load === "vec4" ? "vec4<u32>" : "u32";
	const streams = streamsOf(op).length;
	const bindings = [
		`@group(0) @binding(0) var<storage, read> W: array<${wType}>;`,
		"@group(0) @binding(1) var<storage, read> SB: array<u32>;",
		"@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;",
		"@group(0) @binding(3) var<storage, read> XSum: array<f32>;",
		"@group(0) @binding(4) var<storage, read_write> Y: array<f32>;",
		"@group(0) @binding(5) var<uniform> d: Dims;",
	];
	if (op === "moe" || op === "expertDown" || op === "expertGateUp") bindings.push("@group(0) @binding(6) var<storage, read> ids: array<u32>;");
	if (op === "moe" || op === "expertDown") bindings.push("@group(0) @binding(7) var<storage, read> gates: array<f32>;");
	if (op === "expertGateUp") {
		bindings.push(`@group(0) @binding(8) var<storage, read> W2: array<${wType}>;`);
		bindings.push("@group(0) @binding(9) var<storage, read> SB2: array<u32>;");
	}
	const subgroup = v.reduce === "subgroup";
	return `${subgroup ? "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n" : ""}
${COMMON}
fn silu(g: f32) -> f32 { return g / (1.0 + exp(-g)); }
fn sigmoid(g: f32) -> f32 { return 1.0 / (1.0 + exp(-g)); }
${bindings.join("\n")}
var<workgroup> partial: array<f32, ${streams * R * BLOCKS * LANES}>;
@compute @workgroup_size(${LANES}, ${BLOCKS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${subgroup ? ", @builtin(subgroup_invocation_id) sgLane: u32, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_size) sgSize: u32, @builtin(num_subgroups) sgCount: u32" : ""}) {
	${subgroup ? `// Subgroup ids name the row only for four full 32-lane groups. Every other layout keeps local ids.
	let fullGroups = sgSize == 32u && sgCount == ${BLOCKS}u;
	let lane = select(lid.x, sgLane, fullGroups);
	let block = select(lid.y, sgId, fullGroups);` : `let lane = lid.x;
	let block = lid.y;`}
	let outRow = (wg.x * ${BLOCKS}u + block) * ${R}u;
	let outRows = ${op === "expertGateUp" ? "d.topk * d.rows" : "d.rows"};
${range(R).flatMap((r) => streamsOf(op).map(([, , acc]) => `	var ${acc}${r} = 0.0;`)).join("\n")}
	// Row-blocks past the end still join the reduction so its barriers stay uniform.
	if (outRow < outRows) {${body(v, op, opts)}
	}${reduceAndStore(v, op, opts)}
}`;
}

export const matVecWGSL = (v: MatVecVariant) => decodeWGSL(v, "matvec");
export const moeWGSL = (v: MatVecVariant) => decodeWGSL(v, "moe");

/** Rows of output a dispatch of `op` writes (pass to workgroupsFor): expertGateUp writes topk·rows. */
export function outputRows(op: DecodeOp, rows: number, topk = 0): number {
	return op === "expertGateUp" ? topk * rows : rows;
}

export const XSUM_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> XSum: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	if (gid.x >= arrayLength(&XSum)) { return; }
	var s = 0.0;
	for (var i = 0u; i < 8u; i++) { s += dot(X[gid.x * 8u + i], vec4<f32>(1.0)); }
	XSum[gid.x] = s;
}`;

/** Subgroup reductions assume exactly 32 lanes per subgroup (Apple, NVIDIA, most Intel); else use "workgroup". */
export function subgroupsUsable(device: GPUDevice, info?: GPUAdapterInfo): boolean {
	if (!device.features.has("subgroups")) return false;
	const sizes = info as { subgroupMinSize?: number; subgroupMaxSize?: number } | undefined;
	return sizes?.subgroupMinSize === LANES && sizes?.subgroupMaxSize === LANES;
}

/** Explicit layout so every variant shares one binding scheme (the u32 variant computes its own x sums). */
function decodeLayout(device: GPUDevice, op: DecodeOp): GPUPipelineLayout {
	const ro = { type: "read-only-storage" } as const;
	const entry = (binding: number, buffer: GPUBufferBindingLayout): GPUBindGroupLayoutEntry => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer });
	const entries = [entry(0, ro), entry(1, ro), entry(2, ro), entry(3, ro), entry(4, { type: "storage" }), entry(5, { type: "uniform" })];
	if (op !== "matvec" && op !== "matvecAdd") entries.push(entry(6, ro)); // ids
	if (op === "moe" || op === "expertDown") entries.push(entry(7, ro)); // gates
	if (op === "expertGateUp") entries.push(entry(8, ro), entry(9, ro)); // up weights + scaleBias
	return device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries })] });
}

function pipeline(device: GPUDevice, code: string, layout: GPUPipelineLayout | "auto"): GPUComputePipeline {
	return device.createComputePipeline({ layout, compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
}

export function createDecodePipeline(device: GPUDevice, v: MatVecVariant, op: DecodeOp, opts: GateUpOptions = {}): GPUComputePipeline {
	// Older browsers can run the other subgroup kernels without the subgroup_id built-in.
	if (v.reduce === "subgroup" && (!device.features.has("subgroups") ||
		!globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("subgroup_id"))) {
		v = { ...v, reduce: "workgroup" };
	}
	return pipeline(device, decodeWGSL(v, op, opts), decodeLayout(device, op));
}
export const createMatVecPipeline = (device: GPUDevice, v: MatVecVariant) => createDecodePipeline(device, v, "matvec");
export const createMoEPipeline = (device: GPUDevice, v: MatVecVariant) => createDecodePipeline(device, v, "moe");
export const createXSumPipeline = (device: GPUDevice) => pipeline(device, XSUM_WGSL, "auto");

/** Uniform contents for a rows × cols matrix (cols % 64 === 0; for expert ops, the shape of one expert) and top-k. */
export function dims(rows: number, cols: number, topk = 0): Uint32Array {
	if (cols % 64 !== 0) throw new RangeError("cols must be a multiple of 64");
	return new Uint32Array([rows, cols / 32, cols / 64, topk]);
}
