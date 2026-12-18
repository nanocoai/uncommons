// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Inkling 2 Mini decode from normalized Q/K/V inputs through WO. One set of
// Q3A planes, two histories. Public row first. The caller owns all state.

import { q3DenseBufferSizes, q3aKRowParams, q3aKRowWGSL, q3aKRowWorkgroups } from "../quant/inkling-dense-q3.ts";
import { DYNAMIC_SCONV_INV_SCALE, STATIC_SCONV_INV_SCALE } from "../webgpu/inkling-prefill.ts";
import { kv35SubgroupsSupported } from "./inkling-hadamard-kv35.ts";
import { createInklingKv35PairPipelines, inklingKv35PairEncoder } from "./inkling-kv35-pair.ts";

const WIDTH = 2304;
const Q = 3072;
const INPUT = 5504; // Q, K, V, R
const FUSED = 8600; // K, V, Q, gate, R, sinks
const STRIDE = FUSED + 64; // optional two 8-head, 4-tap adjustments
const GATE = 2 * INPUT;
const SINKS = GATE + 2 * Q;

// Keep each static branch's vec2 load, sum order and typed scale from the
// engine's single-row packer. A scalar load plus a K/V select drifts on Metal.
function staticBranch(kind: "K" | "V") {
	const start = kind === "K" ? Q : Q + 1024;
	return /* wgsl */ `if (i < ${start + 1024}u) {
		let c = i - ${start}u;
		let s = id.y * 3072u + c;
		let s0 = ${kind}S[s];
		let s1 = ${kind}S[1024u + s];
		let s2 = ${kind}S[2048u + s];
		let x = Proj[p + ${start - Q}u + c];
		let wp = ${kind}W[c];
		let w0 = bitcast<f32>(wp.x << 16u);
		let w1 = bitcast<f32>(wp.x & 0xffff0000u);
		let w2 = bitcast<f32>(wp.y << 16u);
		let w3 = bitcast<f32>(wp.y & 0xffff0000u);
		${kind}S[s] = s1;
		${kind}S[1024u + s] = s2;
		${kind}S[2048u + s] = x;
		Prep[y + i] = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * x + x) * INV_SCALE;
		return;
	}`;
}

// Global visits store the taps in time order and add one adjustment per head.
const dynamicPack = /* wgsl */ `
	let v = i >= 4096u;
	let c = i & 1023u;
	let s = id.y * 3072u + c;
	let x = Proj[p + i - 3072u];
	var s0: f32; var s1: f32; var s2: f32;
	if (v) {
		s0 = VS[s]; s1 = VS[s + 1024u]; s2 = VS[s + 2048u];
		VS[s] = s1; VS[s + 1024u] = s2; VS[s + 2048u] = x;
	} else {
		s0 = KS[s]; s1 = KS[s + 1024u]; s2 = KS[s + 2048u];
		KS[s] = s1; KS[s + 1024u] = s2; KS[s + 2048u] = x;
	}
	let a = p + 8600u + select(0u, 32u, v) + (c / 128u) * 4u;
	${[0, 1, 2, 3].map(t => `let w${t} = weight(v, c, ${t}u) + Proj[a + ${t}u];`).join("\n\t")}
	Prep[y + i] = (w0 * x + w1 * s2 + w2 * s1 + w3 * s0 + x) * ${DYNAMIC_SCONV_INV_SCALE};`;

function packWGSL(dynamic: boolean) {
	const taps = dynamic ? "u32" : "vec2<u32>";
	return /* wgsl */ `
@group(0) @binding(0) var<storage, read> Proj: array<f32>;
@group(0) @binding(1) var<storage, read> KW: array<${taps}>;
@group(0) @binding(2) var<storage, read> VW: array<${taps}>;
@group(0) @binding(3) var<storage, read_write> KS: array<f32>;
@group(0) @binding(4) var<storage, read_write> VS: array<f32>;
@group(0) @binding(5) var<storage, read_write> Prep: array<f32>;

${dynamic ? `fn weight(v: bool, c: u32, tap: u32) -> f32 {
	let i = tap * 1024u + c;
	var word: u32;
	if (v) { word = VW[i >> 1u]; } else { word = KW[i >> 1u]; }
	return bitcast<f32>(select(word << 16u, word & 0xffff0000u, (i & 1u) != 0u));
}` : `const INV_SCALE: f32 = ${STATIC_SCONV_INV_SCALE};`}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
	let i = id.x;
	let p = id.y * ${STRIDE}u;
	let y = id.y * ${INPUT}u;
	if (i >= ${FUSED}u) { return; }
	if (i < 3072u) { Prep[y + i] = Proj[p + 2048u + i]; return; }
	if (i >= 8576u) {
		Prep[${SINKS}u + id.y * 24u + i - 8576u] = Proj[p + i];
		return;
	}
	if (i >= 5504u) {
		Prep[${GATE}u + id.y * 3072u + i - 5504u] = Proj[p + 5120u + i - 5504u];
		return;
	}
	if (i >= 5120u) { Prep[y + i] = Proj[p + 8192u + i - 5120u]; return; }
	${dynamic ? dynamicPack : `${staticBranch("K")}\n\t${staticBranch("V")}`}
}`;
}

type Binding = GPUBuffer | GPUBufferBinding;
/** Existing Q3A planes in lo2, hi1, meta order. */
type Planes = readonly [Binding, Binding, Binding];

type PairWeights = {
	fused: Planes;
	wo: Planes;
	kConv: Binding;
	vConv: Binding;
} & (
	| { mode: "shared" | "message" }
	| { mode: "global"; kDyn: Planes; vDyn: Planes }
);

type PairBuffers = Omit<Parameters<typeof inklingKv35PairEncoder>[2], "gate" | "sinks"> & {
	/** Two normalized [Q,K,V] inputs. Shared sliding uses just Q in each. */
	qkv: GPUBuffer;
	/** Two rows of 8664 f32. The final 64 values per row are only used by global visits. */
	projected: GPUBuffer;
	/** Each state is [2,3,1024] f32, initially the two separate histories. */
	kState: GPUBuffer;
	vState: GPUBuffer;
	/** Two output rows of 2304 f32. */
	result: GPUBuffer;
};

/** Build once per device. All layers share these pipelines and immutable uniforms. */
export function createInklingQ3aPairPipelines(device: GPUDevice) {
	if (!kv35SubgroupsSupported(device)) throw new Error("Q3A paired decode requires subgroups and subgroup_id");
	const make = (label: string, code: string) => device.createComputePipeline({
		label, layout: "auto", compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
	});
	const owned: GPUBuffer[] = [];
	const plan = (rows: number, cols: number, opts: Parameters<typeof q3aKRowParams>[3]) => {
		const bytes = q3aKRowParams(rows, cols, 2, opts);
		const params = device.createBuffer({ size: bytes.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
		owned.push(params);
		device.queue.writeBuffer(params, 0, bytes);
		return { rows, cols, params, grid: q3aKRowWorkgroups(rows, 2, 2) };
	};
	const stride = { xTokenStride: 3 * WIDTH, yTokenStride: STRIDE };
	const dynamic = (slot: number) => plan(32, WIDTH, {
		...stride, outOffset: FUSED + 32 * (slot - 1),
		inputSplit: { split0: 0, split1: 0, slots: [slot, slot, slot] },
	});
	return {
		matvec: make("q3a_pair", q3aKRowWGSL(2)),
		slidingPack: make("q3a_pair_sliding", packWGSL(false)),
		globalPack: make("q3a_pair_global", packWGSL(true)),
		kv: createInklingKv35PairPipelines(device),
		shared: plan(FUSED, WIDTH, stride),
		separate: plan(FUSED, WIDTH, { ...stride, inputSplit: { split0: 1024, split1: 2048, slots: [1, 2, 0] } }),
		kDyn: dynamic(1),
		vDyn: dynamic(2),
		wo: plan(WIDTH, Q, { xTokenStride: Q, yTokenStride: WIDTH }),
		destroy() { for (const b of owned) b.destroy(); },
	};
}

/**
 * Bind once per visit. inAct holds two [Q,K,V,R] rows, then both gates and
 * both sink rows (17200 f32). Supply kv35PairParams(step, mode !== "global")
 * and upload its two uniforms just as for inklingKv35PairEncoder.
 */
export function inklingQ3aPairEncoder(
	device: GPUDevice,
	pipes: ReturnType<typeof createInklingQ3aPairPipelines>,
	w: PairWeights,
	b: PairBuffers,
) {
	if (w.mode !== "shared" && w.mode !== "message" && w.mode !== "global") throw new RangeError("invalid Q3A pair mode");
	const writable = [
		b.projected, b.kState, b.vState, b.inAct, b.result, b.q, b.r, b.slotA, b.slotB, b.out,
		b.scratch.m, b.scratch.l, b.scratch.o,
	];
	const unique = new Set(writable);
	const check = (v: Binding, min: number, input = false) => {
		const buffer = "buffer" in v ? v.buffer : v;
		const offset = "buffer" in v ? v.offset ?? 0 : 0;
		const available = v.size ?? buffer.size - offset;
		if (input && unique.has(buffer)) throw new RangeError("aliased Q3A pair input");
		if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(available) || available < min || available + offset > buffer.size) throw new RangeError("undersized Q3A pair buffer");
	};
	if (unique.size !== writable.length) throw new RangeError("aliased Q3A pair outputs");
	check(b.qkv, 2 * 3 * WIDTH * 4, true);
	check(b.projected, 2 * STRIDE * 4);
	check(b.kState, 2 * 3072 * 4);
	check(b.vState, 2 * 3072 * 4);
	check(b.inAct, (SINKS + 2 * 24) * 4);
	check(b.result, 2 * WIDTH * 4);
	check(w.kConv, 4096 * 2, true);
	check(w.vConv, 4096 * 2, true);
	for (const v of [b.scales, b.relTable, b.prepParams, b.attnParams]) check(v, 0, true);

	const op = (pipe: GPUComputePipeline, views: Binding[], grid: [number, number]) => {
		const group = device.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: views.map((v, binding) => ({ binding, resource: "buffer" in v ? v : { buffer: v } })),
		});
		return (pass: GPUComputePassEncoder) => {
			pass.setPipeline(pipe);
			pass.setBindGroup(0, group);
			pass.dispatchWorkgroups(grid[0], grid[1]);
		};
	};
	const mv = (plan: typeof pipes.shared, planes: Planes, x = b.qkv, y = b.projected) => {
		const size = q3DenseBufferSizes("q3a", plan.rows, plan.cols);
		check(planes[0], size.lo2Bytes, true);
		check(planes[1], size.hi1Bytes, true);
		check(planes[2], size.metaBytes, true);
		return op(pipes.matvec, [plan.params, ...planes, x, y], plan.grid);
	};
	const project = mv(w.mode === "shared" ? pipes.shared : pipes.separate, w.fused);
	const dynamic = w.mode === "global" ? [mv(pipes.kDyn, w.kDyn), mv(pipes.vDyn, w.vDyn)] : [];
	const pack = op(w.mode === "global" ? pipes.globalPack : pipes.slidingPack,
		[b.projected, w.kConv, w.vConv, b.kState, b.vState, b.inAct], [Math.ceil(FUSED / 64), 2]);
	const attend = inklingKv35PairEncoder(device, pipes.kv, {
		...b, gate: { buffer: b.inAct, offset: GATE * 4, size: 2 * Q * 4 },
		sinks: { buffer: b.inAct, offset: SINKS * 4, size: 2 * 24 * 4 },
	});
	const output = mv(pipes.wo, w.wo, b.out, b.result);
	return (pass: GPUComputePassEncoder, step: Parameters<typeof attend>[1]) => {
		project(pass);
		for (const apply of dynamic) apply(pass);
		pack(pass);
		attend(pass, step);
		output(pass);
	};
}
