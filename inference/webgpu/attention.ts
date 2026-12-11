// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Decode attention for one new token over a KV cache, split across positions ("flash decoding"):
//   partial: one workgroup per (KV head, chunk of CHUNK positions). It serves every query head of that KV head
//            (grouped-query attention), so K and V are read once, and keeps an online softmax per query head.
//   combine: one 32-lane workgroup per query head merges the chunk results into the output.
// The chunk count follows the context length, so a long context spreads over many workgroups instead of
// one per head.
//
// KV cache slot (one per visit): K and V are separate u32 arrays of f16 pairs, packed as pack2x16float:
//   word (p·kvHeads + h)·64 + i holds dims 2i and 2i+1 of KV head h at slot position p, with headDim = 128.
// Position t lives at slot position t, or t mod ring for a ring buffer (local sliding-window layers only need
// `window` positions). Scores and softmax run in f32. The kernels need 32-lane subgroups (subgroupsUsable).

export const HEAD_DIM = 128;
/**
 * Default positions per partial workgroup (the chunk size travels in the params uniform). 128 with 8 subgroups
 * was fastest at Inkling shapes from 1k to 32k context (attention-bench.ts ?sweep).
 */
export const CHUNK = 128;
/**
 * Default subgroups per partial workgroup; each walks every S-th position of the chunk. The per-subgroup
 * results (S · group · 128 floats) must fit the default 16 KB of workgroup storage.
 */
const defaultSubgroups = (group: number) => (group <= 3 ? 8 : group <= 4 ? 4 : 2);

/** u32 words of one K (or V) slot holding `positions` positions. */
export const kvSlotWords = (positions: number, kvHeads: number) => positions * kvHeads * (HEAD_DIM / 2);

export interface AttentionStep {
	/** Tokens in the context including the new one (the new token sits at position seqLen − 1). */
	seqLen: number;
	/** Attend to the last `window` positions only (0 = all). */
	window: number;
	/** Slot capacity if the slot is a ring buffer (0 = position t at slot position t). */
	ring: number;
}

/** First attended position and the number of partial chunks of `chunk` positions for one step. */
export function attentionSpan(step: AttentionStep, chunk = CHUNK) {
	if (step.seqLen < 1) throw new RangeError("seqLen must be >= 1");
	if (step.ring > 0 && (step.window < 1 || step.window > step.ring)) throw new RangeError("a ring slot needs 1 <= window <= ring");
	const start = step.window > 0 ? Math.max(0, step.seqLen - step.window) : 0;
	return { start, chunks: Math.ceil((step.seqLen - start) / chunk) };
}

/** Uniform contents (32 bytes) for one step: seqLen, start, ring, chunks, kvHeads, scale, chunk size. */
export function attentionParams(step: AttentionStep, kvHeads: number, chunk = CHUNK, scale = 1 / Math.sqrt(HEAD_DIM)): ArrayBuffer {
	const { start, chunks } = attentionSpan(step, chunk);
	const buf = new ArrayBuffer(32);
	new Uint32Array(buf, 0, 5).set([step.seqLen, start, step.ring, chunks, kvHeads]);
	new Float32Array(buf, 20, 1)[0] = scale;
	new Uint32Array(buf, 24, 1)[0] = chunk;
	return buf;
}

const PARAMS = /* wgsl */ `
struct Params { seqLen: u32, start: u32, ring: u32, chunks: u32, kvHeads: u32, scale: f32, chunkSize: u32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;`;

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

/**
 * Partial pass for `group` query heads per KV head. Bindings: 0 params, 1 Q (f32, [heads·128]),
 * 2 K slot, 3 V slot, 4 partial max, 5 partial sum, 6 partial output ([heads · chunks · 128]).
 */
export function attentionPartialWGSL(group: number, subgroups = defaultSubgroups(group)): string {
	const G = range(group);
	const SUBGROUPS = subgroups;
	if (SUBGROUPS * group * 32 * 16 + SUBGROUPS * group * 8 > 16384) throw new RangeError("subgroups × group too large for 16 KB of workgroup storage");
	// Every lane of a subgroup shares `sg`, so the loop around subgroupAdd is subgroup-uniform even though
	// WGSL's analysis can't prove it.
	return /* wgsl */ `enable subgroups;
diagnostic(off, subgroup_uniformity);
${PARAMS}
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> K: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> V: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pl: array<f32>;
@group(0) @binding(6) var<storage, read_write> Po: array<vec4<f32>>;
var<workgroup> wm: array<f32, ${SUBGROUPS * group}>;
var<workgroup> wl: array<f32, ${SUBGROUPS * group}>;
var<workgroup> wo: array<vec4<f32>, ${SUBGROUPS * group * 32}>;
fn load(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }
@compute @workgroup_size(32, ${SUBGROUPS}, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let sg = lid.y;
	let h = wg.x;
	let c = wg.y;
${G.map((g) => `	let q${g} = Q[(h * ${group}u + ${g}u) * 32u + lane] * p.scale;
	var m${g} = -1e30; var l${g} = 0.0; var o${g} = vec4<f32>(0.0);`).join("\n")}
	let t0 = p.start + c * p.chunkSize;
	let t1 = min(t0 + p.chunkSize, p.seqLen);
	for (var t = t0 + sg; t < t1; t += ${SUBGROUPS}u) {
		let slotPos = select(t, t % p.ring, p.ring > 0u);
		let at = (slotPos * p.kvHeads + h) * 32u + lane;
		let k = load(K[at]);
		let v = load(V[at]);
${G.map((g) => `		{
			let s = subgroupAdd(dot(q${g}, k));
			let mNew = max(m${g}, s);
			let corr = exp(m${g} - mNew);
			let e = exp(s - mNew);
			l${g} = l${g} * corr + e;
			o${g} = o${g} * corr + e * v;
			m${g} = mNew;
		}`).join("\n")}
	}
${G.map((g) => `	wo[(${g}u * ${SUBGROUPS}u + sg) * 32u + lane] = o${g};
	if (lane == 0u) { wm[${g}u * ${SUBGROUPS}u + sg] = m${g}; wl[${g}u * ${SUBGROUPS}u + sg] = l${g}; }`).join("\n")}
	workgroupBarrier();
	// Subgroup sg merges the ${SUBGROUPS} subgroup results of query heads sg, sg + ${SUBGROUPS}, ...
	for (var g = sg; g < ${group}u; g += ${SUBGROUPS}u) {
		let base = g * ${SUBGROUPS}u;
		var M = wm[base];
		for (var i = 1u; i < ${SUBGROUPS}u; i++) { M = max(M, wm[base + i]); }
		var L = 0.0;
		var O = vec4<f32>(0.0);
		for (var i = 0u; i < ${SUBGROUPS}u; i++) {
			let w = exp(wm[base + i] - M);
			L += w * wl[base + i];
			O += w * wo[(base + i) * 32u + lane];
		}
		let row = (h * ${group}u + g) * p.chunks + c;
		Po[row * 32u + lane] = O;
		if (lane == 0u) { Pm[row] = M; Pl[row] = L; }
	}
}`;
}

/** Combine pass. Bindings: 0 params, 4 partial max, 5 partial sum, 6 partial output, 7 Out (f32, [heads·128]). */
export const ATTENTION_COMBINE_WGSL = /* wgsl */ `
${PARAMS}
@group(0) @binding(4) var<storage, read> Pm: array<f32>;
@group(0) @binding(5) var<storage, read> Pl: array<f32>;
@group(0) @binding(6) var<storage, read> Po: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> Out: array<vec4<f32>>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
	let lane = lid.x;
	let base = wg.x * p.chunks;
	var M = -1e30;
	for (var c = 0u; c < p.chunks; c++) { M = max(M, Pm[base + c]); }
	var L = 0.0;
	var O = vec4<f32>(0.0);
	for (var c = 0u; c < p.chunks; c++) {
		let w = exp(Pm[base + c] - M);
		L += w * Pl[base + c];
		O += w * Po[(base + c) * 32u + lane];
	}
	Out[wg.x * 32u + lane] = O / L;
}`;

/**
 * Writes the new token's K and V (f32, [kvHeads·128], after RoPE) into a slot at position seqLen − 1 as f16.
 * Bindings: 0 params, 1 k, 2 v, 3 K slot, 4 V slot. Dispatch ceil(kvHeads·64 / 64) workgroups.
 */
export const KV_WRITE_WGSL = /* wgsl */ `
${PARAMS}
@group(0) @binding(1) var<storage, read> k: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> v: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> K: array<u32>;
@group(0) @binding(4) var<storage, read_write> V: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
	let i = gid.x;
	if (i >= p.kvHeads * 64u) { return; }
	let t = p.seqLen - 1u;
	let slotPos = select(t, t % p.ring, p.ring > 0u);
	K[slotPos * p.kvHeads * 64u + i] = pack2x16float(k[i]);
	V[slotPos * p.kvHeads * 64u + i] = pack2x16float(v[i]);
}`;

export interface AttentionPipelines {
	group: number;
	partial: GPUComputePipeline;
	combine: GPUComputePipeline;
	kvWrite: GPUComputePipeline;
}

/** Pipelines for `group` query heads per KV head (numHeads / numKvHeads). */
export function createAttentionPipelines(device: GPUDevice, group: number, subgroups?: number): AttentionPipelines {
	if (!Number.isInteger(group) || group < 1 || group > 8) throw new RangeError("group must be 1..8 query heads per KV head");
	const make = (code: string) => device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
	return { group, partial: make(attentionPartialWGSL(group, subgroups)), combine: make(ATTENTION_COMBINE_WGSL), kvWrite: make(KV_WRITE_WGSL) };
}

/** Scratch for the partial results of `heads` query heads over at most `maxChunks` chunks. */
export function createAttentionScratch(device: GPUDevice, heads: number, maxChunks: number) {
	const make = (bytes: number) => device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE });
	return { m: make(heads * maxChunks * 4), l: make(heads * maxChunks * 4), o: make(heads * maxChunks * HEAD_DIM * 4) };
}

export interface AttentionBindings {
	params: GPUBuffer;
	q: GPUBuffer;
	kSlot: GPUBuffer;
	vSlot: GPUBuffer;
	scratch: ReturnType<typeof createAttentionScratch>;
	out: GPUBuffer;
}

/**
 * Bind groups and dispatch sizes for one attention call. `chunks` must match the params buffer
 * (attentionSpan(step).chunks); dispatching fewer chunks would drop positions.
 */
export function attentionCall(device: GPUDevice, pipes: AttentionPipelines, b: AttentionBindings, kvHeads: number, chunks: number) {
	const entries = (pipeline: GPUComputePipeline, list: [number, GPUBuffer][]) =>
		device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: list.map(([binding, buffer]) => ({ binding, resource: { buffer } })) });
	const scratch: [number, GPUBuffer][] = [[4, b.scratch.m], [5, b.scratch.l], [6, b.scratch.o]];
	const partial = entries(pipes.partial, [[0, b.params], [1, b.q], [2, b.kSlot], [3, b.vSlot], ...scratch]);
	const combine = entries(pipes.combine, [[0, b.params], ...scratch, [7, b.out]]);
	return (pass: GPUComputePassEncoder) => {
		pass.setPipeline(pipes.partial);
		pass.setBindGroup(0, partial);
		pass.dispatchWorkgroups(kvHeads, chunks);
		pass.setPipeline(pipes.combine);
		pass.setBindGroup(0, combine);
		pass.dispatchWorkgroups(kvHeads * pipes.group);
	};
}

/** CPU reference: softmax(q·K^T·scale)·V over the attended positions, with K/V given as f32 per position. */
export function referenceAttention(
	q: Float32Array, keys: Float32Array, values: Float32Array, kvHeads: number, group: number, step: AttentionStep,
	scale = 1 / Math.sqrt(HEAD_DIM),
): Float32Array {
	const { start } = attentionSpan(step);
	const heads = kvHeads * group;
	const out = new Float32Array(heads * HEAD_DIM);
	for (let qh = 0; qh < heads; qh++) {
		const h = Math.floor(qh / group);
		const scores: number[] = [];
		for (let t = start; t < step.seqLen; t++) {
			let s = 0;
			for (let d = 0; d < HEAD_DIM; d++) s += q[qh * HEAD_DIM + d]! * keys[(t * kvHeads + h) * HEAD_DIM + d]!;
			scores.push(s * scale);
		}
		const m = Math.max(...scores);
		const e = scores.map((s) => Math.exp(s - m));
		const sum = e.reduce((a, b) => a + b, 0);
		for (let i = 0; i < e.length; i++) {
			const t = start + i;
			for (let d = 0; d < HEAD_DIM; d++) out[qh * HEAD_DIM + d]! += (e[i]! / sum) * values[(t * kvHeads + h) * HEAD_DIM + d]!;
		}
	}
	return out;
}
