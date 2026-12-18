// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Two independent Inkling 2 Mini decode rows. The caller has already replayed the
// partial fork page and supplied the exact convolution and sliding state in each
// lane. Only complete global PosBlock8 pages before sharedPrefix are shared.
// Uses the CHUNK split and reduction order of ordinary single-token decode.

import {
	D_REL,
	HEAD_DIM,
	REL_EXTENT,
	SLIDING_WINDOW,
	inklingLogScaleTau,
	type InklingAttentionBindings,
	type InklingPrepBindings,
} from "../webgpu/inkling-attention.ts";
import {
	KV35_DATA_WORDS_PER_SLOT,
	KV35_POS_BLOCK,
	kv35SubgroupsSupported,
	kvCombinedMetaWordsKv35,
	kvCombinedWordsKv35,
} from "./inkling-hadamard-kv35.ts";
import {
	KV35_MULTI_MAX_TOKENS,
	inklingAttentionCombineKv35MultiWGSL,
	inklingAttentionPartialKv35MultiWGSL,
	inklingAttnPrepKv35MultiWGSL,
	kv35MultiAttnParams,
	kv35MultiAttnParamsBytes,
	kv35MultiPrepParams,
	kv35MultiScratchSizes,
} from "./inkling-kv35-multi.ts";

const H = 24;
const KV = 8;
const Q = H * HEAD_DIM;
const R = H * D_REL;
const INPUT = Q + 2 * KV * HEAD_DIM + R;
const GROUP = H / KV;
export const kv35PairPrepBytes = 48 + 16 * KV35_MULTI_MAX_TOKENS;

export interface InklingKv35PairStep {
	/** Global storage is [publicSlots, privateSlots] in each of the two existing KV buffers. */
	readonly publicSlots: number;
	readonly privateSlots: number;
	/** Complete global pages in [0, sharedPrefix) are read-only for both streams. */
	readonly sharedPrefix: number;
	/** Absolute, zero-based position of the next write on each stream. */
	readonly publicPosition: number;
	readonly privatePosition: number;
}

/** Make once per step for all global visits and once for all sliding visits. */
export function kv35PairParams(step: InklingKv35PairStep, sliding: boolean) {
	const { publicSlots, privateSlots, sharedPrefix, publicPosition, privatePosition } = step;
	if (
		typeof sliding !== "boolean" ||
		![publicSlots, privateSlots, sharedPrefix].every(n => Number.isSafeInteger(n) && n % KV35_POS_BLOCK === 0) ||
		publicSlots <= 0 || privateSlots <= 0 || sharedPrefix < 0 ||
		(publicSlots + privateSlots) * KV * KV35_DATA_WORDS_PER_SLOT > 0x100000000
	) throw new RangeError("invalid KV35 page layout");
	if (
		!Number.isSafeInteger(publicPosition) || !Number.isSafeInteger(privatePosition) ||
		publicPosition < sharedPrefix || publicPosition >= publicSlots ||
		privatePosition < sharedPrefix || privatePosition >= sharedPrefix + privateSlots
	) throw new RangeError("KV35 write outside its own tail");

	const ring = sliding ? SLIDING_WINDOW : 0;
	const shift = sliding ? ring : publicSlots - sharedPrefix;
	const positions = [publicPosition, privatePosition];
	// Prep needs a physical destination, but tau must always use the logical position.
	const prep = kv35MultiPrepParams(
		positions.map((t, i) => ({
			numHeads: H, kvHeads: KV, ring: 0, logScaling: false,
			position: (ring ? t % ring : t) + i * shift,
		})),
		{ inStride: INPUT, qStride: Q, rStride: R },
	);
	const tau = new Float32Array(prep, 48); // tok[i].y, after the 12-word multi-prep header
	positions.forEach((t, i) => { tau[i * 4 + 1] = inklingLogScaleTau(t, !sliding); });

	// The multi-query helper checks a single shared ring. Compute the two logical
	// spans first, then supply the separate rings to the address calculation.
	const { params: attn, maxChunks } = kv35MultiAttnParams(
		positions.map(t => ({ seqLen: t + 1, window: ring, ring: 0, relExtent: REL_EXTENT })),
		{ kvHeads: KV, numHeads: H, qStride: Q, rStride: R, outStride: Q, gateStride: Q },
	);
	const header = new Uint32Array(attn, 0, 16);
	header[5] = ring;
	header[14] = sliding ? 0 : sharedPrefix; // _p1
	header[15] = shift; // _p2
	return { prep, attn, maxChunks, slots: sliding ? 2 * ring : publicSlots + privateSlots };
}

/** Keep all arithmetic from the multi kernel. Change only addresses. */
export function inklingAttentionPartialKv35PairWGSL(useSubgroups = true): string {
	let source = inklingAttentionPartialKv35MultiWGSL(GROUP, undefined, useSubgroups);
	const specialize = (before: string, after: string, count: number) => {
		const parts = source.split(before);
		if (parts.length !== count + 1) throw new Error("KV35 pair source changed at " + before);
		source = parts.join(after);
	};
	specialize(
		"let sp = select(t, t % p.ring, p.ring > 0u);",
		"let sp = select(t, t % max(p.ring, 1u), p.ring > 0u) + select(0u, p._p2, tq == 1u && t >= p._p1);",
		2,
	);
	// WGSL select evaluates both arguments. Even unused reads must stay within the lane.
	specialize("* 16u + lane] * LOG2E", "* 16u + (lane & 15u)] * LOG2E", GROUP);
	specialize("RelTable[dist * 16u + lane]", "RelTable[min(dist, p.relExtent - 1u) * 16u + (lane & 15u)]", 1);
	return source;
}

export function createInklingKv35PairPipelines(device: GPUDevice, useSubgroups = true) {
	const sg = useSubgroups && kv35SubgroupsSupported(device);
	const make = (label: string, code: string) => device.createComputePipeline({
		label, layout: "auto", compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
	});
	return {
		prep: make("kv35_pair_prep", inklingAttnPrepKv35MultiWGSL(sg)),
		partial: make("kv35_pair_partial", inklingAttentionPartialKv35PairWGSL(sg)),
		combine: make("kv35_pair_combine", inklingAttentionCombineKv35MultiWGSL(sg)),
	};
}

type PairBindings = Omit<InklingAttentionBindings, "params"> & Pick<InklingPrepBindings, "inAct" | "scales"> & {
	prepParams: GPUBuffer;
	attnParams: GPUBuffer;
};

/**
 * Bind once per visit. Input [Q,K,V,R], gate, sinks, Q, R and output each have two
 * tightly packed rows, public first. Scales and relative bias weights are shared.
 * Upload the matching prep and attn uniforms before submission, once per ring kind.
 * Use distinct uniforms for steps queued together. No GPU allocations per step.
 */
export function inklingKv35PairEncoder(
	device: GPUDevice,
	pipes: ReturnType<typeof createInklingKv35PairPipelines>,
	b: PairBindings,
) {
	const { m, l, o } = b.scratch;
	const check = (v: GPUBuffer | GPUBufferBinding, min: number) => {
		const available = "buffer" in v ? v.size ?? v.buffer.size - (v.offset ?? 0) : v.size;
		if (available < min) throw new RangeError("undersized KV35 pair binding");
	};
	const writable = [b.q, b.r, b.slotA, b.slotB, m, l, o, b.out];
	const unique = new Set(writable);
	const inputs = [b.inAct, b.scales, b.relTable, b.gate, b.sinks, b.prepParams, b.attnParams];
	if (
		b.prepParams === b.attnParams || unique.size !== writable.length ||
		inputs.some(v => unique.has("buffer" in v ? v.buffer : v))
	) throw new RangeError("aliased KV35 pair storage");
	check(b.prepParams, kv35PairPrepBytes);
	check(b.attnParams, kv35MultiAttnParamsBytes);
	check(b.inAct, 2 * INPUT * 4);
	check(b.scales, (Q + R) * 4);
	check(b.q, 2 * Q * 4);
	check(b.r, 2 * R * 4);
	check(b.gate, 2 * Q * 4);
	check(b.sinks, 2 * H * 4);
	check(b.out, 2 * Q * 4);
	check(b.relTable, REL_EXTENT * D_REL * 4);
	const bind = (pipe: GPUComputePipeline, entries: [number, GPUBuffer | GPUBufferBinding][]) =>
		device.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: entries.map(([binding, v]) => ({ binding, resource: "buffer" in v ? v : { buffer: v } })),
		});
	const prep = bind(pipes.prep, [
		[0, b.prepParams], [1, b.inAct], [2, b.scales], [3, b.q], [4, b.r], [5, b.slotA], [6, b.slotB],
	]);
	const partial = bind(pipes.partial, [
		[0, b.attnParams], [1, b.q], [2, b.slotA], [3, b.slotB], [4, m], [5, l], [6, o], [7, b.r], [8, b.relTable],
	]);
	const combine = bind(pipes.combine, [
		[0, b.attnParams], [4, m], [5, l], [6, o], [7, b.out], [8, b.sinks], [9, b.gate],
	]);
	return (pass: GPUComputePassEncoder, step: ReturnType<typeof kv35PairParams>) => {
		const { maxChunks, slots } = step;
		const { pmBytes, poBytes } = kv35MultiScratchSizes(2, H, maxChunks);
		check(m, pmBytes);
		check(l, pmBytes);
		check(o, poBytes);
		check(b.slotA, kvCombinedWordsKv35(slots, KV) * 4);
		check(b.slotB, kvCombinedMetaWordsKv35(slots, KV) * 4);
		pass.setPipeline(pipes.prep);
		pass.setBindGroup(0, prep);
		pass.dispatchWorkgroups(2 * H + KV, 2);
		pass.setPipeline(pipes.partial);
		pass.setBindGroup(0, partial);
		pass.dispatchWorkgroups(KV, maxChunks, 2);
		pass.setPipeline(pipes.combine);
		pass.setBindGroup(0, combine);
		pass.dispatchWorkgroups(H, 2);
	};
}
