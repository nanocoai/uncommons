// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
// Opt-in Q3A/Q25 paired voice decoding. This module is loaded only by createVoiceFork.
import type { InklingVoiceForkResources, InklingGpuStepResult } from "./inkling-real-engine.ts";
import { buildVisitSchedule, INKLING_2_MINI_PUBLISHED_CONFIG } from "./inkling-real-types.ts";
import { kv35SubgroupsSupported } from "../kv/inkling-hadamard-kv35.ts";
import { createInklingKv35Fork } from "../kv/inkling-kv35-fork.ts";
import { createInklingQ3aPairPipelines, inklingQ3aPairEncoder } from "../kv/inkling-q3a-pair.ts";
import { kv35PairParams, kv35PairPrepBytes } from "../kv/inkling-kv35-pair.ts";
import { kv35MultiAttnParamsBytes, kv35MultiScratchSizes } from "../kv/inkling-kv35-multi.ts";
import { msgGatePostNormVec4Workgroups } from "../webgpu/inkling-fused-visit-ops.ts";
import { routerLogitsBf16WGSL } from "../webgpu/inkling-loop-router.ts";
import { createQ25StreamingPipelines, q25StreamingTile2WGSL } from "../quant/inkling-q25-streaming-moe.ts";
import { createQ25KStepPipelines } from "../quant/inkling-mixed-moe-quant.ts";
import { kstepPlanUniform } from "../webgpu/nvfp4-kstep-moe.ts";
import { reduceTokensUniform, REDUCE_TOKENS_WGSL } from "../webgpu/nvfp4-grouped-moe.ts";

export interface InklingVoiceForkPoint {
	readonly epochId: number;
	readonly compactionGeneration: number;
	readonly kind: "think" | "tool_lookup_speculative" | "tool_lookup" | "tool_action";
	/** Position just after a committed media boundary. */
	readonly forkPos: number;
}
export interface InklingVoiceForkHandle extends InklingVoiceForkPoint {
	readonly forkId: string;
	readonly forkPageIdx: number;
	readonly exactTrackSeqlen: number;
	readonly encodedTrackSeqlen: number;
	readonly offsetDropped: number;
	readonly copiedGlobalKvBytes: number;
	readonly snapshottedSlidingRings: number;
	readonly snapshottedShortConvs: number;
	readonly privateCursor: number;
	readonly active: boolean;
}
export interface InklingVoiceForkOptions {
	readonly capacity: number;
	/** Read only the live public clock, including after asynchronous work. */
	clock(): { epochId: number; compactionGeneration: number; atMediaBoundary: boolean };
	/** Optional scheduling hook after a route readback. The callback never receives the chosen experts. */
	onRead?(visit: number): void;
}
export interface InklingVoiceFork {
	forkPublic(point: InklingVoiceForkPoint, signal?: AbortSignal): Promise<InklingVoiceForkHandle>;
	/** Only main.taps.get(48) may enter speech. Neither row aliases the other. */
	stepParallelB2(
		handle: InklingVoiceForkHandle,
		publicRow: number | Float32Array,
		privateToken: number,
		options?: { signal?: AbortSignal; readLogits?: boolean },
	): Promise<{ main: InklingGpuStepResult; branch: InklingGpuStepResult }>;
	/** Synchronous invalidation. An in-flight step rejects and retains all earlier public commits. */
	discardFork(handle: InklingVoiceForkHandle): void;
	/** Await before reusing the underlying engine. */
	drained(): Promise<void>;
	accounting(): {
		started: number;
		committed: number;
		headPasses: number;
		publicSaveBytes: number;
		discarded: number;
		extraBuffers: number;
	};
	destroy(): Promise<void>;
}

type Binding = GPUBuffer | GPUBufferBinding;
type PassOp = (pass: GPUComputePassEncoder) => void;
type Fork = ReturnType<ReturnType<typeof createInklingKv35Fork>["begin"]>;
type PairWeights = Parameters<typeof inklingQ3aPairEncoder>[2];
type Layer = InklingVoiceForkResources["layers"][number];

function check(condition: unknown, message: string): asserts condition {
	if (!condition) throw new Error("Inkling voice fork: " + message);
}
function requireValue<T>(value: T | null | undefined, what: string): T {
	check(value != null, "missing " + what);
	return value;
}
// Widths used by the paired attention and routed expert pipelines.
const F = 2304,
	K = 8,
	Q = 3072,
	T = 8,
	E = 128,
	N = 48,
	H = 24;
const part = (buffer: GPUBuffer, i: number, words: number): GPUBufferBinding => ({ buffer, offset: i * words * 4, size: words * 4 });
const join = (p: GPUComputePassEncoder, v: readonly PassOp[]) => {
	for (const op of v) op(p);
};
const copy = (enc: GPUCommandEncoder, src: GPUBuffer, dst: GPUBuffer, bytes = F * 4, offset = 0) =>
	enc.copyBufferToBuffer(src, 0, dst, offset, bytes);
const lanes = [0, 1] as const;

export function createInklingRealVoiceFork(
	e: InklingVoiceForkResources,
	{ clock, capacity, onRead }: InklingVoiceForkOptions,
): InklingVoiceFork {
	e.assertIdle();
	check(
		Number.isSafeInteger(capacity) &&
			capacity > 0 &&
			Math.ceil(capacity / 8) * 16 <= e.maxGlobalPositions &&
			typeof clock === "function" &&
			(!onRead || typeof onRead === "function"),
		"configuration",
	);
	const d = e.device,
		cfg = e.config,
		I = cfg.intermediateSize,
		R = cfg.gateRank;
	const fp = requireValue(e.fusedVisitPipes, "fused visit kernels");
	const bounded = requireValue(e.boundedExperts, "bounded experts");
	const fused = requireValue(e.fusedAttnProjection, "fused attention");
	const stages = requireValue(e.q25Moe, "Q25 stages");
	const uploader = requireValue(e.cpuEmbedUploader, "CPU embedding");
	check(uploader.table.spec.dtype === "bf16", "BF16 CPU embedding required");
	const table = uploader.table;
	const normBlocks = requireValue(e.normBlocksBuf, "norm blocks");
	const V = cfg.unpaddedVocabSize,
		head = e.quantizedProjections.get(e.unembedWeight);
	check(head?.weights.length === 2 && e.q4HeadRows && !e.headPreview && !e.sampling, "expected greedy Q4 head");
	check(
		e.useFusedVisitOps && e.fusedAttnProjections && e.q3Kernel === "stream" && e.kvFormat === "kv35_hadamard",
		"unsupported engine",
	);
	check(
		!e.q25DownL2 && !e.q25Compact19 && !e.q25Compact20 && !e.hasColdProgressiveExperts && e.hasBoundedExperts,
		"unsupported experts",
	);
	check(
		cfg.hiddenSize === F &&
			cfg.nRoutedExperts === E &&
			cfg.numExpertsPerTok === T &&
			cfg.numAttentionHeads === H &&
			cfg.numKeyValueHeads === K &&
			cfg.slidingWindowSize === 1024 &&
			e.schedule.length === N,
		"schedule",
	);
	check(kv35SubgroupsSupported(d) && e.messageGateDownPolicy === "stored_bf16", "unsupported adapter or message gate");
	check(
		cfg.headDim === 128 &&
			cfg.dRel === 16 &&
			cfg.sconvKernelSize === 4 &&
			cfg.numHiddenLayers === 24 &&
			cfg.loopStart === 6 &&
			cfg.loopEnd === 18 &&
			cfg.numPasses === 3 &&
			cfg.nLayersPerAttnResBlock === 6 &&
			cfg.attnResNormalizeValues,
		"incompatible visit layout",
	);
	const expected = buildVisitSchedule(INKLING_2_MINI_PUBLISHED_CONFIG);
	for (const [i, s] of e.schedule.entries()) {
		const t = expected[i];
		check(
			s.visit === i &&
				s.cacheIdx === t.cacheIdx &&
				s.layerIdx === t.layerIdx &&
				s.isSliding === t.isSliding &&
				s.isBoundary === t.isBoundary &&
				s.passIdx === t.passIdx &&
				s.loopOffset === t.loopOffset,
			"cache layout at " + i,
		);
	}
	const reg = e.regDepthMixTail,
		batched = e.batchedDepthMixTail;
	function compatible() {
		check(
			e.fusedAttnProjections &&
				e.useFusedVisitOps &&
				e.regDepthMixTail === reg &&
				e.batchedDepthMixTail === batched &&
				!e.headPreview &&
				!e.sampling,
			"decoder settings changed",
		);
	}
	function planes(source: Layer["wo"] | undefined): PairWeights["wo"] {
		const a = e.quantizedProjections.get(requireValue(source, "projection"))?.weights;
		check(a?.length === 3, "Q3A planes");
		return [a[0], a[1], a[2]];
	}
	// A sliding layer uses shared attention on its first pass and message
	// attention on subsequent passes. Its weights are the same in both cases.
	const dense = e.schedule.map(({ layerIdx: i, loopOffset }): PairWeights => {
		const l = e.layers[i];
		check(l.expertFormat === "q25" && l.q25W13 && l.q25W2 && bounded.layerCapacity(i) >= 2 * T, "expert capacity at layer " + i);
		const a = fused.weightsByLayer.get(l);
		check(a?.length === 3, "fused attention weights");
		const shared: Pick<PairWeights, "fused" | "wo"> = { fused: [a[0], a[1], a[2]], wo: planes(l.wo) };
		if (l.isSliding)
			return {
				...shared,
				mode: loopOffset >= 0 ? "message" : "shared",
				kConv: requireValue(l.kSconvStatic, "K convolution"),
				vConv: requireValue(l.vSconvStatic, "V convolution"),
			};
		return {
			...shared,
			mode: "global",
			kDyn: planes(l.kDynProj),
			vDyn: planes(l.vDynProj),
			kConv: requireValue(l.kDynStaticW, "K static"),
			vConv: requireValue(l.vDynStaticW, "V static"),
		};
	});
	const all: GPUBuffer[] = [];
	const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
	const make = (words: number, usage: GPUBufferUsageFlags = storage) => {
		const b = d.createBuffer({ size: words * 4, usage });
		all.push(b);
		return b;
	};
	const uniform = (x: number | ArrayBuffer | Uint32Array<ArrayBuffer>) => {
		const b = make(typeof x === "number" ? x / 4 : x.byteLength / 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
		if (typeof x !== "number") d.queue.writeBuffer(b, 0, x);
		return b;
	};
	const read = (n: number) => make(n, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
	const pipe = (label: string, code: string) =>
		d.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: d.createShaderModule({ label, code }), entryPoint: "main" },
		});
	const call = (pipe: GPUComputePipeline, views: Binding[], ...groups: [number, number?, number?] | [GPUBuffer]): PassOp => {
		const bg = d.createBindGroup({
			layout: pipe.getBindGroupLayout(0),
			entries: views.map((v, binding) => ({ binding, resource: "buffer" in v ? v : { buffer: v } })),
		});
		return (pass) => {
			pass.setPipeline(pipe);
			pass.setBindGroup(0, bg);
			if (typeof groups[0] === "number") pass.dispatchWorkgroups(groups[0], groups[1], groups[2]);
			else pass.dispatchWorkgroupsIndirect(groups[0], 0);
		};
	};
	const fork = createInklingKv35Fork(d);
	let attentionPipes: ReturnType<typeof createInklingQ3aPairPipelines> | undefined;
	function free() {
		fork.destroy();
		attentionPipes?.destroy();
		for (const b of all.splice(0)) b.destroy();
	}
	try {
		const attn = (attentionPipes = createInklingQ3aPairPipelines(d));
		const tail =
			(e.regDepthMixTail ? fp.depthMixConvTailMultiQReg : null) ??
			(e.batchedDepthMixTail ? fp.depthMixConvTailMultiQBatched : null) ??
			fp.depthMixConvTailMultiQ;
		const qopt = { gateCap: cfg.mlpGateSoftcap, upCap: cfg.mlpUpSoftcap };
		const stream = createQ25StreamingPipelines(d, qopt);
		const plan = createQ25KStepPipelines(d, { ...qopt, lazy: true, decodeMode: "lut_p16" }).buildTilesM2;
		const gate = pipe("pair.gate", q25StreamingTile2WGSL(stream.gateUpSpec, "gateUp", T));
		const down = pipe("pair.down", q25StreamingTile2WGSL(stream.downSpec, "down", T));
		const sum = pipe("pair.reduce", REDUCE_TOKENS_WGSL);
		// Use the serial router's workgroup fallback on variable-width adapters.
		const sg32 = e.reduceMode === "subgroup";
		const route = pipe("pair.router", routerLogitsBf16WGSL(sg32, true));
		const gu = stages.gateUp,
			du = stages.down;
		const tu = uniform(kstepPlanUniform(2, T, E, gu.wgX, du.wgX)),
			su = uniform(new Uint32Array(reduceTokensUniform(2, F, T, false)));
		const ru = uniform(new Uint32Array([E, F, 0, 2]));
		const ids = make(2 * T),
			gates = make(2 * T),
			logits = make(2 * E),
			tiles = make(2 * T * 12);
		const ig = make(4, storage | GPUBufferUsage.INDIRECT),
			id = make(4, storage | GPUBufferUsage.INDIRECT);
		const act = make(2 * T * I),
			partial = make(2 * T * F),
			moe = make(2 * F),
			mlp = make(2 * F),
			out = make(2 * F);
		const qkv = make(2 * 3 * F),
			proj = make(2 * 8664),
			inAct = make(2 * 8600);
		const att = { qkv, result: out, projected: proj, inAct, q: make(2 * Q), r: make(2 * H * 16), out: make(2 * Q) };
		const u = () => ({ prepParams: uniform(kv35PairPrepBytes), attnParams: uniform(kv35MultiAttnParamsBytes) });
		const params = [u(), u()];
		const per = lanes.map(() => ({
			x: make(F),
			tmp: make(F),
			pre: make(F),
			final: make(F),
			mc: make(F),
			mixed: make(3 * F),
			mm: make(F),
			blocks: make(normBlocks.size / 4),
			messages: make(e.allMessagesBuf.size / 4),
			z: make(3 * R),
			mout: make(3 * F),
			parts: make(e.msgPartialsBuf.size / 4),
			picks: make(T),
			weights: make(T),
		}));
		const idRead = read(2 * T),
			slotTable = new Uint32Array(E);
		const cp = (src: Binding, dst: Binding) =>
			call(e.copyFillPipe, [e.getCopyFillUniform(F * 4, 0, 0, false), src, dst], Math.ceil(F / 256));
		const norm = (x: Binding, w: Binding, y: Binding) => call(e.rmsNormBf16Pipe, [e.rmsParamsBuf, x, w, y], 1);
		const first = e.layers[e.schedule[0].layerIdx];
		const start = per.flatMap((l, i) => [
			norm(l.tmp, e.embedNormBf16, l.x),
			norm(l.x, requireValue(first.attnNormBf16, "first norm"), part(qkv, i, 3 * F)),
		]);
		const hidden = make(2 * F),
			bothLogits = make(2 * V),
			col = make(V);
		const candidates = make(e.argmaxValBuf.size / 4),
			indices = make(e.argmaxIdxBuf.size / 4),
			choice = make(1);
		const resultSmall = read(2 * F + 2),
			resultFull = read(2 * F + 2 + 2 * V);
		const headSteps = [
			...per.map((r, j) => cp(r.final, part(hidden, j, F))),
			call(e.q4HeadRows.pipe(2), [e.q4HeadRows.params(0), ...head.weights, hidden, bothLogits], head.workgroups),
		];
		const argSteps = [
			call(e.argmaxPass1Pipe, [e.argmaxParamsBuf, col, candidates, indices], e.argmaxGroups),
			call(e.argmaxPass2Pipe, [e.argmaxParamsBuf, candidates, indices, choice], 1),
		];
		const counts = { started: 0, committed: 0, headPasses: 0, publicSaveBytes: 0, discarded: 0 };
		async function select(enc: GPUCommandEncoder, pass: GPUComputePassEncoder, want: boolean, tokenIds: number[]) {
			const readout = want ? resultFull : resultSmall;
			join(pass, headSteps);
			pass.end();
			counts.headPasses++;
			copy(enc, hidden, readout, 2 * F * 4);
			if (want) copy(enc, bothLogits, readout, 2 * V * 4, (2 * F + 2) * 4);
			for (const i of lanes) {
				enc.copyBufferToBuffer(bothLogits, i * V * 4, col, 0, V * 4);
				const p = enc.beginComputePass();
				join(p, argSteps);
				p.end();
				copy(enc, choice, readout, 4, (2 * F + i) * 4);
			}
			d.queue.submit([enc.finish()]);
			const raw = await mapped(readout),
				a = new Float32Array(raw.buffer);
			try {
				const out = lanes.map((i): InklingGpuStepResult => {
					// Each value is independently owned. Returning views on the combined
					// readback would expose the private row through main.taps.get(48).buffer.
					const h = a.slice(i * F, (i + 1) * F),
						nextToken = raw[2 * F + i],
						start = 2 * F + 2 + i * V;
					const logits = want ? a.slice(start, start + V) : null;
					check(
						nextToken < V && h.every(Number.isFinite) && (!logits || logits.every(Number.isFinite)),
						"invalid head values",
					);
					return { tokenId: tokenIds[i], nextToken, logits, taps: new Map([[48, h]]), gpuMs: null, wallMs: 0 };
				});
				return { main: out[0], branch: out[1] };
			} finally {
				raw.fill(0);
			}
		}

		const reserve = kv35MultiScratchSizes(2, H, Math.ceil(Math.max(1024, e.maxGlobalPositions) / 128) + 1);
		const scratch = { m: make(reserve.pmBytes / 4), l: make(reserve.pmBytes / 4), o: make(reserve.poBytes / 4) };
		// Excludes the KV35 snapshot, persistent engine weights and shared uniforms.
		const peak = all.reduce((a, b) => a + b.size, 0);
		// Bind once per fork. Each visit runs attention and routing before loading
		// the union of both expert sets, then executes the shared expert tiles.
		function build(f: Fork) {
			let blocks = 0,
				pre = 0,
				passIdx = 0;
			return e.schedule.map((s, v) => {
				const lw = e.layers[s.layerIdx],
					vc = f.visits[s.cacheIdx],
					msg = s.loopOffset >= 0,
					next = e.schedule[v + 1],
					tr = next && next.passIdx > passIdx;
				check(lw.expertFormat === "q25" && lw.isSliding === s.isSliding, "layer " + v);
				const before: PassOp[] = [],
					middle: PassOp[] = [],
					after: PassOp[] = [];
				const mode = lw.isSliding ? (msg ? "message" : "shared") : "global";
				check(dense[v].mode === mode, "attention mode");
				const attention = inklingQ3aPairEncoder(d, attn, dense[v], {
					...att,
					scratch,
					...params[+lw.isSliding],
					kState: vc.kConvState,
					vState: vc.vConvState,
					slotA: vc.slotA,
					slotB: vc.slotB,
					scales: lw.prepScalesBuf,
					relTable: lw.relTableBuf,
				});
				if (v === cfg.loopStart) {
					pre = blocks;
					for (const l of per) before.unshift(cp(l.x, l.pre));
				}
				const controller = (l: (typeof per)[number], n: 1 | 3, input: Binding, output: Binding) => {
					const wide = n === 3,
						off = (s.loopOffset * 4 + (wide ? 0 : 3)) * F,
						shared = wide ? lw.isSliding : true;
					return [
						call(
							fp.msgGateDownFusedNorm,
							[
								e.getMsgDownFusedUniform(n, shared, off),
								input,
								l.messages,
								requireValue(wide ? lw.ctrl3DownBuf : lw.ctrlMlpDownBuf, "message gate"),
								l.z,
							],
							Math.ceil(R / 4),
							n,
						),
						call(
							e.loopPipes.msgGateUpMixSplit,
							[
								e.getMsgUpUniform(n, +shared, off, 0, (n * F * R) >> 1),
								l.z,
								input,
								l.messages,
								requireValue(wide ? lw.ctrl3FgBuf : lw.ctrlMlpFgBuf, "message gate"),
								l.mout,
								l.parts,
							],
							Math.ceil(F / 128),
							n,
						),
						call(
							fp.msgGatePostNormVec4,
							[
								e.getMsgPostVec4Uniform(n, shared),
								l.mout,
								l.parts,
								requireValue(wide ? lw.ctrl3NormBf16Buf : lw.ctrlMlpNormBf16Buf, "message gate"),
								output,
							],
							...msgGatePostNormVec4Workgroups(F, n),
						),
					];
				};
				const front = e.getFusedTailUniform(blocks, 1, !msg, s.isBoundary, false);
				if (s.isBoundary) blocks++;
				for (const i of lanes) {
					const l = per[i];
					if (msg) before.push(...controller(l, 3, l.mixed, part(qkv, i, 3 * F)));
					middle.push(
						call(
							tail,
							[
								front,
								l.blocks,
								part(out, i, F),
								lw.attnSconv,
								part(vc.attnConvState, i, 3 * F),
								l.x,
								lw.mlpQuery,
								msg ? e.dummyNormBuf : lw.mlpNormF32Buf,
								msg ? l.mm : part(mlp, i, F),
							],
							1,
						),
					);
					if (msg) middle.push(...controller(l, 1, l.mm, part(mlp, i, F)));
				}
				middle.push(call(route, [ru, mlp, lw.gateWeight, logits], Math.ceil(E / 4), 2));
				for (const i of lanes)
					middle.push(
						call(
							e.loopPipes.routerSigmoidBiasTopK,
							[e.routerTopKParamsBuf, part(logits, i, E), lw.gateBias, per[i].picks, per[i].weights],
							1,
						),
					);
				const a = requireValue(lw.q25W13, "gate weights"),
					b = requireValue(lw.q25W2, "down weights");
				after.push(
					call(plan, [tu, ids, tiles, ig, id], 1),
					call(gate, [a.packed, a.scales, mlp, act, gu.params, tiles], ig),
					call(down, [b.packed, b.scales, act, partial, du.params, tiles, gates], id),
					call(sum, [su, partial, moe], F / 64, 2),
				);
				for (const i of lanes) {
					const l = per[i],
						state = part(vc.mlpConvState, i, 3 * F),
						row = part(moe, i, F);
					if (tr) {
						const first = pre + 1;
						after.push(
							call(e.bf16Pipes.staticSconv, [e.sconvHParamsBuf, row, lw.mlpSconv, state, l.mc], Math.ceil(F / 64)),
							call(e.vecAddPipe, [e.vecAddHParamsBuf, l.mc, l.x, l.tmp], Math.ceil(F / 64)),
							call(
								fp.crossPassMessagesCached,
								[e.getCrossPassCachedUniform(first, blocks - first), l.blocks, l.tmp, e.messageQueriesBuf, l.messages],
								(cfg.loopEnd - cfg.loopStart) * 4,
							),
							cp(l.pre, l.x),
						);
					}
					const nw = next && e.layers[next.layerIdx],
						mix = next && next.loopOffset >= 0;
					const param = e.getFusedTailUniform(tr ? pre : blocks, !next || nw.isSliding ? 1 : 3, !mix, false, !!tr);
					after.push(
						call(
							tail,
							[
								param,
								l.blocks,
								row,
								lw.mlpSconv,
								state,
								l.x,
								next ? requireValue(nw.attnQuery, "query") : e.outputQuery,
								next ? (mix ? e.dummyNormBuf : nw.attnNormF32Buf) : e.finalNormF32Buf,
								next ? (mix ? l.mixed : part(qkv, i, 3 * F)) : l.final,
							],
							1,
						),
					);
				}
				if (tr) {
					blocks = pre;
					passIdx = next.passIdx;
				}
				return {
					v,
					mode,
					layer: s.layerIdx,
					sliding: +s.isSliding,
					before,
					attention,
					middle,
					after,
					needs: bounded.needsResolution(s.layerIdx),
				};
			});
		}
		async function mapped(b: GPUBuffer) {
			await b.mapAsync(GPUMapMode.READ);
			try {
				return new Uint32Array(b.getMappedRange().slice(0));
			} finally {
				b.unmap();
			}
		}
		async function step(
			f: Fork,
			ops: ReturnType<typeof build>,
			index: number,
			rows: Float32Array<ArrayBuffer>[],
			checkLive: () => void,
			want: boolean,
			tokenIds: number[],
			signal: AbortSignal,
		) {
			const pos = f.step(index),
				info = params.map((b, i) => {
					const q = kv35PairParams(pos, Boolean(i));
					d.queue.writeBuffer(b.prepParams, 0, q.prep);
					d.queue.writeBuffer(b.attnParams, 0, q.attn);
					return q;
				});
			for (const i of lanes) {
				check(rows[i] instanceof Float32Array && rows[i].length === F && rows[i].every(Number.isFinite), "row");
				d.queue.writeBuffer(per[i].tmp, 0, rows[i]);
			}
			let enc = d.createCommandEncoder(),
				pass = enc.beginComputePass();
			join(pass, start);
			for (const op of ops) {
				const { v, layer, needs } = op;
				join(pass, op.before);
				op.attention(pass, info[op.sliding]);
				join(pass, op.middle);
				pass.end();
				for (const i of lanes) {
					copy(enc, per[i].picks, needs ? idRead : ids, T * 4, i * T * 4);
					copy(enc, per[i].weights, gates, T * 4, i * T * 4);
				}
				if (needs) {
					d.queue.submit([enc.finish()]);
					const raw = await mapped(idRead);
					onRead?.(v);
					checkLive();
					check(
						raw.every((k) => k < E),
						"raw expert id at " + v,
					);
					// Decode's one-row loader caps cold reads at eight. The existing
					// wave loader admits the full union without serial slot invalidation.
					const waves = bounded.planPrefillWaves(layer, raw);
					check(waves.length === 1 && waves[0].length === new Set(raw).size, "two-row wave capacity at " + v);
					const slots = await bounded.ensureWaveAndMap(layer, waves[0], raw, { signal });
					checkLive();
					const capacity = bounded.layerCapacity(layer);
					bounded.copyLayerSlotTable(layer, slotTable);
					check(raw.length === 2 * T && slots.length === 2 * T, "route count at " + v);
					for (let i = 0; i < 2 * T; i++) {
						const slot = slots[i],
							expert = raw[i];
						check(
							waves[0].includes(expert) &&
								slot < capacity &&
								slotTable[expert] === slot &&
								bounded.slotOf(layer, expert) === slot,
							"slot mismatch at " + v,
						);
						for (let j = 0; j < i; j++) check((expert === raw[j]) === (slot === slots[j]), "aliased slots at " + v);
					}
					d.queue.writeBuffer(ids, 0, slots);
					enc = d.createCommandEncoder();
				}
				pass = enc.beginComputePass();
				join(pass, op.after);
				pass.end();
				pass = enc.beginComputePass();
			}
			return await select(enc, pass, want, tokenIds);
		}
		// Publish only the last committed rolling page and all four short histories.
		// Global KV is already in public storage and invisible beyond the cursor.
		function accept(f: Fork, position: number) {
			const cmd = d.createCommandEncoder();
			const page = Math.floor((position % cfg.slidingWindowSize) / 8);
			let bytes = 0;
			for (const s of e.schedule) {
				const src = f.visits[s.cacheIdx],
					dst = e.visitCaches[s.cacheIdx];
				for (const name of ["kConvState", "vConvState", "attnConvState", "mlpConvState"] as const) {
					const len = dst[name].size;
					copy(cmd, src[name], dst[name], len);
					bytes += len;
				}
				if (s.isSliding)
					for (const name of ["slotA", "slotB"] as const) {
						const len = (dst[name].size * 8) / cfg.slidingWindowSize;
						cmd.copyBufferToBuffer(src[name], page * len, dst[name], page * len, len);
						bytes += len;
					}
			}
			d.queue.submit([cmd.finish()]);
			e.position = position + 1;
			counts.publicSaveBytes += bytes;
			counts.committed++;
		}
		async function embed(token: number, signal: AbortSignal) {
			if (e.pagedCpuEmbed && !e.pagedCpuEmbed.hasRow(token)) await e.pagedCpuEmbed.ensureRows([token], signal);
			const v = table.gatherRawRows([token]).view;
			check(table.spec.dtype === "bf16" && v.byteLength === F * 2, "embed");
			const x = new Uint16Array(v.buffer, v.byteOffset, F);
			return new Float32Array(Uint32Array.from(x, (n) => n << 16).buffer);
		}
		type Session = {
			point: InklingVoiceForkPoint;
			h: InklingVoiceForkHandle;
			ctrl: AbortController;
			signal?: AbortSignal;
			stop: () => void;
			release: () => void;
			i: number;
			pending: boolean;
			ended: boolean;
			f?: Fork;
			ops?: ReturnType<typeof build>;
		};
		const kinds = ["think", "tool_lookup_speculative", "tool_lookup", "tool_action"];
		const align = (n: number) => Math.ceil(n / 8) * 8;
		let serial = 0,
			active: Session | undefined,
			drain: Promise<void> = Promise.resolve(),
			closing: Promise<void> | undefined;
		function current(point: InklingVoiceForkPoint, i: number) {
			const q = clock();
			check(q.epochId === point.epochId && q.compactionGeneration === point.compactionGeneration, "stale fork generation");
			check(q.atMediaBoundary === true, "media cut");
			check(e.position === point.forkPos + i, "wrong position");
			e.assertAlive();
			compatible();
		}
		function live(s: Session, signal?: AbortSignal) {
			current(s.point, s.i);
			s.ctrl.signal.throwIfAborted();
			signal?.throwIfAborted();
		}
		function releaseCache(s: Session) {
			if (!s.f) return;
			s.f.finish(false);
			s.f = undefined;
			s.ops = undefined;
			counts.discarded++;
		}
		function cleanup(s: Session) {
			if (s.ended) return;
			s.ended = true;
			s.signal?.removeEventListener("abort", s.stop);
			try {
				if (s.f) {
					releaseCache(s);
					const cmd = d.createCommandEncoder();
					for (const b of all)
						if (b.usage & GPUBufferUsage.COPY_DST && !(b.usage & GPUBufferUsage.UNIFORM)) cmd.clearBuffer(b);
					d.queue.submit([cmd.finish()]);
				}
			} finally {
				s.release();
			}
		}
		function stop(s: Session) {
			if (s.ended) return;
			s.ctrl.abort();
			if (!s.pending) cleanup(s);
		}
		function checkHandle(h: InklingVoiceForkHandle) {
			const s = active;
			check(s && h === s.h && !s.ended && !s.ctrl.signal.aborted, "closed or wrong handle");
			return s;
		}
		async function forkPublic(point: InklingVoiceForkPoint, signal?: AbortSignal) {
			check(!closing && !active, "fork unavailable");
			signal?.throwIfAborted();
			e.assertIdle();
			const { forkPos: t, epochId, compactionGeneration, kind } = point;
			check(
				[t, epochId, compactionGeneration].every((n) => Number.isSafeInteger(n) && n >= 0) && kinds.includes(kind),
				"invalid fork point",
			);
			const p = t - (t % 8),
				need = align(t + capacity) + align(t - p + capacity);
			check(Number.isSafeInteger(need) && need <= e.maxGlobalPositions, "fork extent");
			const saved = Object.freeze({ forkPos: t, epochId, compactionGeneration, kind });
			current(saved, 0);
			check(!closing && !active, "fork unavailable");
			signal?.throwIfAborted();
			e.assertIdle();
			let release!: () => void;
			const done = new Promise<void>((resolve) => {
				release = resolve;
			});
			const s: Session = {
				point: saved,
				ctrl: new AbortController(),
				signal,
				release,
				i: 0,
				pending: true,
				ended: false,
				stop: () => stop(s),
				h: Object.freeze({
					...saved,
					forkId: "public-" + ++serial,
					forkPageIdx: p / 8,
					exactTrackSeqlen: p,
					encodedTrackSeqlen: -(p + 2),
					offsetDropped: t - p,
					copiedGlobalKvBytes: (t - p) * 8 * K * 112,
					snapshottedSlidingRings: 40,
					snapshottedShortConvs: 48,
					get privateCursor(): number {
						return t + s.i;
					},
					get active(): boolean {
						return !s.ended && !s.ctrl.signal.aborted;
					},
				}),
			};
			active = s;
			signal?.addEventListener("abort", s.stop, { once: true });
			// Keep the engine busy until all paired commands have been submitted and its
			// public cursor is safe for the next operation on the same GPU queue.
			let ok!: (h: InklingVoiceForkHandle) => void, fail!: (err: unknown) => void;
			const ready = new Promise<InklingVoiceForkHandle>((yes, no) => {
				ok = yes;
				fail = no;
			});
			drain = e
				.runExclusive(async () => {
					await e.ensureGlobalPositions(need);
					live(s);
					s.f = fork.begin(e.visitCaches, t, capacity);
					s.ops = build(s.f);
					live(s);
					s.pending = false;
					ok(s.h);
					await done;
				})
				.catch((err: unknown) => {
					try {
						cleanup(s);
					} finally {
						fail(err);
					}
				})
				.finally(() => {
					if (active === s) active = undefined;
				});
			try {
				return await ready;
			} catch (err) {
				await drain;
				throw err;
			}
		}
		async function stepParallelB2(
			h: InklingVoiceForkHandle,
			publicRow: number | Float32Array,
			privateToken: number,
			{ signal, readLogits = false }: { signal?: AbortSignal; readLogits?: boolean } = {},
		) {
			const s = checkHandle(h);
			check(!s.pending && s.i < capacity && s.f && s.ops, "step unavailable");
			s.pending = true;
			const start = performance.now();
			try {
				live(s, signal);
				const id = typeof publicRow === "number" ? publicRow : -1;
				if (typeof publicRow === "number") e.assertToken(id);
				else
					check(
						publicRow instanceof Float32Array && publicRow.length === F && publicRow.every(Number.isFinite),
						"bad public row",
					);
				e.assertToken(privateToken);
				const copy = typeof publicRow === "number" ? null : publicRow.slice();
				const cancel = signal ? AbortSignal.any([s.ctrl.signal, signal]) : s.ctrl.signal;
				const a = copy ?? (await embed(id, cancel)),
					b = await embed(privateToken, cancel);
				const verify = () => live(s, cancel);
				verify();
				counts.started++;
				d.pushErrorScope("validation");
				let pair, err;
				try {
					pair = await step(s.f, s.ops, s.i, [a, b], verify, readLogits, [id, privateToken], cancel);
				} finally {
					err = await d.popErrorScope();
				}
				if (err) throw Error(err.message);
				verify();
				accept(s.f, s.point.forkPos + s.i);
				s.i++;
				pair.main.wallMs = pair.branch.wallMs = performance.now() - start;
				return pair;
			} catch (err) {
				stop(s);
				throw err;
			} finally {
				s.pending = false;
				if (s.ctrl.signal.aborted) cleanup(s);
			}
		}
		function destroy(): Promise<void> {
			if (!closing) {
				closing = drain.finally(() => {
					e.destroyed.removeEventListener("abort", dispose);
					free();
				});
				if (active) stop(active);
			}
			return closing;
		}
		function dispose() {
			// Engine destruction signals us before freeing the borrowed cache.
			// Release it synchronously. Local readbacks can still be mapped, so
			// their buffers stay alive until the pending operation unwinds.
			try {
				if (active) releaseCache(active);
			} finally {
				void destroy().catch(() => {});
			}
		}
		e.destroyed.addEventListener("abort", dispose, { once: true });
		return {
			forkPublic,
			stepParallelB2,
			discardFork(h) {
				stop(checkHandle(h));
			},
			drained: () => drain,
			accounting: () => ({ ...counts, extraBuffers: peak }),
			destroy,
		};
	} catch (error) {
		free();
		throw error;
	}
}
