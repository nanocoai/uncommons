// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Verification suite for True Single-Stream Live Voice (`TalkerV10-Duplex` + `MimiV18WebGPU`):
//   1. Pure WGSL 1.0 static contract audit (0 optional extensions)
//   2. Deterministic `fixedNoise` distribution (`N(0, sqrt(0.65))`)
//   3. `createV10Reply` wired into real `createV7IqVoice`:
//      - Discards turn-switch `200004` (`<|text|>`) tap on `start()`
//      - Feeds ONLY committed answer `h_AFTER_tok` (`Float32Array(2304)`) in exact order (ZERO text handoff!)
//      - Exercises both short (`<= 3` tok) and streaming (`>= 7` tok with 2-token `refreshAudioBatch`) turns
//      - Verifies exact EOS stop rule (`eosLogit > -4.0` from frame >= 5 + 3 tail frames) & 10 ms edge fades
//      - Verifies fail-closed missing/non-finite `onFinalTap` and clean abort + reset replay
//   4. When `V7_PACK_DIR` is provided (e.g. `pack_488f1b3f8be7` VH-108B):
//      - Fail-closed zero-text-path guard (0 GPU allocs on poisoned manifest)
//      - Pure-CPU MockWebGPU exact parity vs Python `ref_trace.json` and CPU `TalkerV10DuplexV7Q8Runtime`
//      - `refreshAudioBatch` bit-exact identity & sequential equivalence + zero post-init GPU allocations.

import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { createV7IqVoice, V7_CHAT_SWITCH, V7_STOP_IDS } from "../v7-iq-stream.ts";
import {
	createV10Reply,
	fixedNoise,
	TALKER_V10_DEFAULT_TEMPERATURE,
	TALKER_V10_EOS_MIN_FRAME,
	TALKER_V10_EOS_THRESHOLD,
	TALKER_V10_FRAMES_AFTER_EOS,
	TALKER_V10_FRAME_SAMPLES,
	type TalkerV10EngineLike,
} from "./reply.ts";
import {
	loadTalkerV10Q8Pack,
	TalkerV10DuplexV7Q8Runtime,
	type TalkerV10Q8Manifest,
	V7_ACOUSTIC_DIM,
	V7_INKLING_DIM,
	V7_LATENT_DIM,
	V7_MAX_KV,
	V7_NUM_HEADS,
} from "./talker_v10_duplex_v7_q8_runtime.ts";
import {
	GEMV_FLAG_ADD_RESIDUAL,
	GEMV_FLAG_GATED_RESIDUAL,
	GEMV_FLAG_GELU,
	GEMV_FLAG_SILU,
	TalkerV10DuplexV7WebGPU,
	V7_ACT_LAYOUT,
	V7_WGSL_SHADERS,
	type V7GPUBindGroup,
	type V7GPUBindGroupLayout,
	type V7GPUBuffer,
	type V7GPUCommandBuffer,
	type V7GPUCommandEncoder,
	type V7GPUComputePassEncoder,
	type V7GPUComputePipeline,
	type V7GPUDevice,
	type V7GPUPipelineLayout,
	type V7GPUShaderModule,
} from "./talker_v10_duplex_v7_webgpu.ts";

const PACK_DIR = process.env.V7_PACK_DIR ?? "";
const HAS_REAL_PACK = Boolean(PACK_DIR && existsSync(join(PACK_DIR, "manifest.json")) && existsSync(join(PACK_DIR, "ref_trace.json")));

function makeHidden(tag: number): Float32Array {
	const h = new Float32Array(V7_INKLING_DIM);
	h[0] = tag;
	h[V7_INKLING_DIM - 1] = -tag * 0.5;
	return h;
}

function makeFakeListener() {
	return {
		async encodeAudioToLatents(_wav16k: Float32Array) {
			return { t80: 2, latents: new Float32Array(2 * V7_INKLING_DIM), totalMs: 1.0 };
		},
	};
}

function makeFakeTokenizer(words: readonly string[]) {
	return {
		vocabSize: 200058,
		decode(ids: number[]) {
			return ids.map((id) => words[id] ?? "").join("");
		},
		createStreamDecoder() {
			return {
				push(id: number) {
					return words[id] ?? "";
				},
				flush() {
					return "";
				},
			};
		},
	};
}

function makeFakeInklingEngine(answerIds: readonly number[], opts?: { omitTap?: boolean; poisonTapAt?: number }) {
	const stopId = Array.from(V7_STOP_IDS)[0]!;
	let pos = 0;
	let answerCursor = -1;
	return {
		get currentPosition() {
			return pos;
		},
		maxGlobalPositions: 2048,
		reset() {
			pos = 0;
			answerCursor = -1;
		},
		async forwardToken(
			x: Float32Array | number,
			fwdOpts: { readLogits?: boolean; captureTaps?: boolean; onFinalTap?: (h: Float32Array) => void },
		) {
			pos += 1;
			if (typeof x === "number" && x === V7_CHAT_SWITCH[2]) {
				// Emit a sentinel tap for `<|text|>` (200004) — MUST be discarded by createV10Reply.start()!
				if (!opts?.omitTap) fwdOpts.onFinalTap?.(makeHidden(99999));
				answerCursor = 0;
				return { nextToken: answerIds[0] ?? stopId };
			}
			if (typeof x === "number" && answerCursor >= 0) {
				const idx = answerCursor;
				const h = makeHidden(100 + idx);
				if (opts?.poisonTapAt === idx) h[17] = Number.NaN;
				if (!opts?.omitTap) fwdOpts.onFinalTap?.(h);
				answerCursor += 1;
				return { nextToken: answerIds[answerCursor] ?? stopId };
			}
			return { nextToken: stopId };
		},
	};
}

function makeSpyV10Engine(opts?: { eosAtFrame?: number; maxAudioFrames?: number }) {
	const eosAtFrame = opts?.eosAtFrame ?? 6;
	const maxAudioFrames = opts?.maxAudioFrames ?? 256;
	const pushedTags: number[] = [];
	const batchLog: number[][] = [];
	let resetCount = 0;
	let kvLen = 8; // speaker prefix
	let frameIdx = 0;

	const engine: TalkerV10EngineLike = {
		waveTag: "VH-108B",
		memoryBytes: 76 * 1024 * 1024,
		maxAudioFrames,
		reset() {
			resetCount += 1;
			pushedTags.length = 0;
			batchLog.length = 0;
			kvLen = 8;
			frameIdx = 0;
		},
		pushHiddenToken(h: Float32Array) {
			pushedTags.push(h[0]!);
			kvLen += 2;
			return { emittedConds: 2, affectA: 0.1, rawAffectA: 0.1 };
		},
		refreshAudioBatch(states: readonly Float32Array[]) {
			const tags = states.map((s) => s[0]!);
			batchLog.push(tags);
			for (const t of tags) pushedTags.push(t);
			kvLen += states.length * 2;
			return { tokensAdded: states.length, emittedConds: states.length * 2, replayedFrames: frameIdx, affectA: 0.1, rawAffectA: 0.1 };
		},
		getKvLen() {
			return kvLen;
		},
		async stepDecodedFrame(_z0: Float32Array) {
			const audio = new Float32Array(TALKER_V10_FRAME_SAMPLES).fill(0.25);
			const eosLogit = frameIdx >= eosAtFrame ? -2.0 : -8.5;
			frameIdx += 1;
			kvLen += 1;
			return { audio, eosLogit };
		},
		dispose() {},
	};
	return { engine, pushedTags, batchLog, getResetCount: () => resetCount, getFrames: () => frameIdx };
}

describe("TalkerV10-Duplex Single-Stream — Contracts & v7-iq Integration", () => {
	test("1. Pure WGSL 1.0 static contract audit (ZERO optional extensions)", () => {
		const names = Object.keys(V7_WGSL_SHADERS) as (keyof typeof V7_WGSL_SHADERS)[];
		expect(names.length).toBe(7);
		for (const name of names) {
			const code = V7_WGSL_SHADERS[name];
			expect(code).not.toMatch(/enable\s+f16/);
			expect(code).not.toMatch(/enable\s+subgroups/);
			expect(code).not.toContain("unpack4xI8");
			expect(code).toContain("@compute");
			expect(code).toContain("fn main(");
			expect(code).not.toContain("};");

			let braces = 0;
			let parens = 0;
			for (const ch of code) {
				if (ch === "{") braces += 1;
				else if (ch === "}") braces -= 1;
				else if (ch === "(") parens += 1;
				else if (ch === ")") parens -= 1;
				expect(braces).toBeGreaterThanOrEqual(0);
				expect(parens).toBeGreaterThanOrEqual(0);
			}
			expect(braces).toBe(0);
			expect(parens).toBe(0);
		}
		expect(V7_WGSL_SHADERS.gemvQ8).toContain(">> 24u");
	});

	test("2. fixedNoise is bit-deterministic and matches N(0, sqrt(0.65)) variance", () => {
		const a = fixedNoise(0x10361037, TALKER_V10_DEFAULT_TEMPERATURE);
		const b = fixedNoise(0x10361037, TALKER_V10_DEFAULT_TEMPERATURE);
		let sum = 0;
		let sumSq = 0;
		const nFrames = 500;
		for (let i = 0; i < nFrames; i++) {
			const za = a();
			const zb = b();
			expect(za.length).toBe(V7_LATENT_DIM);
			for (let j = 0; j < V7_LATENT_DIM; j++) {
				expect(Object.is(za[j], zb[j])).toBe(true);
				sum += za[j]!;
				sumSq += za[j]! * za[j]!;
			}
		}
		const n = nFrames * V7_LATENT_DIM;
		const mean = sum / n;
		const variance = sumSq / n - mean * mean;
		expect(Math.abs(mean)).toBeLessThan(0.05);
		expect(Math.abs(variance - TALKER_V10_DEFAULT_TEMPERATURE)).toBeLessThan(0.05);
	});

	test("3. createV10Reply + createV7IqVoice: discards 200004 tap, streams h_AFTER_tok with refreshAudioBatch, exact EOS + fades", async () => {
		const words = ["", "Hello", " from", " single", " stream", " voice", " wave", " now."];
		const answerIds = [1, 2, 3, 4, 5, 6, 7]; // 7 tokens -> 4 start (4 initial frames) + 3 trailing flushed in finish
		const spy = makeSpyV10Engine({ eosAtFrame: 7 });
		const reply = createV10Reply(spy.engine, { waveLabel: "VH-108B", nowMs: () => 0 });
		const voice = createV7IqVoice({
			listener: makeFakeListener(),
			engine: makeFakeInklingEngine(answerIds),
			v8: reply,
			tokenizer: makeFakeTokenizer(words),
		});

		const blocks: Array<{ row: number; audio: Float32Array; phase: "generating" | "draining"; delta: string }> = [];
		const stages: Array<{ stage: string; detail?: string }> = [];
		const res = await voice.runTurn(new Float32Array(24000), {
			onStage(stage, detail) {
				stages.push({ stage, detail });
			},
			onAudioBlock(ev) {
				blocks.push({ row: ev.row, audio: ev.audio.slice(), phase: ev.phase, delta: ev.spokenDelta });
			},
		});

		// 1. Strictly excludes `<|text|>` (99999) tap; pushes ONLY answer h_AFTER_tok(0..6) = [100..106] in exact order!
		expect(spy.pushedTags).toEqual([100, 101, 102, 103, 104, 105, 106]);
		expect(spy.batchLog).toEqual([[104, 105, 106]]);

		// 2. EOS triggers at frame 7 (>= TALKER_V10_EOS_MIN_FRAME=5, eosLogit=-2.0 > -4.0) + 3 tail frames -> 11 total frames (0..10)
		expect(blocks.length).toBe(7 + TALKER_V10_FRAMES_AFTER_EOS + 1);
		expect(res.audioBlocks).toBe(11);
		expect(res.replyText).toBe("Hello from single stream voice wave now.");
		expect(res.answerComplete).toBe(true);

		// 3. Stage label identifies TalkerV10-Duplex + VH-108B
		expect(stages.some((s) => s.stage === "speaking" && s.detail?.includes("TalkerV10-Duplex (VH-108B)"))).toBe(true);

		// 4. First block has 10 ms onset fade-in; last block has 10 ms fade-out; middle block untouched
		expect(blocks[0]!.audio[0]).toBe(0);
		expect(blocks[0]!.audio[240]).toBeCloseTo(0.25, 6);
		expect(blocks[2]!.audio[0]).toBeCloseTo(0.25, 6);
		expect(blocks[blocks.length - 1]!.audio[TALKER_V10_FRAME_SAMPLES - 1]).toBe(0);

		// 5. Generating phase emitted a smooth 4-frame (320 ms) initial burst at tok 4 before draining the rest
		expect(blocks.filter((b) => b.phase === "generating").length).toBe(4);
		expect(blocks.filter((b) => b.phase === "draining").length).toBe(7);
	});

	test("3b. Real-time streaming maintains zero Web Audio underruns across fast (M5) and slower (16 GB) token timings", async () => {
		for (const profile of [
			{ name: "m5-max", tokenMs: 25, refreshMs: 35, frameMs: 5 },
			{ name: "16gb-laptop", tokenMs: 55, refreshMs: 45, frameMs: 6 },
		]) {
			let clockMs = 1000;
			const answerIds = Array.from({ length: 20 }, (_, i) => i + 1);
			const words = ["", ...answerIds.map((i) => ` w${i}`)];
			const spy = makeSpyV10Engine({ eosAtFrame: 42 });
			const baseEngine = spy.engine;
			const timedEngine: TalkerV10EngineLike = {
				...baseEngine,
				pushHiddenToken(h) {
					clockMs += 1;
					return baseEngine.pushHiddenToken(h);
				},
				refreshAudioBatch(states) {
					clockMs += profile.refreshMs;
					return baseEngine.refreshAudioBatch(states);
				},
				async stepDecodedFrame(z0) {
					clockMs += profile.frameMs;
					return await baseEngine.stepDecodedFrame(z0);
				},
			};
			const baseInkling = makeFakeInklingEngine(answerIds);
			const timedInkling: V7EngineLike = {
				...baseInkling,
				get currentPosition() {
					return baseInkling.currentPosition;
				},
				async forwardToken(input, opts) {
					clockMs += profile.tokenMs;
					return await baseInkling.forwardToken(input, opts);
				},
			};

			const reply = createV10Reply(timedEngine, { waveLabel: "VH-108B", nowMs: () => clockMs });
			const voice = createV7IqVoice({
				listener: makeFakeListener(),
				engine: timedInkling,
				v8: reply,
				tokenizer: makeFakeTokenizer(words),
			});

			// Exact virtual Web Audio cursor matching createV7PlaybackController(streamingStartBlocks=4) + createSubmittedAudioPlayer
			const START_BLOCKS = 4;
			const queuedArrivalMs: number[] = [];
			let released = false;
			let cursorMs = 0;
			let underruns = 0;
			let totalGapMs = 0;

			const res = await voice.runTurn(new Float32Array(24000), {
				onAudioBlock() {
					if (!released) {
						queuedArrivalMs.push(clockMs);
						if (queuedArrivalMs.length >= START_BLOCKS) {
							released = true;
							cursorMs = clockMs + 10.67 + queuedArrivalMs.length * 80;
						}
					} else {
						if (cursorMs < clockMs) {
							underruns += 1;
							totalGapMs += clockMs - cursorMs + 10.67;
							cursorMs = clockMs + 10.67;
						}
						cursorMs += 80;
					}
				},
			});

			expect(res.audioBlocks).toBe(42 + TALKER_V10_FRAMES_AFTER_EOS + 1);
			expect(underruns).toBe(0);
			expect(totalGapMs).toBe(0);
			expect(spy.pushedTags.length).toBe(20);
		}
	});

	test("4. Short turn (<= 3 tokens) skips streaming refresh and drains from frame 0 to EOS + 3", async () => {
		const words = ["", "Yes", "."];
		const spy = makeSpyV10Engine({ eosAtFrame: 3 }); // Should NOT trigger before frame 5 (TALKER_V10_EOS_MIN_FRAME)!
		const reply = createV10Reply(spy.engine, { waveLabel: "VH-108B" });
		const voice = createV7IqVoice({
			listener: makeFakeListener(),
			engine: makeFakeInklingEngine([1, 2]),
			v8: reply,
			tokenizer: makeFakeTokenizer(words),
		});

		let emitted = 0;
		const res = await voice.runTurn(new Float32Array(24000), {
			onAudioBlock() {
				emitted += 1;
			},
		});
		expect(spy.pushedTags).toEqual([100, 101]);
		expect(spy.batchLog).toEqual([]);
		// EOS only eligible at frame >= TALKER_V10_EOS_MIN_FRAME (5), so eosAt = 5 -> frames 0..8 = 9 frames
		expect(spy.getFrames()).toBe(TALKER_V10_EOS_MIN_FRAME + TALKER_V10_FRAMES_AFTER_EOS + 1);
		expect(emitted).toBe(TALKER_V10_EOS_MIN_FRAME + TALKER_V10_FRAMES_AFTER_EOS + 1);
		expect(res.audioBlocks).toBe(TALKER_V10_EOS_MIN_FRAME + TALKER_V10_FRAMES_AFTER_EOS + 1);
		expect(res.replyText).toBe("Yes.");
	});

	test("5. Fail-closed guards: missing onFinalTap and non-finite layer-48 hidden state throw", async () => {
		const words = ["", "Hi"];
		const spy1 = makeSpyV10Engine();
		const voiceMissing = createV7IqVoice({
			listener: makeFakeListener(),
			engine: makeFakeInklingEngine([1], { omitTap: true }),
			v8: createV10Reply(spy1.engine),
			tokenizer: makeFakeTokenizer(words),
		});
		await expect(voiceMissing.runTurn(new Float32Array(24000))).rejects.toThrow(/onFinalTap/);

		const spy2 = makeSpyV10Engine();
		const voiceNan = createV7IqVoice({
			listener: makeFakeListener(),
			engine: makeFakeInklingEngine([1], { poisonTapAt: 0 }),
			v8: createV10Reply(spy2.engine),
			tokenizer: makeFakeTokenizer(words),
		});
		await expect(voiceNan.runTurn(new Float32Array(24000))).rejects.toThrow(/non-finite/i);
		expect(spy2.pushedTags.length).toBe(0);
	});

	test("5b. Mid-turn barge-in abort + reset() replays identically without stale state", async () => {
		const words = ["", "One", " two", " three", " four", " five"];
		const spy = makeSpyV10Engine({ eosAtFrame: 6 });
		const reply = createV10Reply(spy.engine, { waveLabel: "VH-108B" });
		const voice = createV7IqVoice({
			listener: makeFakeListener(),
			engine: makeFakeInklingEngine([1, 2, 3, 4, 5]),
			v8: reply,
			tokenizer: makeFakeTokenizer(words),
		});

		const ac = new AbortController();
		await expect(
			voice.runTurn(new Float32Array(24000), {
				signal: ac.signal,
				onAudioBlock() {
					ac.abort();
				},
			}),
		).rejects.toThrow();

		await voice.reset();
		const blocks: number[] = [];
		const res = await voice.runTurn(new Float32Array(24000), {
			onAudioBlock(ev) {
				blocks.push(ev.row);
			},
		});
		expect(spy.pushedTags).toEqual([100, 101, 102, 103, 104]);
		expect(res.replyText).toBe("One two three four five");
		expect(blocks.length).toBe(6 + TALKER_V10_FRAMES_AFTER_EOS + 1);
	});
});

// =============================================================================
// REAL-WEIGHTS `VH-108B` (`pack_488f1b3f8be7`) MOCK-WEBGPU PARITY SUITE
// Runs when `V7_PACK_DIR` points to the verified pack files.
// =============================================================================
class MockGPUBuffer implements V7GPUBuffer {
	public readonly bytes: Uint8Array;
	public readonly label: string;
	public destroyed = false;
	public mapped = false;
	constructor(size: number, label: string) {
		this.bytes = new Uint8Array(size);
		this.label = label;
	}
	get size(): number {
		return this.bytes.byteLength;
	}
	async mapAsync(_mode: number): Promise<void> {
		if (this.destroyed) throw new Error(`MockGPUBuffer ${this.label} destroyed`);
		this.mapped = true;
	}
	getMappedRange(offset = 0, size?: number): ArrayBuffer {
		if (!this.mapped) throw new Error(`MockGPUBuffer ${this.label} not mapped`);
		const len = size ?? this.bytes.byteLength - offset;
		return this.bytes.slice(offset, offset + len).buffer;
	}
	unmap(): void {
		this.mapped = false;
	}
	destroy(): void {
		this.destroyed = true;
	}
}

interface MockBindingEntry {
	buffer: MockGPUBuffer;
	offset: number;
	size: number;
}
interface MockBindGroup extends V7GPUBindGroup {
	label: string;
	layoutEntries: { binding: number; hasDynamicOffset: boolean }[];
	entries: Map<number, MockBindingEntry>;
}
interface MockPipeline extends V7GPUComputePipeline {
	label: string;
	shaderLabel: string;
}
type RecordedOp =
	| { kind: "dispatch"; pipeline: MockPipeline; bg: MockBindGroup; dyn: number[]; wx: number }
	| { kind: "copy"; src: MockGPUBuffer; srcOff: number; dst: MockGPUBuffer; dstOff: number; size: number }
	| { kind: "clear"; buf: MockGPUBuffer; off: number; size: number };

function geluExactF32(x: number): number {
	const z = Math.fround(x * 0.7071067811865475);
	const s = z < 0 ? -1.0 : 1.0;
	const ax = Math.abs(z);
	const t = 1.0 / (1.0 + 0.3275911 * ax);
	const poly =
		((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
	const y = 1.0 - poly * Math.exp(-ax * ax);
	return Math.fround(0.5 * x * (1.0 + s * y));
}

class MockWebGPUDevice implements V7GPUDevice {
	public readonly limits = {
		minUniformBufferOffsetAlignment: 256,
		maxStorageBufferBindingSize: 134217728,
		maxComputeWorkgroupStorageSize: 16384,
	};
	public createdBuffers: MockGPUBuffer[] = [];
	public createBufferCalls = 0;
	public createBindGroupCalls = 0;
	public createPipelineCalls = 0;

	public readonly queue = {
		writeBuffer: (
			buffer: V7GPUBuffer,
			bufferOffset: number,
			data: ArrayBufferView | ArrayBuffer,
			dataOffset = 0,
			size?: number,
		): void => {
			const mb = buffer as MockGPUBuffer;
			if (mb.destroyed) throw new Error(`writeBuffer on destroyed ${mb.label}`);
			let srcBytes: Uint8Array;
			if (data instanceof ArrayBuffer) {
				const byteLen = size ?? data.byteLength - dataOffset;
				srcBytes = new Uint8Array(data, dataOffset, byteLen);
			} else {
				const bpe = "BYTES_PER_ELEMENT" in data ? (data as Uint8Array).BYTES_PER_ELEMENT : 1;
				const byteOff = data.byteOffset + dataOffset * bpe;
				const byteLen = size !== undefined ? size * bpe : data.byteLength - dataOffset * bpe;
				srcBytes = new Uint8Array(data.buffer, byteOff, byteLen);
			}
			mb.bytes.set(srcBytes, bufferOffset);
		},
		submit: (commandBuffers: Iterable<V7GPUCommandBuffer>): void => {
			for (const cb of commandBuffers) {
				const ops = (cb as { ops: RecordedOp[] }).ops;
				for (const op of ops) {
					if (op.kind === "copy") {
						op.dst.bytes.set(op.src.bytes.subarray(op.srcOff, op.srcOff + op.size), op.dstOff);
					} else if (op.kind === "clear") {
						op.buf.bytes.fill(0, op.off, op.off + op.size);
					} else {
						this.execKernel(op.pipeline, op.bg, op.dyn, op.wx);
					}
				}
			}
		},
	};

	createBuffer(desc: { label?: string; size: number; usage: number }): V7GPUBuffer {
		this.createBufferCalls += 1;
		const b = new MockGPUBuffer(desc.size, desc.label ?? `buf_${this.createBufferCalls}`);
		this.createdBuffers.push(b);
		return b;
	}
	createShaderModule(desc: { label?: string; code: string }): V7GPUShaderModule {
		return { label: desc.label ?? "", code: desc.code };
	}
	createBindGroupLayout(desc: {
		label?: string;
		entries: Iterable<{ binding: number; visibility: number; buffer?: { hasDynamicOffset?: boolean } }>;
	}): V7GPUBindGroupLayout {
		return {
			label: desc.label ?? "",
			layoutEntries: Array.from(desc.entries).map((e) => ({
				binding: e.binding,
				hasDynamicOffset: Boolean(e.buffer?.hasDynamicOffset),
			})),
		};
	}
	createPipelineLayout(desc: { label?: string; bindGroupLayouts: Iterable<V7GPUBindGroupLayout> }): V7GPUPipelineLayout {
		return { label: desc.label ?? "", bgls: Array.from(desc.bindGroupLayouts) };
	}
	createBindGroup(desc: {
		label?: string;
		layout: V7GPUBindGroupLayout;
		entries: Iterable<{ binding: number; resource: { buffer: V7GPUBuffer; offset?: number; size?: number } }>;
	}): V7GPUBindGroup {
		this.createBindGroupCalls += 1;
		const entries = new Map<number, MockBindingEntry>();
		for (const e of desc.entries) {
			const buf = e.resource.buffer as MockGPUBuffer;
			entries.set(e.binding, {
				buffer: buf,
				offset: e.resource.offset ?? 0,
				size: e.resource.size ?? buf.size - (e.resource.offset ?? 0),
			});
		}
		const bgl = desc.layout as { layoutEntries: { binding: number; hasDynamicOffset: boolean }[] };
		return { label: desc.label ?? "", layoutEntries: bgl.layoutEntries, entries } as MockBindGroup;
	}
	createComputePipeline(desc: { label?: string; compute: { module: V7GPUShaderModule; entryPoint?: string } }): V7GPUComputePipeline {
		this.createPipelineCalls += 1;
		return { label: desc.label ?? "", shaderLabel: (desc.compute.module as { label: string }).label } as MockPipeline;
	}
	createCommandEncoder(): V7GPUCommandEncoder {
		const ops: RecordedOp[] = [];
		return {
			beginComputePass: (): V7GPUComputePassEncoder => {
				let curPipe: MockPipeline | null = null;
				let curBg: MockBindGroup | null = null;
				let curDyn: number[] = [];
				return {
					setPipeline: (p) => { curPipe = p as MockPipeline; },
					setBindGroup: (_idx, bg, dyn) => {
						curBg = bg as MockBindGroup;
						curDyn = dyn ? Array.from(dyn) : [];
					},
					dispatchWorkgroups: (wx) => {
						ops.push({ kind: "dispatch", pipeline: curPipe!, bg: curBg!, dyn: curDyn.slice(), wx });
					},
					end: () => {},
				};
			},
			copyBufferToBuffer: (src, srcOff, dst, dstOff, size) => {
				ops.push({ kind: "copy", src: src as MockGPUBuffer, srcOff, dst: dst as MockGPUBuffer, dstOff, size });
			},
			clearBuffer: (buf, off = 0, size) => {
				const mb = buf as MockGPUBuffer;
				ops.push({ kind: "clear", buf: mb, off, size: size ?? mb.size - off });
			},
			finish: () => ({ ops }) as V7GPUCommandBuffer,
		};
	}

	private resolveBinding(bg: MockBindGroup, bindingIdx: number, dyn: number[]): { buf: MockGPUBuffer; off: number } {
		const entry = bg.entries.get(bindingIdx)!;
		let dynSlot = 0;
		let dynOff = 0;
		for (const le of bg.layoutEntries) {
			if (le.hasDynamicOffset) {
				if (le.binding === bindingIdx) { dynOff = dyn[dynSlot]!; break; }
				dynSlot += 1;
			}
		}
		return { buf: entry.buffer, off: entry.offset + dynOff };
	}

	private execKernel(pipe: MockPipeline, bg: MockBindGroup, dyn: number[], wx: number): void {
		if (pipe.label === "v7_gemvQ8") {
			const pBind = this.resolveBinding(bg, 0, dyn);
			const pU32 = new Uint32Array(pBind.buf.bytes.buffer, pBind.off, 12);
			const rows = pU32[0]!, cols = pU32[1]!, qBase = pU32[2]!, sBase = pU32[3]!;
			const xOff = pU32[4]!, biasOff = pU32[5]!, outOff = pU32[6]!, gateOff = pU32[7]!, flags = pU32[8]!;
			const wQ8 = new Uint32Array(this.resolveBinding(bg, 1, dyn).buf.bytes.buffer);
			const wScale = new Float32Array(this.resolveBinding(bg, 2, dyn).buf.bytes.buffer);
			const wF32 = new Float32Array(this.resolveBinding(bg, 3, dyn).buf.bytes.buffer);
			const act = new Float32Array(this.resolveBinding(bg, 4, dyn).buf.bytes.buffer);
			const wordsPerRow = cols >>> 2;
			const groupsPerRow = cols >>> 5;
			for (let row = 0; row < wx; row++) {
				if (row >= rows) continue;
				const qRowBase = qBase + row * wordsPerRow;
				const sRowBase = sBase + row * groupsPerRow;
				let acc = 0.0;
				for (let wIdx = 0; wIdx < wordsPerRow; wIdx++) {
					const sc = wScale[sRowBase + (wIdx >>> 3)]!;
					const packed = wQ8[qRowBase + wIdx]!;
					const cBase = xOff + (wIdx << 2);
					const dot4 =
						((packed << 24) >> 24) * act[cBase]! +
						((packed << 16) >> 24) * act[cBase + 1]! +
						((packed << 8) >> 24) * act[cBase + 2]! +
						(packed >> 24) * act[cBase + 3]!;
					acc = Math.fround(acc + Math.fround(dot4 * sc));
				}
				let val = acc;
				if (biasOff !== 0xffffffff) val = Math.fround(val + wF32[biasOff + row]!);
				if ((flags & GEMV_FLAG_GELU) !== 0) val = geluExactF32(val);
				else if ((flags & GEMV_FLAG_SILU) !== 0) val = Math.fround(val / (1.0 + Math.exp(-val)));
				const outIdx = outOff + row;
				if ((flags & GEMV_FLAG_ADD_RESIDUAL) !== 0) act[outIdx] = Math.fround(act[outIdx]! + val);
				else if ((flags & GEMV_FLAG_GATED_RESIDUAL) !== 0) act[outIdx] = Math.fround(act[outIdx]! + Math.fround(act[gateOff + row]! * val));
				else act[outIdx] = val;
			}
			return;
		}
		if (pipe.label === "v7_layerNorm") {
			const pDv = new DataView(this.resolveBinding(bg, 0, dyn).buf.bytes.buffer, this.resolveBinding(bg, 0, dyn).off, 32);
			const inOff = pDv.getUint32(0, true), outOff = pDv.getUint32(4, true), wOff = pDv.getUint32(8, true), bOff = pDv.getUint32(12, true);
			const preAddOff = pDv.getUint32(16, true), adaOff = pDv.getUint32(20, true), eps = pDv.getFloat32(24, true);
			const isAudio = new Uint32Array(this.resolveBinding(bg, 1, dyn).buf.bytes.buffer, this.resolveBinding(bg, 1, dyn).off, 8)[4]!;
			const wF32 = new Float32Array(this.resolveBinding(bg, 2, dyn).buf.bytes.buffer);
			const act = new Float32Array(this.resolveBinding(bg, 3, dyn).buf.bytes.buffer);
			const doPreAdd = preAddOff !== 0xffffffff && isAudio !== 0;
			let sum = 0.0;
			for (let i = 0; i < V7_ACOUSTIC_DIM; i++) {
				let v = act[inOff + i]!;
				if (doPreAdd) { v = Math.fround(v + act[preAddOff + i]!); act[inOff + i] = v; }
				sum += v;
			}
			const mean = sum / V7_ACOUSTIC_DIM;
			let varSum = 0.0;
			for (let i = 0; i < V7_ACOUSTIC_DIM; i++) { const d = act[inOff + i]! - mean; varSum += d * d; }
			const inv = 1.0 / Math.sqrt(varSum / V7_ACOUSTIC_DIM + eps);
			for (let i = 0; i < V7_ACOUSTIC_DIM; i++) {
				let y = (act[inOff + i]! - mean) * inv;
				if (wOff !== 0xffffffff) y = y * wF32[wOff + i]! + wF32[bOff + i]!;
				if (adaOff !== 0xffffffff) y = y * (1.0 + act[adaOff + 512 + i]!) + act[adaOff + i]!;
				act[outOff + i] = Math.fround(y);
			}
			return;
		}
		if (pipe.label === "v7_ropeKvWrite") {
			const layerIdx = new Uint32Array(this.resolveBinding(bg, 0, dyn).buf.bytes.buffer, this.resolveBinding(bg, 0, dyn).off, 4)[0]!;
			const stU32 = new Uint32Array(this.resolveBinding(bg, 1, dyn).buf.bytes.buffer, this.resolveBinding(bg, 1, dyn).off, 8);
			const pos = stU32[0]!, writeSlot = stU32[2]!;
			const act = new Float32Array(this.resolveBinding(bg, 2, dyn).buf.bytes.buffer);
			const kvK = new Float32Array(this.resolveBinding(bg, 3, dyn).buf.bytes.buffer);
			const kvV = new Float32Array(this.resolveBinding(bg, 4, dyn).buf.bytes.buffer);
			for (let h = 0; h < V7_NUM_HEADS; h++) {
				const hOff = h * 64, qBase = V7_ACT_LAYOUT.Q + hOff, kBase = V7_ACT_LAYOUT.K + hOff, vBase = V7_ACT_LAYOUT.V + hOff;
				const kvOff = (layerIdx * V7_MAX_KV + writeSlot) * V7_ACOUSTIC_DIM + hOff;
				for (let i = 0; i < 32; i++) {
					const ang = pos * Math.pow(10000.0, -(2 * i) / 64.0);
					const c = Math.cos(ang), s = Math.sin(ang);
					const q0 = act[qBase + i]!, q1 = act[qBase + 32 + i]!;
					act[qBase + i] = Math.fround(q0 * c - q1 * s);
					act[qBase + 32 + i] = Math.fround(q1 * c + q0 * s);
					const k0 = act[kBase + i]!, k1 = act[kBase + 32 + i]!;
					kvK[kvOff + i] = Math.fround(k0 * c - k1 * s);
					kvK[kvOff + 32 + i] = Math.fround(k1 * c + k0 * s);
					kvV[kvOff + i] = act[vBase + i]!;
					kvV[kvOff + 32 + i] = act[vBase + 32 + i]!;
				}
			}
			return;
		}
		if (pipe.label === "v7_causalSdpa") {
			const layerIdx = new Uint32Array(this.resolveBinding(bg, 0, dyn).buf.bytes.buffer, this.resolveBinding(bg, 0, dyn).off, 4)[0]!;
			const stU32 = new Uint32Array(this.resolveBinding(bg, 1, dyn).buf.bytes.buffer, this.resolveBinding(bg, 1, dyn).off, 8);
			const curLen = stU32[1]!, kvHead = stU32[3]!;
			const act = new Float32Array(this.resolveBinding(bg, 2, dyn).buf.bytes.buffer);
			const kvK = new Float32Array(this.resolveBinding(bg, 3, dyn).buf.bytes.buffer);
			const kvV = new Float32Array(this.resolveBinding(bg, 4, dyn).buf.bytes.buffer);
			const layerBase = layerIdx * V7_MAX_KV * V7_ACOUSTIC_DIM;
			const scores = new Float32Array(curLen);
			for (let h = 0; h < V7_NUM_HEADS; h++) {
				const hOff = h * 64;
				let maxS = -3.4028234e38;
				for (let t = 0; t < curLen; t++) {
					const slot = (kvHead + t) & (V7_MAX_KV - 1);
					const kBase = layerBase + slot * V7_ACOUSTIC_DIM + hOff;
					let dot = 0.0;
					for (let d = 0; d < 64; d++) dot += act[V7_ACT_LAYOUT.Q + hOff + d]! * kvK[kBase + d]!;
					const sc = dot * 0.125;
					scores[t] = sc;
					if (sc > maxS) maxS = sc;
				}
				let sumE = 0.0;
				for (let t = 0; t < curLen; t++) { const e = Math.exp(scores[t]! - maxS); scores[t] = e; sumE += e; }
				const invSum = 1.0 / sumE;
				for (let d = 0; d < 64; d++) {
					let acc = 0.0;
					for (let t = 0; t < curLen; t++) {
						const slot = (kvHead + t) & (V7_MAX_KV - 1);
						acc += scores[t]! * invSum * kvV[layerBase + slot * V7_ACOUSTIC_DIM + hOff + d]!;
					}
					act[V7_ACT_LAYOUT.ATTN + hOff + d] = Math.fround(acc);
				}
			}
			return;
		}
		if (pipe.label === "v7_copyCondToX") {
			const stageIdx = new Uint32Array(this.resolveBinding(bg, 1, dyn).buf.bytes.buffer, this.resolveBinding(bg, 1, dyn).off, 8)[5]!;
			const act = new Float32Array(this.resolveBinding(bg, 3, dyn).buf.bytes.buffer);
			const src = V7_ACT_LAYOUT.COND_STAGE + stageIdx * V7_ACOUSTIC_DIM;
			for (let i = 0; i < V7_ACOUSTIC_DIM; i++) act[V7_ACT_LAYOUT.X + i] = act[src + i]!;
			return;
		}
		if (pipe.label === "v7_eosAndFlowCond") {
			const mp = new Uint32Array(this.resolveBinding(bg, 0, dyn).buf.bytes.buffer, this.resolveBinding(bg, 0, dyn).off, 8);
			const wF32 = new Float32Array(this.resolveBinding(bg, 2, dyn).buf.bytes.buffer);
			const act = new Float32Array(this.resolveBinding(bg, 3, dyn).buf.bytes.buffer);
			let dot = 0.0;
			for (let i = 0; i < V7_ACOUSTIC_DIM; i++) {
				const cb = act[V7_ACT_LAYOUT.CBASE + i]!;
				dot += wF32[mp[0]! + i]! * cb;
				act[V7_ACT_LAYOUT.CFLOW + i] = Math.fround(cb + act[V7_ACT_LAYOUT.AFF_FLOW + i]!);
			}
			act[V7_ACT_LAYOUT.OUT_LAT_EOS + V7_LATENT_DIM] = Math.fround(dot + wF32[mp[1]!]!);
			return;
		}
		if (pipe.label === "v7_finalizeLatent") {
			const mp = new Uint32Array(this.resolveBinding(bg, 0, dyn).buf.bytes.buffer, this.resolveBinding(bg, 0, dyn).off, 8);
			const wF32 = new Float32Array(this.resolveBinding(bg, 2, dyn).buf.bytes.buffer);
			const act = new Float32Array(this.resolveBinding(bg, 3, dyn).buf.bytes.buffer);
			for (let i = 0; i < V7_LATENT_DIM; i++) {
				const z1n = Math.fround(act[V7_ACT_LAYOUT.Z0 + i]! + act[V7_ACT_LAYOUT.VEL + i]!);
				act[V7_ACT_LAYOUT.ZPREV + i] = z1n;
				act[V7_ACT_LAYOUT.OUT_LAT_EOS + i] = Math.fround(z1n * wF32[mp[3]! + i]! + wF32[mp[2]! + i]!);
			}
			return;
		}
		throw new Error(`Unknown mock kernel: ${pipe.label}`);
	}
}

describe.if(HAS_REAL_PACK)("TalkerV10-Duplex VH-108B (pack_488f1b3f8be7) — Real-Weights Parity", () => {
	function loadPack() {
		const manifest = JSON.parse(readFileSync(join(PACK_DIR, "manifest.json"), "utf8")) as TalkerV10Q8Manifest;
		const q8Bin = new Uint8Array(readFileSync(join(PACK_DIR, "weights_q8_g32.bin")));
		const f32Bin = new Uint8Array(readFileSync(join(PACK_DIR, "weights_f32.bin")));
		const f16Bin = new Uint8Array(readFileSync(join(PACK_DIR, "buffers_f16.bin")));
		return loadTalkerV10Q8Pack(manifest, q8Bin, f32Bin, f16Bin);
	}

	test("6. Fail-closed zero-text-path guard allocates 0 GPU buffers on poisoned manifest", () => {
		const pack = loadPack();
		const dev = new MockWebGPUDevice();
		expect(() =>
			TalkerV10DuplexV7WebGPU.create(dev, { ...pack, manifest: { ...pack.manifest, zero_text_path_verified: false } }),
		).toThrow(/zero-text-path/i);
		expect(dev.createBufferCalls).toBe(0);
	});

	test("7. Exact parity vs VH-108B ref_trace.json & CPU runtime + refreshAudioBatch bit-identity", async () => {
		const pack = loadPack();
		const ref = JSON.parse(readFileSync(join(PACK_DIR, "ref_trace.json"), "utf8")) as {
			h_seq: number[][];
			z0_seq: number[][];
			emitted_counts: number[];
			affect_a: number[];
			eos_logits: number[];
			latents: number[][];
		};

		const cpuRt = new TalkerV10DuplexV7Q8Runtime(pack);
		const dev = new MockWebGPUDevice();
		const gpuRt = TalkerV10DuplexV7WebGPU.create(dev, pack, { maxAudioReplayFrames: 256 });
		expect(gpuRt.memoryStats.totalGpuMiB).toBeLessThan(60.0);
		const initBufs = dev.createBufferCalls;
		const initBgs = dev.createBindGroupCalls;
		const initPipes = dev.createPipelineCalls;

		let maxAffRef = 0;
		for (let i = 0; i < ref.h_seq.length; i++) {
			const h = Float32Array.from(ref.h_seq[i]!);
			const rCpu = cpuRt.pushHiddenToken(h);
			const rGpu = gpuRt.pushHiddenToken(h);
			expect(rGpu.emittedConds).toBe(ref.emitted_counts[i]!);
			expect(rGpu.emittedConds).toBe(rCpu.emittedConds);
			expect(Object.is(rGpu.affectA, rCpu.affectA)).toBe(true);
			maxAffRef = Math.max(maxAffRef, Math.abs(rGpu.affectA - ref.affect_a[i]!));
		}

		let maxEosRef = 0;
		let maxLatRef = 0;
		let maxEosCpu = 0;
		let maxLatCpu = 0;
		for (let f = 0; f < ref.z0_seq.length; f++) {
			const z0 = Float32Array.from(ref.z0_seq[f]!);
			const cOut = cpuRt.stepAudioFrame(z0);
			const gOut = await gpuRt.stepAudioFrame(z0);
			maxEosRef = Math.max(maxEosRef, Math.abs(gOut.eosLogit - ref.eos_logits[f]!));
			maxEosCpu = Math.max(maxEosCpu, Math.abs(gOut.eosLogit - cOut.eosLogit));
			for (let d = 0; d < V7_LATENT_DIM; d++) {
				maxLatRef = Math.max(maxLatRef, Math.abs(gOut.latent[d]! - ref.latents[f]![d]!));
				maxLatCpu = Math.max(maxLatCpu, Math.abs(gOut.latent[d]! - cOut.latent[d]!));
			}
		}

		console.log(
			`[VH-108B Parity] VRAM=${gpuRt.memoryStats.totalGpuMiB.toFixed(2)} MiB | ` +
				`vs Py ref: maxAff=${maxAffRef.toExponential(2)} maxEos=${maxEosRef.toExponential(2)} maxLat=${maxLatRef.toExponential(2)} | ` +
				`vs CPU: maxEos=${maxEosCpu.toExponential(2)} maxLat=${maxLatCpu.toExponential(2)}`,
		);
		expect(maxAffRef).toBeLessThan(1e-6);
		expect(maxEosRef).toBeLessThan(2e-5);
		expect(maxLatRef).toBeLessThan(5e-5);
		expect(maxEosCpu).toBeLessThan(2e-5);
		expect(maxLatCpu).toBeLessThan(5e-5);

		// Bit-exact refreshAudioBatch vs sequential refreshAudio
		const devSeq = new MockWebGPUDevice();
		const rtSeq = TalkerV10DuplexV7WebGPU.create(devSeq, pack, { maxAudioReplayFrames: 256 });
		gpuRt.reset();
		const h0 = Float32Array.from(ref.h_seq[0]!);
		const h1 = Float32Array.from(ref.h_seq[1]!);
		const h2 = Float32Array.from(ref.h_seq[2]!);
		const h3 = Float32Array.from(ref.h_seq[3]!);
		const z0 = Float32Array.from(ref.z0_seq[0]!);
		const z1 = Float32Array.from(ref.z0_seq[1]!);
		const z2 = Float32Array.from(ref.z0_seq[2]!);

		gpuRt.pushHiddenToken(h0);
		gpuRt.pushHiddenToken(h1);
		rtSeq.pushHiddenToken(h0);
		rtSeq.pushHiddenToken(h1);
		await gpuRt.stepAudioFrame(z0);
		await gpuRt.stepAudioFrame(z1);
		await rtSeq.stepAudioFrame(z0);
		await rtSeq.stepAudioFrame(z1);

		const bRes = gpuRt.refreshAudioBatch([h2, h3]);
		const s1 = rtSeq.refreshAudio(h2);
		const s2 = rtSeq.refreshAudio(h3);
		expect(bRes.emittedConds).toBe(s1.emittedConds + s2.emittedConds);
		const ob = await gpuRt.stepAudioFrame(z2);
		const os = await rtSeq.stepAudioFrame(z2);
		expect(Object.is(ob.eosLogit, os.eosLogit)).toBe(true);
		for (let d = 0; d < V7_LATENT_DIM; d++) {
			expect(Object.is(ob.latent[d], os.latent[d])).toBe(true);
		}

		expect(dev.createBufferCalls).toBe(initBufs);
		expect(dev.createBindGroupCalls).toBe(initBgs);
		expect(dev.createPipelineCalls).toBe(initPipes);
		gpuRt.destroy();
		rtSeq.destroy();
		expect(dev.createdBuffers.every((b) => b.destroyed)).toBe(true);
	}, 60000);
});
