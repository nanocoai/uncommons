// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Uncommons contributors
//
// TalkerV9 1-thread CPU-WASM speaker engine built on Apache-2.0 blixt/phonon
// (native Juniper voice, 0 MiB WebGPU VRAM, zero external HF fetches).

import { readVoice, unpackModel, withoutWeights } from "./checkpoint.ts";
import { FRAME } from "./codec.ts";
import { CpuGraph, instantiate, simdLevel } from "./cpu.ts";
import { PhononEngine, TEXT_MAX } from "./engine.ts";
import { paceForSpeed } from "./pace.ts";
import { SAMPLE_RATE, WordTimes, type Span, type Word } from "./timing.ts";
import { Tokenizer, type TokenizerJson } from "./tokenizer.ts";
import { TALKER_V9_PACK } from "./adapter.ts";

export { FRAME, SAMPLE_RATE, TEXT_MAX };
export type { Span, Word };

export interface TalkerV9Assets {
	readonly weightsInt8: Uint8Array;
	readonly tokenizerJson: Uint8Array;
	readonly voiceSafetensors: Uint8Array;
	readonly wasmRelaxed: Uint8Array;
	readonly wasmSimd: Uint8Array;
	readonly voiceName?: string;
}

export interface TalkerV9SpeakOptions {
	readonly speed?: number;
	readonly seed?: number;
	readonly temperature?: number;
	readonly cancelled?: () => boolean;
	readonly onAudio?: (samples: Float32Array, meta: { chunkMs: number; frames: number }) => void | Promise<void>;
	readonly onWord?: (word: Word) => void;
}

export interface TalkerV9SpeakResult {
	readonly chunks: Float32Array[];
	readonly words: Word[];
	readonly tokens: Span[];
	readonly sampleRate: number;
	readonly cancelled: boolean;
}

export interface TalkerV9Engine {
	readonly simd: "relaxed" | "simd";
	readonly voiceName: string;
	readonly memoryBytes: number;
	reset(): void;
	speakChunk(text: string, opts?: TalkerV9SpeakOptions): Promise<TalkerV9SpeakResult>;
	dispose(): void;
}

function splitToTextWindow(text: string, count: (s: string) => number): string[] {
	if (count(text) <= TEXT_MAX) return [text];
	const out: string[] = [];
	let part = "";
	const add = (piece: string) => {
		if (part && count(part + piece) > TEXT_MAX) {
			out.push(part);
			part = "";
		}
		if (count(piece) <= TEXT_MAX) part += piece;
		else if (/\s/.test(piece.trim())) for (const word of piece.split(/(?<=\s)/)) add(word);
		else for (let i = 0; i < piece.length; i += 32) add(piece.slice(i, i + 32));
	};
	for (const sentence of text.match(/[^.!?]+(?:[.!?]+|$)\s*/g) ?? [text]) add(sentence);
	if (part) out.push(part);
	return out.map((p) => p.trim()).filter(Boolean);
}

/**
 * Instantiate TalkerV9 (Phonon-31M int8 + Juniper) on 1 CPU-WASM thread with 0 MiB WebGPU VRAM.
 * All weights, tokenizer, voice latents, and WASM bytes come strictly from SHA-256-verified OPFS buffers.
 */
export async function createTalkerV9(assets: TalkerV9Assets): Promise<TalkerV9Engine> {
	const simd = simdLevel();
	if (!simd) {
		throw new Error("TalkerV9 requires WebAssembly SIMD128 support in this browser.");
	}
	const wasmBytes = simd === "relaxed" ? assets.wasmRelaxed : assets.wasmSimd;
	if (!wasmBytes || wasmBytes.byteLength < 1024) {
		throw new Error(`TalkerV9 missing ${simd} WebAssembly module bytes.`);
	}
	const packedCopy = new Uint8Array(assets.weightsInt8.byteLength);
	packedCopy.set(assets.weightsInt8);
	const model = unpackModel(packedCopy.buffer);

	const initialBytes = model.blob.byteLength + 64 * 1024 * 1024;
	const inst = await instantiate(wasmBytes, false, initialBytes);
	const baseHeap = Math.ceil(Number(inst.exports.__heap_base.value) / 64) * 64;
	const graph = new CpuGraph(inst.exports, model, { threads: 1, heap: baseHeap });
	const bestTile = graph.fastestTile();
	graph.tune({ tile: bestTile, gemv: "int16" });

	const align = TALKER_V9_PACK.align;
	let engine: PhononEngine<unknown, unknown> | null = new PhononEngine(graph, withoutWeights(model), align);
	await engine.ready();

	const tokJson = JSON.parse(new TextDecoder().decode(assets.tokenizerJson)) as TokenizerJson;
	const tokenizer = new Tokenizer(tokJson);
	const voiceName = assets.voiceName ?? TALKER_V9_PACK.defaultVoice;
	const voiceCopy = new Uint8Array(assets.voiceSafetensors.byteLength);
	voiceCopy.set(assets.voiceSafetensors);
	const voiceLatents = readVoice(voiceCopy.buffer);
	engine.preloadVoice(voiceName, voiceLatents);

	const memoryBytes = inst.memory.buffer.byteLength;
	let disposed = false;

	return {
		simd,
		voiceName,
		memoryBytes,
		reset() {
			// PhononEngine resets codec & LM caches at the start of every synthesize() call.
		},
		async speakChunk(text: string, opts: TalkerV9SpeakOptions = {}): Promise<TalkerV9SpeakResult> {
			if (disposed || !engine) {
				throw new Error("TalkerV9 engine has been disposed.");
			}
			const clean = text.trim();
			if (!clean) {
				return { chunks: [], words: [], tokens: [], sampleRate: SAMPLE_RATE, cancelled: false };
			}
			const speed = opts.speed ?? 1.0;
			const seed = opts.seed ?? 1;
			const cancelled = opts.cancelled ?? (() => false);
			const pace = paceForSpeed(speed);
			const parts = splitToTextWindow(clean, (s) => tokenizer.encode(s).length);

			const allChunks: Float32Array[] = [];
			const allWords: Word[] = [];
			const allTokens: Span[] = [];
			let cursorSec = 0;

			for (let pIdx = 0; pIdx < parts.length; pIdx++) {
				if (cancelled()) {
					return { chunks: allChunks, words: allWords, tokens: allTokens, sampleRate: SAMPLE_RATE, cancelled: true };
				}
				const part = parts[pIdx]!;
				const ids = tokenizer.encode(part);
				if (ids.length === 0) continue;

				const shift = <S extends Span>(s: S): S => ({ ...s, start: s.start + cursorSec, end: s.end + cursorSec });
				const shiftWord = (w: Word): Word => ({ ...shift(w), tokens: w.tokens.map(shift) });
				const times = new WordTimes(
					ids.map((id) => tokenizer.pieces[id] ?? ""),
					align.lag,
					opts.onWord ? (w) => opts.onWord!(shiftWord(w)) : undefined,
				);

				let lastChunkAt = performance.now();
				let partSamples = 0;
				const res = await engine.synthesize(ids, voiceName, {
					seed: seed + pIdx,
					words: part.split(/\s+/).filter(Boolean).length,
					pace,
					...(opts.temperature !== undefined ? { temperature: opts.temperature } : {}),
					cancelled,
					onRows: (rows) => times.addRows(rows),
					onChunk: async (samples) => {
						const now = performance.now();
						const chunkMs = Math.max(0.01, now - lastChunkAt);
						lastChunkAt = now;
						partSamples += samples.length;
						times.addAudio(samples);
						allChunks.push(samples);
						const frames = Math.max(1, Math.round(samples.length / FRAME));
						if (opts.onAudio && !cancelled()) {
							await opts.onAudio(samples, { chunkMs, frames });
						}
					},
				});

				if (!res || cancelled()) {
					return { chunks: allChunks, words: allWords, tokens: allTokens, sampleRate: SAMPLE_RATE, cancelled: true };
				}
				const timed = times.finish();
				for (const w of timed.words) allWords.push(shiftWord(w));
				for (const t of timed.tokens) allTokens.push(shift(t));
				cursorSec += partSamples / SAMPLE_RATE;
			}

			return { chunks: allChunks, words: allWords, tokens: allTokens, sampleRate: SAMPLE_RATE, cancelled: false };
		},
		dispose() {
			if (disposed) return;
			disposed = true;
			engine = null;
		},
	};
}
