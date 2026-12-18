// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Uncommons contributors
//
// Binds TalkerV9 (1-thread CPU-WASM Phonon-31M Juniper, 0 MiB WebGPU VRAM) to
// createV7IqVoice's streaming 1920-sample (80 ms) 24 kHz audio block protocol.
// Requires ZERO GPU->CPU layer-48 hidden-state readbacks from 26B Inkling 2 Mini.

import {
	DuplexWordTimeline,
	FirstCommaOrSentChunker,
	type StreamChunk,
	type ThinkingBridgeController,
} from "./adapter.ts";
import { FRAME, SAMPLE_RATE, type TalkerV9Engine } from "./voice.ts";

type Decoder = { push(id: number): string; flush(): string };
type Emit = (audio: Float32Array, delta: string, stepMs: number, draining: boolean) => Promise<void>;

const SILENT_BLOCK_DB = -45;
const FADE_SAMPLES = Math.floor(SAMPLE_RATE * 0.01); // 10 ms = 240 samples

function blockRmsDbfs(block: Float32Array): number {
	let sum = 0;
	for (let i = 0; i < block.length; i++) {
		const v = block[i]!;
		sum += v * v;
	}
	const rms = Math.sqrt(sum / Math.max(1, block.length));
	return rms <= 1e-6 ? -120 : 20 * Math.log10(rms);
}

function applyFadeIn(block: Float32Array): Float32Array {
	const out = new Float32Array(block);
	const n = Math.min(FADE_SAMPLES, out.length);
	for (let i = 0; i < n; i++) out[i] = out[i]! * (i / n);
	return out;
}

function applyFadeOut(block: Float32Array): Float32Array {
	const out = new Float32Array(block);
	const n = Math.min(FADE_SAMPLES, out.length);
	for (let i = 0; i < n; i++) out[out.length - 1 - i] = out[out.length - 1 - i]! * (i / n);
	return out;
}

export interface TalkerV9ReplyController {
	readonly stageLabel: string;
	reset(): void;
	open(
		decode: Decoder,
		spell: (s: string) => string,
		check: () => void,
		emit: Emit,
	): {
		readonly stageLabel: string;
		start(): Promise<void>;
		push(id: number, token: number): Promise<string>;
		finish(token: number, budget: number): Promise<string>;
		getHeardPrefix(playedSec: number): ReturnType<DuplexWordTimeline["getHeardPrefix"]>;
	};
}

export interface TalkerV9ReplyOptions {
	readonly temperature?: number;
}

export function createV9Reply(
	talker: Pick<TalkerV9Engine, "reset" | "speakChunk">,
	seed: () => number = () => 271821,
	bridge?: ThinkingBridgeController,
	opts?: TalkerV9ReplyOptions,
): TalkerV9ReplyController {
	const stageLabel = "Speaking via TalkerV9.5 (Juniper)…";

	function open(
		decode: Decoder,
		_spell: (s: string) => string,
		check: () => void,
		emit: Emit,
	) {
		const chunker = new FirstCommaOrSentChunker();
		const timeline = new DuplexWordTimeline();
		const turnSeed = seed() >>> 0;
		let pendingDelta = "";
		let chunkIndex = 0;
		let aborted = false;

		const isCancelled = (): boolean => {
			if (aborted) return true;
			try {
				check();
				return false;
			} catch {
				aborted = true;
				return true;
			}
		};

		async function emitSingleBlock(block: Float32Array, stepMs: number, draining: boolean) {
			check();
			let aligned = block;
			if (aligned.length !== FRAME) {
				aligned = new Float32Array(FRAME);
				aligned.set(block.subarray(0, Math.min(block.length, FRAME)));
			}
			const delta = pendingDelta;
			pendingDelta = "";
			await emit(aligned, delta, stepMs, draining);
			check();
		}

		async function speakStreamChunk(chunk: StreamChunk, draining: boolean) {
			check();
			const myChunkIndex = chunkIndex++;
			const isFirst = myChunkIndex === 0;
			let chunkAudibleStarted = false;
			let trimLeadBlocks = 0;
			let emittedAudioBlocks = 0;
			const heldSilent: Float32Array[] = [];
			const skipped: number[] = [];
			let sourceSamples = 0;

			const res = await talker.speakChunk(chunk.text, {
				speed: chunk.speed,
				seed: turnSeed + myChunkIndex * 997,
				...(opts?.temperature !== undefined ? { temperature: opts.temperature } : {}),
				cancelled: isCancelled,
				onAudio: async (samples, meta) => {
					check();
					const frames = Math.max(1, Math.ceil(samples.length / FRAME));
					const msPerRow = Number((meta.chunkMs / frames).toFixed(2));
					for (let offset = 0; offset < samples.length; offset += FRAME) {
						check();
						const rawSlice = samples.subarray(offset, Math.min(samples.length, offset + FRAME));
						let block: Float32Array;
						if (rawSlice.length === FRAME) {
							block = rawSlice.slice();
						} else {
							block = new Float32Array(FRAME);
							block.set(rawSlice);
						}
						sourceSamples += FRAME;
						const rmsDb = blockRmsDbfs(block);
						if (!chunkAudibleStarted && !isFirst && rmsDb < SILENT_BLOCK_DB) {
							trimLeadBlocks++;
							continue;
						}
						if (rmsDb >= SILENT_BLOCK_DB || !chunkAudibleStarted) {
							if (heldSilent.length > 0) {
								for (const s of heldSilent) {
									await emitSingleBlock(s, msPerRow, draining);
									emittedAudioBlocks++;
								}
								heldSilent.length = 0;
							}
							// Always apply 10 ms onset fade-in on the first emitted block of every chunk (including chunk 0)
							// to eliminate Mimi decoder's deterministic sample-0 impulse click with 0 ms latency cost (#27350).
							const shaped = emittedAudioBlocks === 0 ? applyFadeIn(block) : block;
							if (rmsDb >= SILENT_BLOCK_DB) chunkAudibleStarted = true;
							await emitSingleBlock(shaped, msPerRow, draining);
							emittedAudioBlocks++;
						} else {
							// Buffer trailing quiet blocks so mid-sentence breaths survive while excess 636 ms end-tails trim cleanly.
							if (heldSilent.length < 12) heldSilent.push(block);
							else skipped.push(sourceSamples - FRAME);
						}
					}
				},
			});

			check();
			if (res.cancelled) return;

			// Emit at most one soft-faded trailing decay block if present, then any inter-chunk pause gap.
			let trailingSilenceBlocks = 0;
			if (heldSilent.length > 0) {
				await emitSingleBlock(applyFadeOut(heldSilent[0]!), 0.1, draining);
				emittedAudioBlocks++;
				trailingSilenceBlocks = 1;
				heldSilent.length = 0;
			}
			const targetGapBlocks = chunk.gapAfterMs >= 160 ? 2 : chunk.gapAfterMs >= 60 ? 1 : 0;
			const extraGapBlocks = Math.max(0, targetGapBlocks - trailingSilenceBlocks);
			for (let g = 0; g < extraGapBlocks; g++) {
				await emitSingleBlock(new Float32Array(FRAME), 0.1, draining);
			}

			const audioDurSec = (emittedAudioBlocks * FRAME) / SAMPLE_RATE;
			const gapSec = (extraGapBlocks * FRAME) / SAMPLE_RATE;
			const trimLeadSec = (trimLeadBlocks * FRAME) / SAMPLE_RATE;
			// A long internal pause can lose whole frames. Subtract only the
			// skipped samples preceding each boundary, including partial overlap.
			const retainedTime = (seconds: number) => {
				const at = Math.round(seconds * SAMPLE_RATE);
				let kept = at;
				for (const start of skipped) {
					if (start >= at) break;
					kept -= Math.min(FRAME, at - start);
				}
				return kept / SAMPLE_RATE;
			};
			const labels = skipped.length
				? res.words.map(w => ({ text: w.text, start: retainedTime(w.start), end: retainedTime(w.end) }))
				: res.words;
			timeline.addChunkWords(labels, audioDurSec, gapSec, trimLeadSec);
		}

		async function start(): Promise<void> {
			check();
			chunker.reset(undefined, bridge?.hasPlayedBridge());
			bridge?.closeTurn();
			timeline.reset();
			pendingDelta = "";
			chunkIndex = 0;
		}

		async function push(id: number, _token: number): Promise<string> {
			check();
			const piece = decode.push(id);
			pendingDelta += piece;
			const ready = chunker.push(piece);
			for (const chunk of ready) {
				await speakStreamChunk(chunk, false);
			}
			return piece;
		}

		async function finish(_token: number, _budget: number): Promise<string> {
			check();
			const tail = decode.flush();
			pendingDelta += tail;
			if (tail) {
				const more = chunker.push(tail);
				for (const chunk of more) {
					await speakStreamChunk(chunk, true);
				}
			}
			const last = chunker.flush();
			if (last) {
				await speakStreamChunk(last, true);
			}
			return tail;
		}

		return {
			stageLabel,
			start,
			push,
			finish,
			getHeardPrefix: (playedSec: number) => timeline.getHeardPrefix(playedSec),
		};
	}

	return {
		stageLabel,
		reset: () => talker.reset(),
		open,
	};
}
