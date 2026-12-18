// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// True Single-Stream Latent-to-Speech Voice Adapter (`TalkerV10-Duplex` + `MimiV18WebGPU`).
// ZERO text-to-TTS handoff: consumes frozen 26B Inkling 2 Mini post-AttnRes & final-RMSNorm
// layer-48 `h_AFTER_tok` (`Float32Array(2304)`) directly from `onFinalTap`, steps the 1-step
// distilled LSD FlowHead on WebGPU, and hands the 128-byte latent buffer zero-copy on-GPU to
// `MimiV18WebGPU` in a single `GPUCommandEncoder` submission (~4.2 ms per 80 ms 24 kHz frame).

import { FRAME } from "../talker-v9/codec.ts";
import { openMimiV18Gpu, type MimiV18GpuDecoder } from "../talker-v9/mimi-gpu.ts";
import {
	loadTalkerV10Q8Pack,
	MIMI_SAMPLE_RATE,
	type TalkerV10Q8Manifest,
	V7_INKLING_DIM,
	V7_LATENT_DIM,
	V7_MAX_KV,
	V7_MAX_SLOTS,
} from "./talker_v10_duplex_v7_q8_runtime.ts";
import {
	TalkerV10DuplexV7WebGPU,
	V7_MAX_AUDIO_REPLAY,
	type V7GPUCommandEncoder,
	type V7GPUDevice,
} from "./talker_v10_duplex_v7_webgpu.ts";

export { FRAME as TALKER_V10_FRAME_SAMPLES, MIMI_SAMPLE_RATE as TALKER_V10_SAMPLE_RATE, V7_MAX_AUDIO_REPLAY };

type Decoder = { push(id: number): string; flush(): string };
type Emit = (audio: Float32Array, delta: string, stepMs: number, draining: boolean) => Promise<void>;

export const TALKER_V10_DEFAULT_TEMPERATURE = 0.65;
export const TALKER_V10_DEFAULT_SEED = 0x10361037;
export const TALKER_V10_FRAME_MS = 80;
export const TALKER_V10_START_TOKENS = 4;
export const TALKER_V10_INITIAL_FRAMES = 4;
export const TALKER_V10_REFRESH_BATCH_TOKENS = 4;
export const TALKER_V10_LOW_WATER_MS = 240;
export const TALKER_V10_TARGET_BUFFER_MS = 560;
export const TALKER_V10_MIN_REFILL_FRAMES = 2;
export const TALKER_V10_EOS_MIN_FRAME = 5;
export const TALKER_V10_EOS_THRESHOLD = -4.0;
export const TALKER_V10_FRAMES_AFTER_EOS = 3;

const INKLING_SPECIAL_TOKEN_MIN_ID = 199998;
const FADE_SAMPLES = Math.floor(MIMI_SAMPLE_RATE * 0.01); // 10 ms = 240 samples

/**
 * Deterministic xorshift32 + Box-Muller Gaussian noise generator matching the verified
 * TalkerV10-Duplex `t = 0.65` evaluation distribution (`N(0, sqrt(temperature))`).
 */
export function fixedNoise(
	seed: number = TALKER_V10_DEFAULT_SEED,
	temperature: number = TALKER_V10_DEFAULT_TEMPERATURE,
): () => Float32Array {
	if (!Number.isFinite(temperature) || temperature < 0) {
		throw new RangeError(`Invalid TalkerV10 noise temperature: ${String(temperature)}`);
	}
	let state = (seed >>> 0) || 1;
	const rand = () => {
		state ^= state << 13;
		state ^= state >>> 17;
		state ^= state << 5;
		return ((state >>> 0) + 0.5) / 4294967296;
	};
	const z = new Float32Array(V7_LATENT_DIM);
	const twoTemp = 2 * temperature;
	return () => {
		if (twoTemp === 0) {
			z.fill(0);
			return z;
		}
		for (let j = 0; j < V7_LATENT_DIM; j += 2) {
			const r = Math.sqrt(-twoTemp * Math.log(rand()));
			const a = 2 * Math.PI * rand();
			z[j] = r * Math.cos(a);
			z[j + 1] = r * Math.sin(a);
		}
		return z;
	};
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

export interface TalkerV10Assets {
	readonly manifestJson: Uint8Array;
	readonly weightsQ8Bin: Uint8Array;
	readonly weightsF32Bin: Uint8Array;
	readonly buffersF16Bin: Uint8Array;
	readonly mimiManifestBytes: Uint8Array;
	readonly mimiCodecQ8Bytes: Uint8Array;
}

export interface TalkerV10EngineLike {
	readonly waveTag: string;
	readonly memoryBytes: number;
	readonly maxAudioFrames: number;
	reset(): void;
	pushHiddenToken(h: Float32Array): { emittedConds: number; affectA: number; rawAffectA: number };
	refreshAudioBatch(states: readonly Float32Array[]): {
		tokensAdded: number;
		emittedConds: number;
		replayedFrames: number;
		affectA: number;
		rawAffectA: number;
	};
	getKvLen(): number;
	stepDecodedFrame(z0: Float32Array): Promise<{ audio: Float32Array; eosLogit: number }>;
	dispose(): void;
}

export interface TalkerV10Engine extends TalkerV10EngineLike {
	readonly talker: TalkerV10DuplexV7WebGPU;
	readonly mimi: MimiV18GpuDecoder;
}

/**
 * Instantiate the joint WebGPU TalkerV10-Duplex V7 + MimiV18WebGPU single-stream engine
 * (~56.76 MiB TalkerV10 + ~19.29 MiB MimiV18 = ~76.05 MiB total VRAM, zero text tensors).
 * The caller retains ownership of `device`; `dispose()` releases only speaker/codec buffers.
 */
export async function createTalkerV10(
	device: GPUDevice,
	assets: TalkerV10Assets,
	opts?: { readonly maxAudioReplayFrames?: number },
): Promise<TalkerV10Engine> {
	const manifest = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(assets.manifestJson)) as TalkerV10Q8Manifest;
	const pack = loadTalkerV10Q8Pack(manifest, assets.weightsQ8Bin, assets.weightsF32Bin, assets.buffersF16Bin);
	const maxAudioFrames = Math.max(
		80,
		Math.min(V7_MAX_AUDIO_REPLAY, Math.floor(opts?.maxAudioReplayFrames ?? V7_MAX_AUDIO_REPLAY)),
	);

	let talker: TalkerV10DuplexV7WebGPU | null = null;
	let mimi: MimiV18GpuDecoder | null = null;
	try {
		device.pushErrorScope("out-of-memory");
		device.pushErrorScope("validation");
		let validation: Promise<GPUError | null>;
		let memory: Promise<GPUError | null>;
		try {
			talker = TalkerV10DuplexV7WebGPU.create(device as unknown as V7GPUDevice, pack, {
				maxAudioReplayFrames: maxAudioFrames,
			});
		} finally {
			validation = device.popErrorScope();
			memory = device.popErrorScope();
		}
		const [valErr, oomErr] = await Promise.all([validation, memory, device.queue.onSubmittedWorkDone()]);
		if (valErr || oomErr) {
			throw new Error(`TalkerV10 WebGPU init error: ${(valErr ?? oomErr)!.message}`);
		}

		mimi = await openMimiV18Gpu(device, assets.mimiManifestBytes, assets.mimiCodecQ8Bytes);
		const rt = talker;
		const dec = mimi;
		const memoryBytes = rt.memoryStats.totalGpuBytes + dec.bytes;
		let disposed = false;

		return {
			waveTag: manifest.tag,
			memoryBytes,
			maxAudioFrames,
			talker: rt,
			mimi: dec,
			reset() {
				if (disposed) return;
				rt.reset();
				dec.reset();
			},
			pushHiddenToken(h: Float32Array) {
				if (disposed) throw new Error("TalkerV10 engine has been disposed.");
				return rt.pushHiddenToken(h);
			},
			refreshAudioBatch(states: readonly Float32Array[]) {
				if (disposed) throw new Error("TalkerV10 engine has been disposed.");
				return rt.refreshAudioBatch(states);
			},
			getKvLen() {
				return rt.getStateSnapshot().kvLen;
			},
			async stepDecodedFrame(z0: Float32Array) {
				if (disposed) throw new Error("TalkerV10 engine has been disposed.");
				return await dec.decodeGpuFrame((cmd) => {
					rt.encodeStepAudioFrame(cmd as unknown as V7GPUCommandEncoder, z0);
					return {
						latent: rt.latentGpuBuffer as unknown as GPUBuffer,
						eos: rt.eosGpuBuffer as unknown as GPUBuffer,
					};
				});
			},
			dispose() {
				if (disposed) return;
				disposed = true;
				try { dec.close(); } catch { /* ignore */ }
				try { rt.destroy(); } catch { /* ignore */ }
			},
		};
	} catch (err) {
		try { mimi?.close(); } catch { /* ignore */ }
		try { talker?.destroy(); } catch { /* ignore */ }
		throw err;
	}
}

export interface TalkerV10ReplyOptions {
	readonly waveLabel?: string;
	readonly temperature?: number;
	readonly seed?: () => number;
	/** Number of committed answer tokens before emitting the initial audio burst (default 4). */
	readonly startTokens?: number;
	/** Number of consecutive 80 ms frames emitted in the initial burst for smooth jitter-free start (default 4 = 320 ms). */
	readonly initialFrames?: number;
	/** Number of newly arrived tokens batched per amortized contiguous-prefix GPU replay (default 4). */
	readonly refreshBatchTokens?: number;
	/** Refill audio proactively whenever estimated real-time playback runway falls to or below this watermark (default 240 ms). */
	readonly lowWaterMs?: number;
	/** Target real-time playback runway refilled on each burst (default 560 ms = 7 frames). */
	readonly targetBufferMs?: number;
	/** Optional clock source for deterministic real-time streaming tests. */
	readonly nowMs?: () => number;
	/** Apply 10 ms onset fade-in / terminal fade-out to eliminate boundary clicks (default true). */
	readonly edgeFades?: boolean;
}

export interface TalkerV10ReplyController {
	readonly stageLabel: string;
	reset(): void;
	open(
		decode: Decoder,
		spell: (s: string) => string,
		check: () => void,
		emit: Emit,
	): {
		readonly stageLabel: string;
		readonly onFinalTap: (h: Float32Array) => void;
		readonly requireState: (token: number) => void;
		start(): Promise<void>;
		push(id: number, token: number): Promise<string>;
		finish(token: number, budget: number): Promise<string>;
	};
}

/**
 * Bind `TalkerV10-Duplex` + `MimiV18WebGPU` to `createV7IqVoice`'s `V7ReplySpeakerLike` protocol.
 *
 * CRITICAL CONTRACT (verified against `sagas/live-voice/architecture.md` & `art_689b13bba0`):
 * - `v7-iq-stream.ts` fires `onFinalTap` once on `V7_CHAT_SWITCH[2]` (`200004`, `<|text|>`) BEFORE
 *   `start()`, and then once on each answer token `id` BEFORE `push(id, token)`.
 * - `start()` explicitly discards the `200004` marker tap so ONLY committed answer-token
 *   `h_AFTER_tok` states enter `TalkerV10`.
 * - `decode` is strictly for UI transcript captions (`spokenDelta` / `replyText`). ZERO text
 *   strings or token IDs ever cross into `TalkerV10` or `MimiV18WebGPU`.
 */
export function createV10Reply(
	engine: TalkerV10EngineLike,
	opts?: TalkerV10ReplyOptions,
): TalkerV10ReplyController {
	const waveTag = opts?.waveLabel?.trim() || engine.waveTag || "VH-108B";
	const stageLabel = `Speaking single-stream via TalkerV10-Duplex (${waveTag})…`;
	const temperature = opts?.temperature ?? TALKER_V10_DEFAULT_TEMPERATURE;
	const seedFn = opts?.seed ?? (() => TALKER_V10_DEFAULT_SEED);
	const startTokens = Math.max(1, Math.floor(opts?.startTokens ?? TALKER_V10_START_TOKENS));
	const initialFrames = Math.max(1, Math.floor(opts?.initialFrames ?? TALKER_V10_INITIAL_FRAMES));
	const refreshBatchTokens = Math.max(1, Math.floor(opts?.refreshBatchTokens ?? TALKER_V10_REFRESH_BATCH_TOKENS));
	const lowWaterMs = Math.max(TALKER_V10_FRAME_MS, Math.floor(opts?.lowWaterMs ?? TALKER_V10_LOW_WATER_MS));
	const targetBufferMs = Math.max(
		lowWaterMs + TALKER_V10_FRAME_MS,
		Math.floor(opts?.targetBufferMs ?? TALKER_V10_TARGET_BUFFER_MS),
	);
	const nowMs = opts?.nowMs ?? (() => performance.now());
	const edgeFades = opts?.edgeFades !== false;

	function open(
		decode: Decoder,
		_spell: (s: string) => string,
		check: () => void,
		emit: Emit,
	) {
		const nextNoise = fixedNoise(seedFn(), temperature);
		let latestTap: Float32Array | null = null;
		let pendingDelta = "";
		let committedTokens = 0;
		let framesEmitted = 0;
		let streamStartWallMs: number | null = null;
		let earlyEosFrame = -1;
		const pendingRefreshStates: Float32Array[] = [];

		const onFinalTap = (h: Float32Array) => {
			if (!(h instanceof Float32Array) || h.length !== V7_INKLING_DIM) {
				throw new RangeError(`TalkerV10 expected Float32Array(${V7_INKLING_DIM}) layer-48 hidden state, got ${h?.length ?? 0}`);
			}
			for (let i = 0; i < V7_INKLING_DIM; i++) {
				if (!Number.isFinite(h[i]!)) {
					throw new RangeError(`TalkerV10 received non-finite layer-48 hidden state at dim ${i}`);
				}
			}
			latestTap = h.slice();
		};

		const requireState = (token: number) => {
			if (token === 0 && latestTap === null) {
				throw new Error("TalkerV10 requires layer-48 onFinalTap hidden states from InklingRealEngine.");
			}
		};

		const bufferedAheadMs = (): number => {
			if (streamStartWallMs === null) return framesEmitted * TALKER_V10_FRAME_MS;
			const elapsed = Math.max(0, nowMs() - streamStartWallMs);
			return framesEmitted * TALKER_V10_FRAME_MS - elapsed;
		};

		async function stepOneFrame(draining: boolean, fadeOutOnEmit = false): Promise<{ eosLogit: number }> {
			check();
			const t0 = nowMs();
			const z0 = nextNoise();
			const { audio, eosLogit } = await engine.stepDecodedFrame(z0);
			check();
			const stepMs = Number(Math.max(0, nowMs() - t0).toFixed(2));
			let shaped = audio;
			if (edgeFades && framesEmitted === 0) {
				shaped = applyFadeIn(shaped);
			}
			if (edgeFades && fadeOutOnEmit) {
				shaped = applyFadeOut(shaped);
			}
			const delta = pendingDelta;
			pendingDelta = "";
			framesEmitted += 1;
			await emit(shaped, delta, stepMs, draining);
			check();
			return { eosLogit };
		}

		function canAddCondBatch(tokenCount: number): boolean {
			const maxNewConds = tokenCount * (V7_MAX_SLOTS + 1);
			return engine.getKvLen() + maxNewConds <= V7_MAX_KV - 32;
		}

		async function start(): Promise<void> {
			check();
			// Discard the turn-switch `<|text|>` (200004) tap so only committed answer h_AFTER_tok states enter TalkerV10!
			latestTap = null;
			pendingDelta = "";
			committedTokens = 0;
			framesEmitted = 0;
			streamStartWallMs = null;
			earlyEosFrame = -1;
			pendingRefreshStates.length = 0;
			engine.reset();
		}

		async function push(id: number, _token: number): Promise<string> {
			check();
			const h = latestTap;
			latestTap = null;
			const piece = decode.push(id);
			pendingDelta += piece;

			// Ignore any special control token IDs (only content answer tokens condition TalkerV10).
			if (id >= INKLING_SPECIAL_TOKEN_MIN_ID) {
				return piece;
			}
			if (!h) {
				throw new Error("TalkerV10 missing committed layer-48 hidden state for generated answer token.");
			}

			// Cap live pre-finish frames so streaming keeps ahead of playback without hitting KV/replay limits.
			const maxStreamingFrames = Math.max(1, Math.min(96, engine.maxAudioFrames - 64));

			if (framesEmitted === 0) {
				if (canAddCondBatch(1)) {
					engine.pushHiddenToken(h);
					committedTokens += 1;
				}
				if (committedTokens === startTokens) {
					const burstCount = Math.min(initialFrames, maxStreamingFrames);
					for (let k = 0; k < burstCount; k++) {
						if (engine.getKvLen() >= V7_MAX_KV - 16) break;
						const { eosLogit } = await stepOneFrame(false, false);
						const lastIdx = framesEmitted - 1;
						if (lastIdx >= TALKER_V10_EOS_MIN_FRAME && eosLogit > TALKER_V10_EOS_THRESHOLD && earlyEosFrame < 0) {
							earlyEosFrame = lastIdx;
							break;
						}
					}
					// Playback begins once the initial burst lands (matching streamingStartBlocks = 4).
					streamStartWallMs = nowMs();
				}
			} else {
				pendingRefreshStates.push(h);
				committedTokens += 1;
				const shouldRefill =
					pendingRefreshStates.length >= refreshBatchTokens ||
					bufferedAheadMs() <= lowWaterMs;
				if (shouldRefill) {
					const batch = pendingRefreshStates.splice(0, pendingRefreshStates.length);
					if (canAddCondBatch(batch.length)) {
						engine.refreshAudioBatch(batch);
						// New tokens extended the conditioning prefix; clear any tentative pre-finish EOS.
						earlyEosFrame = -1;
					}
					// Keep real-time playback runway comfortably positive (>= targetBufferMs) while never outrunning committed words.
					const maxForTokens = Math.min(maxStreamingFrames, Math.floor(committedTokens * 2.2) + 2);
					let refilled = 0;
					while (
						earlyEosFrame < 0 &&
						framesEmitted < maxForTokens &&
						engine.getKvLen() < V7_MAX_KV - 16 &&
						(refilled < TALKER_V10_MIN_REFILL_FRAMES || bufferedAheadMs() < targetBufferMs)
					) {
						const { eosLogit } = await stepOneFrame(false, false);
						refilled += 1;
						const lastIdx = framesEmitted - 1;
						if (lastIdx >= TALKER_V10_EOS_MIN_FRAME && eosLogit > TALKER_V10_EOS_THRESHOLD) {
							earlyEosFrame = lastIdx;
							break;
						}
					}
				}
			}
			return piece;
		}

		async function finish(_token: number, budget: number): Promise<string> {
			check();
			const tail = decode.flush();
			pendingDelta += tail;

			let refreshedInFinish = false;
			if (pendingRefreshStates.length > 0) {
				const batch = pendingRefreshStates.splice(0, pendingRefreshStates.length);
				if (framesEmitted === 0) {
					for (const h of batch) {
						if (!canAddCondBatch(1)) break;
						engine.pushHiddenToken(h);
					}
				} else if (canAddCondBatch(batch.length)) {
					engine.refreshAudioBatch(batch);
					refreshedInFinish = true;
				}
			}

			if (committedTokens === 0) {
				return tail;
			}

			const drainBudget = Number.isInteger(budget) && budget > 0 ? budget : 96;
			const kvHeadroom = Math.max(0, V7_MAX_KV - engine.getKvLen());
			const maxTotalFrames = Math.min(
				engine.maxAudioFrames,
				framesEmitted + Math.min(drainBudget, kvHeadroom),
			);

			let eosAt = !refreshedInFinish && earlyEosFrame >= 0 ? earlyEosFrame : -1;
			while (framesEmitted < maxTotalFrames) {
				check();
				const isFinalCap = framesEmitted === maxTotalFrames - 1;
				const isKnownTerminalTail = eosAt >= 0 && framesEmitted === eosAt + TALKER_V10_FRAMES_AFTER_EOS;
				const { eosLogit } = await stepOneFrame(true, isFinalCap || isKnownTerminalTail);
				const lastIdx = framesEmitted - 1;
				if (lastIdx >= TALKER_V10_EOS_MIN_FRAME && eosLogit > TALKER_V10_EOS_THRESHOLD && eosAt < 0) {
					eosAt = lastIdx;
				}
				if (eosAt >= 0 && lastIdx >= eosAt + TALKER_V10_FRAMES_AFTER_EOS) {
					break;
				}
			}
			return tail;
		}

		return {
			stageLabel,
			onFinalTap,
			requireState,
			start,
			push,
			finish,
		};
	}

	return {
		stageLabel,
		reset: () => engine.reset(),
		open,
	};
}
