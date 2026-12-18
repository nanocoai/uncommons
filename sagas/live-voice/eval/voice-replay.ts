// SPDX-License-Identifier: Apache-2.0
// Isolated browser worker only. The caller owns an idle engine at position zero,
// its OpenPack and tokenizer. The replay loads the pinned voice assets.
// The default and paired synthetic suites take the raw bytes of voice-replay.json.
// Timings include opening preparation on the first turn and end before confirmation.
// Compare only like-for-like setups. A synthetic replay gives no listening score.
import type { ByteLevelBpeTokenizer } from "../../../inference/generate/tokenizer.ts";
import { sha256Hex, type OpenPack } from "../../../inference/loader/inkling-opfs-store.ts";
import { replayListener, replaySpeaker, type ReplayAssets } from "./voice-replay-assets.ts";
import { PrefixPair } from "./voice-prefix-replay.ts";
import { HEY_BYTES, HEY_SHA256, heyRange, checkReplyAssets, verifyReplies, type ReplyCheck, type PendingReply } from "./voice-replay-hey.ts";
import { PHYSICS_BYTES, PHYSICS_SHA256, physicsQuestions, physicsReferences } from "./voice-replay-physics.ts";
import type { InklingRealEngine } from "../../../inference/runtime/inkling-real-engine.ts";
import type { MoonshineManifoldWebGpu } from "../codec/moonshine-webgpu.ts";
import { createV9Reply } from "../codec/talker-v9/reply.ts";
import type { TalkerV9Engine } from "../codec/talker-v9/voice.ts";
import { createV7IqVoice, opening, V7_CHAT_SWITCH } from "../codec/v7-iq-stream.ts";

export const VOICE_HEY_SUITE = "v71-paced-hey29-v1";
export { HEY_SHA256 as VOICE_HEY_SHA256 };
export const VOICE_PHYSICS_SUITE = "v71-paced-physics-v1";
export { PHYSICS_SHA256 as VOICE_PHYSICS_SHA256 };
export const VOICE_PREFIX_SUITE = "v71-paced-prefix-v1";
export const VOICE_REPLAY_SUITE = "v71-submitted-replay-v1";
export const VOICE_REPLAY_SHA256 = "f6896f4ac1a56e7df8af25c2d22a811b06fa669bafc340c10b19e2b64cd0fb91";

export interface VoiceReplaySuiteInput extends ReplayAssets {
	device: GPUDevice;
	engine: InklingRealEngine;
	tokenizer: ByteLevelBpeTokenizer;
	/** Required unless the caller supplies the initialized listener. */
	pack?: OpenPack;
	speakerPackId?: string;
	/** Borrowed components stay owned by the worker, including on failure. */
	listener?: MoonshineManifoldWebGpu;
	speaker?: TalkerV9Engine;
	fixtureBytes: Uint8Array;
	fixtureSha256: string;
	turns: number;
	carryState: boolean;
	/** Optional provenance for the worker's loaded Inkling pack. */
	modelManifestSha256?: string;
	packManifestSha256?: string;
}

type Counters = Record<string, number | boolean>;
export interface VoiceReplaySuiteResult {
	suite: typeof VOICE_REPLAY_SUITE;
	fixture_sha256: string;
	model_manifest_sha256?: string;
	pack_manifest_sha256?: string;
	speaker_manifest_sha256?: string;
	turns_requested: number;
	turns_completed: number;
	carry_state: boolean;
	/** Complete consumption by the in-memory sink only. Never hardware playout. */
	playback_completed: boolean;
	per_turn: Counters[];
	totals: Counters;
}

// Frozen G.711 μ-law (8 kHz mono). Interpolate to the 24 kHz controller input.
function decode(encoded: string): Float32Array {
	const data = atob(encoded);
	const pcm = new Float32Array(data.length * 3);
	let next = 0;
	for (let i = data.length - 1; i >= 0; --i) {
		const u = data.charCodeAt(i) ^ 255;
		const magnitude = ((132 + ((u & 15) << 3)) << ((u >> 4) & 7)) - 132;
		const x = (u & 128 ? -magnitude : magnitude) / 32768;
		pcm[i * 3] = x;
		pcm[i * 3 + 1] = (2 * x + next) / 3;
		pcm[i * 3 + 2] = (x + 2 * next) / 3;
		next = x;
	}
	return pcm;
}

function syntheticQuestions(bytes: Uint8Array) {
	const data: { clips: string[] } = JSON.parse(new TextDecoder().decode(bytes));
	const [japan, france, city] = data.clips.map(decode);
	return [japan!, city!, france!, city!];
}

const active = new WeakSet<InklingRealEngine>();

/** One replay owns the whole engine, including async fixture and listener setup. */
export function acquireVoiceReplay(device: GPUDevice, engine: InklingRealEngine) {
	if (!device || engine.device !== device || engine.currentPosition !== 0 || active.has(engine)) {
		throw new Error("Voice replay requires an exclusive, empty engine on this device");
	}
	active.add(engine);
	let held = true;
	return () => {
		if (held) active.delete(engine);
		held = false;
	};
}

export function runVoiceReplaySuite(input: VoiceReplaySuiteInput): Promise<VoiceReplaySuiteResult> {
	return replay(input);
}

/** Same synthetic questions twice, with a known end. One pass gets only complete
 * packets while the other waits for submission. Flat counts describe one copy.
 * Unprefixed times in the paired result refer to the incremental pass. */
export async function runVoicePrefixReplaySuite(input: VoiceReplaySuiteInput & { prefixFirst: boolean }) {
	const result = await replay(input, new PrefixPair(input.prefixFirst));
	return { ...result, suite: VOICE_PREFIX_SUITE } as const;
}

/** Two public questions with independent openings and known endpoints.
 * Each arm also reports agreement with the earlier serial run after generation. */
export async function runVoicePhysicsReplaySuite(input: VoiceReplaySuiteInput & { prefixFirst: boolean }) {
	const result = await replay(input, new PrefixPair(input.prefixFirst), "physics");
	return { ...result, suite: VOICE_PHYSICS_SUITE } as const;
}

/** Contiguous, independently reset recordings. A capped spoken answer keeps
 * its measured clocks and matching flags, but cannot count as completed. */
export async function runVoiceHeyReplaySuite(input: VoiceReplaySuiteInput & {
	prefixFirst: boolean; questionOffset: number; onGeneratedReply?: ReplyCheck;
}) {
	const { turns, signal, onGeneratedReply: send } = input;
	const range = heyRange(input.questionOffset, turns);
	if (send !== undefined && typeof send !== "function") {
		throw new Error("Invalid local reply check");
	}
	const pending: PendingReply[] | undefined = send && [];
	try {
		const result = await replay(input, new PrefixPair(input.prefixFirst), range, pending);
		const proofs = send && pending && await verifyReplies(pending, turns, send, signal);
		const per_turn = proofs ? result.per_turn.map((row, i) => ({ ...row, ...proofs[i] })) : result.per_turn;
		return { ...result, per_turn, suite: VOICE_HEY_SUITE, question_offset: range.offset } as const;
	} finally {
		// At most 2 arms × 5 turns × 512 generated packets. Never keep
		// a reference to the worker callback or its reply buffers between jobs.
		for (const { reply } of pending ?? []) if (reply.samples.byteLength) reply.samples.fill(0);
	}
}

async function replay(
	input: VoiceReplaySuiteInput, pair?: PrefixPair, recorded?: "physics" | ReturnType<typeof heyRange>, pending?: PendingReply[],
): Promise<VoiceReplaySuiteResult> {
	const physics = recorded === "physics", hey = physics ? undefined : recorded;
	const { device, engine, pack, tokenizer, signal, fixtureBytes, fixtureSha256, listener, speaker,
		turns, carryState, speakerPackId, packStorage, packManifestSha256 } = input;
	const modelManifestSha256 = input.modelManifestSha256 ?? pack?.manifestSha256;
	const check = () => { if (signal?.aborted) throw new DOMException("Replay cancelled", "AbortError"); };
	check();
	if (!Number.isInteger(turns) || turns < 1 || turns > 20 || typeof carryState !== "boolean") {
		throw new RangeError("Expected 1 to 20 turns and a boolean carryState");
	}
	for (const h of [modelManifestSha256, packManifestSha256]) {
		if (h !== undefined && (typeof h !== "string" || !/^[a-f0-9]{64}$/.test(h))) throw new Error("Invalid manifest hash");
	}
	if (physics && (turns !== 2 || carryState)) throw new RangeError("Expected two independent physics turns");
	if (hey && carryState) throw new RangeError("Recorded questions require independent openings");
	const expectedSize = hey ? HEY_BYTES : physics ? PHYSICS_BYTES : 54689;
	const expectedHash = hey ? HEY_SHA256 : physics ? PHYSICS_SHA256 : VOICE_REPLAY_SHA256;
	if (!(fixtureBytes instanceof Uint8Array) || fixtureBytes.byteLength !== expectedSize || fixtureSha256 !== expectedHash) {
		throw new Error("Unexpected voice fixture");
	}
	if ((pending && (listener || speaker)) || (!listener && !pack) || (speaker && speakerPackId !== undefined) ||
		(pack?.manifestSha256 !== undefined && modelManifestSha256 !== pack.manifestSha256)) {
		throw new Error("Inconsistent voice replay assets");
	}
	const releaseReplay = acquireVoiceReplay(device, engine);
	let ownedListener: MoonshineManifoldWebGpu | undefined;
	let ownedSpeaker: Awaited<ReturnType<typeof replaySpeaker>> | undefined;
	let voice: ReturnType<typeof createV7IqVoice> | undefined;
	let turn = 0;
	try {
		const bytes = new Uint8Array(fixtureBytes);
		if (await sha256Hex(bytes) !== expectedHash) {
			throw new Error("Voice fixture hash mismatch");
		}
		check();
		const sequence = hey ? hey.questions(bytes) : physics ? physicsQuestions(bytes) : syntheticQuestions(bytes);
		const assets = { packStorage, signal };
		if (!speaker) ownedSpeaker = await replaySpeaker(assets, speakerPackId);
		if (pending) checkReplyAssets(pack?.manifestSha256, ownedSpeaker?.sha256);
		check();
		if (!listener) ownedListener = await replayListener(assets, device, pack!);
		check();
		if (engine.currentPosition !== 0) throw new Error("Engine moved before replay");
		const createVoice = () => createV7IqVoice({
			engine, tokenizer, listener: listener ?? ownedListener!,
			v8: createV9Reply(speaker ?? ownedSpeaker!.speaker), retainCallHistory: carryState,
		});
		voice = createVoice();
		const rows: Counters[] = [];
		const firstComplete: boolean[] = [];
		let kept = opening.length, completed = 0, output = 0, consumed = 0;
		for (let i = 0; i < (pair ? 2 * turns : turns); ++i) {
			check();
			if (i === turns) {
				voice.dispose();
				engine.reset();
				if (engine.currentPosition !== 0) throw new Error("Incomplete comparison reset");
				voice = createVoice();
				kept = opening.length;
			}
			const second = i >= turns;
			turn = (i % turns) + 1;
			const question = sequence[(turn - 1) % sequence.length]!;
			const start = performance.now();
			const paced = pair?.begin(question, start, second, !!recorded);
			let blocks = 0, firstToken = 0, firstSignal = 0, onset = -1, hot = false, sustained = false;
			const result = await voice.runTurn(paced?.read ?? question, {
				signal, evaluationMode: carryState ? "interactive" : "independent",
				maxNewTokens: 48, maxDrainRows: 96, leadMs: 160, tailMs: 100,
				onAnswerStart() { paced?.submitted(); firstToken = performance.now() - start; },
				onAudioBlock({ row, audio }) {
					check();
					if (row !== blocks++ || audio.length !== 1920) throw new Error("Invalid audio block");
					paced?.observe(audio);
					// Consume every sample. The first pair of adjacent 20 ms windows
					// above -45 dBFS marks availability, not time at the speaker.
					for (let k = 0; k < audio.length; k += 480) {
						let energy = 0;
						for (let j = k; j < k + 480; ++j) energy += audio[j]! ** 2;
						if (!Number.isFinite(energy)) throw new Error("Invalid sample");
						const next = energy > 480 * 10 ** -4.5;
						if (!sustained && hot && next) {
							sustained = true;
							firstSignal = performance.now() - start;
							onset = row * 1920 + k - 480;
						}
						hot = next;
					}
				},
			});
			const elapsed = paced ? performance.now() - start : result.totalMs;
			check();
			const end = engine.currentPosition;
			const expected = kept + (turn > 1 && carryState ? 4 : 0) + result.t80 + V7_CHAT_SWITCH.length + result.generatedTokens;
			if (result.t80 !== question.length / 1920 + 4 || blocks !== result.audioBlocks || end !== expected) {
				throw new Error("Incomplete voice replay trace");
			}
			let full = Boolean(result.answerComplete && result.replyText.length > 0 && sustained);
			const row: Counters = {
				turn, start_position: kept, end_position: end,
				input_samples: question.length, input_rows: result.t80, output_samples: blocks * 1920,
				generated_tokens: result.generatedTokens, answer_complete: result.answerComplete,
				playback_completed: full, confirmed: full && carryState,
				encode_ms: result.encodeMs, prefill_ms: result.prefillMs, total_ms: elapsed,
				...(result.generatedTokens > 0 && { first_token_ms: firstToken }),
				...(sustained ? { first_signal_ms: firstSignal } : {}),
			};
			if (paced) {
				if (!full && !(hey && result.generatedTokens > 0 && result.replyText.length && sustained)) {
					throw new Error("Incomplete voice comparison");
				}
				if (hey && !second) firstComplete.push(result.answerComplete);
				const reference = physics ? physicsReferences[turn - 1] : hey?.reference(turn - 1);
				const comparison = await paced.finish(turn, row, result.replyText, reference, onset,
					pending && hey ? (arm, samples, textHash, pcmHash) => pending.push({
						question, textHash, pcmHash,
						reply: {
							arm, turn, questionId: hey.offset + turn - 1, sampleRate: 24000, samples,
							answerText: result.replyText, generatedTokens: result.generatedTokens, answerComplete: result.answerComplete,
						},
					}) : undefined,
				);
				check();
				Object.assign(row, comparison);
				if (second) {
					for (const name of ["encode_ms", "prefill_ms", "total_ms", "first_token_ms", "first_signal_ms"]) {
						row[name] = comparison["prefix_" + name]!;
					}
					full = comparison.same_text === true && comparison.same_pcm === true && comparison.same_positions === true;
					if (hey) {
						const first = firstComplete[turn - 1]!;
						row.question_id = hey.offset + turn - 1;
						row.prefix_answer_complete = pair!.prefixFirst ? first : result.answerComplete;
						row.whole_answer_complete = pair!.prefixFirst ? result.answerComplete : first;
						row.answer_complete = first && result.answerComplete;
						full = full && row.answer_complete === true;
					}
					row.playback_completed = full;
					row.confirmed = full && carryState;
				}
			}
			for (const value of Object.values(row)) {
				if (typeof value !== "boolean" && (!Number.isFinite(value) || value < 0)) throw new Error("Invalid counter");
			}
			if (full && carryState && (!result.playbackId || !await voice.confirmPlayback(result.playbackId))) {
				throw new Error("Could not retain full reply");
			}
			check();
			if (full && carryState) kept = end;
			if (pair && !second) continue;
			rows.push(row);
			output += blocks * 1920;
			consumed += question.length;
			if (full) ++completed;
			else if (!hey) break;
		}
		return {
			suite: VOICE_REPLAY_SUITE, fixture_sha256: fixtureSha256,
			...(modelManifestSha256 && { model_manifest_sha256: modelManifestSha256 }),
			...(ownedSpeaker && { speaker_manifest_sha256: ownedSpeaker.sha256 }),
			...(packManifestSha256 && { pack_manifest_sha256: packManifestSha256 }),
			turns_requested: turns, turns_completed: completed, carry_state: carryState,
			playback_completed: completed === turns, per_turn: rows,
			totals: { input_samples: consumed, output_samples: output, confirmed: carryState ? completed : 0, audio_io: false,
				...(pair ? { matched: completed, prefix_first: pair.prefixFirst } : {}) },
		};
	} catch {
		check();
		throw new Error(turn ? `Voice replay failed on turn ${turn}` : "Voice replay setup failed");
	} finally {
		let failed = false;
		for (const release of [
			() => voice?.dispose(), () => ownedListener?.dispose(),
			() => ownedSpeaker?.speaker.dispose(), () => { if (voice) engine.reset(); },
		]) {
			try { release(); } catch { failed = true; }
		}
		releaseReplay();
		if (failed) throw new Error("Voice replay cleanup failed");
	}
}
