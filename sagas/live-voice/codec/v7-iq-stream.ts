// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Voice v7-iq continuous-latent voice stream:
//   24 kHz mic PCM -> 16 kHz WebGPU MoonshineStreamingEncoder + ManifoldLatentProjector
//   -> continuous raw Float32Array(2304) latents -> 100% frozen 26B Inkling 2 Mini
//   -> progressive CharMimiTalker + Mimi 24 kHz audio streaming (zero wait for full reply!).

import { prepare16kWaveformFrom24k, type MoonshineManifoldWebGpu } from "./moonshine-webgpu.ts";

/** Fixed 26-token system/user opening for frozen Inkling 2 Mini voice turns (zero caller input). */
export const opening: readonly number[] = Object.freeze([
	200002, 200004, 4836, 149878, 150921, 11, 150934, 178490, 150893, 149881, 150011, 156021, 13, 200010, 200002,
	200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
]);
const DEFAULT_CHAT_PREFIX = opening;

export const V7_CHAT_SWITCH = Object.freeze([200010, 200001, 200004]);
// The stop was predicted, not consumed. Close the assistant and open a user message.
const NEXT_QUESTION = [200010, 200006, 200000, 200004] as const;
export const V7_STOP_IDS = new Set([200010, 200006]);

const ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
const TEENS = [
	"ten", "eleven", "twelve", "thirteen", "fourteen",
	"fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
];
const TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

function spellTwoDigits(n: number): string {
	if (n < 10) return ONES[n]!;
	if (n < 20) return TEENS[n - 10]!;
	const t = Math.floor(n / 10);
	const o = n % 10;
	return o === 0 ? TENS[t]! : `${TENS[t]} ${ONES[o]}`;
}

/**
 * Empirically verified (@sorrel #22756 / art_cfdb73006d: 45/83 -> 83/83 on v6c) lowercase cardinal
 * spelling ONLY at the CharMimiTalker byte boundary (never mutating Inkling's token stream).
 * Leaves single digits 0..9 untouched; spells 10..99, 100..999, and 4-digit years 1900..2099 cleanly.
 */
export function spellIntegerForTalker(digits: string): string {
	if (!/^\d+$/.test(digits)) return digits;
	if (digits.length === 1) return digits; // @sorrel #22756: keep single digits raw
	if (digits.startsWith("0")) return digits;
	const n = Number(digits);
	if (!Number.isSafeInteger(n)) return digits;
	if (n >= 10 && n <= 99) return spellTwoDigits(n);
	if (n >= 100 && n <= 999) {
		const h = Math.floor(n / 100);
		const rem = n % 100;
		return rem === 0 ? `${ONES[h]} hundred` : `${ONES[h]} hundred ${spellTwoDigits(rem)}`;
	}
	if (n >= 1900 && n <= 2099) {
		const hi = Math.floor(n / 100);
		const lo = n % 100;
		if (n >= 2000 && n <= 2009) {
			return lo === 0 ? "two thousand" : `two thousand ${ONES[lo]}`;
		}
		return lo === 0 ? `${spellTwoDigits(hi)} hundred` : lo < 10 ? `${spellTwoDigits(hi)} oh ${ONES[lo]}` : `${spellTwoDigits(hi)} ${spellTwoDigits(lo)}`;
	}
	return digits;
}

/**
 * Incremental digit buffer so multi-token numbers ("2" + "8" or "1" + "0" + "0") spell identically
 * to single-token numbers before entering CharMimiTalker's UTF-8 byte stream.
 */
export function createTalkerTextNormalizer() {
	let pendingDigits = "";
	let hadDecimalDot = false;

	function push(piece: string): string {
		let out = "";
		for (let i = 0; i < piece.length; i++) {
			const ch = piece[i]!;
			if (ch >= "0" && ch <= "9") {
				if (hadDecimalDot) {
					out += ch;
				} else {
					pendingDigits += ch;
				}
			} else {
				if (pendingDigits) {
					out += spellIntegerForTalker(pendingDigits);
					pendingDigits = "";
				}
				hadDecimalDot = ch === "." && out.length > 0;
				out += ch;
			}
		}
		return out;
	}

	function flush(): string {
		const out = pendingDigits ? spellIntegerForTalker(pendingDigits) : "";
		pendingDigits = "";
		hadDecimalDot = false;
		return out;
	}

	function reset() {
		pendingDigits = "";
		hadDecimalDot = false;
	}

	return { push, flush, reset };
}

export interface V7EngineLike {
	readonly currentPosition: number;
	readonly maxGlobalPositions?: number;
	reset(): void;
	captureState?(): { position: number; valid: boolean; ready: Promise<void>; destroy(): void };
	restoreState?(snapshot: { position: number; valid: boolean; ready: Promise<void>; destroy(): void }): void;
	/** Opt in only for a batch that reproduces consecutive forwardToken
	 * calls on this engine without scores or taps. Consume the input view
	 * before resolving. Reject on failure, without retrying partial work. */
	readonly audioBatch?: {
		readonly rows: number;
		/** Before the final read, consume stable rows individually or in available groups.
		 * Omit to keep the existing policy of waiting for full groups. */
		readonly partial?: "serial" | "ready";
		/** Drain available groups down to this width. Defaults to rows. */
		readonly minTailRows?: number;
		forward(latents: Float32Array, signal?: AbortSignal): Promise<void>;
		/** A complete final group may include the known switch and return its last prediction. */
		finish?(latents: Float32Array, suffix: readonly number[], opts: {
			signal?: AbortSignal; onFinalTap?: (h: Float32Array) => void;
		}): Promise<{ nextToken: number }>;
	};
	forwardToken(
		input: number | Float32Array,
		opts?: { captureTaps?: boolean; readLogits?: boolean; onFinalTap?: (h: Float32Array) => void },
	): Promise<{ nextToken?: number; tokenId?: number; logits?: Float32Array | null; taps?: Map<number, Float32Array> }>;
}

export interface V7SpeakerCoreLike {
	reset(): void;
	advance(
		h: Float32Array,
		keys: Uint32Array,
		codes: Uint32Array,
		logits?: boolean,
	): Promise<{ row: number; words: number; gpu: number; prediction: Uint32Array | null }>;
}

export interface V7CodecLike {
	decode(codes: Uint32Array): Promise<Float32Array>;
	resetDecoder(): void;
}

export interface V7TokenizerLike {
	readonly vocabSize: number;
	decode(ids: number[], opts?: { skipSpecialTokens?: boolean }): string;
}

export interface V7AudioBlockEvent {
	row: number;
	audio: Float32Array;
	spokenDelta: string;
	rmsDbfs: number;
	stepMs: number;
	phase: "generating" | "draining";
	/** Present at drain. A speaker tail can follow a truncated answer. */
	answerComplete?: boolean;
}

/**
 * Return the latest complete 24 kHz prefix on each pull. Wait for more audio
 * between reads. Keep each snapshot immutable until the next pull. The signal
 * cancels this read on Stop or disposal. Only a final snapshot allows a reply.
 */
export type V7QuestionReader = (signal: AbortSignal) => Promise<{ pcm24k: Float32Array; final: boolean }>;

export interface V7TurnResult {
	replyText: string;
	t80: number;
	encodeMs: number;
	prefillMs: number;
	firstAudioMs: number;
	totalMs: number;
	generatedTokens: number;
	audioBlocks: number;
	speakerMeanMs: number;
	/** A non-empty generation reached a model stop, including on its last allowed token. */
	answerComplete: boolean;
	/** Single-use. Confirm on the originating voice after the entire answer plays. */
	playbackId?: string;
}

function computeRmsDbfs(pcm: Float32Array): number {
	let sum = 0;
	for (let i = 0; i < pcm.length; i++) {
		const v = pcm[i]!;
		sum += v * v;
	}
	const rms = Math.sqrt(sum / Math.max(1, pcm.length));
	return rms <= 1e-6 ? -120 : 20 * Math.log10(rms);
}

export interface V7ReplySpeakerOpen {
	readonly stageLabel?: string;
	readonly onFinalTap?: (h: Float32Array) => void;
	readonly requireState?: (token: number) => void;
	start(): Promise<unknown>;
	push(id: number, token: number): Promise<string>;
	finish(token: number, budget: number): Promise<string>;
}

export interface V7ReplySpeakerLike {
	readonly stageLabel?: string;
	reset(): void;
	open(
		decode: { push(id: number): string; flush(): string },
		spell: (s: string) => string,
		check: () => void,
		emit: (audio: Float32Array, delta: string, stepMs: number, draining: boolean) => Promise<void>,
	): V7ReplySpeakerOpen;
}

export function createV7IqVoice(opts: {
	listener: MoonshineManifoldWebGpu;
	engine: V7EngineLike;
	openingTokens?: readonly number[];
	/** Opt in to call-local checkpoints on an exclusively owned, bounded engine. */
	retainCallHistory?: boolean;
	/** An existing owner can restore this same opening on the same engine.
	 * It owns the snapshot and must serialize access with this voice. */
	restoreOpening?: (signal?: AbortSignal) => Promise<void>;
} & ({
	speakerCore: V7SpeakerCoreLike;
	codec: V7CodecLike;
	tokenizer: V7TokenizerLike;
} | {
	v8: V7ReplySpeakerLike;
	tokenizer: V7TokenizerLike & {
		createStreamDecoder(opts: { skipSpecialTokens: boolean }): { push(id: number): string; flush(): string };
	};
})) {
	const { listener, engine, tokenizer } = opts;
	const batch = engine.audioBatch;
	const batchRows = batch?.rows ?? 0;
	const partial = batch?.partial;
	if (partial !== undefined && partial !== "serial" && partial !== "ready") {
		throw new TypeError("Invalid partial speech policy");
	}
	const minTailRows = batch?.minTailRows ?? batchRows;
	if (batch?.finish !== undefined && (typeof batch.finish !== "function" || batchRows !== 16 || minTailRows !== 8)) {
		throw new TypeError("A combined role change requires 8–16 row speech groups");
	}
	if (batch && (!Number.isSafeInteger(batchRows) || batchRows < 1 ||
		!Number.isSafeInteger(minTailRows) || minTailRows < 1 || minTailRows > batchRows)) {
		throw new RangeError("Invalid voice batch size");
	}
	const opening = opts.openingTokens ?? DEFAULT_CHAT_PREFIX;
	const utf8 = new TextEncoder();
	const emptyKeys = new Uint32Array(0);
	const eotKey = Uint32Array.of(256);
	const zeroH = new Float32Array(2304);
	const zeroCodes = new Uint32Array(8);
	const norm = createTalkerTextNormalizer();

	let savedOpening: { position: number; valid: boolean; ready: Promise<void>; destroy(): void } | undefined;
	let busy = false;
	let disposed = false;
	let historyEnabled = opts.retainCallHistory === true;
	let lastPlayed: typeof savedOpening;
	let offered: { id: string; position: number } | undefined;
	let cancelRead: (() => void) | undefined;

	// A recording source may never wake again after its track is stopped.
	async function readQuestion(read: V7QuestionReader, signal?: AbortSignal) {
		const pending = new AbortController();
		try {
			return await new Promise<Awaited<ReturnType<V7QuestionReader>>>((resolve, reject) => {
				cancelRead = () => {
					reject(new DOMException("Aborted", "AbortError"));
					pending.abort();
				};
				signal?.addEventListener("abort", cancelRead, { once: true });
				read(pending.signal).then(resolve, reject);
			});
		} finally {
			if (cancelRead) signal?.removeEventListener("abort", cancelRead);
			cancelRead = undefined;
		}
	}

	// A submitted GPU operation may finish after cancellation. Do not start
	// more work or deliver its result to a caller that has left the turn.
	function checkActive(signal?: AbortSignal) {
		if (disposed || signal?.aborted) throw new DOMException("Aborted", "AbortError");
	}

	function clearOpening() {
		const old = savedOpening;
		savedOpening = undefined;
		old?.destroy();
	}

	function forget() {
		offered = undefined;
		lastPlayed?.destroy();
		lastPlayed = undefined;
	}

	function setCallHistoryEnabled(enabled: boolean) {
		if (busy || disposed) throw new Error("v7-iq voice busy or disposed");
		historyEnabled = enabled;
		if (!enabled) forget();
	}

	async function confirmPlayback(id: string): Promise<boolean> {
		if (busy || disposed || !offered || offered.id !== id || !engine.captureState) return false;
		const { position } = offered;
		offered = undefined;
		if (engine.currentPosition !== position) return false;
		busy = true;
		try {
			const snapshot = engine.captureState();
			try {
				await snapshot.ready;
				if (disposed || !snapshot.valid || snapshot.position !== position || engine.currentPosition !== position) {
					return false;
				}
				lastPlayed?.destroy();
				lastPlayed = snapshot;
				return true;
			} finally {
				if (lastPlayed !== snapshot) snapshot.destroy();
			}
		} finally {
			busy = false;
		}
	}

	function checkRoom(end: number) {
		if (!historyEnabled) return;
		if (!engine.captureState || !engine.restoreState || !Number.isSafeInteger(engine.maxGlobalPositions)) {
			throw new Error("Call history requires a bounded checkpointable voice engine");
		}
		if (!Number.isSafeInteger(end) || end > engine.maxGlobalPositions!) {
			throw new RangeError("Call memory is full. Clear the call before asking another question.");
		}
	}

	async function prepare(signal?: AbortSignal, question = false) {
		offered = undefined;
		checkActive(signal);
		if (lastPlayed) {
			if (!lastPlayed.valid || !engine.restoreState) throw new Error("Call checkpoint expired. Clear the call.");
			engine.restoreState(lastPlayed);
			if (engine.currentPosition !== lastPlayed.position) throw new Error("Incomplete call restore");
			if (question) {
				checkRoom(lastPlayed.position + NEXT_QUESTION.length);
				for (const id of NEXT_QUESTION) {
					await engine.forwardToken(id, { readLogits: false, captureTaps: false });
					checkActive(signal);
				}
			}
		} else if (opts.restoreOpening) {
			await opts.restoreOpening(signal);
			checkActive(signal);
			if (engine.currentPosition !== opening.length) throw new Error("Incomplete v7-iq opening");
		} else if (savedOpening?.valid && engine.restoreState) {
			engine.restoreState(savedOpening);
		} else {
			clearOpening();
			engine.reset();
			checkActive(signal);
			for (const id of opening) {
				await engine.forwardToken(id, { readLogits: false, captureTaps: false });
				checkActive(signal);
			}
			if (engine.captureState && engine.restoreState) {
				const snapshot = engine.captureState();
				savedOpening = snapshot;
				let keep = false;
				try {
					await snapshot.ready;
					checkActive(signal);
					keep = snapshot.valid && snapshot.position === opening.length;
				} finally {
					// dispose() may already have released it while ready was pending.
					if (!keep && savedOpening === snapshot) clearOpening();
				}
			}
		}
		checkActive(signal);
		if ("v8" in opts) {
			opts.v8.reset();
		} else {
			opts.speakerCore.reset();
			checkActive(signal);
			opts.codec.resetDecoder();
			checkActive(signal);
			norm.reset();
		}
	}

	// A turn reset cancels an unconfirmed offer. Only a call clear or opt-out
	// forgets completed playback. Never rewind below a checkpoint still in use.
	async function clearCall(): Promise<void> {
		if (busy || disposed) throw new Error("v7-iq voice busy or disposed");
		forget();
		await reset();
	}

	async function reset(): Promise<void> {
		if (busy || disposed) throw new Error("v7-iq voice busy or disposed");
		busy = true;
		try {
			await prepare();
			checkActive();
		} finally {
			busy = false;
		}
	}

	// For a reader, totalMs and firstAudioMs include time waiting for input.
	// encodeMs and prefillMs measure accumulated work across all snapshots.
	async function runTurn(
		input: Float32Array | V7QuestionReader,
		turnOpts?: {
			maxNewTokens?: number;
			retainCallHistory?: boolean;
			evaluationMode?: "interactive" | "independent";
			maxDrainRows?: number;
			quietStopDbfs?: number;
			quietStopRows?: number;
			leadMs?: number;
			tailMs?: number;
			signal?: AbortSignal;
			onStage?: (stage: "encoding" | "thinking" | "speaking", detail?: string) => void;
			/** Called synchronously once for the first non-stop answer token, before speaker priming.
			 * Cancel any lead-in here. Audio may still fail or be cancelled. */
			onAnswerStart?: () => void;
			onAudioBlock?: (ev: V7AudioBlockEvent) => void | Promise<void>;
		},
	): Promise<V7TurnResult> {
		if (busy || disposed) throw new Error("v7-iq voice busy or disposed");
		const independent = turnOpts?.evaluationMode === "independent";
		// Rewinding this engine below a saved turn invalidates the checkpoint.
		// A replay must never read or silently erase a live conversation.
		if (independent && (lastPlayed || offered)) {
			throw new Error("Clear the call or turn off call history before independent replay.");
		}
		if (!independent && turnOpts?.retainCallHistory !== undefined) setCallHistoryEnabled(turnOpts.retainCallHistory);
		busy = true;
		const t0 = performance.now();
		const maxNewTokens = turnOpts?.maxNewTokens ?? 48;
		const maxDrainRows = turnOpts?.maxDrainRows ?? 96;
		const quietStopDbfs = turnOpts?.quietStopDbfs ?? -44;
		const quietStopRows = turnOpts?.quietStopRows ?? 6;
		const signal = turnOpts?.signal;

		try {
			await prepare(signal, true);
			const questionStart = engine.currentPosition;
			checkActive(signal);

			// Only the final snapshot authorizes generation. Re-encoding the observed
			// prefix is cheap compared with forwarding its rows through Inkling.
			let retained: Uint32Array | undefined;
			let lastRows: Float32Array | undefined;
			let encodeMs = 0, prefill = 0, t80 = 0;
			for (;;) {
				checkActive(signal);
				const { pcm24k, final } = typeof input === "function"
					? await readQuestion(input, signal)
					: { pcm24k: input, final: true };
				checkActive(signal);
				if (typeof final !== "boolean") throw new TypeError("Expected a boolean final marker");
				if (final) turnOpts?.onStage?.("encoding", "Encoding continuous audio latents (Moonshine + Manifold)…");
				checkActive(signal);
				const wav16k = prepare16kWaveformFrom24k(pcm24k, {
					leadMs: turnOpts?.leadMs ?? 160,
					tailMs: final ? turnOpts?.tailMs ?? 100 : 0,
				});
				const enc = await listener.encodeAudioToLatents(wav16k);
				checkActive(signal);
				t80 = enc.t80;
				encodeMs += enc.totalMs;
				if (!Number.isInteger(t80) || t80 <= 0 || enc.latents.length !== t80 * 2304) {
					throw new Error("Invalid audio row count");
				}
				if (final) turnOpts?.onStage?.("thinking", "Thinking directly on continuous audio latents…");
				checkActive(signal);

				// Moonshine can revise the last three 80 ms rows. Gain, onset
				// or model changes can also revise any earlier row. Verify bits.
				const stable = final ? t80 : Math.max(0, t80 - 3);
				// A live caller can send stable rows one by one while the speaker is talking.
				// Group only complete work already available under the chosen policy.
				const activeBatch = partial === "serial" && !final ? undefined : batch;
				const limit = batch && !final && !partial ? stable - stable % batchRows : stable;
				checkRoom(questionStart + stable + V7_CHAT_SWITCH.length + (final ? maxNewTokens : 0));
				const words = new Uint32Array(enc.latents.buffer, enc.latents.byteOffset, limit * 2304);
				const start = performance.now();
				let row = (retained?.length ?? 0) / 2304;
				// The first read or a short prefix can yield control without retaining a row.
				if (typeof input === "function" && (
					engine.currentPosition !== questionStart + row || row > limit ||
					(retained && !retained.every((v, i) => v === words[i]))
				)) {
					await prepare(signal, true);
					if (engine.currentPosition !== questionStart) throw new Error("Voice prefix moved during correction");
					checkActive(signal);
					row = 0;
				}
				if (activeBatch) {
					// Mix only the final speech rows with the three known markers. If the
					// group would overflow, leave at least five real rows for the next one.
					const suffix = final && activeBatch.finish ? V7_CHAT_SWITCH.length : 0;
					const reserve = suffix ? minTailRows - suffix : 0;
					while (row + minTailRows <= limit && (!suffix || row + batchRows < limit + suffix)) {
						checkActive(signal);
						const end = Math.min(row + batchRows, limit - reserve);
						await activeBatch.forward(enc.latents.subarray(row * 2304, end * 2304), signal);
						checkActive(signal);
						if (engine.currentPosition !== questionStart + end) throw new Error("Incomplete voice batch");
						row = end;
					}
					if (suffix && row + reserve <= limit) {
						lastRows = enc.latents.subarray(row * 2304);
						prefill += performance.now() - start;
						break;
					}
				}
				for (; row < limit; row++) {
					checkActive(signal);
					await engine.forwardToken(enc.latents.subarray(row * 2304, (row + 1) * 2304),
						{ readLogits: false, captureTaps: false });
				}
				checkActive(signal);
				prefill += performance.now() - start;
				if (final) break;
				retained = words.slice();
			}
			// Open only after the final question prefix is confirmed. The default
			// speaker does not request final-state readback.
			const v8 = "v8" in opts ? opts.v8.open(
				opts.tokenizer.createStreamDecoder({ skipSpecialTokens: false }),
				spellIntegerForTalker, () => checkActive(signal), emit,
			) : undefined;
			const switchStart = performance.now();
			// Turn switch: <|im_end|> <|model|> <|text|>
			let nxt = -1;
			if (lastRows) {
				checkActive(signal);
				const step = await batch!.finish!(lastRows, V7_CHAT_SWITCH, {
					signal, ...(v8?.onFinalTap && { onFinalTap: v8.onFinalTap }),
				});
				checkActive(signal);
				if (engine.currentPosition !== questionStart + t80 + V7_CHAT_SWITCH.length) {
					throw new Error("Incomplete speech and role batch");
				}
				nxt = step.nextToken;
			} else {
				for (const id of V7_CHAT_SWITCH) {
					checkActive(signal);
					const step = await engine.forwardToken(id, {
						readLogits: false, captureTaps: false,
						...(v8?.onFinalTap && id === V7_CHAT_SWITCH[2] && { onFinalTap: v8.onFinalTap }),
					});
					nxt = step.nextToken ?? -1;
				}
			}
			checkActive(signal);
			const prefillMs = Number((prefill + performance.now() - switchStart).toFixed(1));
			if (!Number.isSafeInteger(nxt) || nxt < 0 || nxt >= tokenizer.vocabSize) {
				throw new Error(`Invalid first token from Inkling engine: ${nxt}`);
			}
			v8?.requireState?.(0);
			const hasAnswer = maxNewTokens > 0 && !V7_STOP_IDS.has(nxt);
			if (hasAnswer) {
				turnOpts?.onAnswerStart?.();
				checkActive(signal);
			}

			let replyText = "";
			let generatedTokens = 0;
			let answerComplete: boolean | undefined;
			let audioBlocks = 0;
			let firstAudioMs = 0;
			let hadSpeechAudio = false;
			let consecutiveQuiet = 0;
			const speakerTimes: number[] = [];
			let prevCodes: Uint32Array = zeroCodes;
			if ("v8" in opts) {
				if (hasAnswer) await v8?.start();
			} else {
				const lead = await opts.speakerCore.advance(zeroH, emptyKeys, zeroCodes, false);
				checkActive(signal);
				if (!lead.prediction) throw new Error("Missing speaker lead prediction");
				prevCodes = new Uint32Array(lead.prediction);
			}

			async function emit(audio: Float32Array, spokenDelta: string, stepMs: number, draining: boolean) {
				speakerTimes.push(stepMs);
				const rmsDbfs = computeRmsDbfs(audio);
				if (rmsDbfs >= quietStopDbfs) {
					hadSpeechAudio = true;
					consecutiveQuiet = 0;
				} else {
					consecutiveQuiet++;
				}
				if (!audioBlocks) {
					firstAudioMs = Number((performance.now() - t0).toFixed(1));
					turnOpts?.onStage?.(
						"speaking",
						v8
							? ("stageLabel" in v8 && typeof v8.stageLabel === "string" && v8.stageLabel ? v8.stageLabel : "Speaking via TalkerV8…")
							: "Speaking reply natively via CharMimiTalker…",
					);
				}
				checkActive(signal);
				await turnOpts?.onAudioBlock?.({
					row: audioBlocks++, audio, spokenDelta, rmsDbfs, stepMs,
					phase: draining ? "draining" : "generating",
					answerComplete: draining ? answerComplete : undefined,
				});
				checkActive(signal);
			}

			async function emitSpeakerStep(
				keys: Uint32Array,
				spokenDelta: string,
				phase: "generating" | "draining",
			): Promise<boolean> {
				checkActive(signal);
				const ts0 = performance.now();
				if ("v8" in opts) throw new Error("Unexpected CharMimi step");
				const sp = await opts.speakerCore.advance(zeroH, keys, prevCodes, false);
				checkActive(signal);
				if (!sp.prediction) throw new Error("Missing speaker prediction");
				prevCodes = new Uint32Array(sp.prediction);
				const audio = await opts.codec.decode(prevCodes);
				checkActive(signal);
				await emit(audio, spokenDelta, Number((performance.now() - ts0).toFixed(2)), phase === "draining");
				return hadSpeechAudio && consecutiveQuiet >= quietStopRows;
			}

			for (let i = 0; i < maxNewTokens; i++) {
				checkActive(signal);
				if (V7_STOP_IDS.has(nxt)) break;
				generatedTokens++;
				const id = nxt;
				const piece = v8 ? "" : tokenizer.decode([id], { skipSpecialTokens: false });
				checkActive(signal);
				const nextStep = await engine.forwardToken(id, {
					readLogits: false, captureTaps: false,
					...(v8?.onFinalTap && { onFinalTap: v8.onFinalTap }),
				});
				checkActive(signal);
				nxt = nextStep.nextToken ?? -1;
				if (!Number.isSafeInteger(nxt) || nxt < 0 || nxt >= tokenizer.vocabSize) {
					throw new Error(`Invalid reply token from Inkling engine: ${nxt}`);
				}

				if (v8) {
					replyText += await v8.push(id, generatedTokens);
				} else {
					replyText += piece;
					const talkerText = norm.push(piece);
					const keys = talkerText.length > 0 ? Uint32Array.from(utf8.encode(talkerText)) : emptyKeys;
					await emitSpeakerStep(keys, piece, "generating");
				}
			}

			answerComplete = generatedTokens > 0 && V7_STOP_IDS.has(nxt);
			if (v8) {
				if (generatedTokens) replyText += await v8.finish(generatedTokens, maxDrainRows);
			} else {
				// Flush any trailing held digits (e.g. reply ended with "68" right before EOT)
				const tailDigits = norm.flush();
				if (tailDigits.length > 0) {
					await emitSpeakerStep(Uint32Array.from(utf8.encode(tailDigits)), "", "generating");
				}

				// Send EOT byte key (256) to CharMimiTalker, then drain remaining spoken audio at ~10 ms/row!
				if (audioBlocks > 0 || generatedTokens > 0) {
					const stoppedOnEot = await emitSpeakerStep(eotKey, "", "draining");
					if (!stoppedOnEot) {
						for (let k = 0; k < maxDrainRows; k++) {
							const done = await emitSpeakerStep(emptyKeys, "", "draining");
							if (done) break;
						}
					}
				}
			}

			checkActive(signal);
			const speakerMeanMs = speakerTimes.length
				? Number((speakerTimes.reduce((a, b) => a + b, 0) / speakerTimes.length).toFixed(2))
				: 0;

			if (!independent && historyEnabled && answerComplete && audioBlocks > 0 && turnOpts?.onAudioBlock) {
				offered = { id: crypto.randomUUID(), position: engine.currentPosition };
			}
			return {
				...(offered && { playbackId: offered.id }),
				replyText: replyText.trim(),
				t80,
				encodeMs,
				prefillMs,
				firstAudioMs: firstAudioMs || Number((performance.now() - t0).toFixed(1)),
				totalMs: Number((performance.now() - t0).toFixed(1)),
				generatedTokens,
				audioBlocks,
				speakerMeanMs,
				answerComplete,
			};
		} finally {
			busy = false;
		}
	}

	function dispose() {
		if (disposed) return;
		disposed = true;
		cancelRead?.();
		forget();
		clearOpening();
	}

	return { reset, runTurn, dispose, confirmPlayback, clearCall, setCallHistoryEnabled };
}
