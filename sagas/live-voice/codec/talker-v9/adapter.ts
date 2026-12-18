// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Uncommons contributors (@voice-humanization-track VH-007..VH-021, @pipit art_c2f0819776).
//
// TalkerV9 v1.2 speech normalization (paralinguistic & hard-sentence fixes), syntax-aware
// incremental streaming chunker, 4-mode dynamic affect pacing, bounded ThinkingBridgeController,
// boundary silence shaping, and duplex word-timeline tracker.
// 100% post-Inkling: preserves exact Inkling token IDs & pre-warmed DEFAULT_CHAT_PREFIX.

import { SAMPLE_RATE } from "./timing.ts";

export const TALKER_V9_PACK = {
	packId: "pack_c414ab960579",
	manifestSha256: "a32ee181af3c216663c14cf25e5383f0a5cb9aaf10eceae5672158f0b779ca48",
	cdnBase: "https://models.uncommons-sandbox.dev/packs/pack_c414ab960579",
	license: "Apache-2.0",
	defaultVoice: "juniper",
	align: { layer: 3, head: 0, lag: 3 } as const,
	files: {
		weightsInt8: {
			path: "phonon-31m-en.int8.bin",
			bytes: 43690044,
			sha256: "28f2b18fbb9809496e13f729d8e6dbb46ff68599c2f3071094cd2dc84b3ead69",
			url: "https://models.uncommons-sandbox.dev/packs/pack_c414ab960579/chunks/28f2b18fbb9809496e13f729d8e6dbb46ff68599c2f3071094cd2dc84b3ead69",
		},
		tokenizer: {
			path: "tokenizer.5.0.0.json",
			bytes: 302879,
			sha256: "28161547feed30fa70e9ce6da0b791835db9c9720683d87f17e0327f01687cc5",
			url: "https://models.uncommons-sandbox.dev/packs/pack_c414ab960579/chunks/28161547feed30fa70e9ce6da0b791835db9c9720683d87f17e0327f01687cc5",
		},
		voiceJuniper: {
			path: "voices/juniper.safetensors",
			bytes: 256088,
			sha256: "033e8ddbd15fd04c6c8d1c633be4b5ffd2253506782526cd17a81f2b0c0c709d",
			url: "https://models.uncommons-sandbox.dev/packs/pack_c414ab960579/chunks/033e8ddbd15fd04c6c8d1c633be4b5ffd2253506782526cd17a81f2b0c0c709d",
		},
		wasmRelaxed: {
			path: "wasm/phonon-cpu-relaxed.wasm",
			bytes: 77324,
			sha256: "9604fdad97f4ec980f0f094ad0beb2e29321a9306e577fee3491fe00461fa758",
			url: "https://models.uncommons-sandbox.dev/packs/pack_c414ab960579/chunks/9604fdad97f4ec980f0f094ad0beb2e29321a9306e577fee3491fe00461fa758",
		},
		wasmSimd: {
			path: "wasm/phonon-cpu-simd.wasm",
			bytes: 80421,
			sha256: "ad2f609bf7813350badc6d2ed1b50930ea1323691b0ed36366110eae79992e18",
			url: "https://models.uncommons-sandbox.dev/packs/pack_c414ab960579/chunks/ad2f609bf7813350badc6d2ed1b50930ea1323691b0ed36366110eae79992e18",
		},
	},
} as const;

export type AffectMode = "standard" | "empathy" | "excited" | "bridging";

export interface StreamChunk {
	text: string;
	gapAfterMs: number;
	speed: number;
	mode: AffectMode;
	isFirstChunk: boolean;
}

export interface WordSpan {
	text: string;
	start: number;
	end: number;
}

const EMPATHY_CUE_RE =
	/\b(exhausting|so sorry|really sorry|i'm sorry|tough|rough day|overwhelming|breather|beat yourself up|hang in there|hear you|hard day|ugh|aww?|oof|oh man|awful|stressful|burnt out|burned out|frustrating|worst feeling|such a relief|take your time|losing a whole)\b/i;

const EXCITED_CUE_RE =
	/\b(no way|awesome|love that|amazing|incredible|fantastic|congrats|congratulations|woohoo|heck yeah|haha|whoa|oh wow|nailed it|so good|so excited|brilliant|can't wait)\b/i;

const BRIDGING_CUE_RE =
	/^(good question|hmm|mmm|let me think|let's see|ooh,?\s+interesting|one moment while|hold on|give me a second|well,?\s+let's see|that's a really interesting)/i;

const ABBREV_RE = /^(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|a\.m|p\.m|U\.S|U\.K)\.$/i;
const COORD_CONJ_RE = /^(and|but|so|because|while|whereas)$/i;
const MULTIWORD_HOOK_RE =
	/^(good question|great question|great point|fair enough|easy fix|short answer|quick answer|funny enough|truth is)[,;]$/i;

const ONES = [
	"zero",
	"one",
	"two",
	"three",
	"four",
	"five",
	"six",
	"seven",
	"eight",
	"nine",
	"ten",
	"eleven",
	"twelve",
	"thirteen",
	"fourteen",
	"fifteen",
	"sixteen",
	"seventeen",
	"eighteen",
	"nineteen",
];
const TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

function intToWordsUnder1000(n: number): string {
	if (n < 20) return ONES[n] ?? String(n);
	if (n < 100) {
		const t = Math.floor(n / 10);
		const r = n % 10;
		return r ? `${TENS[t]!}-${ONES[r]!}` : TENS[t]!;
	}
	const h = Math.floor(n / 100);
	const rem = n % 100;
	return rem ? `${ONES[h]!} hundred ${intToWordsUnder1000(rem)}` : `${ONES[h]!} hundred`;
}

/**
 * Spoken-first system prompt add-on (VH-017, 9-1 blind win). Exported separately and held
 * out of Live Voice's pre-warmed 26-token DEFAULT_CHAT_PREFIX until M1 Pro Q25 prefix parity clears.
 */
export const LIVE_VOICE_SPOKEN_SYSTEM_PROMPT = [
	"You are speaking live out loud in a natural back-and-forth voice conversation — write for EARS, not eyes.",
	"- Use natural contractions (I'd, you'll, that's, let's) and warm, conversational phrasing instead of formal prose.",
	"- Never use markdown, bullet lists, numbered lists, code blocks, URLs, or colon-separated outlines.",
	"- Keep sentences breath-sized (8-18 words) and open with brief natural hooks when helpful (e.g. 'Good question,', 'Honestly,', 'Oh, nice!', 'Hmm, let's see.').",
	"- Match the user's emotional moment naturally (warm & unhurried when they're stressed; upbeat when celebrating; crisp & direct on quick facts).",
].join("\n");

/**
 * Strip markdown/code formatting and expand symbols/paralinguistics/hard sentences not natively spoken
 * cleanly by Phonon's tokenizer.5.0.0.json normalizer (VH-017 + VH-021a/b + art_c2f0819776).
 */
export function sanitizeForSpeech(raw: string): string {
	let s = raw;
	s = s.replace(/```[\s\S]*?```/g, " ");
	s = s.replace(/\[([^\]]+)\]\((?:https?:\/\/|\/)[^)]+\)/g, "$1");
	s = s.replace(/https?:\/\/\S+/g, "");
	// VH-021a (EchoLoc paralinguistic normalizer)
	s = s.replace(/(?:\[(?:laughs?|laughter|chuckles?|giggles?)\]|\*(?:laughs?|chuckles?|giggles?)\*|\((?:laughs?|chuckles?|giggles?)\))/gi, "Haha, ");
	s = s.replace(/(?:\[(?:sighs?|exhales?)\]|\*(?:sighs?|exhales?)\*|\((?:sighs?|exhales?)\))/gi, "Ugh, ");
	s = s.replace(/\bhehe+\b/gi, (m) => (m[0] === "H" ? "Haha" : "haha"));
	s = s.replace(/\bmmm+\b/gi, (m) => (m[0] === "M" ? "Hmm" : "hmm"));
	s = s.replace(/\baww+\b/gi, (m) => (m[0] === "A" ? "Aw" : "aw"));
	// Strip inline markdown WITHOUT mangling snake_case identifiers (VH-021b H07)
	s = s.replace(/(^|\n)\s{0,3}#{1,6}\s+/g, "$1");
	s = s.replace(/(^|\n)\s*>\s+/g, "$1");
	s = s.replace(/(^|\n)\s*[-*•]\s+/g, "$1");
	// Expand a short final count before introducing spaces in versions and identifiers.
	s = s.replace(/(?<!\S)(?:0|[1-9]\d?)(?=[.?!](?:\s|$))/g, (n) => intToWordsUnder1000(Number(n)));
	// Read final grouped counts before splitting identifiers. Leave years and decimals alone.
	s = s.replace(/(?<![$€£:\d.])(?<!\d,)\b[1-9]\d{0,2}(?:,\d{3}){1,3}(?=[.?!](?:\s|$))/g, (count) => {
		const groups = count.split(",").map(Number);
		const scales = ["", " thousand", " million", " billion"];
		return groups
			.map((n, i) => n ? intToWordsUnder1000(n) + scales[groups.length - 1 - i]! : "")
			.filter(Boolean)
			.join(" ");
	});
	s = s.replace(/(?<=\w)_(?=\w)/g, " ");
	s = s.replace(/[`*~]+/g, "");
	s = s.replace(/(?<!\w)_+|_+(?!\w)/g, "");
	// Preserve breath pause on em/en dashes (VH-017)
	s = s.replace(/\s*[—–]\s*/g, ", ");
	// VH-021b + art_c2f0819776 (Gradium tts-hard-sentences-202610, preserving Saint/city names & singular currency)
	s = s.replace(/±\s*(\d+(?:\.\d+)?)/g, "plus or minus $1");
	s = s.replace(/\b([A-Z][a-z]+)\s+St\.(?=\s*$|\s+[a-z]|[,;:!?])/g, "$1 Street.");
	s = s.replace(/\b([A-Z][a-z]+)\s+Ave\.(?=\s|$)/g, "$1 Avenue.");
	s = s.replace(/\b([A-Z][a-z]+)\s+Blvd\.(?=\s|$)/g, "$1 Boulevard.");
	s = s.replace(/\b(Version|v)\s*(\d+)\.(\d+)(?:\.(\d+))?\b/gi, (_, pfx: string, a: string, b: string, c?: string) =>
		`${pfx.toLowerCase() === "v" ? "version" : pfx} ${a} point ${b}${c !== undefined ? ` point ${c}` : ""}`,
	);
	s = s.replace(/\$(\d+)\.(\d{2})\b/g, (_, d: string, c: string) => {
		const dollars = `${d} ${Number(d) === 1 ? "dollar" : "dollars"}`;
		const cents = `${Number(c)} ${Number(c) === 1 ? "cent" : "cents"}`;
		return c === "00" ? dollars : Number(d) === 0 ? cents : `${dollars} and ${cents}`;
	});
	// Spoken symbols & units
	s = s.replace(/(\d+(?:\.\d+)?)\s*°\s*C\b/gi, "$1 degrees Celsius");
	s = s.replace(/(\d+(?:\.\d+)?)\s*°\s*F\b/gi, "$1 degrees Fahrenheit");
	s = s.replace(/(\d+(?:\.\d+)?)\s*%/g, "$1 percent");
	s = s.replace(/(\d+(?:\.\d+)?)\s*ms\b/gi, "$1 milliseconds");
	s = s.replace(/(\d+(?:\.\d+)?)\s*mm\b/gi, "$1 millimeters");
	s = s.replace(/(\d+(?:\.\d+)?)\s*cm\b/gi, "$1 centimeters");
	s = s.replace(/(\d+(?:\.\d+)?)\s*km\b/gi, "$1 kilometers");
	s = s.replace(/(\d+(?:\.\d+)?)\s*FPS\b/gi, "$1 frames per second");
	s = s.replace(/(\d+(?:\.\d+)?)\s*tok\/s\b/gi, "$1 tokens per second");
	s = s.replace(/(\d+(?:\.\d+)?)\s*Mbps\b/gi, "$1 megabits per second");
	s = s.replace(/(\d+(?:\.\d+)?)\s*Gbps\b/gi, "$1 gigabits per second");
	s = s.replace(/(\d+(?:\.\d+)?)\s*kHz\b/gi, "$1 kilohertz");
	s = s.replace(/(\d+(?:\.\d+)?)\s*Hz\b/gi, "$1 hertz");
	s = s.replace(/(\d+(?:\.\d+)?)\s*(?:KiB|KB)\b/gi, "$1 kilobytes");
	s = s.replace(/(\d+(?:\.\d+)?)\s*(?:MiB|MB)\b/gi, "$1 megabytes");
	s = s.replace(/(\d+(?:\.\d+)?)\s*(?:GiB|GB)\b/gi, "$1 gigabytes");
	s = s.replace(/(\d+(?:\.\d+)?)\s*(?:TiB|TB)\b/gi, "$1 terabytes");
	s = s.replace(/(\d+(?:\.\d+)?)x\b/gi, "$1 times");
	s = s.replace(/\bQ([1-4])\s+(20\d{2})\b/g, "Q$1 of $2");
	s = s.replace(/\s&\s/g, " and ");
	s = s.replace(/(\d)\s*-\s*(\d)/g, "$1 to $2");
	s = s.replace(/(?<![$€£:\d.])(?<!\d,)\b([1-9]\d{2})(?=[.?!](?:\s|$))/g, (_, d: string) => intToWordsUnder1000(Number(d)));
	s = s.replace(/\s+/g, " ").trim();
	return s;
}

/**
 * Natural affect pacing (VH-026b / TalkerV9.1 blind Tasks 6B & 7B-8B, #27350):
 * - excited: 1.05 (upbeat when exclamation + cue or multiple exclamations)
 * - empathy / bridging / standard: 1.00 (natural model pacing; removing 0.92x slowdown lifted EMP-01 +1.3 pts)
 */
export function detectAffectPacing(
	text: string,
	hint?: AffectMode,
	isFirstChunk = true,
): { speed: number; mode: AffectMode } {
	const t = text.trim();
	let mode: AffectMode = hint ?? "standard";
	if (!hint) {
		if (EMPATHY_CUE_RE.test(t)) mode = "empathy";
		else if (isFirstChunk && BRIDGING_CUE_RE.test(t)) mode = "bridging";
		else if (t.includes("!") && (EXCITED_CUE_RE.test(t) || (t.match(/!/g)?.length ?? 0) >= 2)) mode = "excited";
	}
	if (mode === "empathy") return { mode, speed: 1.0 };
	if (mode === "excited") return { mode, speed: 1.05 };
	if (mode === "bridging") return { mode: isFirstChunk ? "bridging" : "standard", speed: 1.0 };
	return { mode: "standard", speed: 1.0 };
}

/**
 * Incremental live LLM token-stream chunker implementing VH-007 + VH-018's verified
 * syntax-aware Pareto early phrase flushing policy.
 */
export class FirstCommaOrSentChunker {
	private buf = "";
	private emittedCount = 0;
	private afterBridge = false;
	private turnText = "";
	private affectHint?: AffectMode;
	private readonly minSentWords: number;
	private readonly minFirstCommaWords: number;
	private readonly minEarlyConjWords: number;

	constructor(opts?: {
		minSentWords?: number;
		minFirstCommaWords?: number;
		minEarlyConjWords?: number;
		affectHint?: AffectMode;
	}) {
		this.minSentWords = opts?.minSentWords ?? 2;
		this.minFirstCommaWords = opts?.minFirstCommaWords ?? 4;
		this.minEarlyConjWords = opts?.minEarlyConjWords ?? 8;
		this.affectHint = opts?.affectHint;
	}

	reset(affectHint?: AffectMode, afterBridge = false) {
		this.afterBridge = afterBridge;
		this.buf = "";
		this.emittedCount = 0;
		this.turnText = "";
		this.affectHint = affectHint;
	}

	private spoken(raw: string): string {
		const text = sanitizeForSpeech(raw);
		return this.afterBridge && !this.emittedCount ? stripRedundantBridgeOpener(text) : text;
	}

	push(delta: string): StreamChunk[] {
		this.buf += delta;
		this.turnText += delta;
		const out: StreamChunk[] = [];
		while (true) {
			const m = this.findFlushSplit(this.buf);
			if (!m) break;
			const piece = this.spoken(this.buf.slice(0, m.splitIdx));
			this.buf = this.buf.slice(m.splitIdx).trimStart();
			if (!piece) continue;
			const isFirst = this.emittedCount === 0;
			const { speed, mode } = detectAffectPacing(isFirst ? piece : this.turnText, this.affectHint, isFirst);
			out.push({
				text: piece,
				gapAfterMs: m.gapMs,
				speed,
				mode,
				isFirstChunk: isFirst,
			});
			this.emittedCount++;
		}
		return out;
	}

	flush(): StreamChunk | null {
		const piece = this.spoken(this.buf);
		this.buf = "";
		if (!piece) return null;
		const isFirst = this.emittedCount === 0;
		const { speed, mode } = detectAffectPacing(isFirst ? piece : this.turnText, this.affectHint, isFirst);
		const chunk: StreamChunk = {
			text: piece,
			gapAfterMs: 0,
			speed,
			mode,
			isFirstChunk: isFirst,
		};
		this.emittedCount++;
		return chunk;
	}

	private findFlushSplit(raw: string): { splitIdx: number; gapMs: number } | null {
		const re = /\S+\s+/g;
		let words = 0;
		let prevEnd = 0;
		let match: RegExpExecArray | null;
		while ((match = re.exec(raw)) !== null) {
			const tok = match[0].trim();
			const cleanTok = tok.replace(/^["'(\[]+|["')\]]+$/g, "");
			if (!cleanTok) continue;
			if (this.emittedCount === 0 && words >= this.minEarlyConjWords && COORD_CONJ_RE.test(cleanTok) && prevEnd > 0) {
				return { splitIdx: prevEnd, gapMs: 45 };
			}
			words++;
			const last = cleanTok[cleanTok.length - 1]!;
			if (
				this.afterBridge &&
				!this.emittedCount &&
				",.!—–".includes(last) &&
				!afterOpeners(raw.slice(0, re.lastIndex))
			) {
				prevEnd = re.lastIndex;
				continue;
			}
			if (".?!".includes(last) && !ABBREV_RE.test(cleanTok) && words >= this.minSentWords) {
				return { splitIdx: match.index + match[0].length, gapMs: 220 };
			}
			if (this.emittedCount === 0 && ",;—".includes(last)) {
				const rest = raw.slice(match.index + match[0].length);
				if (/^(?:right|huh|yeah|no|okay|ok|though)[?.!]/i.test(rest)) {
					prevEnd = match.index + match[0].length;
					continue;
				}
				const prefix = raw.slice(0, match.index + match[0].length).trim();
				if (words >= 2 && words <= 3 && MULTIWORD_HOOK_RE.test(prefix)) {
					return { splitIdx: match.index + match[0].length, gapMs: 110 };
				}
				if (words >= this.minFirstCommaWords) {
					return { splitIdx: match.index + match[0].length, gapMs: 95 };
				}
			}
			prevEnd = match.index + match[0].length;
		}
		return null;
	}
}

export function shapeChunkBoundary(
	pcm: Float32Array,
	opts: { isFirst: boolean; isLast: boolean; sr?: number },
): { audio: Float32Array; trimLeadSec: number } {
	const sr = opts.sr ?? 24000;
	const binN = Math.floor(sr * 0.02);
	let w = pcm;
	let trimLeadSamples = 0;
	const nB = Math.floor(w.length / binN);
	if (nB >= 2) {
		let firstAct = -1;
		let lastAct = -1;
		for (let i = 0; i < nB; i++) {
			let e = 0;
			for (let j = i * binN; j < (i + 1) * binN; j++) e += w[j]! * w[j]!;
			const db = 10 * Math.log10(e / binN + 1e-12);
			if (db > -45) {
				if (firstAct < 0) firstAct = i;
				lastAct = i;
			}
		}
		if (firstAct >= 0) {
			const s0 = opts.isFirst ? 0 : Math.max(0, (firstAct - 1) * binN);
			const s1 = opts.isLast ? Math.min(w.length, (lastAct + 4) * binN) : Math.min(w.length, (lastAct + 2) * binN);
			trimLeadSamples = s0;
			w = w.slice(s0, s1);
		}
	}
	const out = new Float32Array(w);
	const fade = Math.min(Math.floor(sr * 0.01), Math.floor(out.length / 4));
	// Always apply 10 ms onset fade-in (including chunk 0) to kill Mimi's deterministic sample-0 zero-state click (#27350).
	if (fade > 0) {
		for (let k = 0; k < fade; k++) out[k] = out[k]! * (k / fade);
	}
	if (fade > 0) {
		for (let k = 0; k < fade; k++) out[out.length - 1 - k] = out[out.length - 1 - k]! * (k / fade);
	}
	return { audio: out, trimLeadSec: trimLeadSamples / sr };
}

export class DuplexWordTimeline {
	private readonly words: WordSpan[] = [];
	private cursorSamples = 0;

	reset() {
		this.words.length = 0;
		this.cursorSamples = 0;
	}

	addChunkWords(chunkWords: WordSpan[], chunkAudioDurSec: number, gapAfterSec: number, trimLeadSec = 0) {
		const size = Math.round(chunkAudioDurSec * SAMPLE_RATE);
		const lead = Math.round(trimLeadSec * SAMPLE_RATE);
		for (const w of chunkWords) {
			// A trimmed start cannot fall into the previous chunk. The last label
			// can extend to the raw synthesis end, including discarded silence.
			const from = Math.max(0, Math.round(w.start * SAMPLE_RATE) - lead);
			const to = Math.min(size, Math.round(w.end * SAMPLE_RATE) - lead);
			this.words.push({
				text: w.text,
				start: (this.cursorSamples + from) / SAMPLE_RATE,
				end: (this.cursorSamples + to) / SAMPLE_RATE,
			});
		}
		this.cursorSamples += size + Math.round(gapAfterSec * SAMPLE_RATE);
	}

	/** Completed estimated spans in continuous playback. Only finalized chunks have labels. */
	getHeardPrefix(playedSec: number): {
		heardText: string;
		heardWords: number;
		totalWords: number;
		interrupted: boolean;
	} {
		const heard: string[] = [];
		if (Number.isFinite(playedSec)) {
			for (const w of this.words) {
				// Stop at the first missing or unfinished interval to preserve the prefix.
				if (!(w.start < w.end && w.end <= playedSec)) break;
				heard.push(w.text);
			}
		}
		return {
			heardText: heard.join(" "),
			heardWords: heard.length,
			totalWords: this.words.length,
			interrupted: heard.length < this.words.length,
		};
	}
}

// VH-020 + art_c2f0819776: Anchor-Producer Zero-Dead-Air Thinking Bridge Controller.
// Whitespace alone is not a boundary so ordinary phrases such as "Right angles" stay intact.
const REDUNDANT_BRIDGE_OPENER_RE =
	/^(?:good question|great question|hmm+|mmm+|let'?s see(?: here)?|let me think(?: for a second| about that)?|one sec(?:ond)?|sure|well|okay|alright|got it|gotcha|right|mm-hmm|uh-huh)[,!.\u2014–]+(?:\s+|$)/i;

function afterOpeners(text: string): string {
	let cur = text.trim();
	for (let i = 0; i < 3; i++) {
		const next = cur.replace(REDUNDANT_BRIDGE_OPENER_RE, "");
		if (next === cur) break;
		cur = next;
	}
	return cur;
}

export function stripRedundantBridgeOpener(answerFirstChunk: string): string {
	const rest = afterOpeners(answerFirstChunk);
	return rest && rest !== answerFirstChunk.trim() ? rest : answerFirstChunk;
}

export type BridgeTone = "short_fact" | "deep_question" | "attentive";
const BRIDGE_POOLS: Record<BridgeTone, readonly string[]> = {
	short_fact: ["Hmm, let's see.", "One sec, let me check.", "Let's see here.", "Mm-hmm, one sec."],
	deep_question: ["Good question, let me think for a second.", "Hmm, good question.", "Ooh, let me think about that.", "Let me think for a second."],
	attentive: ["Gotcha, give me just a second.", "Okay, let me think.", "Right, one second."],
};

export interface ThinkingBridgeDecision {
	text: string;
	speed: number;
	gainDb: number;
	tone: BridgeTone;
}

export class ThinkingBridgeController {
	private readonly triggerDelayMs: number;
	private readonly lastIdx: Record<BridgeTone, number> = { short_fact: -1, deep_question: -1, attentive: -1 };
	private active = false;
	private pending?: ThinkingBridgeDecision;
	private bridgePlayedThisTurn = false;

	constructor(opts?: { triggerDelayMs?: number }) {
		this.triggerDelayMs = opts?.triggerDelayMs ?? 1200;
	}

	onTurnSubmitted() {
		this.active = true;
		this.pending = undefined;
		this.bridgePlayedThisTurn = false;
	}

	// Confirm only completed rendering of the exact offer in this turn.
	confirmPlayed(pick: ThinkingBridgeDecision): boolean {
		if (!pick || this.pending !== pick || !this.active || this.bridgePlayedThisTurn) return false;
		this.bridgePlayedThisTurn = true;
		return true;
	}

	closeTurn() {
		this.active = false;
		this.pending = undefined;
		this.bridgePlayedThisTurn = false;
	}

	hasPlayedBridge(): boolean {
		return this.bridgePlayedThisTurn;
	}

	maybePickBridge(opts: { elapsedMs: number; userTurnMs: number; highEnergyUser?: boolean }): ThinkingBridgeDecision | null {
		if (
			!this.active ||
			this.pending ||
			!Number.isFinite(opts.elapsedMs) ||
			!Number.isFinite(opts.userTurnMs) ||
			opts.userTurnMs < 0 ||
			!Number.isFinite(this.triggerDelayMs) ||
			this.triggerDelayMs < 0 ||
			opts.elapsedMs < this.triggerDelayMs
		) {
			return null;
		}
		const tone: BridgeTone = opts.highEnergyUser ? "attentive" : opts.userTurnMs >= 2500 ? "deep_question" : "short_fact";
		const pool = BRIDGE_POOLS[tone];
		const next = (this.lastIdx[tone] + 1) % pool.length;
		this.lastIdx[tone] = next;
		this.pending = { text: pool[next]!, speed: 0.96, gainDb: -1.0, tone };
		return this.pending;
	}

	dedupFirstAnswerChunk(chunkText: string): string {
		return this.bridgePlayedThisTurn ? stripRedundantBridgeOpener(chunkText) : chunkText;
	}
}
