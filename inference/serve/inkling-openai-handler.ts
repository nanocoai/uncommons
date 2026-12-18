// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/serve/inkling-openai-handler.ts
//
// Mission #2c.1 — Pure Web-Standard `Request -> Response` OpenAI-Compatible Local Inference Handler
// for Inkling 2 Mini (`http://inkling.local/v1`).
//
// Zero DOM or Node-only dependencies: runs identically in browser host main thread, Dedicated
// Workers (`?worker=1`), and Bun (`Bun.serve({ fetch: handler })`).
//
// Endpoints:
//   GET  /health, /v1/health       — lightweight liveness & readiness probe
//   GET  /v1/status                — live download/load/KV/tok_s runtime telemetry
//   GET  /v1/models, /v1/models/:id — OpenAI model listing (`inkling-2-mini`, tool use + reasoning)
//   POST /v1/chat/completions      — streaming SSE (`text/event-stream`) & non-streaming JSON with
//                                    native `tools[]`, streamed `delta.tool_calls`, `reasoning_content`,
//                                    `stop` sequences, multi-turn KV-prefix reuse, and `AbortSignal` cancel
//   POST /v1/reset                 — explicit KV-cache reset for the active session
//   OPTIONS *                      — CORS preflight

import {
	formatInklingChatPrompt,
	INKLING_EFFORT_MAP,
	INKLING_SPECIAL_TOKENS,
	InklingResponseStreamParser,
	inklingMarkers,
	isWebGpuBufferOrDeviceError,
	resolveInklingStopIds,
	type InklingChatMessage,
	type InklingContentPart,
	type InklingDecodeBackend,
	type InklingReasoningEffort,
	type InklingStreamEvent,
	type InklingToolCall,
	type InklingToolDefinition,
} from "../generate/inkling-chat.ts";
import type { ByteLevelBpeTokenizer } from "../generate/tokenizer.ts";
import { computeCanonicalPrefixCuts } from "../prefix-registry.ts";
import type { InklingExportedState } from "../runtime/inkling-kv-checkpoints.ts";
import type { InklingKvRestoreOptions } from "../runtime/inkling-kv-store.ts";
import { resolveSampling, type InklingSampling } from "../webgpu/inkling-sampling.ts";
import {
	InklingBatteryMonitor,
	hasActiveGpuPacing,
	normalizeInklingPowerMode,
	resolveInklingPowerPolicy,
	sleepAbortable,
	toPowerPolicySnapshot,
	type InklingEffectivePowerPolicy,
	type InklingGpuPacing,
	type InklingPowerEffortCap,
	type InklingPowerMode,
	type InklingPowerPolicySnapshot,
	type InklingPowerState,
} from "../runtime/inkling-power-policy.ts";

export type { InklingPowerMode, InklingPowerPolicySnapshot, InklingPowerState };

// ---------------------------------------------------------------------------
// Public Runtime & Handler Types (consumed by 2c.4 os/web/src/inkling-local.ts)
// ---------------------------------------------------------------------------

export type InklingRuntimePhase =
	| "idle"
	| "downloading"
	| "loading"
	| "ready"
	| "generating"
	| "error";

export type InklingRequestPriority = "interactive" | "normal" | "guest";
export type InklingEphemeralMode = false | "standard" | "strict";
export type InklingKvMissReason = "full_hit" | "partial_hit" | "cold_cache" | "prefix_changed";
export type InklingPrefixSource = "gpu_ram" | "parked_ram" | "opfs" | "cdn_fetched" | "cold_prefill";

export interface InklingRuntimeStatus {
	phase: InklingRuntimePhase;
	modelId: string;
	ready: boolean;
	contextWindow: number;
	maxOutputTokens?: number;
	profile?: string;
	backendMode?: "single" | "speculative";
	bytesLoaded?: number;
	totalBytes?: number;
	mbPerSec?: number;
	etaSec?: number;
	cached?: boolean;
	tokPerSec?: number;
	/** Sum of decode-step GPU time for the last finished turn, or null when any sample was missing. */
	decodeGpuMs?: number | null;
	/** Speculative decoding counts for the last finished turn, or null when the backend did not report them. */
	lastDraftStats?: InklingDraftStats | null;
	lastTtftMs?: number;
	reusedKvTokens?: number;
	/** Total prompt tokens for the active or most recent turn (paired with `reusedKvTokens` for hit-rate display). */
	lastPromptTokens?: number;
	/** Classification of the active or most recent turn's prefix cache outcome. */
	lastKvMissReason?: InklingKvMissReason | null;
	/** Exact origin of the active or most recent turn's KV prefix (`gpu_ram`, `parked_ram`, `opfs`, `cdn_fetched`, `cold_prefill`). */
	lastPrefixSource?: InklingPrefixSource | null;
	committedKvTokens?: number;
	/** Chat requests waiting for or holding the serialized turn slot (local host/VM turns only; excludes P2P guest turns). */
	activeRequests?: number;
	/** Active ephemeral P2P volunteer guest turns (tracked strictly separately from local `activeRequests`). */
	guestActiveRequests?: number;
	/** Requests currently queued behind the active turn slot. */
	queuedRequests?: number;
	/** Optional caller tag (from `X-Inkling-Source`) of the request currently holding the GPU slot. */
	activeRequestSource?: string | null;
	/** Priority tier (from `X-Inkling-Priority`) of the request currently holding the GPU slot. */
	activeRequestPriority?: InklingRequestPriority | null;
	/** Live prefill token progress while reading a long prompt or priming the harness prompt cache. */
	prefillDoneTokens?: number;
	prefillTotalTokens?: number;
	prefillMode?: "warming" | "prompt" | "fetching_prefix" | null;
	powerPolicy?: InklingPowerPolicySnapshot;
	error?: string;
}

export interface InklingLoadedRuntime {
	readonly tokenizer: ByteLevelBpeTokenizer;
	readonly backend: InklingDecodeBackend;
}

export interface InklingOpenAIHandlerRuntime {
	readonly modelId?: string;
	readonly contextWindow?: number;
	readonly maxOutputTokens?: number;
	/** Optional live status provider (download/load progress, profile, cached, error). */
	getStatus?(): Partial<InklingRuntimeStatus>;
	/** Ensure model + tokenizer are ready (lazy-loads on first completion request). */
	ensureReady(signal?: AbortSignal): Promise<InklingLoadedRuntime>;
	/** Tear down a lost or broken runtime. `failedRuntime` identifies the runtime used by the turn, if loading succeeded. */
	invalidate?(reason?: string, failedRuntime?: InklingLoadedRuntime): void;
	/** Report whether the device for this turn's runtime has signalled loss. */
	isDeviceLost?(runtime?: InklingLoadedRuntime): boolean;
}

export interface InklingOpenAIHandlerOptions {
	/** Lazy-loading runtime adapter (preferred for 2c.4 OS host bridge). */
	runtime?: InklingOpenAIHandlerRuntime;
	/** Direct pre-loaded tokenizer (alternative to `runtime` for Bun/tests). */
	tokenizer?: ByteLevelBpeTokenizer;
	/** Direct pre-loaded decode backend (alternative to `runtime` for Bun/tests). */
	backend?: InklingDecodeBackend;
	/** Model ID advertised on `/v1/models` and responses (default `"inkling-2-mini"`). */
	modelId?: string;
	/** Context window advertised on `/v1/models` and `/v1/status` (default `32768`). */
	contextWindow?: number;
	/** Advertised maximum output tokens on `/v1/models` and `/v1/status` (optional; defaults from `contextWindow`). */
	maxOutputTokens?: number;
	/** Default `max_tokens` when omitted by client (default `1024`, or `maxOutputTokens` when configured). */
	defaultMaxTokens?: number;
	/**
	 * When `true`, clamp `max_tokens` to remaining room (`contextWindow - promptTokens`) instead of
	 * failing with HTTP 400 when `promptTokens + max_tokens > contextWindow`. Still returns HTTP 400
	 * `context_length_exceeded` whenever `promptTokens >= contextWindow`. Default `false`.
	 */
	clampMaxTokens?: boolean;
	/** Default reasoning effort when omitted by client (default `"low"`). */
	defaultReasoningEffort?: InklingReasoningEffort | number;
	/** Maximum accepted JSON body size in bytes (default `4 MiB`). */
	maxBodyBytes?: number;
	/** SSE comment keepalive interval during silent prefill/waits in ms (default `15000`; `0` disables). */
	sseKeepaliveMs?: number;
	/** Optional custom stop token IDs override. */
	stopTokenIds?: readonly number[];
	/** Battery-aware power policy mode (`"auto"` tracks AC/battery with zero polling; `"performance"` disables pacing; `"battery-saver"` forces low-battery pacing). Default `"auto"`. */
	powerMode?: InklingPowerMode;
	/** Optional host power-state provider (overrides built-in zero-polling `InklingBatteryMonitor`). */
	getPowerState?: () => InklingPowerState | null;
	/** Ends battery observation when the host is disposed, even during an active turn. */
	powerMonitorSignal?: AbortSignal;
	/** Optional deterministic abortable sleep hook for battery GPU pacing tests. */
	pacingSleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
	/** Optional deterministic clock/ID hooks for testing. */
	now?: () => number;
	idFactory?: () => string;
	/** Optional live status push callback (fires during prefill progress and background prefix warm). */
	onStatusChange?: (status: InklingRuntimeStatus) => void;
}

export interface InklingOpenAIHandler {
	(request: Request): Promise<Response>;
	readonly fetch: (request: Request) => Promise<Response>;
	getStatus(): InklingRuntimeStatus;
	getPowerPolicy(): InklingPowerPolicySnapshot;
	setPowerMode(mode: InklingPowerMode): InklingPowerPolicySnapshot;
	resetKv(): void;
	/** Abort any in-flight P2P volunteer guest turn immediately (`<100ms` local-first preemption). Returns true if a guest turn was aborted. */
	preemptGuest(reason?: string): boolean;
	/** Forget the loaded runtime and its chats so the host can free them. Returns false while a turn is running or being saved. */
	releaseRuntime(): boolean;
}

// ---------------------------------------------------------------------------
// OpenAI Request / Response Types
// ---------------------------------------------------------------------------

interface OpenAIToolCallInput {
	id?: unknown;
	type?: unknown;
	function?: {
		name?: unknown;
		arguments?: unknown;
	};
}

interface OpenAIMessageInput {
	role?: unknown;
	content?: unknown;
	name?: unknown;
	reasoning_content?: unknown;
	tool_calls?: unknown;
	tool_call_id?: unknown;
}

interface OpenAIChatCompletionRequest {
	model?: unknown;
	prompt_cache_key?: unknown;
	messages?: unknown;
	tools?: unknown;
	tool_choice?: unknown;
	stream?: unknown;
	stream_options?: { include_usage?: unknown } | null;
	max_tokens?: unknown;
	max_completion_tokens?: unknown;
	reasoning_effort?: unknown;
	stop?: unknown;
	/** 0..2; 0 or omitted is greedy. `top_p` is ignored. */
	temperature?: unknown;
	/** Integer: the same seed and prompt replay the same reply. */
	seed?: unknown;
	/** Speed-test opt-in. Ordinary chat omits it, so a confidence draft is not timed. */
	time_draft_gpu?: unknown;
	/** Benchmark opt-in per-turn speculative verify width (`1..8`, or `"auto"` / `"dynamic"` for backend default); `1` forces exact K=1. */
	spec_width?: unknown;
	/** Benchmark opt-in per-turn decode pipelining override (`true`, `false`, or `"auto"` for backend default). */
	decode_pipelined?: unknown;
	/** Benchmark opt-in: include exact `completion_token_ids` in the final `usage` payload. */
	include_token_ids?: unknown;
}

interface OpenAICompletionUsage {
	prompt_tokens: number;
	prompt_tokens_details: {
		cached_tokens: number;
		prefix_source?: InklingPrefixSource;
		/** Longest matching prefix seen in the live KV, parked chats and existing store lookups.
		 * The portion above `cached_tokens` was seen before but had to be read again. */
		unchanged_prefix_tokens?: number;
	};
	completion_tokens: number;
	completion_tokens_details: { reasoning_tokens: number };
	total_tokens: number;
	/** Decode-step GPU time in milliseconds, or null when the engine could not time every step. */
	decode_gpu_ms: number | null;
	/** Effective decode backend and speculative verify width used for this turn. */
	backend_mode?: "single" | "speculative";
	spec_mode?: "single" | "fixed" | "dynamic";
	effective_spec_width?: number | "dynamic";
	max_spec_width?: number;
	/** Effective decode pipelining state used for this turn. */
	decode_pipelined?: boolean;
	/** Speculative decoding only: verify steps, drafted tokens and accepted drafted tokens. */
	verify_steps?: number;
	draft_tokens?: number;
	accepted_draft_tokens?: number;
	/** Exact generated token IDs when requested via `include_token_ids: true`. */
	completion_token_ids?: number[];
	/**
	 * Set only when the repetition-loop detector fired: `"reply"` when it cut the reply or tool call short (the finish
	 * reason still reads "stop" or "tool_calls"), `"thinking"` when it cut looping thinking and the model then answered.
	 */
	loop_break?: InklingLoopBreak;
}

type InklingLoopBreak = "thinking" | "reply";

/** Verify steps, drafted tokens and accepted drafted tokens over one turn's decode. */
export interface InklingDraftStats {
	steps: number;
	drafted: number;
	accepted: number;
}

interface OpenAIResponseToolCall {
	id: string;
	type: "function";
	function: {
		name: string;
		arguments: string;
	};
}

// ---------------------------------------------------------------------------
// Constants & Helpers
// ---------------------------------------------------------------------------

const DEFAULT_MODEL_ID = "inkling-2-mini";
const DEFAULT_CONTEXT_WINDOW = 32768;
const DEFAULT_MAX_TOKENS = 1024;
const DEFAULT_MAX_BODY_BYTES = 4 * 1024 * 1024;
const DEFAULT_SSE_KEEPALIVE_MS = 15_000;
const MODEL_CREATED_EPOCH = 1735689600;
/**
 * Maximum continuous silent thinking-only tokens allowed before cleanly closing
 * `<|content_thinking|>` and transitioning to `<|content_text|>` so a turn never
 * burns its full token budget silently without emitting text or a tool call.
 */
const MAX_THINKING_ONLY_TOKENS = 8192;
/**
 * Smallest gain (tokens past the restored prefix, or past the previous new branch point) worth another persisted
 * branch checkpoint on a cold start; below this, re-reading the gap costs less than storing another prefix entry.
 */
const MIN_STORED_BRANCH_GAP = 256;
/** A chat leaving the KV is parked in RAM if at least this many tokens would have to be read again. */
const MIN_PARKED_TOKENS = 1024;
/**
 * Limits on parked chats: about 0.9 GB for the speculative engine, and the backend's `maxSavedChatBytes` (256 MiB on
 * 16 GB). RAM can hold up to one more chat while two chats change places.
 */
const MAX_PARKED_CHATS = 4;
const MAX_PARKED_TOKENS = 65_536;
const TEXT_ENCODER = new TextEncoder();
const SSE_KEEPALIVE_FRAME = TEXT_ENCODER.encode(": ping\n\n");

interface InklingParkedChat {
	workload?: string;
	tokenIds: number[];
	/** `tokenIds`, plus the last token of a cut-off reply. */
	writtenIds: number[];
	text: string;
	/** True when `writtenIds`'s special token sequence matches `tokenizer.matchSpecialTokenIds(text)`. */
	specialsOk?: boolean;
	/** Absent for a chat in the backend's prefix store. */
	state?: InklingExportedState;
}

/** A reply that repeats one token this many times in a row is stuck ("aaaa..."). Real rows of dashes or padding are far shorter. */
const MAX_TOKEN_RUN = 512;

/**
 * Detect degenerate greedy-decoding periodic repetition loops at the tail of `tokens[startIdx..]`.
 * Requires exact consecutive repetition of a multi-token period (>= 2 distinct token IDs), or a very long run of
 * one token, so normal code, prose, indentation, and markdown separators never false-positive, while breaking
 * infinite greedy attractors within ~100-1,500 tokens instead of burning 65K tokens (~45m).
 */
export function hasGreedyTokenRepetitionLoop(tokens: readonly number[], startIdx = 0, thinking = false): boolean {
	const end = tokens.length;
	const len = end - startIdx;
	if (len < 96) return false;
	// A reply may repeat a long passage on purpose. Thinking that does so twice in a row is stuck.
	const maxPeriod = thinking ? Math.min(2048, Math.floor(len / 2)) : Math.min(512, Math.floor(len / 3));
	// A short run of one token (spaces, dashes) is not a loop, so only try periods longer than the run at the end.
	let run = 1;
	while (run < len && tokens[end - 1 - run] === tokens[end - 1]) run++;
	if (run >= MAX_TOKEN_RUN) return true;
	for (let p = Math.max(4, run + 1); p <= maxPeriod; p++) {
		const minRepeats = p <= 15 ? 12 : p <= 64 ? 6 : p <= 256 ? 4 : p <= 512 ? 3 : 2;
		const minSpan = p <= 15 ? 96 : p <= 64 ? 192 : p <= 256 ? 260 : 771;
		const needed = Math.max(p * minRepeats, Math.ceil(minSpan / p) * p);
		if (len < needed) continue;
		const spanStart = end - needed;
		// Fast O(1)-ish rejection on the final token of each period before checking the full span.
		let quickMatch = true;
		const lastTok = tokens[end - 1]!;
		for (let pos = end - 1 - p; pos >= spanStart; pos -= p) {
			if (tokens[pos] !== lastTok) {
				quickMatch = false;
				break;
			}
		}
		if (!quickMatch) continue;
		let exact = true;
		for (let i = spanStart; i < end - p; i++) {
			if (tokens[i] !== tokens[i + p]) {
				exact = false;
				break;
			}
		}
		if (exact) return true;
	}
	return false;
}

/**
 * Detect reply text that cycles through the same lines with only numbers changing ("F31: …", "F32: …", …),
 * which the exact token check misses. Digits are ignored; the block must be at least a third letters. Blocks of up to
 * 24 lines must repeat back-to-back at least 8 times and 12,000 characters; longer blocks (up to 160 lines) at least
 * 4 times and 24,000 characters. Real summary replies looped like this to 65,536 tokens, once with a 40-line block.
 */
export function hasNumberedLineCycle(text: string): boolean {
	return text.length >= MIN_CYCLE_CHARS && new NumberedLineWindow(text).hasCycle();
}

const MIN_CYCLE_CHARS = 12_000;
const LINE_WINDOW_CHARS = 65_536;
type CompletedLine = { start: number; text: string; letters: number };

/** Reuse normalized lines between checks. Window boundaries use original UTF-16 offsets. */
class NumberedLineWindow {
	private readonly lines: CompletedLine[] = [];
	private pending = "";
	private offset = 0;
	private changed = false;

	constructor(text: string) {
		this.append(text);
	}

	append(delta: string): void {
		this.changed ||= delta.includes("\n");
		this.pending += delta;
		// Bound a single unfinished line without copying it on every token.
		if (this.pending.length > 2 * LINE_WINDOW_CHARS) {
			this.offset += this.pending.length - LINE_WINDOW_CHARS;
			this.pending = this.pending.slice(-LINE_WINDOW_CHARS);
		}
	}

	hasCycle(): boolean {
		// Without another newline only older lines can disappear.
		if (!this.changed) return false;
		this.changed = false;
		const length = this.offset + this.pending.length;
		// When the tail is clipped, discard its first line even if it starts at the cut.
		const cut = length > LINE_WINDOW_CHARS ? length - LINE_WINDOW_CHARS : -1;
		let expired = 0;
		while (expired < this.lines.length && this.lines[expired]!.start <= cut) expired++;
		if (expired) this.lines.splice(0, expired);
		const parts = this.pending.split("\n");
		this.pending = parts.pop()!;
		for (const raw of parts) {
			if (this.offset > cut) {
				const text = raw.replace(/\d+/g, "#").trimEnd();
				this.lines.push({ start: this.offset, text, letters: text.match(/\p{L}/gu)?.length ?? 0 });
			}
			this.offset += raw.length + 1;
		}
		return repeatedLineBlock(this.lines);
	}
}

function repeatedLineBlock(norm: readonly CompletedLine[]): boolean {
	const n = norm.length;
	let chars = 0;
	let letters = 0;
	for (let k = 1; k <= 160; k++) {
		if (k * 4 > n) break;
		// Grow the block by one line from the end, so each k costs O(1) here.
		chars += norm[n - k]!.text.length + 1;
		letters += norm[n - k]!.letters;
		const long = k > 24;
		if (letters * 3 < chars) continue;
		const repeats = long ? Math.max(4, Math.ceil(24000 / chars)) : Math.max(8, Math.ceil(MIN_CYCLE_CHARS / chars));
		if (k * repeats > n) continue;
		let same = true;
		for (let r = 1; r < repeats && same; r++) {
			for (let i = 0; i < k; i++) {
				if (norm[n - k * (r + 1) + i]!.text !== norm[n - k + i]!.text) {
					same = false;
					break;
				}
			}
		}
		if (same) return true;
	}
	return false;
}

const CORS_HEADERS: Record<string, string> = {
	"access-control-allow-origin": "*",
	"access-control-allow-methods": "GET, POST, OPTIONS",
	"access-control-allow-headers": "content-type, authorization",
};

function isPlainObject(v: unknown): v is Record<string, unknown> {
	return v !== null && typeof v === "object" && !Array.isArray(v);
}

/** Stack-safe array append (avoids `RangeError: Maximum call stack size exceeded` on >100K-token `.push(...arr)` in V8). */
function appendAll<T>(dst: T[], src: readonly T[]): void {
	for (let i = 0; i < src.length; i++) dst.push(src[i]!);
}

function jsonResponse(body: unknown, status = 200, extraHeaders?: Record<string, string>): Response {
	return new Response(JSON.stringify(body), {
		status,
		headers: {
			...CORS_HEADERS,
			"content-type": "application/json; charset=utf-8",
			"cache-control": "no-store",
			...(extraHeaders ?? {}),
		},
	});
}

function errorResponse(
	status: number,
	message: string,
	type = "invalid_request_error",
	code: string | null = null,
): Response {
	return jsonResponse({ error: { message, type, param: null, code } }, status);
}

class ContextLengthError extends RangeError {}
class InvalidRequestParamError extends RangeError {}

function normalizeSpecWidth(raw: unknown): number | undefined {
	if (raw === undefined || raw === null) return undefined;
	if (typeof raw === "string") {
		const trimmed = raw.trim().toLowerCase();
		if (!trimmed || trimmed === "auto" || trimmed === "dynamic") return undefined;
		if (/^\d+$/.test(trimmed)) {
			const parsed = Number(trimmed);
			if (Number.isSafeInteger(parsed) && parsed >= 1 && parsed <= 8) return parsed;
		}
		throw new InvalidRequestParamError(`Invalid spec_width "${raw}" (expected integer 1..8 or "auto")`);
	}
	if (typeof raw === "number" && Number.isSafeInteger(raw) && raw >= 1 && raw <= 8) {
		return raw;
	}
	throw new InvalidRequestParamError(`Invalid spec_width "${String(raw)}" (expected integer 1..8 or "auto")`);
}

function normalizeOptionalBoolean(raw: unknown, name: string): boolean {
	if (raw === undefined || raw === null) return false;
	if (typeof raw === "boolean") return raw;
	throw new InvalidRequestParamError(`Invalid ${name}: expected boolean`);
}

function normalizeDecodePipelined(raw: unknown): boolean | undefined {
	if (raw === undefined || raw === null) return undefined;
	if (typeof raw === "boolean") return raw;
	if (typeof raw === "string") {
		const trimmed = raw.trim().toLowerCase();
		if (!trimmed || trimmed === "auto" || trimmed === "default") return undefined;
	}
	throw new InvalidRequestParamError(`Invalid decode_pipelined "${String(raw)}" (expected boolean or "auto")`);
}

class VolunteerPreemptedError extends Error {
	readonly code: "preempted" | "volunteer_busy";
	constructor(message: string, code: "preempted" | "volunteer_busy" = "preempted") {
		super(message);
		this.name = "VolunteerPreemptedError";
		this.code = code;
	}
}

function isClientAbortError(err: unknown, signal?: AbortSignal): boolean {
	// Preempted volunteer turns must surface structured `preempted` errors, not client cancels.
	if (err instanceof VolunteerPreemptedError) return false;
	// A lost GPU often aborts the in-flight request too. That is not a client cancel:
	// callers must still drop the dead device before the next chat.
	if (isWebGpuBufferOrDeviceError(err)) return false;
	if (signal?.aborted) return true;
	return err !== null && typeof err === "object" && (err as { name?: unknown }).name === "AbortError";
}

function turnErrorResponse(err: unknown, signal?: AbortSignal): Response {
	if (err instanceof VolunteerPreemptedError) {
		return errorResponse(503, err.message, err.code, err.code);
	}
	if (isClientAbortError(err, signal)) {
		return errorResponse(499, "Request aborted by client", "request_cancelled", "aborted");
	}
	if (err instanceof ContextLengthError) {
		return errorResponse(400, err.message, "invalid_request_error", "context_length_exceeded");
	}
	if (err instanceof InvalidRequestParamError) {
		return errorResponse(400, err.message, "invalid_request_error", "invalid_param");
	}
	if (err instanceof Error && err.name === "InklingWebGpuUnavailableError") {
		return errorResponse(422, err.message, "invalid_request_error", "webgpu_unavailable");
	}
	const code = isWebGpuBufferOrDeviceError(err) ? "gpu_device_lost" : "internal_error";
	return errorResponse(500, err instanceof Error ? err.message : String(err), "server_error", code);
}

/** Stream-read a JSON object request body with a hard raw-byte ceiling and abort-safe 499 mapping. */
async function readJsonObjectBody(
	request: Request,
	maxBytes: number,
	tooLargeMessage: string,
): Promise<{ ok: true; value: Record<string, unknown> } | { ok: false; response: Response }> {
	const signal = request.signal;
	if (signal?.aborted) {
		void request.body?.cancel().catch(() => {});
		return { ok: false, response: turnErrorResponse(new DOMException("Aborted", "AbortError"), signal) };
	}
	let rawText = "";
	if (request.body) {
		let reader: ReadableStreamDefaultReader<Uint8Array>;
		try {
			reader = request.body.getReader();
		} catch (err) {
			return { ok: false, response: turnErrorResponse(err, signal) };
		}
		const decoder = new TextDecoder("utf-8", { fatal: true });
		let totalBytes = 0;
		const onAbort = () => {
			void reader.cancel().catch(() => {});
		};
		signal?.addEventListener("abort", onAbort, { once: true });
		try {
			if (signal?.aborted) {
				void reader.cancel().catch(() => {});
				return { ok: false, response: turnErrorResponse(new DOMException("Aborted", "AbortError"), signal) };
			}
			for (;;) {
				const { done, value } = await reader.read();
				if (signal?.aborted) {
					return { ok: false, response: turnErrorResponse(new DOMException("Aborted", "AbortError"), signal) };
				}
				totalBytes += value?.byteLength ?? 0;
				if (totalBytes > maxBytes) {
					void reader.cancel().catch(() => {});
					return {
						ok: false,
						response: errorResponse(413, tooLargeMessage, "invalid_request_error", "payload_too_large"),
					};
				}
				try {
					rawText += done ? decoder.decode() : decoder.decode(value, { stream: true });
				} catch {
					if (!done) void reader.cancel().catch(() => {});
					return { ok: false, response: errorResponse(400, "Request body must be valid UTF-8") };
				}
				if (done) break;
			}
		} catch (err) {
			return { ok: false, response: turnErrorResponse(err, signal) };
		} finally {
			signal?.removeEventListener("abort", onAbort);
			try {
				reader.releaseLock();
			} catch {
				// Already released or stream errored.
			}
		}
	} else if (request.body === undefined && typeof request.text === "function") {
		try {
			rawText = await request.text();
		} catch (err) {
			return { ok: false, response: turnErrorResponse(err, signal) };
		}
		if (signal?.aborted) {
			return { ok: false, response: turnErrorResponse(new DOMException("Aborted", "AbortError"), signal) };
		}
		if (TEXT_ENCODER.encode(rawText).byteLength > maxBytes) {
			return { ok: false, response: errorResponse(413, tooLargeMessage, "invalid_request_error", "payload_too_large") };
		}
	}
	let parsed: unknown;
	try {
		parsed = JSON.parse(rawText);
	} catch {
		return { ok: false, response: errorResponse(400, "Invalid JSON request body") };
	}
	if (!isPlainObject(parsed)) {
		return { ok: false, response: errorResponse(400, "Request body must be a JSON object") };
	}
	return { ok: true, value: parsed };
}

function makeCompletionId(idFactory?: () => string): string {
	if (idFactory) return idFactory();
	if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
		return `chatcmpl-${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
	}
	return `chatcmpl-${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`;
}

function nowMs(clock?: () => number): number {
	if (clock) return clock();
	if (typeof performance !== "undefined" && typeof performance.now === "function") {
		return performance.now();
	}
	return Date.now();
}

function normalizeToolCallArgs(raw: unknown): Record<string, unknown> {
	if (raw === undefined || raw === null) return {};
	if (isPlainObject(raw)) return raw;
	if (typeof raw === "string") {
		const trimmed = raw.trim();
		if (!trimmed) return {};
		try {
			const parsed: unknown = JSON.parse(trimmed);
			if (isPlainObject(parsed)) return parsed;
			return { value: parsed };
		} catch {
			return { raw: trimmed };
		}
	}
	return { value: raw };
}

/**
 * fx's shell tool takes action run, interact or stop. The model sometimes writes action "shell" for
 * a plain command, and fx rejects it, so the model writes the whole call again. Send it as run.
 */
function repairShellAction(tc: InklingToolCall, tools: readonly InklingToolDefinition[] | undefined): InklingToolCall {
	const args = tc.function.arguments;
	if (tc.function.name !== "shell" || !isPlainObject(args) || args.action !== "shell") return tc;
	if (typeof args.command !== "string" || "session_id" in args || "chars" in args) return tc;
	const def = tools?.find((t) => (t.function?.name ?? t.name) === "shell");
	const params = def?.function?.parameters ?? def?.parameters;
	const props = isPlainObject(params) && isPlainObject(params.properties) ? params.properties : undefined;
	const allowed = props && isPlainObject(props.action) ? props.action.enum : undefined;
	if (!Array.isArray(allowed) || allowed.includes("shell") || !allowed.includes("run")) return tc;
	return { ...tc, function: { ...tc.function, arguments: { ...args, action: "run" } } };
}

/**
 * fx's grep_files matches literal text, but the model often writes "a|b" as if it were a regex. In saved
 * fx sessions all 41 such searches came back "no matches", and the model can take that as "not in the
 * code". Send one search per part instead. A line holding the literal "a|b" holds each part, so nothing
 * the literal search would find is lost. The searches share fx's result limit, so together they show about
 * as much as one search would. Without that, one live "range|Range|resume|download" search added ~15K tokens.
 */
function splitGrepAlternation(tc: InklingToolCall, tools: readonly InklingToolDefinition[] | undefined): InklingToolCall[] {
	const args = tc.function.arguments;
	if (tc.function.name !== "grep_files" || !isPlainObject(args) || typeof args.pattern !== "string") return [tc];
	const pattern = args.pattern;
	if (!pattern.includes("|") || pattern.includes("||")) return [tc];
	const def = tools?.find((t) => (t.function?.name ?? t.name) === "grep_files");
	if (!/\bliteral\b/i.test(def?.function?.description ?? def?.description ?? "")) return [tc];
	const parts = [...new Set(pattern.split("|"))];
	if (parts.length > 8 || parts.some((p) => p === "" || p.trim() !== p)) return [tc];
	const params = def?.function?.parameters ?? def?.parameters;
	const props = isPlainObject(params) && isPlainObject(params.properties) ? params.properties : undefined;
	const limit = typeof args.head_limit === "number" && args.head_limit > 0 ? args.head_limit : 100; // fx's default
	const share = parts.length > 1 && props && "head_limit" in props ? { head_limit: Math.ceil(limit / parts.length) } : {};
	return parts.map((p, i) => ({
		...tc,
		id: tc.id && i > 0 ? `${tc.id}_${i + 1}` : tc.id,
		function: { ...tc.function, arguments: { ...args, pattern: p, ...share } },
	}));
}

/** Every tool result in the chat as the model reads it, plus the string fields of fx's JSON results. */
function toolResultTexts(messages: readonly InklingChatMessage[]): string[] {
	const out: string[] = [];
	for (const m of messages) {
		if (m.role !== "tool") continue;
		const c = typeof m.content === "string" ? m.content : (m.content ?? []).map((p) => (typeof p === "string" ? p : (p.text ?? ""))).join("");
		out.push(c);
		if (!c.startsWith("{")) continue;
		try {
			const parsed: unknown = JSON.parse(c);
			if (isPlainObject(parsed)) for (const v of Object.values(parsed)) if (typeof v === "string") out.push(v);
		} catch {
			// not JSON: the text above is all there is
		}
	}
	return out;
}

const oneMoreTab = (s: string) => s.split("\n").map((line) => (line ? `\t${line}` : line)).join("\n");

/**
 * After a thought that ends "I'll use the edit_file tool", fx's next call was an edit only 26 times in 225 saved
 * requests; the rest re-read lines the model already had (sed -n, grep). Forcing edit_file at 22 such points gave
 * 22 valid, on-plan edits.
 */
const SAYS_EDIT_FILE = /(use|using|with|call|via)\s+(the\s+)?`?(edit_file|edit tool|edit_file tool)`?|edit_file tool|`edit_file`/gi;
function saysEditFile(reasoning: string, content: string): boolean {
	const lastSentences = reasoning.trim().split(/(?<=[.!?])\s+/).slice(-2).join(" ");
	const recent = `${lastSentences} ${content}`.slice(-400);
	const mentions = Array.from(recent.matchAll(SAYS_EDIT_FILE));
	// A later bare tool name does not override an explicit plan to use or avoid it.
	const intent = mentions.filter((match) => match[1] !== undefined).at(-1) ?? mentions[0];
	if (intent === undefined) return false;
	// Only an explicit new plan resets the negation lookback. A bare subject can be a parenthetical.
	const beforeIntent = recent.slice(0, intent.index);
	const startsNewPlan = /[,;]\s*(?:(?:so|then|and|but|now)\s+)?(?:(?:I|we)(?:['’]ll|\s+will)|let me)\s+$/i.test(beforeIntent);
	return startsNewPlan || !/(?:\b(?:not|never|no|without|instead of|rather than|avoid|cannot)\b|n['’]t\b)[^.!?]{0,40}$/i.test(beforeIntent);
}

/**
 * The same gap without the tool's name: "Now I'll make the fix in fetchInto." followed by sed -n or grep on a file
 * an earlier call already read. Forcing edit_file at 8 such saved points gave 8 valid, on-plan edits.
 */
const ANNOUNCES_CHANGE =
	/\b(I'll|I will|Let me|Now I'll|Now let me)\s+(now\s+)?(make|apply|do|write|implement)\s+(the|this|that|these|my)?\s*(fix|edit|edits|change|changes|patch)\b|\bI'll fix\b|\b(make|apply) the (fix|edit|change)s? now\b/i;
// Keep the retry limited to simple reads. Shell operators, substitutions and
// commands with executable or write-capable programs can change the workspace.
const SIMPLE_READ_COMMAND = /^\s*(?:grep|cat|head|tail|rg|nl)\s+/;
const SED_PRINT_COMMAND = /^\s*sed\s+-n\s+(['"]?)\d+(?:,\d+)?p\1\s+(['"]?)((?!-)[\w.-]*\/[\w./-]*\.\w+)\2\s*$/;
const SHELL_SYNTAX = /["';&|<>$`\\()\r\n]/;
// Single quotes are literal; inside double quotes only $ and a backtick can run something.
const QUOTED_TEXT = /'[^'\r\n]*'|"(?:[^"\\$`\r\n]|\\[^\r\n])*"/g;
const FINAL_HEAD = /\|\s*head(?:\s+-(?:n\s*)?\d+)?\s*$/;
const FILE_PATH = /(?:^|[\s'"])([\w.-]*\/[\w./-]*\.\w+)(?=$|[\s'"])/g;

function readPaths(call: InklingToolCall): string[] {
	const args = isPlainObject(call.function.arguments) ? call.function.arguments : {};
	switch (call.function.name) {
		case "read_file":
		case "grep_files":
			return typeof args.path === "string" ? [args.path] : [];
		case "shell": {
			if (typeof args.command !== "string") return [];
			// `grep -n "a\|b" file | head -20` only reads.
			const command = args.command.replace(FINAL_HEAD, "");
			if (SHELL_SYNTAX.test(command.replace(QUOTED_TEXT, "Q"))) return [];
			const sedPrint = SED_PRINT_COMMAND.exec(command);
			if (sedPrint) return [sedPrint[3]!];
			if (!SIMPLE_READ_COMMAND.test(command) ||
				/\s--(?:pre|hostname-bin)(?=[\s=]|$)/.test(command)) return [];
			return Array.from(command.matchAll(FILE_PATH), (match) => match[1]!);
		}
		default:
			return [];
	}
}

function announcesChangeThenRereads(
	reasoning: string,
	content: string,
	call: InklingToolCall,
	messages: readonly InklingChatMessage[],
): boolean {
	const said = content.trim() ? content : reasoning.trim().split(/(?<=[.!?])\s+/).slice(-2).join(" ");
	if (!ANNOUNCES_CHANGE.test(said)) return false;
	const paths = readPaths(call);
	return paths.length === 1 && messages.some((message) =>
		message.role === "assistant" && message.tool_calls?.some((previous) =>
			readPaths(previous).includes(paths[0]!)));
}

/**
 * The model sometimes copies tab-indented lines into edit_file one tab short on every line, and after the
 * failure it often gives up on edit_file. If old_string appears in no tool result but does with one more
 * tab on each line, add that tab to old_string and new_string. In saved fx sessions this matched all 22
 * one-tab-short edits and none of the 159 edits fx accepted.
 */
function repairEditIndent(tc: InklingToolCall, texts: () => readonly string[]): InklingToolCall {
	const args = tc.function.arguments;
	if (tc.function.name !== "edit_file" || !isPlainObject(args)) return tc;
	const { old_string: oldText, new_string: newText } = args;
	if (typeof oldText !== "string" || typeof newText !== "string" || !oldText.trim()) return tc;
	const shifted = oneMoreTab(oldText);
	if (texts().some((t) => t.includes(oldText)) || !texts().some((t) => t.includes(shifted))) return tc;
	return { ...tc, function: { ...tc.function, arguments: { ...args, old_string: shifted, new_string: oneMoreTab(newText) } } };
}

/**
 * Inkling writes arguments in alphabetical order, so edit_file's path comes last, and a compressed model sometimes
 * leaves it out. Fill it in only when old_string was shown by read_file results that all name the same file. If any
 * other tool result may show the text, or an earlier call wrote it to another file, leave the call alone. A search
 * limited to that same file is fine.
 */
function repairEditPath(
	tc: InklingToolCall,
	tools: readonly InklingToolDefinition[] | undefined,
	messages: readonly InklingChatMessage[],
): InklingToolCall {
	const args = tc.function.arguments;
	if (tc.function.name !== "edit_file" || !isPlainObject(args) || "path" in args || "file_path" in args) return tc;
	const { old_string: oldText, new_string: newText } = args;
	if (typeof oldText !== "string" || typeof newText !== "string" || !oldText.trim()) return tc;
	const def = tools?.find((t) => (t.function?.name ?? t.name) === "edit_file");
	const params = def?.function?.parameters ?? def?.parameters;
	const required = isPlainObject(params) && Array.isArray(params.required) ? params.required : [];
	const key = ["path", "file_path"].find((k) => required.includes(k));
	if (!key) return tc;
	// Deliberately loose: spacing, JSON escapes (cut-off JSON cannot be parsed), and whatever a tool adds around each line are ignored.
	const squash = (t: string) =>
		t.replace(/\\+u([0-9a-f]{4})/gi, (_, hex) => String.fromCharCode(parseInt(hex, 16))).replace(/\\+[nrtbf]?|[\s\x08]+/g, "");
	const lines = oldText.split("\n").map(squash).filter(Boolean);
	const mayShow = (t: string) => {
		const flat = squash(t);
		let from = 0;
		return lines.every((line) => {
			const at = flat.indexOf(line, from);
			from = at + line.length;
			return at >= 0;
		});
	};
	const calls = new Map<string, InklingToolCall>();
	const readFrom = new Set<string>();
	// Other places that may hold the text. "" means the file is unknown.
	const alsoIn = new Set<string>();
	for (const m of messages) {
		for (const call of m.tool_calls ?? []) {
			if (call.id) calls.set(call.id, call);
			const a = isPlainObject(call.function.arguments) ? call.function.arguments : {};
			const target = a.path ?? a.file_path;
			if (typeof target === "string" && [a.new_string, a.content].some((t) => typeof t === "string" && t.includes(oldText))) alsoIn.add(target);
		}
		if (m.role !== "tool") continue;
		const texts = toolResultTexts([m]);
		const source = calls.get(m.tool_call_id ?? "")?.function;
		// Only a successful read starts with this header, and it names the file that was opened.
		const header = source?.name === "read_file" ? /^File: (.+) \(lines \d+-\d+ of \d+\)\n/.exec(texts[0] ?? "") : null;
		if (header) {
			if (texts[0]!.slice(header[0].length).replace(/^\d+: /gm, "").includes(oldText)) readFrom.add(header[1]!);
		} else if (texts.some(mayShow)) {
			const searched = /^grep_(search|files)$/.test(source?.name ?? "") ? source?.arguments.path : undefined;
			alsoIn.add(typeof searched === "string" ? searched : "");
		}
	}
	const [path] = readFrom;
	if (!path || readFrom.size !== 1 || [...alsoIn].some((p) => p !== path)) return tc;
	return { ...tc, function: { ...tc.function, arguments: { ...args, [key]: path } } };
}

/** fx wraps command output in JSON, so line breaks reach the model as "\n". Put multi-line fields after the JSON as plain text. */
function plainToolResult(content: string): string {
	if (!content.startsWith("{") || !content.includes("\\n")) return content;
	let parsed: unknown;
	try {
		parsed = JSON.parse(content);
	} catch {
		return content;
	}
	// Leave it alone if parsing loses anything else, such as a repeated key or a large number.
	if (!isPlainObject(parsed) || JSON.stringify(parsed) !== content) return content;
	const entries = Object.entries(parsed);
	const isText = ([, v]: [string, unknown]) => typeof v === "string" && v.includes("\n");
	const texts = entries.filter(isText);
	if (texts.length === 0) return content;
	const rest = Object.fromEntries(entries.filter((e) => !isText(e)));
	const text = [JSON.stringify(rest), ...texts.map(([k, v]) => `${k}:\n${v}`)].join("\n");
	// The tokenizer's UTF-8 encoder replaces lone surrogates. Keep them JSON-escaped.
	return /[\uD800-\uDFFF]/u.test(text) ? content : text;
}

function normalizeMessages(rawMessages: unknown): InklingChatMessage[] {
	if (!Array.isArray(rawMessages) || rawMessages.length === 0) {
		throw new RangeError("`messages` must be a non-empty array");
	}
	const out: InklingChatMessage[] = [];
	for (let i = 0; i < rawMessages.length; i++) {
		const item = rawMessages[i];
		if (!isPlainObject(item)) {
			throw new TypeError(`messages[${i}] must be an object`);
		}
		const m = item as OpenAIMessageInput;
		const rawRole = typeof m.role === "string" ? m.role.trim() : "";
		// Map OpenAI o1/o3/codex `"developer"` role cleanly to `"system"`.
		const role = rawRole === "developer" ? "system" : rawRole;
		if (role !== "system" && role !== "user" && role !== "assistant" && role !== "tool") {
			throw new RangeError(`messages[${i}].role "${rawRole}" is not supported`);
		}

		let content: string | InklingContentPart[] | null | undefined;
		if (m.content === null || m.content === undefined) {
			content = role === "tool" ? "" : null;
		} else if (typeof m.content === "string") {
			content = m.content;
		} else if (Array.isArray(m.content)) {
			const parts: InklingContentPart[] = [];
			for (const p of m.content) {
				if (typeof p === "string") {
					parts.push(p);
				} else if (isPlainObject(p)) {
					const type = typeof p.type === "string" ? p.type : "text";
					if (type === "audio" || type === "input_audio" || type === "audio_url") {
						throw new RangeError("Inkling 2 does not accept audio input");
					}
					if (type === "image" || type === "input_image" || type === "image_url") {
						if (role !== "user" && role !== "tool") {
							throw new RangeError("Image content is only supported for user and tool messages");
						}
					} else if (type !== "text" && type !== "input_text") {
						throw new RangeError(`Unsupported content part type: ${type}`);
					}
					parts.push({
						type,
						text: typeof p.text === "string" ? p.text : undefined,
						image_url: p.image_url,
					});
				} else {
					throw new TypeError(`messages[${i}].content contains an invalid part`);
				}
			}
			content = parts;
		} else {
			throw new TypeError(`messages[${i}].content must be a string, array, or null`);
		}

		let toolCalls: InklingToolCall[] | undefined;
		if (m.tool_calls !== undefined && m.tool_calls !== null) {
			if (!Array.isArray(m.tool_calls)) {
				throw new TypeError(`messages[${i}].tool_calls must be an array`);
			}
			toolCalls = m.tool_calls.map((tcRaw, idx) => {
				if (!isPlainObject(tcRaw)) throw new TypeError(`messages[${i}].tool_calls[${idx}] must be an object`);
				const tc = tcRaw as OpenAIToolCallInput;
				const fn = tc.function;
				if (!fn || !isPlainObject(fn) || typeof fn.name !== "string" || !fn.name.trim()) {
					throw new TypeError(`messages[${i}].tool_calls[${idx}].function.name must be a non-empty string`);
				}
				if (role === "assistant" && typeof m.name === "string" && m.name && fn.name !== m.name) {
					throw new RangeError(`assistant name ${m.name} does not match its tool call ${fn.name}`);
				}
				return {
					id: typeof tc.id === "string" && tc.id ? tc.id : `call_${i}_${idx}`,
					type: "function" as const,
					function: {
						name: fn.name,
						arguments: normalizeToolCallArgs(fn.arguments),
					},
				};
			});
		}

		out.push({
			role,
			content,
			name: typeof m.name === "string" && m.name ? m.name : undefined,
			reasoning_content: typeof m.reasoning_content === "string" ? m.reasoning_content : undefined,
			tool_calls: toolCalls && toolCalls.length > 0 ? toolCalls : undefined,
			tool_call_id: typeof m.tool_call_id === "string" && m.tool_call_id ? m.tool_call_id : undefined,
		});
	}
	return out;
}

function normalizeTools(rawTools: unknown): InklingToolDefinition[] | undefined {
	if (rawTools === undefined || rawTools === null) return undefined;
	if (!Array.isArray(rawTools)) throw new TypeError("`tools` must be an array");
	if (rawTools.length === 0) return undefined;
	return rawTools.map((t, idx) => {
		if (!isPlainObject(t)) throw new TypeError(`tools[${idx}] must be an object`);
		const fn = isPlainObject(t.function) ? t.function : t;
		if (typeof fn.name !== "string" || !fn.name.trim()) {
			throw new TypeError(`tools[${idx}] must have a non-empty function name`);
		}
		return {
			type: typeof t.type === "string" ? t.type : "function",
			function: {
				name: fn.name,
				description: typeof fn.description === "string" ? fn.description : "",
				parameters: isPlainObject(fn.parameters) ? fn.parameters : {},
			},
		};
	});
}

interface AppliedToolChoice {
	tools: InklingToolDefinition[] | undefined;
	generationPrefix?: string;
	suppressToolCalls?: boolean;
}

function applyToolChoice(
	rawToolChoice: unknown,
	tools: InklingToolDefinition[] | undefined,
): AppliedToolChoice {
	if (rawToolChoice === undefined || rawToolChoice === null || rawToolChoice === "auto") {
		return { tools };
	}
	if (rawToolChoice === "none") {
		if (!tools || tools.length === 0) return { tools: undefined, suppressToolCalls: true };
		// Keep full `tools` unchanged so Layer 1 KV prefix cache stays 100% hot; `generationPrefix` opens text and `suppressToolCalls` blocks late calls.
		return {
			tools,
			generationPrefix: `${INKLING_SPECIAL_TOKENS.messageModel}${INKLING_SPECIAL_TOKENS.contentText}`,
			suppressToolCalls: true,
		};
	}
	if (rawToolChoice === "required") {
		if (!tools || tools.length === 0) {
			throw new RangeError('`tool_choice: "required"` requires at least one entry in `tools`');
		}
		return { tools };
	}
	if (isPlainObject(rawToolChoice) && rawToolChoice.type === "function") {
		const fn = rawToolChoice.function;
		if (!isPlainObject(fn) || typeof fn.name !== "string" || !fn.name.trim()) {
			throw new TypeError("`tool_choice.function.name` must be a non-empty string");
		}
		const targetName = fn.name;
		const match = tools?.find((t) => (t.function?.name ?? t.name) === targetName);
		if (!match) {
			throw new RangeError(`\`tool_choice\` requested unknown function "${targetName}"`);
		}
		const name = match.function?.name ?? match.name!;
		return {
			// Keep full `tools` unchanged so Layer 1 KV prefix cache stays 100% hot; `generationPrefix` forces `name`.
			tools,
			generationPrefix: `${INKLING_SPECIAL_TOKENS.messageModel}${name}${INKLING_SPECIAL_TOKENS.contentInvokeToolJson}{"name":${JSON.stringify(name)},"args":`,
		};
	}
	throw new TypeError('`tool_choice` must be "none", "auto", "required", or { type: "function", function: { name } }');
}

function messageTextPreview(content: InklingChatMessage["content"]): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content
		.map((p) => (typeof p === "string" ? p : typeof p.text === "string" ? p.text : ""))
		.join("\n");
}

function requestWorkload(messages: InklingChatMessage[], promptCacheKey: unknown): string {
	if (typeof promptCacheKey === "string" && promptCacheKey) return `key:${promptCacheKey}`;
	const first = messages[0];
	return `system:${first?.role === "system" ? messageTextPreview(first.content) : ""}`;
}

/**
 * fx adds "This exact call has already failed N times this turn" to a failed call that repeats; N goes up each time.
 * Codex starts each finished command's result with a random "Chunk ID" and the run's "Wall time", so repeats never matched.
 * Polls of a still-running command keep them, so waiting on a long build doesn't count as a loop.
 */
function normalizeLoopToolOutput(raw: string): string {
	return raw
		.replace(/"duration_ms"\s*:\s*\d+/g, '"duration_ms":0')
		.replace(/This exact call has already failed \d+ times this turn/g, "This exact call has already failed N times this turn")
		.replace(/^Chunk ID: [0-9a-f]+\nWall time: \d+(?:\.\d+)? seconds\n(?=Process exited with code )/, "")
		.trim();
}

function toolCallSignature(message: InklingChatMessage): string {
	return (message.tool_calls ?? []).map((tc) => `${tc.function.name}:${JSON.stringify(tc.function.arguments ?? {})}`).join("|");
}

/**
 * Detect greedy-decoding infinite tool-call loops: 3+ identical consecutive
 * (assistant tool_calls -> identical normalized tool output) cycles right at the end of `messages`.
 * Returns the repeated call signature when stuck, or `null` on normal turns.
 */
function detectIdenticalConsecutiveToolLoop(messages: readonly InklingChatMessage[], minRepeats = 3): string | null {
	const signatures: string[] = [];
	let repeatedCallSig = "";
	let i = messages.length - 1;
	while (i >= 1 && signatures.length < minRepeats) {
		const toolTexts: string[] = [];
		while (i >= 0 && messages[i]!.role === "tool") {
			toolTexts.push(normalizeLoopToolOutput(messageTextPreview(messages[i]!.content)));
			i--;
		}
		if (toolTexts.length === 0 || i < 0) break;
		const asst = messages[i]!;
		if (asst.role !== "assistant" || !asst.tool_calls || asst.tool_calls.length === 0) break;
		const callSig = toolCallSignature(asst);
		if (!repeatedCallSig) repeatedCallSig = callSig;
		signatures.push(`${callSig}=>${toolTexts.reverse().join("\u001f")}`);
		i--;
	}
	if (signatures.length < minRepeats) return null;
	return signatures.every((sig) => sig === signatures[0]) ? repeatedCallSig : null;
}

/** This many steps in a row that only repeat earlier ones mean an agent is stuck. After twice as many, its turn ends. */
const STUCK_STEPS = 4;

/**
 * A stuck agent keeps making tool calls it has already made, with the same results, because the model copies its own earlier steps and thoughts.
 * So leave those steps and every thought before them out of the prompt, and say so instead.
 * `looping` is the calls in such a run when the chat ends with one.
 */
function hideRepeatedSteps(messages: readonly InklingChatMessage[], tailMin = STUCK_STEPS): { messages: InklingChatMessage[]; looping: string[] } {
	const out: InklingChatMessage[] = [];
	const seen = new Set<string>();
	/** The calls in the current run of repeated steps, and where in `out` it starts. */
	let run: string[] = [];
	let runStart = 0;
	const endRun = (min = STUCK_STEPS) => {
		const calls = run;
		run = [];
		if (calls.length < min) return [];
		out.length = runStart;
		for (const [i, m] of out.entries()) if (m.reasoning_content) out[i] = { ...m, reasoning_content: undefined };
		const next =
			calls.length < 2 * STUCK_STEPS
				? "Say in one sentence what comes next, then do it with a different tool call. If everything is done, give your final answer instead."
				: "Don't call any more tools: briefly summarize what you found and what's left to do.";
		out.push({
			role: "user",
			content: `Your last ${calls.length} tool calls only repeated earlier ones with the same results, so they were removed:\n${[...new Set(calls)].map((c) => `- ${c.replace(":", " ").slice(0, 200)}`).join("\n")}\nTheir results are above, so don't run them again. ${next}`,
		});
		return calls;
	};
	for (let i = 0; i < messages.length; ) {
		let end = i + 1;
		while (messages[end]?.role === "tool") end++;
		const [first, ...results] = messages.slice(i, end) as [InklingChatMessage, ...InklingChatMessage[]];
		i = end;
		const call = first.role === "assistant" && results.length > 0 ? toolCallSignature(first) : "";
		const step = `${call}=>${results.map((m) => normalizeLoopToolOutput(messageTextPreview(m.content))).join("\u001f")}`;
		if (call && seen.has(step)) {
			if (run.length === 0) runStart = out.length;
			run.push(call);
		} else {
			endRun();
			if (first.role === "user") seen.clear();
			if (call) seen.add(step);
		}
		out.push(first, ...results);
	}
	// A shorter trailing run can be hidden on request (the same call repeated three times in a row).
	const looping = endRun(tailMin);
	return { messages: out, looping };
}

const MAX_COPY_SOURCE_CHARS = 131_072;

const isHighSurrogate = (unit: number) => unit >= 0xd800 && unit <= 0xdbff;
const isLowSurrogate = (unit: number) => unit >= 0xdc00 && unit <= 0xdfff;

/** Longest whole-character prefix whose JSON-escaped body fits the budget. */
function escapedPrefix(raw: string, limit: number): string {
	let end = Math.min(raw.length, limit);
	if (isHighSurrogate(raw.charCodeAt(end - 1)) && isLowSurrogate(raw.charCodeAt(end))) end--;
	const escaped = JSON.stringify(raw.slice(0, end)).slice(1, -1);
	if (escaped.length <= limit) return escaped;

	let used = 0;
	for (let i = 0; i < end;) {
		const unit = raw.charCodeAt(i);
		const paired = isHighSurrogate(unit) && isLowSurrogate(raw.charCodeAt(i + 1));
		let cost = 1;
		if (paired || unit === 34 || unit === 92 || unit === 8 || unit === 9 ||
			unit === 10 || unit === 12 || unit === 13) {
			cost = 2;
		} else if (unit < 32 || isHighSurrogate(unit) || isLowSurrogate(unit)) {
			cost = 6;
		}
		if (used + cost > limit) break;
		used += cost;
		i += paired ? 2 : 1;
	}
	return escaped.slice(0, used);
}

/** The newest tool results as they would appear inside JSON tool arguments, where escaping makes them tokenize differently. */
function escapedToolResults(messages: readonly InklingChatMessage[]): string {
	const texts: string[] = [];
	let room = MAX_COPY_SOURCE_CHARS;
	for (let i = messages.length - 1; i >= 0 && room > 0; i--) {
		if (messages[i]!.role !== "tool") continue;
		// File readers often number lines ("  12\tcode", "00012| code", "12: code"); the model writes them back without.
		const raw = messageTextPreview(messages[i]!.content).replace(/^ *\d+(?:[\t→]|\| |: )/gm, "");
		if (!raw) continue;
		const separatorLength = texts.length > 0 ? 1 : 0;
		const limit = room - separatorLength;
		if (limit <= 0) break;
		const text = escapedPrefix(raw, limit);
		if (!text) continue;
		texts.push(text);
		room -= text.length + separatorLength;
	}
	return texts.reverse().join("\n");
}

function normalizeStopSequences(raw: unknown): string[] {
	if (raw === undefined || raw === null) return [];
	if (typeof raw === "string") return raw.length > 0 ? [raw] : [];
	if (Array.isArray(raw)) {
		if (raw.length > 4) throw new RangeError("`stop` supports at most 4 sequences");
		const out: string[] = [];
		for (const s of raw) {
			if (typeof s !== "string") throw new TypeError("`stop` entries must be strings");
			if (s.length > 0) out.push(s);
		}
		return out;
	}
	throw new TypeError("`stop` must be a string or string[]");
}

function normalizeReasoningEffort(
	raw: unknown,
	fallback: InklingReasoningEffort | number,
): InklingReasoningEffort | number {
	if (raw === undefined || raw === null) return fallback;
	if (typeof raw === "string") {
		const k = raw.trim() as InklingReasoningEffort;
		if (!Object.hasOwn(INKLING_EFFORT_MAP, k)) {
			throw new RangeError(`Unknown reasoning_effort "${raw}"`);
		}
		return k;
	}
	if (typeof raw === "number" && Number.isFinite(raw) && raw >= 0 && raw <= 0.99) {
		return raw;
	}
	throw new RangeError("`reasoning_effort` must be a known preset or number in [0.0, 0.99]");
}

function normalizeMaxTokens(raw: unknown, fallback: number, ceiling: number): number {
	if (raw === undefined || raw === null) return Math.min(fallback, ceiling);
	if (typeof raw !== "number" || !Number.isInteger(raw) || raw < 1) {
		throw new RangeError("`max_tokens` / `max_completion_tokens` must be a positive integer");
	}
	return Math.min(raw, ceiling);
}

/**
 * Hold back possible stop prefixes across streamed deltas, keeping surrogate pairs intact.
 */
class StopSequenceFilter {
	private readonly stops: readonly string[];
	private readonly maxLen: number;
	private buf = "";
	stopped = false;

	constructor(stops: readonly string[]) {
		this.stops = stops;
		let m = 0;
		for (const s of stops) if (s.length > m) m = s.length;
		this.maxLen = m;
	}

	push(chunk: string): string {
		if (this.stopped || !chunk) return "";
		if (this.maxLen === 0) return chunk;
		this.buf += chunk;
		let hitIdx = -1;
		for (const s of this.stops) {
			const idx = this.buf.indexOf(s);
			if (idx !== -1 && (hitIdx === -1 || idx < hitIdx)) hitIdx = idx;
		}
		if (hitIdx !== -1) {
			const cut = hitIdx > 0 && isHighSurrogate(this.buf.charCodeAt(hitIdx - 1)) &&
				isLowSurrogate(this.buf.charCodeAt(hitIdx)) ? hitIdx - 1 : hitIdx;
			const out = this.buf.slice(0, cut);
			this.buf = "";
			this.stopped = true;
			return out;
		}
		let cut = this.buf.length - (this.maxLen - 1);
		// Bound suffix comparisons for arbitrary client input. Longer stops keep the fixed window.
		if (this.maxLen > 1 && this.maxLen <= 128) {
			cut = this.buf.length;
			for (const stop of this.stops) {
				const start = Math.max(0, this.buf.length - stop.length + 1);
				for (let i = start; i < cut; i++) {
					if (this.buf[i] === stop[0] && stop.startsWith(this.buf.slice(i))) {
						cut = i;
						break;
					}
				}
			}
		}
		// Never end a delta between the two halves of a surrogate pair: each SSE chunk must be valid Unicode.
		if (cut > 0 && isHighSurrogate(this.buf.charCodeAt(cut - 1))) cut--;
		if (cut <= 0) return "";
		const emit = this.buf.slice(0, cut);
		this.buf = this.buf.slice(cut);
		return emit;
	}

	flush(): string {
		if (this.stopped || !this.buf) return "";
		const out = this.buf;
		this.buf = "";
		return out;
	}
}

function formatOpenAIToolCall(tc: InklingToolCall, idx: number): OpenAIResponseToolCall {
	return {
		id: tc.id && tc.id.length > 0 ? tc.id : `call_${idx + 1}`,
		type: "function",
		function: {
			name: tc.function.name,
			arguments: JSON.stringify(tc.function.arguments ?? {}),
		},
	};
}

const JSON_NUMBER_RE = /-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/y;
const MAX_TOOL_JSON_DEPTH = 64;

/**
 * Strictly parse a tool-call `{name, args}` JSON payload into canonical sorted form without
 * `JSON.parse` lossiness: rejects duplicate object keys (including escaped aliases like `"\u0061"`
 * vs `"a"`), preserves exact raw JSON number lexemes (no IEEE-754 rounding of adjacent large
 * integers or overflow to `Infinity`), and requires exact top-level keys `name` (string) and
 * `args` (object). Returns `null` on any syntax, depth, duplicate-key, or shape mismatch.
 */
function parseStrictToolInvokeJson(raw: string): string | null {
	const len = raw.length;
	let pos = 0;
	const skipWs = () => {
		while (pos < len) {
			const c = raw.charCodeAt(pos);
			if (c === 0x20 || c === 0x09 || c === 0x0a || c === 0x0d) pos++;
			else break;
		}
	};
	const readString = (): string | null => {
		if (raw.charCodeAt(pos) !== 0x22) return null; // '"'
		const start = pos++;
		while (pos < len) {
			const c = raw.charCodeAt(pos);
			if (c === 0x22) {
				pos++;
				try {
					const val = JSON.parse(raw.slice(start, pos));
					return typeof val === "string" ? val : null;
				} catch {
					return null;
				}
			}
			if (c === 0x5c) {
				pos += 2;
				continue;
			}
			if (c < 0x20) return null;
			pos++;
		}
		return null;
	};
	const readValue = (depth: number): { kind: "object" | "string" | "other"; canon: string } | null => {
		if (depth > MAX_TOOL_JSON_DEPTH) return null;
		skipWs();
		if (pos >= len) return null;
		const ch = raw.charCodeAt(pos);
		if (ch === 0x22) {
			const s = readString();
			return s === null ? null : { kind: "string", canon: JSON.stringify(s) };
		}
		if (ch === 0x7b) {
			// '{'
			pos++;
			skipWs();
			if (pos < len && raw.charCodeAt(pos) === 0x7d) {
				pos++;
				return { kind: "object", canon: "{}" };
			}
			const seen = new Set<string>();
			const entries: Array<[string, string]> = [];
			for (;;) {
				skipWs();
				const key = readString();
				if (key === null || seen.has(key)) return null;
				seen.add(key);
				skipWs();
				if (pos >= len || raw.charCodeAt(pos) !== 0x3a) return null; // ':'
				pos++;
				const val = readValue(depth + 1);
				if (val === null) return null;
				entries.push([key, val.canon]);
				skipWs();
				if (pos >= len) return null;
				const sep = raw.charCodeAt(pos);
				if (sep === 0x2c) {
					pos++;
					continue;
				}
				if (sep === 0x7d) {
					pos++;
					break;
				}
				return null;
			}
			entries.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
			return {
				kind: "object",
				canon: `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${v}`).join(",")}}`,
			};
		}
		if (ch === 0x5b) {
			// '['
			pos++;
			skipWs();
			if (pos < len && raw.charCodeAt(pos) === 0x5d) {
				pos++;
				return { kind: "other", canon: "[]" };
			}
			const items: string[] = [];
			for (;;) {
				const val = readValue(depth + 1);
				if (val === null) return null;
				items.push(val.canon);
				skipWs();
				if (pos >= len) return null;
				const sep = raw.charCodeAt(pos);
				if (sep === 0x2c) {
					pos++;
					continue;
				}
				if (sep === 0x5d) {
					pos++;
					break;
				}
				return null;
			}
			return { kind: "other", canon: `[${items.join(",")}]` };
		}
		if (raw.startsWith("true", pos)) {
			pos += 4;
			return { kind: "other", canon: "true" };
		}
		if (raw.startsWith("false", pos)) {
			pos += 5;
			return { kind: "other", canon: "false" };
		}
		if (raw.startsWith("null", pos)) {
			pos += 4;
			return { kind: "other", canon: "null" };
		}
		JSON_NUMBER_RE.lastIndex = pos;
		const numMatch = JSON_NUMBER_RE.exec(raw);
		if (numMatch) {
			pos = JSON_NUMBER_RE.lastIndex;
			return { kind: "other", canon: numMatch[0] };
		}
		return null;
	};

	skipWs();
	if (pos >= len || raw.charCodeAt(pos) !== 0x7b) return null;
	pos++;
	skipWs();
	let nameCanon: string | null = null;
	let argsCanon: string | null = null;
	const topSeen = new Set<string>();
	if (pos >= len || raw.charCodeAt(pos) === 0x7d) return null;
	for (;;) {
		skipWs();
		const key = readString();
		if (key === null || topSeen.has(key) || (key !== "name" && key !== "args")) return null;
		topSeen.add(key);
		skipWs();
		if (pos >= len || raw.charCodeAt(pos) !== 0x3a) return null;
		pos++;
		const val = readValue(1);
		if (val === null) return null;
		if (key === "name") {
			if (val.kind !== "string") return null;
			nameCanon = val.canon;
		} else {
			if (val.kind !== "object") return null;
			argsCanon = val.canon;
		}
		skipWs();
		if (pos >= len) return null;
		const sep = raw.charCodeAt(pos);
		if (sep === 0x2c) {
			pos++;
			continue;
		}
		if (sep === 0x7d) {
			pos++;
			break;
		}
		return null;
	}
	skipWs();
	if (pos !== len || nameCanon === null || argsCanon === null) return null;
	return `{"name":${nameCanon},"args":${argsCanon}}`;
}

/**
 * End offset in `promptText` matched by `cachedText`, or `null` on mismatch.
 * Outside `<|content_invoke_tool_json|>...<|end_message|>` payloads, text must match byte-for-byte.
 * Inside a tool-call payload, strictly equivalent `{name, args}` JSON (such as natural key order
 * or extra whitespace) still matches so tool calls stay in the GPU KV cache across turns.
 */
function matchCachedPrefixEnd(promptText: string, cachedText: string, startOffset = 0): number | null {
	if (promptText.startsWith(cachedText, startOffset)) return startOffset + cachedText.length;
	const toolTag = INKLING_SPECIAL_TOKENS.contentInvokeToolJson;
	const endTag = INKLING_SPECIAL_TOKENS.endMessage;
	if (!cachedText.includes(toolTag)) return null;
	let ci = 0;
	let pi = startOffset;
	while (ci < cachedText.length) {
		const cTag = cachedText.indexOf(toolTag, ci);
		if (cTag === -1) {
			const tail = cachedText.slice(ci);
			if (!promptText.startsWith(tail, pi)) return null;
			return pi + tail.length;
		}
		const cPrefixEnd = cTag + toolTag.length;
		const prefix = cachedText.slice(ci, cPrefixEnd);
		if (!promptText.startsWith(prefix, pi)) return null;
		ci = cPrefixEnd;
		pi += prefix.length;
		const cEnd = cachedText.indexOf(endTag, ci);
		const pEnd = promptText.indexOf(endTag, pi);
		if (cEnd === -1 || pEnd === -1) return null;
		const cPayload = cachedText.slice(ci, cEnd);
		const pPayload = promptText.slice(pi, pEnd);
		if (cPayload !== pPayload) {
			const cCanon = parseStrictToolInvokeJson(cPayload);
			if (cCanon === null) return null;
			const pCanon = parseStrictToolInvokeJson(pPayload);
			if (cCanon !== pCanon) return null;
		}
		ci = cEnd + endTag.length;
		pi = pEnd + endTag.length;
	}
	return pi;
}

function arrayEqual(a: readonly number[], b: readonly number[]): boolean {
	if (a.length !== b.length) return false;
	for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
	return true;
}

function specialTokensMatchText(tokenizer: ByteLevelBpeTokenizer, ids: readonly number[], text: string): boolean {
	if (!tokenizer.canEncodeAfterSpecialBoundary) return false;
	const expected = tokenizer.matchSpecialTokenIds(text);
	let k = 0;
	for (let i = 0; i < ids.length; i++) {
		const id = ids[i]!;
		if (!tokenizer.specialIds.has(id)) continue;
		if (k >= expected.length || expected[k] !== id) return false;
		k++;
	}
	return k === expected.length;
}

interface KeptMessagePrefixResult {
	n: number;
	promptPrefixEnd: number;
	cachedTextEnd?: number;
	specialsOk: boolean;
	/** Exclusive upper bound on tokens shared with `cachedIds` before the first mismatching message ends. */
	nextMessageEnd: number;
}

interface EncodePromptHint {
	/** Exact (or tool-JSON-canonicalized equivalent) decoded text of `cachedIds`. */
	cachedText?: string;
	/** True when `cachedIds`'s special token sequence matches `tokenizer.matchSpecialTokenIds(cachedText)`. */
	specialsOk?: boolean;
	/** Pre-computed `matchCachedPrefixEnd(promptText, cachedText)` result, when already checked by the caller. */
	preMatchedEnd?: number | null;
	/** Pre-computed `keptMessagePrefix(tokenizer, promptText, cachedIds)` result, when already checked by the caller. */
	preComputedKept?: KeptMessagePrefixResult | null;
	/** Shared lazy full tokenization of `promptText`, computed at most once per request across callers. */
	getRawIds?: () => number[];
	/** Invoked when a tool-call JSON canonicalization matched `promptText.slice(0, end)` so later turns hit `startsWith`. */
	onCanonicalMatch?: (canonicalPrefix: string) => void;
	/** Invoked when the returned token IDs are verified to represent `promptText` with `specialsOk` special-token parity. */
	onVerifiedPromptText?: (specialsOk: boolean) => void;
}

/**
 * Token ids of `promptText`. A reply can be split into tokens differently from how `encode` splits the same text,
 * or emit tool-call JSON with a different key order or whitespace than canonical re-formatting, so cached ids that
 * match the start of the prompt are kept instead of being read again. That is done only if the text (up to
 * semantically identical tool-call `{name, args}` JSON) and special tokens all match, the split is next to a
 * special token, where text cannot merge, and nothing is lost by the kept ids being longer (`maxPromptTokens` is
 * the most that leaves room for the full reply).
 */
function encodePrompt(
	tokenizer: ByteLevelBpeTokenizer,
	promptText: string,
	cachedIds: readonly number[],
	maxPromptTokens: number,
	hint?: EncodePromptHint,
): number[] {
	const rawIds = () => (hint?.getRawIds ? hint.getRawIds() : tokenizer.encode(promptText));
	const nCached = cachedIds.length;
	const isSpecial = (id: number | undefined) => id !== undefined && tokenizer.specialIds.has(id);
	let computedKept: KeptMessagePrefixResult | null | undefined = hint?.preComputedKept;

	// Fast paths when `canEncodeAfterSpecialBoundary` guarantees no special token can cross a special boundary:
	// (1) whole `cachedIds` matches `promptText[0..prefixEnd)` and either `cachedIds` ends on a special token or
	//     `tailIds` starts with one (e.g. `<|end_message|>` after a length cutoff or direct EOS);
	// (2) newest reply changed (e.g. `fx` adding `"action":"run"` or echoing a cut-off thought): keep all intact
	//     messages up to `<|end_message|>` via `keptMessagePrefix` and encode ONLY the changed tail without `rawIds()`.
	if (
		nCached > 0 &&
		tokenizer.canEncodeAfterSpecialBoundary &&
		hint?.cachedText !== undefined &&
		hint.specialsOk === true
	) {
		const prefixEnd =
			hint.preMatchedEnd !== undefined ? hint.preMatchedEnd : matchCachedPrefixEnd(promptText, hint.cachedText);
		if (prefixEnd !== null) {
			const exactBytes = prefixEnd === hint.cachedText.length && promptText.startsWith(hint.cachedText);
			const canonicalSpecialsOk =
				exactBytes ||
				arrayEqual(
					tokenizer.matchSpecialTokenIds(promptText.slice(0, prefixEnd)),
					tokenizer.matchSpecialTokenIds(hint.cachedText),
				);
			if (canonicalSpecialsOk) {
				const endsOnSpecial = isSpecial(cachedIds[nCached - 1]);
				if (endsOnSpecial || prefixEnd < promptText.length) {
					const tailIds = tokenizer.encode(promptText.slice(prefixEnd));
					if (endsOnSpecial || (tailIds.length > 0 && isSpecial(tailIds[0]))) {
						if (!exactBytes) hint.onCanonicalMatch?.(promptText.slice(0, prefixEnd));
						if (nCached + tailIds.length <= maxPromptTokens) {
							hint.onVerifiedPromptText?.(true);
							return cachedIds.concat(tailIds);
						}
						const ids = rawIds();
						if (nCached + tailIds.length > Math.max(ids.length, maxPromptTokens)) {
							hint.onVerifiedPromptText?.(tokenizer.canEncodeAfterSpecialBoundary);
							return ids;
						}
						hint.onVerifiedPromptText?.(true);
						return cachedIds.concat(tailIds);
					}
				}
			}
		} else {
			if (computedKept === undefined) {
				computedKept = keptMessagePrefix(tokenizer, promptText, cachedIds, {
					text: hint.cachedText,
					specialsOk: true,
				});
			}
			if (computedKept && computedKept.specialsOk && isSpecial(cachedIds[computedKept.n - 1])) {
				const tailIds = tokenizer.encode(promptText.slice(computedKept.promptPrefixEnd));
				if (computedKept.n + tailIds.length <= maxPromptTokens) {
					hint.onVerifiedPromptText?.(true);
					return cachedIds.slice(0, computedKept.n).concat(tailIds);
				}
				const ids = rawIds();
				if (computedKept.n + tailIds.length > Math.max(ids.length, maxPromptTokens)) {
					hint.onVerifiedPromptText?.(tokenizer.canEncodeAfterSpecialBoundary);
					return ids;
				}
				hint.onVerifiedPromptText?.(true);
				return cachedIds.slice(0, computedKept.n).concat(tailIds);
			}
		}
	}

	const ids = rawIds();
	if (nCached === 0 || (nCached <= ids.length && cachedIds.every((id, i) => id === ids[i]))) {
		hint?.onVerifiedPromptText?.(tokenizer.canEncodeAfterSpecialBoundary);
		return ids;
	}
	let n = nCached;
	let promptPrefixEnd: number | null;
	if (hint?.preMatchedEnd !== undefined) {
		promptPrefixEnd = hint.preMatchedEnd;
	} else if (hint?.cachedText !== undefined) {
		promptPrefixEnd = matchCachedPrefixEnd(promptText, hint.cachedText);
	} else {
		try {
			promptPrefixEnd = matchCachedPrefixEnd(promptText, tokenizer.decode(cachedIds, { strictUtf8: true }));
		} catch {
			promptPrefixEnd = null;
		}
	}
	if (promptPrefixEnd === null) {
		// The newest reply can come back changed (a client adds a field to a tool call, a cut-off thought). Keep the cached
		// ids through the last whole message that still matches: encoding everything again would split earlier replies
		// differently (their tool-call keys come back sorted), so the KV would be reused only up to the first of those.
		const kept = computedKept !== undefined ? computedKept : keptMessagePrefix(tokenizer, promptText, cachedIds);
		if (!kept) {
			hint?.onVerifiedPromptText?.(tokenizer.canEncodeAfterSpecialBoundary);
			return ids;
		}
		({ n, promptPrefixEnd } = kept);
		// If cachedIds[0..n) already matches ids[0..n) up to a verified special boundary, kept === ids without re-encoding the suffix.
		if (
			n <= ids.length &&
			tokenizer.canEncodeAfterSpecialBoundary &&
			isSpecial(cachedIds[n - 1]) &&
			sharedLength(cachedIds, ids) >= n &&
			arrayEqual(
				tokenizer.matchSpecialTokenIds(promptText.slice(0, promptPrefixEnd)),
				ids.slice(0, n).filter(isSpecial),
			)
		) {
			hint?.onVerifiedPromptText?.(true);
			return ids;
		}
	}
	const kept = cachedIds.slice(0, n).concat(tokenizer.encode(promptText.slice(promptPrefixEnd)));
	if (kept.length > Math.max(ids.length, maxPromptTokens)) {
		hint?.onVerifiedPromptText?.(tokenizer.canEncodeAfterSpecialBoundary);
		return ids;
	}
	const sameSpecials = arrayEqual(kept.filter(isSpecial), ids.filter(isSpecial));
	if (sameSpecials && (isSpecial(kept[n - 1]) || isSpecial(kept[n]))) return kept;
	hint?.onVerifiedPromptText?.(tokenizer.canEncodeAfterSpecialBoundary);
	return ids;
}

/** Exact UTF-8 byte length of a JS string without allocating a Uint8Array. */
function utf8ByteLength(text: string): number {
	let bytes = 0;
	for (let i = 0; i < text.length; i++) {
		const code = text.charCodeAt(i);
		if (code < 0x80) {
			bytes += 1;
		} else if (code < 0x800) {
			bytes += 2;
		} else if (code >= 0xd800 && code <= 0xdbff && i + 1 < text.length) {
			const next = text.charCodeAt(i + 1);
			if (next >= 0xdc00 && next <= 0xdfff) {
				bytes += 4;
				i++;
			} else {
				bytes += 3;
			}
		} else {
			bytes += 3;
		}
	}
	return bytes;
}

/**
 * Tight sound upper bound on `sharedLength(cachedIds, currentIds)` when `cachedText` does not match
 * `promptText` in full, using the exact first character mismatch inside the first differing message.
 */
function maxSharedTokensWithMismatch(
	tokenizer: ByteLevelBpeTokenizer,
	promptText: string,
	cachedIds: readonly number[],
	cachedText: string,
	kept: KeptMessagePrefixResult | null,
): number {
	const msgEndTokens = kept ? kept.nextMessageEnd : firstMessageEnd(tokenizer, cachedIds);
	if (kept && kept.cachedTextEnd === undefined) return msgEndTokens;
	const baseTokens = kept ? kept.n : 0;
	const pi = kept ? kept.promptPrefixEnd : 0;
	const ci = kept ? kept.cachedTextEnd! : 0;
	const endTag = INKLING_SPECIAL_TOKENS.endMessage;
	const nextEndChar = cachedText.indexOf(endTag, ci);
	const msgCharEnd = nextEndChar === -1 ? cachedText.length : nextEndChar + endTag.length;
	// If the mismatching message contains a tool invocation, canonical JSON matching could extend past a raw char mismatch.
	if (cachedText.slice(ci, msgCharEnd).includes(INKLING_SPECIAL_TOKENS.contentInvokeToolJson)) {
		return msgEndTokens;
	}
	const maxScan = Math.min(promptText.length - pi, msgCharEnd - ci);
	let common = 0;
	while (common < maxScan && promptText.charCodeAt(pi + common) === cachedText.charCodeAt(ci + common)) {
		common++;
	}
	// +3 covers up to 3 shared leading UTF-8 bytes at the first differing multi-byte character (e.g. 'é' vs 'è').
	return Math.min(msgEndTokens, baseTokens + utf8ByteLength(promptText.slice(pi, pi + common)) + 3);
}

/** End index of the first `<|end_message|>` in `cachedIds` (or `cachedIds.length` if none). */
function firstMessageEnd(tokenizer: ByteLevelBpeTokenizer, cachedIds: readonly number[]): number {
	const endMessage = tokenizer.encode(INKLING_SPECIAL_TOKENS.endMessage)[0];
	if (endMessage === undefined) return cachedIds.length;
	for (let i = 0; i < cachedIds.length; i++) {
		if (cachedIds[i] === endMessage) return i + 1;
	}
	return cachedIds.length;
}

/**
 * The longest prefix of `cachedIds` that ends a message (`<|end_message|>`) and that `promptText` continues, as its
 * length `n` and the end of the matched text. Each piece ends at `<|end_message|>`, which closes every tool call and
 * never splits a UTF-8 character, so a single forward scan matches piece-by-piece in O(L) without quadratic joins.
 * When a verified `synced` text for `cachedIds` is available, slices `synced.text` directly with zero `tokenizer.decode()`.
 */
function keptMessagePrefix(
	tokenizer: ByteLevelBpeTokenizer,
	promptText: string,
	cachedIds: readonly number[],
	synced?: { text: string; specialsOk: boolean } | null,
): KeptMessagePrefixResult | null {
	const endMessage = tokenizer.encode(INKLING_SPECIAL_TOKENS.endMessage)[0];
	if (endMessage === undefined) return null;
	const endTag = INKLING_SPECIAL_TOKENS.endMessage;
	const useSynced = Boolean(synced && synced.specialsOk && tokenizer.canEncodeAfterSpecialBoundary);
	let best: KeptMessagePrefixResult | null = null;
	let pi = 0;
	let ci = 0;
	let specialsOk = tokenizer.canEncodeAfterSpecialBoundary;
	for (let start = 0, i = 0; i < cachedIds.length; i++) {
		if (cachedIds[i] !== endMessage) continue;
		let pieceText: string;
		let nextCi: number | undefined;
		if (useSynced) {
			const cEnd = synced!.text.indexOf(endTag, ci);
			if (cEnd === -1) {
				try {
					pieceText = tokenizer.decode(cachedIds.slice(start, i + 1), { strictUtf8: true });
				} catch {
					if (best) best.nextMessageEnd = cachedIds.length;
					break;
				}
			} else {
				nextCi = cEnd + endTag.length;
				pieceText = synced!.text.slice(ci, nextCi);
			}
		} else {
			try {
				pieceText = tokenizer.decode(cachedIds.slice(start, i + 1), { strictUtf8: true });
			} catch {
				if (best) best.nextMessageEnd = cachedIds.length;
				break;
			}
		}
		let end: number | null;
		if (promptText.startsWith(pieceText, pi)) {
			end = pi + pieceText.length;
		} else {
			end = matchCachedPrefixEnd(promptText, pieceText, pi);
			if (end === null) {
				if (best) best.nextMessageEnd = i + 1;
				break;
			}
			if (specialsOk) {
				specialsOk = arrayEqual(
					tokenizer.matchSpecialTokenIds(promptText.slice(pi, end)),
					tokenizer.matchSpecialTokenIds(pieceText),
				);
			}
		}
		pi = end;
		if (nextCi !== undefined) ci = nextCi;
		best = {
			n: i + 1,
			promptPrefixEnd: pi,
			...(nextCi !== undefined ? { cachedTextEnd: ci } : {}),
			specialsOk,
			nextMessageEnd: cachedIds.length,
		};
		start = i + 1;
	}
	return best;
}

/** How many leading ids `a` and `b` have in common. */
function sharedLength(a: readonly number[], b: readonly number[]): number {
	let n = 0;
	while (n < a.length && n < b.length && a[n] === b[n]) n++;
	return n;
}

function toSseFrame(payload: unknown): Uint8Array {
	return TEXT_ENCODER.encode(`data: ${JSON.stringify(payload)}\n\n`);
}

function combineSignals(a?: AbortSignal, b?: AbortSignal): { signal: AbortSignal; cleanup: () => void } {
	const ctrl = new AbortController();
	const onAbort = () => {
		if (!ctrl.signal.aborted) ctrl.abort();
	};
	if (a?.aborted || b?.aborted) {
		ctrl.abort();
		return { signal: ctrl.signal, cleanup: () => {} };
	}
	a?.addEventListener("abort", onAbort, { once: true });
	b?.addEventListener("abort", onAbort, { once: true });
	return {
		signal: ctrl.signal,
		cleanup: () => {
			a?.removeEventListener("abort", onAbort);
			b?.removeEventListener("abort", onAbort);
		},
	};
}

// ---------------------------------------------------------------------------
// Core Handler Factory
// ---------------------------------------------------------------------------

/**
 * Create a pure Web-Standard `Request -> Promise<Response>` OpenAI-compatible HTTP handler
 * backed by `InklingDecodeBackend` + `ByteLevelBpeTokenizer` (or a lazy `InklingOpenAIHandlerRuntime`).
 */
export function createInklingOpenAIHandler(opts: InklingOpenAIHandlerOptions): InklingOpenAIHandler {
	const runtime: InklingOpenAIHandlerRuntime =
		opts.runtime ??
		(() => {
			if (!opts.tokenizer || !opts.backend) {
				throw new TypeError("createInklingOpenAIHandler requires either `runtime` or both `tokenizer` and `backend`");
			}
			const loaded: InklingLoadedRuntime = { tokenizer: opts.tokenizer, backend: opts.backend };
			return {
				modelId: opts.modelId,
				contextWindow: opts.contextWindow,
				getStatus: () => ({ phase: "ready", ready: true, backendMode: loaded.backend.mode }),
				ensureReady: async () => loaded,
			};
		})();

	const modelId = opts.modelId ?? runtime.modelId ?? DEFAULT_MODEL_ID;
	const fallbackContextWindow = opts.contextWindow ?? runtime.contextWindow ?? DEFAULT_CONTEXT_WINDOW;
	const currentContextWindow = (): number => {
		const live = runtime.getStatus?.().contextWindow;
		return typeof live === "number" && Number.isFinite(live) && live > 0 ? live : fallbackContextWindow;
	};
	const currentMaxOutputTokens = (): number => {
		const live = runtime.getStatus?.().maxOutputTokens;
		if (typeof live === "number" && Number.isFinite(live) && live > 0) return Math.min(live, currentContextWindow());
		const configured = opts.maxOutputTokens ?? runtime.maxOutputTokens;
		if (typeof configured === "number" && Number.isFinite(configured) && configured > 0) {
			return Math.min(configured, currentContextWindow());
		}
		return Math.min(65536, Math.max(4096, Math.floor(currentContextWindow() / 4)));
	};
	const currentDefaultMaxTokens = (): number => {
		if (opts.defaultMaxTokens !== undefined) return opts.defaultMaxTokens;
		const liveOut = runtime.getStatus?.().maxOutputTokens ?? opts.maxOutputTokens ?? runtime.maxOutputTokens;
		if (typeof liveOut === "number" && Number.isFinite(liveOut) && liveOut > 0) return currentMaxOutputTokens();
		return DEFAULT_MAX_TOKENS;
	};
	const clampMaxTokens = opts.clampMaxTokens === true;
	const defaultEffort = opts.defaultReasoningEffort ?? "low";
	const maxBodyBytes = opts.maxBodyBytes ?? DEFAULT_MAX_BODY_BYTES;
	const sseKeepaliveMs =
		opts.sseKeepaliveMs === undefined
			? DEFAULT_SSE_KEEPALIVE_MS
			: Number.isFinite(opts.sseKeepaliveMs) && opts.sseKeepaliveMs > 0
				? opts.sseKeepaliveMs
				: 0;

	let powerMode: InklingPowerMode = normalizeInklingPowerMode(opts.powerMode) ?? "auto";
	let batteryMonitor: InklingBatteryMonitor | null = null;
	const stopBatteryMonitor = (): void => {
		batteryMonitor?.dispose();
		batteryMonitor = null;
	};
	opts.powerMonitorSignal?.addEventListener("abort", stopBatteryMonitor, { once: true });
	const ensurePowerStateReady = async (): Promise<void> => {
		if (opts.getPowerState || powerMode !== "auto" || opts.powerMonitorSignal?.aborted) return;
		batteryMonitor ??= new InklingBatteryMonitor();
		await batteryMonitor.start();
	};
	const readPowerState = (): InklingPowerState | null => {
		if (opts.getPowerState) return opts.getPowerState();
		return batteryMonitor?.getState() ?? null;
	};
	const resolveCurrentPowerPolicy = (): InklingEffectivePowerPolicy =>
		resolveInklingPowerPolicy(powerMode, readPowerState(), opts.pacingSleep ? { sleep: opts.pacingSleep } : undefined);
	const getPowerPolicy = (): InklingPowerPolicySnapshot => toPowerPolicySnapshot(resolveCurrentPowerPolicy());
	const setPowerMode = (mode: InklingPowerMode): InklingPowerPolicySnapshot => {
		powerMode = mode;
		if (mode !== "auto") stopBatteryMonitor();
		return getPowerPolicy();
	};
	const capDefaultReasoningEffort = (
		base: InklingReasoningEffort | number,
		cap: InklingPowerEffortCap,
	): InklingReasoningEffort | number => {
		if (!cap) return base;
		const baseVal = typeof base === "number" ? base : INKLING_EFFORT_MAP[base];
		return baseVal > INKLING_EFFORT_MAP[cap] ? cap : base;
	};

	// Serialized single-GPU KV state & metrics
	let committedTokenIds: number[] = [];
	// Stop can leave the entire prompt in KV, either untouched or restored from a checkpoint.
	let retryAnchor: { tokenizer: ByteLevelBpeTokenizer; position: number; nextToken: number } | undefined;
	/** Incremental decoded/canonicalized text for `committedTokenIds[0..cachedPromptLen)` so continuing turns skip full re-decode & re-encode. */
	let cachedPromptLen = 0;
	let cachedPromptText = "";
	let cachedPromptValid = true;
	let cachedPromptSpecialsOk = true;
	let cachedPromptTokenizer: ByteLevelBpeTokenizer | null = null;

	// One bounded snapshot. Use concat for fast copies of large ID arrays in Chrome.
	let cachedCopy: { tokenizer: ByteLevelBpeTokenizer; text: string; ids: number[] } | undefined;
	function copyTokens(tokenizer: ByteLevelBpeTokenizer, messages: readonly InklingChatMessage[]): number[] {
		const text = escapedToolResults(messages);
		const prev = cachedCopy?.tokenizer === tokenizer ? cachedCopy : undefined;
		if (prev?.text === text) return prev.ids.concat();
		const ids = prev && tokenizer.encodeWithPrefix
			? tokenizer.encodeWithPrefix(text, prev.text, prev.ids)
			: tokenizer.encode(text);
		cachedCopy = text && ids.length <= MAX_COPY_SOURCE_CHARS ? { tokenizer, text, ids: ids.concat() } : undefined;
		return ids;
	}

	const clearCachedPrompt = () => {
		cachedPromptLen = 0;
		cachedPromptText = "";
		cachedPromptValid = true;
		cachedPromptSpecialsOk = true;
		cachedPromptTokenizer = null;
	};
	const setCommittedTokens = (
		next: number[],
		seed?: { tokenizer: ByteLevelBpeTokenizer; text: string; specialsOk: boolean },
	) => {
		committedTokenIds = next;
		retryAnchor = undefined;
		if (seed && next.length > 0) {
			cachedPromptLen = next.length;
			cachedPromptText = seed.text;
			cachedPromptValid = true;
			cachedPromptSpecialsOk = seed.specialsOk;
			cachedPromptTokenizer = seed.tokenizer;
		} else {
			clearCachedPrompt();
		}
	};
	const syncCachedPrompt = (
		tokenizer: ByteLevelBpeTokenizer,
		extraTokenId?: number,
	): { text: string; specialsOk: boolean } | null => {
		const len = committedTokenIds.length;
		if (len === 0 && extraTokenId === undefined) {
			clearCachedPrompt();
			return null;
		}
		if (cachedPromptTokenizer !== tokenizer || cachedPromptLen > len) {
			clearCachedPrompt();
		}
		if (extraTokenId !== undefined) {
			if (cachedPromptLen > 0 && cachedPromptValid && tokenizer.specialIds.has(committedTokenIds[cachedPromptLen - 1]!)) {
				try {
					const delta = [...committedTokenIds.slice(cachedPromptLen), extraTokenId];
					const deltaText = tokenizer.decode(delta, { strictUtf8: true });
					const specialsOk = cachedPromptSpecialsOk && specialTokensMatchText(tokenizer, delta, deltaText);
					return { text: cachedPromptText + deltaText, specialsOk };
				} catch {
					// Fall through to full decode check below.
				}
			}
			try {
				const all = [...committedTokenIds, extraTokenId];
				const text = tokenizer.decode(all, { strictUtf8: true });
				return { text, specialsOk: specialTokensMatchText(tokenizer, all, text) };
			} catch {
				return null;
			}
		}
		if (cachedPromptLen === len) {
			return cachedPromptValid ? { text: cachedPromptText, specialsOk: cachedPromptSpecialsOk } : null;
		}
		if (cachedPromptLen > 0 && cachedPromptValid && tokenizer.specialIds.has(committedTokenIds[cachedPromptLen - 1]!)) {
			try {
				const delta = committedTokenIds.slice(cachedPromptLen);
				const deltaText = tokenizer.decode(delta, { strictUtf8: true });
				cachedPromptText += deltaText;
				cachedPromptLen = len;
				if (cachedPromptSpecialsOk) {
					cachedPromptSpecialsOk = specialTokensMatchText(tokenizer, delta, deltaText);
				}
				return { text: cachedPromptText, specialsOk: cachedPromptSpecialsOk };
			} catch {
				// Fall through to full decode check below.
			}
		}
		try {
			const text = tokenizer.decode(committedTokenIds, { strictUtf8: true });
			cachedPromptLen = len;
			cachedPromptText = text;
			cachedPromptValid = true;
			cachedPromptSpecialsOk = specialTokensMatchText(tokenizer, committedTokenIds, text);
			cachedPromptTokenizer = tokenizer;
			return { text, specialsOk: cachedPromptSpecialsOk };
		} catch {
			cachedPromptLen = len;
			cachedPromptText = "";
			cachedPromptValid = false;
			cachedPromptSpecialsOk = false;
			cachedPromptTokenizer = tokenizer;
			return null;
		}
	};
	/** Last token of a reply cut off by its length limit, if it is not in the KV yet. */
	let unfedTokenId: number | undefined;
	/** Chats that other chats pushed out of the KV, oldest first within each workload, so agents need not re-read their history. */
	let parkedChats: InklingParkedChat[] = [];
	let activeWorkload = "";
	/** Bounded decode cache for persisted `backend.savedChats()` entries so large turns skip repeated 60K decodes. */
	let decodedSavedChats: Array<{ tokenIds: number[]; text: string; specialsOk: boolean }> = [];
	let decodedSavedChatsTokenizer: ByteLevelBpeTokenizer | null = null;
	let loadedRuntime: InklingLoadedRuntime | null = null;
	let resetRequiredBackend: InklingLoadedRuntime["backend"] | null = null;
	let activeRequests = 0;
	let guestActiveRequests = 0;
	let activeGuestAbort: AbortController | null = null;
	let activeGuestPreemptReason: string | null = null;
	let activeRequestSource: string | null = null;
	let activeRequestPriority: InklingRequestPriority | null = null;
	let lastTokPerSec = 0;
	let lastDecodeGpuMs: number | null = null;
	let lastDraftStats: InklingDraftStats | null = null;
	let lastTtftMs = 0;
	let lastReusedKvTokens = 0;
	let lastPromptTokens = 0;
	let lastKvMissReason: InklingKvMissReason | null = null;
	let lastPrefixSource: InklingPrefixSource | null = null;
	let prefillDoneTokens = 0;
	let prefillTotalTokens = 0;
	let prefillMode: "warming" | "prompt" | "fetching_prefix" | null = null;
	let activeWarmAbort: AbortController | null = null;
	let warmSeq = 0;
	type WarmStatusEntry = {
		state: "idle" | "warming" | "ready" | "skipped_busy" | "aborted" | "error";
		mode: string;
		seq: number;
		doneTokens: number;
		totalTokens: number;
		reusedTokens: number;
		elapsedMs: number;
		error?: string;
	};
	let warmStatus: WarmStatusEntry = { state: "idle", mode: "default", seq: 0, doneTokens: 0, totalTokens: 0, reusedTokens: 0, elapsedMs: 0 };
	const warmStatusByMode = new Map<string, WarmStatusEntry>();
	const setWarmStatus = (next: WarmStatusEntry) => {
		if (next.seq >= warmStatus.seq) warmStatus = next;
		const prevMode = warmStatusByMode.get(next.mode);
		if (!prevMode || next.seq >= prevMode.seq) warmStatusByMode.set(next.mode, next);
	};
	let lastError: string | undefined;
	const emitStatusChange = () => {
		try {
			opts.onStatusChange?.(getStatus());
		} catch {
			// Status notifications are best-effort.
		}
	};
	// Monotonic per-handler tool-call sequence (salted per instance unless deterministic idFactory is provided)
	// so multi-turn harnesses like fx (which omit `name` on role="tool" messages and persist history across reloads)
	// never collide on `call_1` across turns.
	let toolCallSeq = 0;
	const toolCallPrefix = opts.idFactory
		? "call_"
		: `call_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}_`;
	const nextToolCallId = () => `${toolCallPrefix}${++toolCallSeq}`;

	// Two-tier priority mutex ensuring concurrent HTTP requests never interleave GPU KV mutations,
	// while interactive foreground UI turns (Playground, Live Voice) jump ahead of queued background
	// agents/benchmarks without preempting an in-flight GPU pass.
	interface TurnWaiter {
		priority: InklingRequestPriority;
		grant: () => void;
	}
	let turnSlotHeld = false;
	const interactiveWaiters: TurnWaiter[] = [];
	const normalWaiters: TurnWaiter[] = [];
	/** Turns waiting, running or still saving their chat. */
	let openTurns = 0;
	const queuedTurnCount = (): number => interactiveWaiters.length + normalWaiters.length;
	const parseRequestPriority = (req: Request): InklingRequestPriority => {
		const raw = (req.headers.get("x-inkling-priority") || "").trim().toLowerCase();
		if (raw === "interactive") return "interactive";
		if (raw === "guest") return "guest";
		return "normal";
	};
	const parseRequestEphemeral = (req: Request, priority: InklingRequestPriority): InklingEphemeralMode => {
		const raw = (req.headers.get("x-inkling-ephemeral") || "").trim().toLowerCase();
		if (raw === "strict") return "strict";
		if (raw === "1" || raw === "true" || raw === "yes") return "standard";
		return priority === "guest" ? "standard" : false;
	};
	const preemptGuest = (reason = "local_user"): boolean => {
		if (!activeGuestAbort) return false;
		const ctl = activeGuestAbort;
		activeGuestAbort = null;
		activeGuestPreemptReason = reason;
		if (!ctl.signal.aborted) {
			ctl.abort(new VolunteerPreemptedError(`Volunteer preempted (${reason})`, "preempted"));
		}
		return true;
	};
	const parseRequestSource = (req: Request): string | null => {
		const raw = (req.headers.get("x-inkling-source") || "").trim().toLowerCase().replace(/[^a-z0-9_-]/g, "").slice(0, 32);
		return raw || null;
	};
	const classifyKvOutcome = (promptLen: number, reused: number, hadPriorKv: boolean): InklingKvMissReason => {
		if (promptLen <= 0) return "cold_cache";
		if (reused >= promptLen - 1 || reused / promptLen >= 0.85) return "full_hit";
		if (reused > 0) return "partial_hit";
		return hadPriorKv ? "prefix_changed" : "cold_cache";
	};

	// Defer automatic background conversation-naming title requests (such as OpenCode's title turn)
	// while a tool-using coding loop is active or awaiting its next tool-result step, mirroring
	// `withResponsesApi`'s Codex deferral so Step 2 keeps GPU KV warm instead of stalling and evicting.
	const TITLE_NEXT_STEP_MS = 10_000;
	const TITLE_MAX_WAIT_MS = 30_000;
	let runningToolTurns = 0;
	let nextToolStepUntil = 0;
	const titleWaiters = new Set<() => void>();
	const wakeTitleWaiters = (): void => {
		for (const wake of [...titleWaiters]) wake();
	};
	const isBackgroundTitleRequest = (
		messages: readonly InklingChatMessage[],
		tools: readonly InklingToolDefinition[] | undefined,
	): boolean => {
		if (tools && tools.length > 0) return false;
		if (messages.length !== 2) return false;
		const sys = messages[0]!;
		const usr = messages[1]!;
		if (sys.role !== "system" || usr.role !== "user") return false;
		return (
			messageTextPreview(sys.content).trimStart().startsWith("You name conversations so the user can find them later in a list") &&
			messageTextPreview(usr.content).trimEnd().endsWith("Reply with only the title.")
		);
	};
	const beginToolTurn = (): ((calledTools: boolean) => void) => {
		nextToolStepUntil = 0;
		runningToolTurns++;
		let ended = false;
		return (calledTools: boolean) => {
			if (ended) return;
			ended = true;
			if (calledTools) nextToolStepUntil = Math.max(nextToolStepUntil, nowMs(opts.now) + TITLE_NEXT_STEP_MS);
			runningToolTurns = Math.max(0, runningToolTurns - 1);
			if (runningToolTurns === 0 && nowMs(opts.now) >= nextToolStepUntil) wakeTitleWaiters();
		};
	};
	const waitForToolLoopPause = async (signal: AbortSignal): Promise<void> => {
		const deadline = nowMs(opts.now) + TITLE_MAX_WAIT_MS;
		while (!signal.aborted) {
			const now = nowMs(opts.now);
			if (now >= deadline) return;
			if (runningToolTurns === 0 && now >= nextToolStepUntil) return;
			const remaining = runningToolTurns > 0 ? deadline - now : Math.min(nextToolStepUntil - now, deadline - now);
			const sliceMs = Math.max(10, Math.min(100, remaining));
			await new Promise<void>((resolve) => {
				let done = false;
				const finish = () => {
					if (done) return;
					done = true;
					clearTimeout(timer);
					titleWaiters.delete(finish);
					signal.removeEventListener("abort", finish);
					resolve();
				};
				const timer = setTimeout(finish, sliceMs);
				titleWaiters.add(finish);
				signal.addEventListener("abort", finish, { once: true });
			});
		}
	};

	function releaseTurnSlot(): void {
		openTurns = Math.max(0, openTurns - 1);
		const next = interactiveWaiters.shift() ?? normalWaiters.shift();
		if (next) {
			next.grant();
			emitStatusChange();
			return;
		}
		turnSlotHeld = false;
		emitStatusChange();
	}

	async function acquireTurnSlot(
		signal: AbortSignal,
		priority: InklingRequestPriority = "normal",
	): Promise<() => void> {
		if (signal.aborted) throw new DOMException("Aborted", "AbortError");
		const makeRelease = () => {
			let released = false;
			return () => {
				if (released) return;
				released = true;
				releaseTurnSlot();
			};
		};
		openTurns++;
		if (!turnSlotHeld) {
			turnSlotHeld = true;
			return makeRelease();
		}
		const bucket = priority === "interactive" ? interactiveWaiters : normalWaiters;
		await new Promise<void>((resolve, reject) => {
			let settled = false;
			const waiter: TurnWaiter = {
				priority,
				grant: () => {
					signal.removeEventListener("abort", onAbort);
					if (settled) {
						releaseTurnSlot();
						return;
					}
					settled = true;
					resolve();
				},
			};
			const onAbort = () => {
				if (settled) return;
				settled = true;
				const idx = bucket.indexOf(waiter);
				if (idx >= 0) bucket.splice(idx, 1);
				openTurns = Math.max(0, openTurns - 1);
				emitStatusChange();
				reject(new DOMException("Aborted", "AbortError"));
			};
			bucket.push(waiter);
			signal.addEventListener("abort", onAbort, { once: true });
			emitStatusChange();
		});
		const release = makeRelease();
		if (signal.aborted) {
			release();
			throw new DOMException("Aborted", "AbortError");
		}
		return release;
	}

	const safeCurrentPosition = (backend: InklingLoadedRuntime["backend"]): number | undefined => {
		if (!backend.currentPosition) return undefined;
		try {
			const pos = backend.currentPosition();
			return Number.isSafeInteger(pos) && pos >= 0 ? pos : undefined;
		} catch {
			return undefined;
		}
	};
	const resetBackendOrThrow = (backend: InklingLoadedRuntime["backend"]): void => {
		setCommittedTokens([]);
		unfedTokenId = undefined;
		lastReusedKvTokens = 0;
		try {
			backend.reset();
			if (resetRequiredBackend === backend) resetRequiredBackend = null;
		} catch (error) {
			resetRequiredBackend = backend;
			throw error;
		}
	};
	const safeResetBackend = (backend: InklingLoadedRuntime["backend"]): void => {
		try {
			backend.reset();
			if (resetRequiredBackend === backend) resetRequiredBackend = null;
		} catch {
			resetRequiredBackend = backend;
		}
	};
	const safeIsDeviceLost = (rt?: InklingLoadedRuntime | null): boolean => {
		if (!rt || !runtime.isDeviceLost) return false;
		try {
			return runtime.isDeviceLost(rt) === true;
		} catch {
			return false;
		}
	};
	const isValidRewind = (backend: InklingLoadedRuntime["backend"], kept: number, maxPos: number): boolean => {
		if (!Number.isSafeInteger(kept) || kept <= 0 || kept > maxPos) return false;
		const cur = safeCurrentPosition(backend);
		return cur === undefined || cur === kept;
	};

	/** `backend.restorePrefix(prompt)`; 0 when nothing loads (after a reset if the load failed part-way). */
	async function restoreBackendPrefix(
		backend: InklingLoadedRuntime["backend"],
		promptTokenIds: readonly number[],
		signal: AbortSignal,
		activeTokens?: readonly number[],
		restoreOpts?: InklingKvRestoreOptions,
	): Promise<{ restored: number; source: "opfs" | "cdn_fetched" | null }> {
		if (!backend.restorePrefix || promptTokenIds.length < 2) return { restored: 0, source: null };
		const curPos = safeCurrentPosition(backend);
		const liveTokens =
			activeTokens &&
			activeTokens.length > 0 &&
			(!backend.currentPosition || curPos === activeTokens.length)
				? activeTokens
				: undefined;
		let detectedSource: "opfs" | "cdn_fetched" | null = null;
		const mergedOpts: InklingKvRestoreOptions | undefined = restoreOpts
			? {
					...restoreOpts,
					onSource: (source, meta) => {
						detectedSource = source;
						restoreOpts.onSource?.(source, meta);
					},
					onRemoteFetchState: (fetching) => {
						if (fetching) {
							prefillMode = "fetching_prefix";
							emitStatusChange();
						} else if (prefillMode === "fetching_prefix") {
							prefillMode = null;
							emitStatusChange();
						}
						restoreOpts.onRemoteFetchState?.(fetching);
					},
				}
			: undefined;
		try {
			const n = await backend.restorePrefix(promptTokenIds, signal, liveTokens, mergedOpts);
			if (n === 0) return { restored: 0, source: null };
			if (n > 0 && n < promptTokenIds.length) {
				return { restored: n, source: detectedSource ?? "opfs" };
			}
		} catch (error) {
			if (
				isClientAbortError(error, signal) ||
				isWebGpuBufferOrDeviceError(error) ||
				safeIsDeviceLost(loadedRuntime)
			) {
				throw error;
			}
			// fall through: a failed load may have touched the KV
		} finally {
			if (prefillMode === "fetching_prefix") {
				prefillMode = null;
				emitStatusChange();
			}
		}
		resetBackendOrThrow(backend);
		return { restored: 0, source: null };
	}

	/**
	 * Branch checkpoints worth persisting for a prompt prefilled from `start` on a cold start (backends with a prefix
	 * store only), ascending:
	 * - where the harness preamble ends (its first user message), which every later session of that harness shares
	 *   on the same day, even after a reload;
	 * - where the prompt diverges from the stored session it shares most with. A stored prefix that stops at a date
	 *   or working directory in a harness system prompt cannot be restored once that line changes, so without this
	 *   every new day or repository would resume from the same earlier periodic checkpoint.
	 * Each point must gain at least `MIN_STORED_BRANCH_GAP` tokens over the previous one.
	 */
	async function storedBranchPoints(
		backend: InklingLoadedRuntime["backend"],
		tokenizer: ByteLevelBpeTokenizer,
		promptTokenIds: readonly number[],
		start: number,
	): Promise<{ shared: number; points?: number[] }> {
		if (!backend.sharedStoredPrefix) return { shared: 0 };
		let shared = 0;
		try {
			const n = await backend.sharedStoredPrefix(promptTokenIds);
			if (Number.isSafeInteger(n) && n > 0) shared = n;
		} catch {
			// the lookup is an optimization only
		}
		const userStart = tokenizer.encode(INKLING_SPECIAL_TOKENS.messageUser);
		const preambleEnd = userStart.length === 1 ? promptTokenIds.indexOf(userStart[0]!) : -1;
		const points: number[] = [];
		let last = start;
		for (const p of [shared, preambleEnd].sort((a, b) => a - b)) {
			if (p >= last + MIN_STORED_BRANCH_GAP && p < promptTokenIds.length - 1) {
				points.push(p);
				last = p;
			}
		}
		return { shared, points: points.length > 0 ? points : undefined };
	}

	/** Keep the retained GPU slot until checkpoint export (and interrupted-prefill publication) finishes. */
	function schedulePersist(
		backend: InklingLoadedRuntime["backend"],
		tokens: number[],
		releaseSlot: () => void,
		retainedCheckpoint?: boolean,
	): Promise<void> {
		const runFallbackExport = async <T>(run: () => Promise<T>): Promise<T | undefined> => {
			if (openTurns > 0 || loadedRuntime?.backend !== backend) return undefined;
			const releaseFallback = await acquireTurnSlot(new AbortController().signal, "normal");
			try {
				if (loadedRuntime?.backend !== backend) return undefined;
				return await run();
			} finally {
				releaseFallback();
			}
		};
		return Promise.resolve().then(async () => {
			try {
				if (loadedRuntime?.backend === backend) {
					await backend.persistPrefixes!(
						tokens,
						retainedCheckpoint,
						retainedCheckpoint ? undefined : { runFallbackExport },
					);
				}
			} catch {
				// persistence is best effort
			} finally {
				releaseSlot();
			}
		});
	}

	/** `backend.rewindTo(position)`, or 0 when the backend has no checkpoints or the rewind fails. */
	async function rewindBackend(
		backend: InklingLoadedRuntime["backend"],
		position: number,
		propagateDeviceLoss = false,
	): Promise<number> {
		if (!backend.rewindTo || position <= 0) return 0;
		try {
			return await backend.rewindTo(position);
		} catch (error) {
			if (propagateDeviceLoss && (isWebGpuBufferOrDeviceError(error) || safeIsDeviceLost(loadedRuntime))) throw error;
			return 0;
		}
	}

	const writtenTokenIds = () => (unfedTokenId === undefined ? committedTokenIds.slice() : [...committedTokenIds, unfedTokenId]);
	const exportedStateBytes = (state: InklingExportedState | undefined): number => {
		if (!state) return 0;
		let sum = 0;
		for (const part of state.parts) sum += part.byteLength;
		if (state.children) {
			for (const child of state.children) sum += exportedStateBytes(child);
		}
		return sum;
	};

	/** Copy the chat in the KV to RAM; if that fails, it is read again later. */
	async function parkChat(
		backend: InklingLoadedRuntime["backend"],
		tokenizer: ByteLevelBpeTokenizer,
		workload = activeWorkload,
		propagateDeviceLoss = false,
	): Promise<void> {
		if (!backend.saveChat || committedTokenIds.length > MAX_PARKED_TOKENS) return;
		try {
			// A chat over the RAM budget is not copied; the prefix store or a re-read brings it back.
			const maxBytes = backend.maxSavedChatBytes ?? Number.POSITIVE_INFINITY;
			const bytes = backend.saveChatBytes?.() ?? 0;
			if (bytes > maxBytes) return;
			const tokenIds = committedTokenIds.slice();
			const writtenIds = writtenTokenIds();
			const synced = syncCachedPrompt(tokenizer, unfedTokenId);
			const text = synced ? synced.text : tokenizer.decode(writtenIds, { strictUtf8: true });
			const specialsOk = synced ? synced.specialsOk : specialTokensMatchText(tokenizer, writtenIds, text);
			const outgrown = (chat: InklingParkedChat) => matchCachedPrefixEnd(text, chat.text) !== null;
			const total = () => parkedChats.reduce((n, c) => n + c.tokenIds.length, tokenIds.length);
			const held = (incomingBytes: number) =>
				parkedChats.reduce((n, c) => n + exportedStateBytes(c.state), incomingBytes);
			// A sweep evicts its own oldest chat before another workload's conversation.
			const victim = () => {
				const old = parkedChats.findIndex(outgrown);
				if (old >= 0) return old;
				const counts = new Map<string, number>([[workload, 1]]);
				for (const chat of parkedChats) counts.set(chat.workload ?? "", (counts.get(chat.workload ?? "") ?? 0) + 1);
				const max = Math.max(...counts.values());
				return parkedChats.findIndex((chat) => counts.get(chat.workload ?? "") === max);
			};
			// Make room before the copy, so the parked chats never exceed the limits.
			while (
				parkedChats.length > 0 &&
				(parkedChats.length >= MAX_PARKED_CHATS || total() > MAX_PARKED_TOKENS || held(bytes) > maxBytes)
			) {
				parkedChats.splice(victim(), 1);
			}
			const state = await backend.saveChat();
			if (loadedRuntime?.backend !== backend) return;
			if (state.position === tokenIds.length) {
				const stateBytes = exportedStateBytes(state);
				if (stateBytes > maxBytes) return;
				parkedChats = parkedChats.filter((chat) => !outgrown(chat));
				while (
					parkedChats.length > 0 &&
					(parkedChats.length >= MAX_PARKED_CHATS || total() > MAX_PARKED_TOKENS || held(stateBytes) > maxBytes)
				) {
					parkedChats.splice(victim(), 1);
				}
				parkedChats.push({ workload, tokenIds, writtenIds, text, specialsOk, state });
			}
		} catch (err) {
			if (propagateDeviceLoss && (isWebGpuBufferOrDeviceError(err) || safeIsDeviceLost(loadedRuntime))) {
				throw err;
			}
			// parking is an optimization only
		}
	}

	/** Chats in the backend's prefix store, which outlast a page reload. */
	async function savedChats(
		backend: InklingLoadedRuntime["backend"],
		tokenizer: ByteLevelBpeTokenizer,
		minTokens = 0,
	): Promise<InklingParkedChat[]> {
		try {
			const chats = (await backend.savedChats?.()) ?? [];
			if (decodedSavedChatsTokenizer !== tokenizer) {
				decodedSavedChats = [];
				decodedSavedChatsTokenizer = tokenizer;
			}
			const out: InklingParkedChat[] = [];
			for (const ids of chats) {
				if (ids.length < minTokens) continue;
				let cached = decodedSavedChats.find((entry) => arrayEqual(entry.tokenIds, ids));
				if (!cached) {
					const text = tokenizer.decode(ids, { strictUtf8: true });
					cached = {
						tokenIds: ids.slice(),
						text,
						specialsOk: specialTokensMatchText(tokenizer, ids, text),
					};
					decodedSavedChats.push(cached);
					if (decodedSavedChats.length > 8) decodedSavedChats.shift();
				}
				out.push({
					tokenIds: ids,
					writtenIds: ids,
					text: cached.text,
					specialsOk: cached.specialsOk,
				});
			}
			return out;
		} catch {
			return [];
		}
	}

	/** The longest of `chats` with at least `minTokens` that `promptText` continues, with the prompt's ids after its own. */
	function findChat(
		chats: InklingParkedChat[],
		tokenizer: ByteLevelBpeTokenizer,
		promptText: string,
		maxPromptTokens: number,
		minTokens: number,
		getRawIds?: () => number[],
	) {
		for (const chat of [...chats].sort((a, b) => b.tokenIds.length - a.tokenIds.length)) {
			if (chat.tokenIds.length < minTokens) continue;
			const matchedEnd = matchCachedPrefixEnd(promptText, chat.text);
			if (matchedEnd === null) continue;
			let verifiedPromptSpecials: boolean | null = null;
			const ids = encodePrompt(tokenizer, promptText, chat.writtenIds, maxPromptTokens, {
				cachedText: chat.text,
				specialsOk: chat.specialsOk,
				preMatchedEnd: matchedEnd,
				getRawIds,
				onVerifiedPromptText: (specialsOk) => {
					verifiedPromptSpecials = specialsOk;
				},
			});
			const n = chat.tokenIds.length;
			if (ids.length > n && sharedLength(chat.tokenIds, ids) === n) return { chat, ids, verifiedPromptSpecials };
		}
		return undefined;
	}

	function resetKv(): void {
		cachedCopy = undefined;
		setCommittedTokens([]);
		unfedTokenId = undefined;
		lastReusedKvTokens = 0;
		if (loadedRuntime) {
			safeResetBackend(loadedRuntime.backend);
		}
	}

	/** An explicit reset also forgets the parked chats. */
	function forgetChats(): void {
		activeWarmAbort?.abort();
		activeWarmAbort = null;
		parkedChats = [];
		activeWorkload = "";
		nextToolStepUntil = 0;
		wakeTitleWaiters();
		resetKv();
	}

	function discardRuntime(): void {
		// In-memory token positions and parked states belong to the old backend.
		loadedRuntime = null;
		resetRequiredBackend = null;
		decodedSavedChats = [];
		decodedSavedChatsTokenizer = null;
		forgetChats();
	}

	function getStatus(): InklingRuntimeStatus {
		const ext = runtime.getStatus?.() ?? {};
		const ready = ext.ready ?? loadedRuntime !== null;
		const basePhase: InklingRuntimePhase =
			ext.phase ?? (lastError ? "error" : ready ? "ready" : "idle");
		const phase: InklingRuntimePhase = activeRequests > 0 && ready ? "generating" : basePhase;
		const contextWindow = currentContextWindow();
		const maxOutputTokens = currentMaxOutputTokens();
		return {
			...ext,
			phase,
			modelId,
			ready,
			contextWindow,
			maxOutputTokens,
			backendMode: ext.backendMode ?? loadedRuntime?.backend.mode,
			tokPerSec: lastTokPerSec > 0 ? lastTokPerSec : ext.tokPerSec,
			decodeGpuMs: lastDecodeGpuMs,
			lastDraftStats,
			lastTtftMs: lastTtftMs > 0 ? lastTtftMs : ext.lastTtftMs,
			reusedKvTokens: lastReusedKvTokens,
			lastPromptTokens,
			lastKvMissReason,
			lastPrefixSource,
			committedKvTokens: committedTokenIds.length,
			activeRequests,
			guestActiveRequests,
			queuedRequests: queuedTurnCount(),
			activeRequestSource,
			activeRequestPriority,
			prefillDoneTokens,
			prefillTotalTokens,
			prefillMode,
			powerPolicy: getPowerPolicy(),
			error: ext.error ?? lastError,
		};
	}

	function modelDescriptor() {
		return {
			id: modelId,
			object: "model",
			created: MODEL_CREATED_EPOCH,
			owned_by: "uncommons-local",
			context_window: currentContextWindow(),
			max_output_tokens: currentMaxOutputTokens(),
			supports_tool_use: true,
			supports_reasoning: true,
		};
	}

	interface PreparedTurnMeta {
		backendMode: "single" | "speculative";
		effectiveSpecMode: "single" | "fixed" | "dynamic";
		effectiveSpecWidth: number | "dynamic";
		maxSpecWidth: number;
		effectiveDecodePipelined: boolean;
	}

	interface ExecutedTurn {
		content: string;
		reasoningContent: string;
		toolCalls: OpenAIResponseToolCall[];
		promptTokens: number;
		completionTokens: number;
		reasoningTokens: number;
		reusedKvTokens: number;
		unchangedPrefixTokens: number;
		prefixSource: InklingPrefixSource;
		finishReason: "stop" | "tool_calls" | "length";
		aborted: boolean;
		tokPerSec: number;
		ttftMs: number;
		decodeGpuMs: number | null;
		draftStats: InklingDraftStats | null;
		backendMode: "single" | "speculative";
		effectiveSpecMode: "single" | "fixed" | "dynamic";
		effectiveSpecWidth: number | "dynamic";
		maxSpecWidth: number;
		effectiveDecodePipelined: boolean;
		completionTokenIds?: number[];
		loopBreak?: InklingLoopBreak;
	}

	function completionUsage(turn: ExecutedTurn): OpenAICompletionUsage {
		const d = turn.draftStats;
		return {
			prompt_tokens: turn.promptTokens,
			prompt_tokens_details: {
				cached_tokens: turn.reusedKvTokens,
				prefix_source: turn.prefixSource,
				unchanged_prefix_tokens: turn.unchangedPrefixTokens,
			},
			completion_tokens: turn.completionTokens,
			completion_tokens_details: { reasoning_tokens: turn.reasoningTokens },
			total_tokens: turn.promptTokens + turn.completionTokens,
			decode_gpu_ms: turn.decodeGpuMs,
			backend_mode: turn.backendMode,
			spec_mode: turn.effectiveSpecMode,
			effective_spec_width: turn.effectiveSpecWidth,
			max_spec_width: turn.maxSpecWidth,
			decode_pipelined: turn.effectiveDecodePipelined,
			...(d ? { verify_steps: d.steps, draft_tokens: d.drafted, accepted_draft_tokens: d.accepted } : {}),
			...(turn.completionTokenIds ? { completion_token_ids: turn.completionTokenIds } : {}),
			...(turn.loopBreak ? { loop_break: turn.loopBreak } : {}),
		};
	}

	async function executeTurn(
		params: {
			messages: InklingChatMessage[];
			workloadKey: string;
			tools?: InklingToolDefinition[];
			reasoningEffort: InklingReasoningEffort | number;
			maxNewTokens: number;
			stopSequences: string[];
			generationPrefix?: string;
			suppressToolCalls?: boolean;
			allowEditRetry?: boolean;
			powerPolicy: InklingEffectivePowerPolicy;
			/** `null` or omitted: greedy. A retry after device loss keeps the same seed. */
			sampling?: InklingSampling | null;
			/** Set by the speed test. Ordinary chat leaves draft GPU time unmeasured. */
			timeDraftGpu?: boolean;
			/** Optional benchmark-scoped fixed speculative verify width (`1..maxSpecWidth`); `1` forces K=1. */
			specWidth?: number;
			/** Optional benchmark-scoped decode pipelining override (`true` = pipelined, `false` = serial, omitted = backend default). */
			decodePipelined?: boolean;
			/** Optional benchmark opt-in: return exact `completionTokenIds`. */
			includeTokenIds?: boolean;
			priority?: InklingRequestPriority;
			ephemeral?: InklingEphemeralMode;
			requestSource?: string | null;
			signal: AbortSignal;
			/** Signals that serialized loading/tokenization and budget validation have completed. */
			onPrepared?: (meta: PreparedTurnMeta) => void;
			onContentDelta?: (text: string) => void;
			onReasoningDelta?: (text: string) => void;
			onToolCall?: (tc: OpenAIResponseToolCall, index: number) => void;
		},
	): Promise<ExecutedTurn> {
		const { messages, looping } = hideRepeatedSteps(params.messages);
		// Still going in circles: let the turn end.
		const endTurn = !params.generationPrefix && looping.length >= 2 * STUCK_STEPS;
		if (endTurn) params = { ...params, generationPrefix: `${INKLING_SPECIAL_TOKENS.messageModel}${INKLING_SPECIAL_TOKENS.contentText}` };
		if (params.signal.aborted) {
			throw new DOMException("Aborted", "AbortError");
		}
		// Preempt any background prefix warm immediately so real user turns never wait behind it
		// (completed 1K checkpoints stay hot in GPU KV and are reused seamlessly below).
		if (activeWarmAbort) {
			activeWarmAbort.abort();
			activeWarmAbort = null;
		}
		const priority: InklingRequestPriority = params.priority ?? "normal";
		const isGuestTurn = priority === "guest";
		const ephemeralMode: InklingEphemeralMode = params.ephemeral ?? (isGuestTurn ? "standard" : false);
		const isEphemeral = ephemeralMode !== false;
		const requestSource = params.requestSource ?? null;

		if (isGuestTurn) {
			// Volunteer guest turns never queue behind the host owner or another guest turn: fail fast so
			// Community Pool routes immediately to another peer or platform fallback.
			if (activeRequests > 0 || guestActiveRequests > 0 || turnSlotHeld || queuedTurnCount() > 0) {
				throw new VolunteerPreemptedError("Volunteer GPU is busy serving a local turn", "volunteer_busy");
			}
		} else {
			// Local-first preemption: abort any active volunteer guest turn immediately so the host owner
			// reclaims the GPU in <100ms (chunked prefill & per-token decode abort).
			preemptGuest("local_turn");
		}

		const callerSignal = params.signal;
		let guestCtl: AbortController | null = null;
		let guestSignalCleanup: (() => void) | null = null;
		if (isGuestTurn) {
			guestCtl = new AbortController();
			activeGuestAbort = guestCtl;
			activeGuestPreemptReason = null;
			const combined = combineSignals(callerSignal, guestCtl.signal);
			guestSignalCleanup = combined.cleanup;
			params = { ...params, signal: combined.signal };
			guestActiveRequests++;
		} else {
			activeRequests++;
		}
		emitStatusChange();
		let release: () => void;
		try {
			release = await acquireTurnSlot(params.signal, priority);
		} catch (err) {
			if (isGuestTurn) {
				if (activeGuestAbort === guestCtl) activeGuestAbort = null;
				guestSignalCleanup?.();
				guestActiveRequests = Math.max(0, guestActiveRequests - 1);
				emitStatusChange();
				if (guestCtl?.signal.aborted && !callerSignal.aborted) {
					throw new VolunteerPreemptedError(
						`Volunteer preempted (${activeGuestPreemptReason || "local_user"})`,
						"preempted",
					);
				}
			} else {
				activeRequests = Math.max(0, activeRequests - 1);
				emitStatusChange();
			}
			throw err;
		}
		if (!isGuestTurn) {
			activeRequestSource = requestSource;
			activeRequestPriority = priority;
		}
		emitStatusChange();
		let preparedNotified = false;
		try {
			for (let attempt = 0; ; attempt++) {
				let kvDirty = false;
				let initialPrefillDone = false;
				let interruptedDecode: typeof retryAnchor;
				// Prompt tokens being prefilled when the KV went dirty (positions after committedTokenIds).
				let pendingTokens: number[] = [];
				let emittedAnyOutput = false;
				let attemptRuntime: InklingLoadedRuntime | undefined;
				try {
					const rt = await runtime.ensureReady(params.signal);
					attemptRuntime = rt;
					if (rt.backend !== loadedRuntime?.backend) discardRuntime();
					loadedRuntime = rt;
					// Ephemeral isolation: park any valuable local owner KV chat in RAM first, then reset active KV
					// so an ephemeral/guest turn NEVER inspects, reuses, or mutates the owner's live chat state.
					if (isEphemeral && committedTokenIds.length > 0) {
						if (committedTokenIds.length >= MIN_PARKED_TOKENS) {
							await parkChat(rt.backend, rt.tokenizer, activeWorkload, true);
						}
						resetKv();
					}
					if (params.signal.aborted) {
						throw new DOMException("Aborted", "AbortError");
					}

					const { tokenizer, backend } = rt;
					if (resetRequiredBackend === backend) resetBackendOrThrow(backend);
					const backendMode: "single" | "speculative" = backend.mode ?? "single";
					const backendMaxSpecWidth = backend.maxSpecWidth ?? (backendMode === "speculative" ? 8 : 1);
					if (params.specWidth !== undefined) {
						if (backendMode === "single" && params.specWidth > 1) {
							throw new InvalidRequestParamError(
								`spec_width=${params.specWidth} requires a speculative backend (active backend is single-token K=1)`,
							);
						}
						if (params.specWidth > backendMaxSpecWidth) {
							throw new InvalidRequestParamError(
								`spec_width=${params.specWidth} exceeds active backend maxSpecWidth (${backendMaxSpecWidth})`,
							);
						}
					}
					const effectiveSpecMode: "single" | "fixed" | "dynamic" =
						backendMode === "single"
							? "single"
							: params.specWidth !== undefined
								? "fixed"
								: (backend.defaultSpecMode ?? "dynamic");
					const effectiveSpecWidth: number | "dynamic" =
						backendMode === "single"
							? 1
							: params.specWidth !== undefined
								? params.specWidth
								: effectiveSpecMode === "fixed"
									? (backend.defaultSpecWidth ?? backendMaxSpecWidth)
									: "dynamic";
					const plannedDecodePipelined = (() => {
						if (!backend.streamFromAnchor) return false;
						const requested = params.decodePipelined ?? (backend.defaultPipelined ?? true);
						const supported = typeof backend.canPipelineDecode === "function" ? backend.canPipelineDecode() : true;
						return Boolean(requested && supported);
					})();
					let effectiveDecodePipelined = plannedDecodePipelined;
					const preparedMeta: PreparedTurnMeta = {
						backendMode,
						effectiveSpecMode,
						effectiveSpecWidth,
						maxSpecWidth: backendMaxSpecWidth,
						effectiveDecodePipelined: plannedDecodePipelined,
					};
					// Every turn sets its own sampling before the first prefill picks a token.
					await backend.setSampling?.(params.sampling ?? null);
					const stopSet = new Set<number>(opts.stopTokenIds ?? resolveInklingStopIds(tokenizer));
					const hardStops = opts.stopTokenIds === undefined ? undefined : stopSet;
					const [turnEndTokenId] = stopSet;
					const stuckLoopSig = !params.generationPrefix ? detectIdenticalConsecutiveToolLoop(messages) : null;
					// Stuck on the same call for the third time since the user's last message: let the turn end.
					const sinceUser = params.messages.slice(params.messages.findLastIndex((m) => m.role === "user") + 1);
					const giveUp = stuckLoopSig !== null && sinceUser.filter((m) => toolCallSignature(m) === stuckLoopSig).length >= 9;
					// Compare original results for loops; their display text need not be unique.
					const promptMessages = params.messages.map((message) =>
						message.role === "tool" && typeof message.content === "string"
							? { ...message, content: plainToolResult(message.content) }
							: message,
					);
					// Same call 3 times in a row: hide the repeats and say so, as for longer runs. A notice that forced a sentence
					// first often got only that sentence, which ends an agent's task.
					const effectiveMessages = stuckLoopSig && giveUp
						? [
								...promptMessages,
								{
									role: "user" as const,
									content: "You already ran that exact tool call 3 times in a row with the same result. Do not repeat it — briefly summarize what you found and what different next step to take.",
								},
							]
						: promptMessages;
					const effectiveGenerationPrefix =
						params.generationPrefix ??
						(stuckLoopSig && giveUp ? `${INKLING_SPECIAL_TOKENS.messageModel}${INKLING_SPECIAL_TOKENS.contentText}` : undefined);
					const promptText = formatInklingChatPrompt(hideRepeatedSteps(effectiveMessages, stuckLoopSig && !giveUp ? 2 : STUCK_STEPS).messages, {
						tools: params.tools,
						reasoningEffort: params.reasoningEffort,
						generationPrefix: effectiveGenerationPrefix,
						markers: inklingMarkers(tokenizer),
					});
					const activeContextWindow = currentContextWindow();
					const maxPromptTokens = clampMaxTokens ? activeContextWindow - 1 : activeContextWindow - params.maxNewTokens;
					let memoRawPromptIds: number[] | undefined;
					const getRawPromptIds = () => (memoRawPromptIds ??= tokenizer.encode(promptText));
					const activeWrittenIds = writtenTokenIds();
					const activeSynced = syncCachedPrompt(tokenizer, unfedTokenId);
					const activeMatchedEnd = activeSynced ? matchCachedPrefixEnd(promptText, activeSynced.text) : null;
					let currentVerifiedSpecials: boolean | null = null;
					let currentIds: number[] | undefined;
					let parked: ReturnType<typeof findChat>;
					let fromStore = false;
					let longerStoredPrefix = 0;
					let storedPrefixTokens = 0;
					if (committedTokenIds.length === 0) {
						if (!isEphemeral && promptText.length * 4 >= MIN_PARKED_TOKENS && (parkedChats.length > 0 || backend.savedChats)) {
							const chats = [...parkedChats, ...(await savedChats(backend, tokenizer, MIN_PARKED_TOKENS))];
							parked = findChat(chats, tokenizer, promptText, maxPromptTokens, MIN_PARKED_TOKENS, getRawPromptIds);
						}
						if (!parked) {
							currentIds = encodePrompt(tokenizer, promptText, activeWrittenIds, maxPromptTokens, {
								getRawIds: getRawPromptIds,
								onVerifiedPromptText: (specialsOk) => {
									currentVerifiedSpecials = specialsOk;
								},
							});
						}
					} else {
						let activeKept: KeptMessagePrefixResult | null | undefined;
						if (!isEphemeral && activeMatchedEnd === null && (parkedChats.length > 0 || backend.savedChats)) {
							activeKept = keptMessagePrefix(tokenizer, promptText, activeWrittenIds, activeSynced);
							const upperShared =
								activeSynced && activeSynced.specialsOk && tokenizer.canEncodeAfterSpecialBoundary
									? maxSharedTokensWithMismatch(tokenizer, promptText, activeWrittenIds, activeSynced.text, activeKept)
									: activeKept
										? activeKept.nextMessageEnd
										: firstMessageEnd(tokenizer, activeWrittenIds);
							const safeMinTokens = Math.min(committedTokenIds.length, upperShared) + MIN_PARKED_TOKENS;
							if (promptText.length * 4 >= safeMinTokens) {
								const chats = [...parkedChats, ...(await savedChats(backend, tokenizer, safeMinTokens))];
								parked = findChat(chats, tokenizer, promptText, maxPromptTokens, safeMinTokens, getRawPromptIds);
							}
						}
						if (!parked) {
							currentIds = encodePrompt(tokenizer, promptText, activeWrittenIds, maxPromptTokens, {
								...(activeSynced
									? {
											cachedText: activeSynced.text,
											specialsOk: activeSynced.specialsOk,
											preMatchedEnd: activeMatchedEnd,
											...(activeKept !== undefined ? { preComputedKept: activeKept } : {}),
											onCanonicalMatch: (canonicalPrefix) => {
												if (unfedTokenId === undefined && cachedPromptLen === committedTokenIds.length) {
													cachedPromptText = canonicalPrefix;
												}
											},
										}
									: {}),
								getRawIds: getRawPromptIds,
								onVerifiedPromptText: (specialsOk) => {
									currentVerifiedSpecials = specialsOk;
								},
							});
							const minTokens = sharedLength(committedTokenIds, currentIds) + MIN_PARKED_TOKENS;
							if (currentIds.length >= minTokens) {
								const chats = [...parkedChats, ...(await savedChats(backend, tokenizer, minTokens))];
								parked = findChat(chats, tokenizer, promptText, maxPromptTokens, minTokens, getRawPromptIds);
								// No chat continues the prompt's text (say, an agent edited its last reply), but the prefix store may
								// still hold most of this prompt. Restoring that beats rewinding to the little the KV shares.
								if (!parked && backend.restorePrefix && backend.storedPrefixLength) {
									try {
										storedPrefixTokens = await backend.storedPrefixLength(currentIds);
										fromStore = storedPrefixTokens >= minTokens;
									} catch {
										// the lookup is an optimization only
									}
								}
							}
						}
					}
					if (parked?.chat.state && backend.restorePrefix && backend.storedPrefixLength) {
						try {
							// A parked chat is a cheaper restore, but not when the store has strictly more of this exact prompt.
							// Keep the parked chat as a fallback until the store import succeeds.
							longerStoredPrefix = await backend.storedPrefixLength(parked.ids);
							fromStore = longerStoredPrefix > parked.chat.tokenIds.length;
						} catch {
							// the lookup is an optimization only
						}
					}
					const hadPriorKv = committedTokenIds.length > 0;
					const getColdIds = () => (parked ? getRawPromptIds() : currentIds!);
					let promptTokenIds = parked?.ids ?? currentIds!;
					let promptVerifiedSpecials: boolean | null = parked ? parked.verifiedPromptSpecials : currentVerifiedSpecials;
					if (promptTokenIds.length === 0) {
						throw new Error("Formatted chat prompt encoded to 0 tokens");
					}
					const validatePromptBudget = (promptLen: number): number => {
						if (clampMaxTokens) {
							if (promptLen >= activeContextWindow) {
								throw new ContextLengthError(
									`This model's context window is ${activeContextWindow} tokens, and the prompt already uses ${promptLen} tokens. Compact or reduce the messages.`,
								);
							}
							return Math.min(params.maxNewTokens, activeContextWindow - promptLen);
						}
						if (promptLen + params.maxNewTokens > activeContextWindow) {
							throw new ContextLengthError(
								`This model's context window is ${activeContextWindow} tokens, but the request needs ${promptLen} prompt tokens plus ${params.maxNewTokens} completion tokens. Reduce the messages or completion budget.`,
							);
						}
						return params.maxNewTokens;
					};
					const notifyPrepared = () => {
						params.signal.throwIfAborted();
						if (!preparedNotified) {
							preparedNotified = true;
							params.onPrepared?.(preparedMeta);
						}
					};
					let effectiveMaxNewTokens = validatePromptBudget(promptTokenIds.length);
					// For in-memory parked chats, defer `onPrepared()` past `loadChat()` so a failed import can still
					// validate the cold tokenization and return HTTP 400 before streaming, while successful switches skip `getColdIds()`.
					if (!(parked && parked.chat.state)) {
						notifyPrepared();
					}

					// Normally leave one token for prefillDelta to compute the anchor. An exact greedy retry
					// can use the previous result. Resets, backend changes and restores clear it via setCommittedTokens.
					const shared = sharedLength(committedTokenIds, promptTokenIds);
					// Count the overlap we already know, even when a restore or rewind has to start earlier.
					let heldPrefixTokens = Math.max(shared, parked?.chat.tokenIds.length ?? 0, longerStoredPrefix, storedPrefixTokens);
					// After a switch to the cold encoding the lengths above count a different encoding. Re-measure the parked text
					// in the served ids; later store lookups on the served ids add to it.
					let parkedTextIds: number[] | undefined;
					const heldAfterColdSwitch = () =>
						parked ? sharedLength(promptTokenIds, (parkedTextIds ??= tokenizer.encode(tokenizer.decode(parked.chat.tokenIds)))) : 0;
					const retryToken = retryAnchor && !params.sampling && !parked && !fromStore &&
						retryAnchor.tokenizer === tokenizer && activeWorkload === params.workloadKey &&
						retryAnchor.position === shared && shared === committedTokenIds.length && shared === promptTokenIds.length &&
						safeCurrentPosition(backend) === shared && !safeIsDeviceLost(rt)
						? retryAnchor.nextToken : undefined;
					retryAnchor = undefined;
					let prefixMatch = retryToken !== undefined ? shared : Math.min(shared, promptTokenIds.length - 1);
					const prefixCuts = computeCanonicalPrefixCuts(promptText, promptTokenIds, tokenizer);
					let turnPrefixSource: InklingPrefixSource = prefixMatch > 0 ? "gpu_ram" : "cold_prefill";
					// A diverging prompt (new session with the same tools/system prompt, or a re-rendered earlier turn) resumes
					// from the latest KV checkpoint inside the shared prefix when the backend keeps them; otherwise reset.
					// Time to first token includes that rewind.
					const tTurnStart = nowMs(opts.now);
					let checkpointAt: number[] | undefined;
					let triedStoreRestore = false;
					let shorterFallback: number[] | undefined;
					params.signal.throwIfAborted();
					// Another chat takes over: park this one, and load the parked chat that the prompt continues. Loading it
					// replaces everything in the KV, including the part the two chats share.
					let detachedParkedChat: InklingParkedChat | undefined;
					if (parked && !fromStore) {
						if (parked.chat.state) detachedParkedChat = parked.chat;
						parkedChats = parkedChats.filter((c) => c !== parked!.chat);
					}
					if (committedTokenIds.length - (parked || fromStore ? 0 : prefixMatch) >= MIN_PARKED_TOKENS) {
						await parkChat(backend, tokenizer, activeWorkload, true);
					}
					if (params.signal.aborted) {
						if (detachedParkedChat && loadedRuntime?.backend === backend && !parkedChats.includes(detachedParkedChat)) {
							const maxBytes = backend.maxSavedChatBytes ?? Number.POSITIVE_INFINITY;
							const totalTokens = parkedChats.reduce((n, c) => n + c.tokenIds.length, detachedParkedChat.tokenIds.length);
							const totalBytes = parkedChats.reduce((n, c) => n + exportedStateBytes(c.state), exportedStateBytes(detachedParkedChat.state));
							if (parkedChats.length < MAX_PARKED_CHATS && totalTokens <= MAX_PARKED_TOKENS && totalBytes <= maxBytes) {
								parkedChats.push(detachedParkedChat);
							}
						}
						params.signal.throwIfAborted();
					}
					if (!isEphemeral) activeWorkload = params.workloadKey;
					unfedTokenId = undefined;
					const restoringSavedChatFromStore = Boolean(parked && !parked.chat.state && backend.restorePrefix && backend.currentPosition);
					if ((fromStore || restoringSavedChatFromStore) && backend.currentPosition && backend.restorePrefix) {
						const activePosition = safeCurrentPosition(backend);
						fromStore = false;
						triedStoreRestore = true;
						params.signal.throwIfAborted();
						let restored: number;
						let restoreSrc: "opfs" | "cdn_fetched" | null = null;
						try {
							const r = await restoreBackendPrefix(backend, promptTokenIds, params.signal, committedTokenIds, {
								candidateLengths: prefixCuts,
								...(parked?.chat.state ? { minRestoreTokens: parked.chat.tokenIds.length } : {}),
							});
							restored = r.restored;
							restoreSrc = r.source;
						} catch (err) {
							const curPos = safeCurrentPosition(backend);
							if (curPos === undefined || curPos !== activePosition) resetKv();
							throw err;
						}
						if (restored > 0) {
							if (restoringSavedChatFromStore && parked && restored < parked.chat.tokenIds.length) {
								const coldIds = getColdIds();
								const coldFitsBudget = clampMaxTokens
									? coldIds.length < activeContextWindow
									: coldIds.length + effectiveMaxNewTokens <= activeContextWindow;
								if (coldFitsBudget && sharedLength(promptTokenIds, coldIds) >= restored) {
									promptTokenIds = coldIds;
									heldPrefixTokens = heldAfterColdSwitch();
									promptVerifiedSpecials = tokenizer.canEncodeAfterSpecialBoundary;
									if (clampMaxTokens) {
										effectiveMaxNewTokens = Math.min(params.maxNewTokens, activeContextWindow - promptTokenIds.length);
									}
								}
							}
							const restoredSeed =
								restoringSavedChatFromStore &&
								parked &&
								restored === parked.chat.tokenIds.length &&
								parked.chat.specialsOk !== undefined
									? { tokenizer, text: parked.chat.text, specialsOk: parked.chat.specialsOk }
									: undefined;
							if (parked) {
								parkedChats = parkedChats.filter((c) => c !== parked!.chat);
								parked = undefined;
							}
							setCommittedTokens(promptTokenIds.slice(0, restored), restoredSeed);
							prefixMatch = restored;
							turnPrefixSource = restoreSrc ?? "opfs";
							params.signal.throwIfAborted();
							const branch = await storedBranchPoints(backend, tokenizer, promptTokenIds, prefixMatch);
							checkpointAt = branch.points;
							heldPrefixTokens = Math.max(heldPrefixTokens, branch.shared);
						} else {
							const curPos = safeCurrentPosition(backend);
							if (curPos === undefined || curPos !== activePosition) {
								resetBackendOrThrow(backend);
								setCommittedTokens([]);
								prefixMatch = 0;
								turnPrefixSource = "cold_prefill";
							}
						}
					}
					if ((parked && !parked.chat.state) || fromStore) {
						// The cold start below loads it.
						if (parked && fromStore) parkedChats = parkedChats.filter((c) => c !== parked!.chat);
						resetBackendOrThrow(backend);
						setCommittedTokens([]);
						prefixMatch = 0;
						turnPrefixSource = "cold_prefill";
					} else if (parked) {
						parkedChats = parkedChats.filter((c) => c !== parked!.chat);
						try {
							const curPos = safeCurrentPosition(backend);
							const keepPrefix =
								!backend.currentPosition || curPos === committedTokenIds.length
									? sharedLength(committedTokenIds, parked.chat.tokenIds)
									: 0;
							await backend.loadChat!(parked.chat.state!, parked.chat.tokenIds, keepPrefix);
							const exactSeed =
								parked.chat.writtenIds.length === parked.chat.tokenIds.length && parked.chat.specialsOk !== undefined
									? { tokenizer, text: parked.chat.text, specialsOk: parked.chat.specialsOk }
									: undefined;
							setCommittedTokens(parked.chat.tokenIds, exactSeed);
							turnPrefixSource = "parked_ram";
							// Keep the failed boundary for retries. The next prefill replaces the parked turn checkpoint.
							if (longerStoredPrefix > parked.chat.tokenIds.length && longerStoredPrefix < promptTokenIds.length) {
								checkpointAt = [longerStoredPrefix];
							}
						} catch (err) {
							if (
								isClientAbortError(err, params.signal) ||
								isWebGpuBufferOrDeviceError(err) ||
								safeIsDeviceLost(rt)
							) {
								throw err;
							}
							resetBackendOrThrow(backend);
							setCommittedTokens([]);
							promptTokenIds = getColdIds();
							promptVerifiedSpecials = tokenizer.canEncodeAfterSpecialBoundary;
							effectiveMaxNewTokens = validatePromptBudget(promptTokenIds.length);
							heldPrefixTokens = heldAfterColdSwitch();
							// A failed parked copy leaves any shorter local saves untried. Include one token for prefill.
							if (triedStoreRestore) shorterFallback = promptTokenIds.slice(0, parked.chat.tokenIds.length + 1);
							turnPrefixSource = "cold_prefill";
						}
						prefixMatch = committedTokenIds.length;
					}
					notifyPrepared();
					if (prefixMatch < committedTokenIds.length) {
						const kept = await rewindBackend(backend, prefixMatch, true);
						if (isValidRewind(backend, kept, prefixMatch)) {
							if (kept < prefixMatch && prefixMatch < promptTokenIds.length - 1) checkpointAt = [prefixMatch];
							setCommittedTokens(committedTokenIds.slice(0, kept));
							prefixMatch = kept;
							turnPrefixSource = kept > 0 ? "gpu_ram" : "cold_prefill";
						} else {
							resetBackendOrThrow(backend);
							setCommittedTokens([]);
							prefixMatch = 0;
							turnPrefixSource = "cold_prefill";
						}
						params.signal.throwIfAborted();
					}
					// Nothing reusable in memory (cold start, page reload, or ephemeral read-only prefix hit) OR live KV matches less
					// than a canonical Layer 1 prefix (e.g. prompt version upgrade or surface switch): restore from OPFS or fetch
					// content-addressed prefix from CDN (strict ephemeral mode skips both OPFS and CDN).
					const hasLongerCanonicalCut = prefixCuts.some((cut) => cut > prefixMatch);
					if (committedTokenIds.length === 0 || (!triedStoreRestore && ephemeralMode !== "strict" && hasLongerCanonicalCut && backend.restorePrefix)) {
						params.signal.throwIfAborted();
						const priorMatch = committedTokenIds.length === 0 ? 0 : prefixMatch;
						const activeForRestore = committedTokenIds.length > 0 ? committedTokenIds : undefined;
						let failedUpgrade = 0;
						const r =
							(triedStoreRestore && !shorterFallback) || ephemeralMode === "strict"
								? { restored: 0, source: null as "opfs" | "cdn_fetched" | null }
								: await restoreBackendPrefix(backend, shorterFallback ?? promptTokenIds, params.signal, activeForRestore, {
										...(shorterFallback ? { skipIncomingWait: true } : { candidateLengths: prefixCuts }),
										...(priorMatch > 0 ? {
											minRestoreTokens: priorMatch,
											allowShorterAfterReset: true,
											onUnchangedAfterFailure: (n: number) => { failedUpgrade = Math.max(failedUpgrade, n); },
										} : {}),
									});
						const restored = r.restored;
						if (committedTokenIds.length === 0 && parked && restored < parked.chat.tokenIds.length) {
							const coldIds = getColdIds();
							const coldFitsBudget = clampMaxTokens
								? coldIds.length < activeContextWindow
								: coldIds.length + effectiveMaxNewTokens <= activeContextWindow;
							if (coldFitsBudget && sharedLength(promptTokenIds, coldIds) >= restored) {
								promptTokenIds = coldIds;
								heldPrefixTokens = heldAfterColdSwitch();
								promptVerifiedSpecials = tokenizer.canEncodeAfterSpecialBoundary;
								if (clampMaxTokens) {
									effectiveMaxNewTokens = Math.min(params.maxNewTokens, activeContextWindow - promptTokenIds.length);
								}
							}
						}
						const imported = restored > priorMatch || (restored > 0 && safeCurrentPosition(backend) === restored);
						if (imported) {
							const restoredSeed =
								committedTokenIds.length === 0 &&
								parked &&
								!parked.chat.state &&
								restored === parked.chat.tokenIds.length &&
								parked.chat.specialsOk !== undefined
									? { tokenizer, text: parked.chat.text, specialsOk: parked.chat.specialsOk }
									: undefined;
							setCommittedTokens(promptTokenIds.slice(0, restored), restoredSeed);
							prefixMatch = restored;
							turnPrefixSource = r.source ?? "opfs";
						} else if (priorMatch > 0) {
							// A miss leaves the live prefix intact, but a failed import can reset it before returning 0.
							const pos = safeCurrentPosition(backend);
							if (pos !== priorMatch) {
								if (pos === 0) setCommittedTokens([]);
								else resetBackendOrThrow(backend);
								prefixMatch = 0;
							} else if (failedUpgrade > priorMatch && failedUpgrade < promptTokenIds.length) {
								// Rebuild the failed boundary once so the next retry can resume from it.
								checkpointAt = [...(checkpointAt ?? []), failedUpgrade];
							}
						}
						params.signal.throwIfAborted();
						if (committedTokenIds.length === 0 || imported) {
							const branch = await storedBranchPoints(backend, tokenizer, promptTokenIds, prefixMatch);
							checkpointAt = branch.points;
							heldPrefixTokens = Math.max(heldPrefixTokens, branch.shared);
						}
					}
					if (prefixMatch <= 0) {
						turnPrefixSource = "cold_prefill";
					}

					params.signal.throwIfAborted();
					const turnPacing: InklingGpuPacing | undefined = hasActiveGpuPacing(params.powerPolicy)
						? {
								decodeBurstTokens: params.powerPolicy.decodeBurstTokens,
								decodeBurstGapMs: params.powerPolicy.decodeBurstGapMs,
								maxPrefillChunkTokens: params.powerPolicy.maxPrefillChunkTokens,
								prefillChunkGapMs: params.powerPolicy.prefillChunkGapMs,
								...(params.powerPolicy.sleep ? { sleep: params.powerPolicy.sleep } : {}),
							}
						: undefined;
					const deltaTokens = promptTokenIds.slice(prefixMatch);
					if (!isGuestTurn) {
						lastPromptTokens = promptTokenIds.length;
						lastReusedKvTokens = prefixMatch;
						lastKvMissReason = classifyKvOutcome(promptTokenIds.length, prefixMatch, hadPriorKv);
						lastPrefixSource = turnPrefixSource;
					}
					kvDirty = true;
					pendingTokens = deltaTokens;
					const reportPrefill = !isGuestTurn && deltaTokens.length >= 256;
					if (reportPrefill) {
						prefillMode = "prompt";
						prefillDoneTokens = 0;
						prefillTotalTokens = deltaTokens.length;
					}
					emitStatusChange();
					let pre: { nextToken: number; gpuMs: number | null };
					try {
						// Yield for prepared SSE headers even when a retry skips the prefill.
						pre = await (retryToken !== undefined ? { nextToken: retryToken, gpuMs: 0 } : backend.prefillDelta(deltaTokens, {
							signal: params.signal,
							...(checkpointAt ? { checkpointAt } : {}),
							...(turnPacing ? { pacing: turnPacing } : {}),
							...(reportPrefill
								? {
										onProgress: (done: number, total: number) => {
											prefillDoneTokens = done;
											prefillTotalTokens = total;
											emitStatusChange();
										},
									}
								: {}),
						}));
					} finally {
						if (reportPrefill) {
							prefillMode = null;
							prefillDoneTokens = 0;
							prefillTotalTokens = 0;
							emitStatusChange();
						}
					}
					initialPrefillDone = true;
					appendAll(committedTokenIds, deltaTokens);
					if (promptVerifiedSpecials !== null && committedTokenIds.length === promptTokenIds.length) {
						cachedPromptLen = committedTokenIds.length;
						cachedPromptText = promptText;
						cachedPromptValid = true;
						cachedPromptSpecialsOk = promptVerifiedSpecials;
						cachedPromptTokenizer = tokenizer;
					}
					pendingTokens = [];
					kvDirty = false;
					lastReusedKvTokens = prefixMatch;
					lastError = undefined;

					const allowTools = Boolean(params.tools?.length && !params.suppressToolCalls);
					const invokeEnc = params.suppressToolCalls ? tokenizer.encode(INKLING_SPECIAL_TOKENS.contentInvokeToolJson) : [];
					const suppressInvokeTokenId = invokeEnc.length === 1 ? invokeEnc[0] : undefined;

					let parser = new InklingResponseStreamParser({
						tools: allowTools ? params.tools : undefined,
						toolCallIdFactory: nextToolCallId,
						specialTokenIds: tokenizer.specialIds,
					});
					if (effectiveGenerationPrefix) parser.pushText(effectiveGenerationPrefix);
					let utf8 = tokenizer.createStreamDecoder({ skipSpecialTokens: false });
					let reasoningTokensBefore = 0;
					// The call the model wrote instead of the edit its thought named; held back until the edit is opened.
					let heldCalls = null as OpenAIResponseToolCall[] | null;
					let retryCalls: OpenAIResponseToolCall[] | null = null;
					let bindTried = !(
						params.allowEditRetry && params.generationPrefix === undefined &&
						backend.rewindTo &&
						params.tools?.some((t) => (t.function?.name ?? t.name) === "edit_file")
					);
					const stopFilter = new StopSequenceFilter(params.stopSequences);
					const generatedTokenIds: number[] = [];
					let phaseKvStart = committedTokenIds.length;
					let phaseOutputStart = 0;
					const emittedToolCalls: OpenAIResponseToolCall[] = [];
					const emitText = (text: string) => {
						if (!text) return;
						emittedAnyOutput = true;
						contentAcc += text;
						if (numberedLines) numberedLines.append(text);
						else if (contentAcc.length >= MIN_CYCLE_CHARS) numberedLines = new NumberedLineWindow(contentAcc);
						params.onContentDelta?.(text);
					};
					const sendToolCall = (call: OpenAIResponseToolCall) => {
						if (params.suppressToolCalls) return;
						// Text before a call stays before it, including calls cut short by the token budget.
						emitText(stopFilter.flush());
						const buffered = retryCalls ?? heldCalls;
						if (buffered) {
							buffered.push(call);
							return;
						}
						emittedAnyOutput = true;
						const idx = emittedToolCalls.push(call) - 1;
						params.onToolCall?.(call, idx);
					};
					let contentAcc = "";
					let numberedLines: NumberedLineWindow | undefined;
					let reasoningAcc = "";
					const turnState: { stopReason: "eos" | "stop_seq" | "length" | "aborted" } = { stopReason: "length" };
					let loopCheckStartIdx = 0;
					let nextLoopCheckLen = 96;
					let thinkingBreakTriggered = false;
					let repetitionBreakTriggered = false;
					let loopBreak: InklingLoopBreak | undefined;
					const policyThinkingCap = params.powerPolicy.thinkingOnlyTokenCap;
					let thinkingOnlyCap = 0;
					if (effectiveMaxNewTokens >= 1024) {
						const hardCap = policyThinkingCap > 0 ? Math.min(policyThinkingCap, MAX_THINKING_ONLY_TOKENS) : MAX_THINKING_ONLY_TOKENS;
						// Reserve 35% (minimum 384 tokens) on tool turns, or 25% (minimum 256 tokens) on non-tool turns for visible answer text.
						const reserve = allowTools
							? Math.max(384, Math.floor(effectiveMaxNewTokens * 0.35))
							: Math.max(256, Math.floor(effectiveMaxNewTokens * 0.25));
						thinkingOnlyCap = Math.min(hardCap, effectiveMaxNewTokens - reserve);
					} else if (policyThinkingCap > 0 && effectiveMaxNewTokens >= policyThinkingCap + 512) {
						thinkingOnlyCap = policyThinkingCap;
					}

					let seenTexts: string[] | undefined;
					const toolTexts = () => (seenTexts ??= toolResultTexts(params.messages));
					const handleEvents = (events: InklingStreamEvent[]) => {
						for (const ev of events) {
							if (retryCalls && ev.type !== "tool_call") continue;
							if (ev.type === "thinking_delta" && ev.text) {
								emittedAnyOutput = true;
								reasoningAcc += ev.text;
								params.onReasoningDelta?.(ev.text);
							} else if (ev.type === "text_delta" && ev.text) {
								emitText(stopFilter.push(ev.text));
								if (stopFilter.stopped) {
									turnState.stopReason = "stop_seq";
									return;
								}
							} else if (ev.type === "tool_call" && ev.toolCall) {
								if (params.suppressToolCalls) continue;
								const shifted = repairEditIndent(repairShellAction(ev.toolCall, params.tools), toolTexts);
								const repaired = repairEditPath(shifted, params.tools, params.messages);
								for (const call of splitGrepAlternation(repaired, params.tools)) {
									if (stuckLoopSig || endTurn) {
										const sig = `${call.function.name}:${JSON.stringify(call.function.arguments ?? {})}`;
										if (sig === stuckLoopSig || (endTurn && looping.includes(sig))) continue;
									}
									if (
										!bindTried &&
										emittedToolCalls.length === 0 &&
										call.function.name !== "edit_file" &&
										call.function.name !== "write_file" &&
										(saysEditFile(reasoningAcc, contentAcc) ||
											announcesChangeThenRereads(reasoningAcc, contentAcc, call, params.messages))
									) {
										bindTried = true;
										heldCalls = [];
									}
									sendToolCall(formatOpenAIToolCall(call, emittedToolCalls.length));
								}
							}
						}
					};

					const processBurst = (tokens: readonly number[], maxTotal = effectiveMaxNewTokens): boolean => {
						let limit = tokens.length;
						let hitStop = false;
						let hitSuppressedInvoke = false;
						for (let i = 0; i < tokens.length; i++) {
							if (hardStops?.has(tokens[i]!)) {
								limit = i + 1;
								hitStop = true;
								break;
							}
							if (suppressInvokeTokenId !== undefined && tokens[i] === suppressInvokeTokenId) {
								limit = i + 1;
								hitSuppressedInvoke = true;
								break;
							}
							if (generatedTokenIds.length + i + 1 >= maxTotal) {
								limit = i + 1;
								break;
							}
						}
						const slice = tokens.slice(0, limit);
						const parsed = parser.pushTokenIds(slice, utf8, stopSet);
						handleEvents(parsed.events);
						for (let i = 0; i < parsed.consumed; i++) {
							generatedTokenIds.push(slice[i]!);
						}
						if (stopFilter.stopped) {
							turnState.stopReason = "stop_seq";
							return true;
						}
						if (hitStop || hitSuppressedInvoke || parsed.stoppedByEos) {
							turnState.stopReason = "eos";
							return true;
						}
						if (generatedTokenIds.length >= maxTotal) {
							// A budget cut mid-command used to leave the partial call as plain text, which ends the agent's turn.
							if (!params.suppressToolCalls) {
								const cut = parser.takeCutOffToolCall();
								if (cut) sendToolCall({ id: cut.id, type: "function", function: { name: cut.name, arguments: cut.args } });
							}
							return true;
						}
						const phaseLen = generatedTokenIds.length - loopCheckStartIdx;
						if (phaseLen >= nextLoopCheckLen) {
							nextLoopCheckLen = Math.floor(phaseLen / 16) * 16 + 16;
							if (
								hasGreedyTokenRepetitionLoop(generatedTokenIds, loopCheckStartIdx, parser.isThinking) ||
								(!parser.isThinking && numberedLines?.hasCycle())
							) {
								repetitionBreakTriggered = true;
								loopBreak = "reply";
								turnState.stopReason = "eos";
								// Agents refuse an unfinished call and tell the model, which can try again. As text, it ends their turn.
								if (!params.suppressToolCalls) {
									const cut = parser.takeUnfinishedToolCall();
									if (cut) sendToolCall({ id: cut.id, type: "function", function: { name: cut.name, arguments: cut.args } });
								}
								return true;
							}
						}
						if (
							!thinkingBreakTriggered &&
							// A tool call or answer already being written is not thinking: cutting it would lose the call.
							thinkingOnlyCap > 0 && parser.isThinking && !heldCalls && !retryCalls &&
							contentAcc.length === 0 &&
							emittedToolCalls.length === 0 &&
							reasoningAcc.length > 0 &&
							generatedTokenIds.length >= thinkingOnlyCap
						) {
							thinkingBreakTriggered = true;
							turnState.stopReason = "eos";
							return true;
						}
						return false;
					};

					// Prefill supplies the first token. Dynamic turns can widen beyond their default width for copies.
					const minCopyWidth = backend.minCopyWidth ?? 0;
					const canCopy = backend.copiesText && effectiveMaxNewTokens > minCopyWidth &&
						(effectiveSpecWidth === "dynamic" || effectiveSpecWidth >= minCopyWidth);
					const copySource = canCopy && params.tools?.length ? copyTokens(tokenizer, promptMessages) : undefined;
					if (!copySource) cachedCopy = undefined;
					// Decode GPU time only. One missing sample makes the total unknown so a partial sum is not reported as complete.
					let decodeGpuMs: number | null = 0;
					const addDecodeGpu = (ms: number | null) => {
						if (decodeGpuMs === null) return;
						if (ms === null || !Number.isFinite(ms) || ms < 0) {
							decodeGpuMs = null;
							return;
						}
						decodeGpuMs += ms;
					};
					// Speculative counts; one decode call without them makes the turn's counts unknown.
					let draftStats: InklingDraftStats | null = backend.mode === "speculative" ? { steps: 0, drafted: 0, accepted: 0 } : null;
					const addDraft = (steps: number | undefined, drafted: number | undefined, accepted: number | undefined) => {
						if (!draftStats) return;
						if (steps === undefined || drafted === undefined || accepted === undefined) {
							draftStats = null;
							return;
						}
						draftStats.steps += steps;
						draftStats.drafted += drafted;
						draftStats.accepted += accepted;
					};
					const runDecodeLoop = async (startAnchor: number, maxTotal: number): Promise<void> => {
						let loopFinished = false;
						let curAnchor = startAnchor;
						if (backend.streamFromAnchor) {
							if (params.signal.aborted) {
								turnState.stopReason = "aborted";
								return;
							}
							const budget = maxTotal - generatedTokenIds.length;
							if (budget <= 0) return;
							kvDirty = true;
							const stream = await backend.streamFromAnchor(curAnchor, budget, {
								stopTokenIds: hardStops ? [...hardStops] : [],
								...(turnEndTokenId !== undefined ? { turnEndTokenId } : {}),
								...(copySource?.length ? { copySource } : {}),
								...(turnPacing ? { pacing: turnPacing } : {}),
								...(params.timeDraftGpu ? { timeDraftGpu: true } : {}),
								...(params.specWidth !== undefined ? { specWidth: params.specWidth } : {}),
								...(params.decodePipelined !== undefined ? { pipelined: params.decodePipelined } : {}),
								signal: params.signal,
								onToken: (tokenId) => {
									loopFinished = processBurst([tokenId], maxTotal);
									return !loopFinished;
								},
							});
							if (typeof stream.pipelined === "boolean") {
								effectiveDecodePipelined = stream.pipelined;
							}
							appendAll(committedTokenIds, stream.fedTokens);
							kvDirty = false;
							addDecodeGpu(stream.gpuMs);
							addDraft(stream.steps, stream.drafted, stream.accepted);
							if (stream.stopReason === "aborted" && !loopFinished) turnState.stopReason = "aborted";
							return;
						}
						const stepBurstTokens =
							turnPacing && turnPacing.decodeBurstTokens > 0 && turnPacing.decodeBurstGapMs > 0
								? Math.floor(turnPacing.decodeBurstTokens)
								: 0;
						const stepBurstGapMs = stepBurstTokens > 0 ? turnPacing!.decodeBurstGapMs : 0;
						const stepSleep = turnPacing?.sleep ?? sleepAbortable;
						const stepOpts = params.specWidth === undefined
							? { signal: params.signal }
							: { specWidth: params.specWidth, signal: params.signal };
						let stepBurstCount = 0;
						while (!loopFinished && generatedTokenIds.length < maxTotal) {
							if (params.signal.aborted) {
								turnState.stopReason = "aborted";
								break;
							}
							const remaining = maxTotal - generatedTokenIds.length;
							kvDirty = true;
							const step = await backend.stepFromAnchor(curAnchor, remaining, stepOpts);
							if (step.abortedBeforeCommit) {
								kvDirty = false;
								turnState.stopReason = "aborted";
								break;
							}
							addDecodeGpu(step.gpuMs);
							addDraft(1, step.drafted, step.accepted);
							committedTokenIds.push(curAnchor);
							if (step.emittedTokens.length > 1) {
								for (let i = 0; i < step.emittedTokens.length - 1; i++) {
									committedTokenIds.push(step.emittedTokens[i]!);
								}
							}
							kvDirty = false;
							if (params.signal.aborted) {
								turnState.stopReason = "aborted";
								break;
							}
							loopFinished = processBurst(step.emittedTokens, maxTotal);
							curAnchor = step.nextAnchor;
							if (!loopFinished && generatedTokenIds.length < maxTotal && stepBurstTokens > 0) {
								stepBurstCount += step.emittedTokens.length;
								if (stepBurstCount >= stepBurstTokens) {
									stepBurstCount = 0;
									try {
										await stepSleep(stepBurstGapMs, params.signal);
									} catch (err) {
										if (params.signal.aborted) {
											turnState.stopReason = "aborted";
											break;
										}
										throw err;
									}
								}
							}
						}
					};

					const ttftMs = nowMs(opts.now) - tTurnStart;
					if (params.signal.aborted) {
						turnState.stopReason = "aborted";
					}
					let finished = turnState.stopReason === "aborted" ? true : processBurst([pre.nextToken], effectiveMaxNewTokens);
					const anchor = pre.nextToken;

					const tDecodeStart = nowMs(opts.now);
					if (!finished) {
						if (backend.rewindTo && !isEphemeral && !params.sampling) {
							interruptedDecode = { tokenizer, position: promptTokenIds.length, nextToken: anchor };
						}
						await runDecodeLoop(anchor, effectiveMaxNewTokens);
						interruptedDecode = undefined;
					}
					// If greedy decoding looped or over-ran inside `<|content_thinking|>` before emitting any
					// text or tool call, close thinking and transition cleanly into `<|content_text|>` so the
					// agent delivers an actual response/tool call instead of burning 65K tokens silently.
					if (
						(thinkingBreakTriggered || repetitionBreakTriggered) &&
						contentAcc.length === 0 &&
						emittedToolCalls.length === 0 &&
						reasoningAcc.length > 0 &&
						!params.signal.aborted &&
						turnState.stopReason !== "aborted"
					) {
						// Close the thinking with the markers alone, so the KV holds what the client saw and its next prompt continues it.
						const hasTools = allowTools;
						const transitionTags = hasTools
							? `${INKLING_SPECIAL_TOKENS.endMessage}${INKLING_SPECIAL_TOKENS.messageModel}`
							: `${INKLING_SPECIAL_TOKENS.endMessage}${INKLING_SPECIAL_TOKENS.messageModel}${INKLING_SPECIAL_TOKENS.contentText}`;
						const transitionTokens = tokenizer.encode(transitionTags);
						const remainingKv = activeContextWindow - committedTokenIds.length - transitionTokens.length - 1;
						const answerBudget = Math.min(4096, effectiveMaxNewTokens - generatedTokenIds.length, remainingKv);
						if (transitionTokens.length > 0 && answerBudget >= 16) {
							// The engine writes several tokens at once, so the KV can hold a few past the cut. Show those too, or the next prompt leaves the KV before them.
							const unseen = committedTokenIds.slice(phaseKvStart + generatedTokenIds.length - phaseOutputStart);
							if (answerBudget - unseen.length >= 16 && !unseen.some((id) => tokenizer.specialIds.has(id))) processBurst(unseen);
							// The client already saw one token the engine has not written. Write it before the hidden close, or this checkpoint is not a prefix of the next prompt.
							const fedNow = committedTokenIds.length - phaseKvStart;
							const generatedNow = generatedTokenIds.length - phaseOutputStart;
							if (
								generatedNow === fedNow + 1 &&
								committedTokenIds.slice(phaseKvStart).every((tokenId, i) => tokenId === generatedTokenIds[phaseOutputStart + i])
							) {
								const missing = generatedTokenIds[generatedTokenIds.length - 1]!;
								if (!stopSet.has(missing) && activeContextWindow - committedTokenIds.length > transitionTokens.length + 1) {
									kvDirty = true;
									pendingTokens = [missing];
									await backend.prefillDelta([missing], {
										signal: params.signal,
										checkpoint: "none",
										...(turnPacing ? { pacing: turnPacing } : {}),
									});
									appendAll(committedTokenIds, [missing]);
									pendingTokens = [];
									kvDirty = false;
								}
							}
							const pendingUtf8 = utf8.flush();
							if (pendingUtf8) handleEvents(parser.pushText(pendingUtf8));
							handleEvents(parser.pushText(transitionTags));
							kvDirty = true;
							pendingTokens = transitionTokens;
							// A client that changes the reply (fx adds fields to a tool call) leaves the KV after the thinking; this checkpoint keeps the thinking.
							let contPre = await backend.prefillDelta(transitionTokens, {
								signal: params.signal,
								checkpoint: "before",
								...(turnPacing ? { pacing: turnPacing } : {}),
							});
							appendAll(committedTokenIds, transitionTokens);
							pendingTokens = [];
							kvDirty = false;
							// Thinking again would use up the answer's tokens and can end the turn with nothing: answer in text.
							// Only prefill <|content_text|> when `hasTools` left the transition open after <|message_model|>.
							if (hasTools && contPre.nextToken === tokenizer.encode(INKLING_SPECIAL_TOKENS.contentThinking)[0]) {
								const contentTextTokens = tokenizer.encode(INKLING_SPECIAL_TOKENS.contentText);
								if (committedTokenIds.length + contentTextTokens.length < activeContextWindow) {
									handleEvents(parser.pushText(INKLING_SPECIAL_TOKENS.contentText));
									kvDirty = true;
									pendingTokens = contentTextTokens;
									contPre = await backend.prefillDelta(pendingTokens, {
										signal: params.signal,
										checkpoint: "none",
										...(turnPacing ? { pacing: turnPacing } : {}),
									});
									appendAll(committedTokenIds, pendingTokens);
									pendingTokens = [];
									kvDirty = false;
								}
							}
							if (repetitionBreakTriggered) loopBreak = "thinking";
							thinkingBreakTriggered = true;
							repetitionBreakTriggered = false;
							loopCheckStartIdx = generatedTokenIds.length;
							phaseKvStart = committedTokenIds.length;
							phaseOutputStart = generatedTokenIds.length;
							nextLoopCheckLen = 96;
							turnState.stopReason = "length";
							const contBudget = Math.min(answerBudget, Math.max(0, activeContextWindow - committedTokenIds.length - 1));
							const contMaxTotal = Math.min(effectiveMaxNewTokens, generatedTokenIds.length + contBudget);
							if (contBudget > 0) {
								finished = processBurst([contPre.nextToken], contMaxTotal);
								if (!finished) {
									await runDecodeLoop(contPre.nextToken, contMaxTotal);
								}
							}
						}
					}

					if (turnState.stopReason !== "aborted") {
						const tailText = utf8.flush();
						if (tailText && !stopFilter.stopped) handleEvents(parser.pushText(tailText));
						if (!stopFilter.stopped) handleEvents(parser.finish().events);
						emitText(stopFilter.flush());
					}

					// Open the edit the thought named: rewind to the call the model wrote instead, keep everything before it
					// (the thought is re-read from the latest checkpoint, usually the prompt's end) and continue as edit_file.
					if (heldCalls && turnState.stopReason !== "aborted" && !params.signal.aborted) {
						const held = heldCalls;
						const originalStop = turnState.stopReason;
						const originalTokens = generatedTokenIds.slice();
						heldCalls = null;
						const forcedText = `${INKLING_SPECIAL_TOKENS.messageModel}edit_file${INKLING_SPECIAL_TOKENS.contentInvokeToolJson}{"name":"edit_file","args":{`;
						const forced = tokenizer.encode(forcedText);
						const out = generatedTokenIds.slice(phaseOutputStart);
						const invokeAt = out.lastIndexOf(tokenizer.encode(INKLING_SPECIAL_TOKENS.contentInvokeToolJson)[0]!);
						const open = invokeAt > 0 ? out.lastIndexOf(tokenizer.encode(INKLING_SPECIAL_TOKENS.messageModel)[0]!, invokeAt) : -1;
						const at = phaseKvStart + open;
						const kvHoldsReply =
							held.length === 1 && originalStop === "eos" && !stopFilter.stopped && open >= 0 &&
							tokenizer.decode(out.slice(open + 1, invokeAt)) === held[0]!.function.name &&
							committedTokenIds.length >= at &&
							committedTokenIds.slice(phaseKvStart, at).every((id, i) => id === out[i]);
						const budget = Math.min(effectiveMaxNewTokens - phaseOutputStart - open, activeContextWindow - at - forced.length - 1);
						let kept = 0;
						if (kvHoldsReply && at > 0 && budget >= 64) {
							const known = committedTokenIds.slice(0, at);
							const rawKept = await rewindBackend(backend, at, true);
							if (isValidRewind(backend, rawKept, at)) {
								kept = rawKept;
								setCommittedTokens(committedTokenIds.slice(0, kept));
								params.signal.throwIfAborted();
								kvDirty = true;
								pendingTokens = [...known.slice(kept), ...forced];
								const contPre = await backend.prefillDelta(pendingTokens, {
									signal: params.signal,
									checkpoint: "none",
									...(turnPacing ? { pacing: turnPacing } : {}),
								});
								appendAll(committedTokenIds, pendingTokens);
								pendingTokens = [];
								kvDirty = false;
								reasoningTokensBefore += parser.reasoningTokens;
									retryCalls = [];
								parser = new InklingResponseStreamParser({
									tools: params.tools,
									toolCallIdFactory: nextToolCallId,
									specialTokenIds: tokenizer.specialIds,
								});
								parser.pushText(forcedText);
								utf8 = tokenizer.createStreamDecoder({ skipSpecialTokens: false });
								generatedTokenIds.length = phaseOutputStart + open;
								phaseKvStart = committedTokenIds.length;
								phaseOutputStart = generatedTokenIds.length;
								loopCheckStartIdx = generatedTokenIds.length;
								nextLoopCheckLen = 96;
								turnState.stopReason = "length";
								const contMaxTotal = generatedTokenIds.length + budget;
								if (params.signal.aborted) {
									turnState.stopReason = "aborted";
								} else if (!processBurst([contPre.nextToken], contMaxTotal)) {
									await runDecodeLoop(contPre.nextToken, contMaxTotal);
								}
									if (!params.signal.aborted) {
										handleEvents(parser.pushText(utf8.flush()));
										handleEvents(parser.finish().events);
									}
							} else if (backend.currentPosition) {
								const curPos = safeCurrentPosition(backend);
								if (curPos === undefined || curPos !== committedTokenIds.length) resetKv();
							}
						}
						const retried = retryCalls?.length === 1 ? retryCalls[0] : undefined;
						retryCalls = null;
						if (!params.signal.aborted) {
							let args: unknown;
							try {
								if (retried?.function.name === "edit_file") args = JSON.parse(retried.function.arguments);
							} catch {
								// A truncated replacement leaves the original tool call intact.
							}
							if (turnState.stopReason === "eos" && retried && isPlainObject(args) &&
								((typeof args.path === "string" && args.path.length > 0) ||
									(typeof args.file_path === "string" && args.file_path.length > 0)) &&
								typeof args.old_string === "string" && typeof args.new_string === "string") {
								sendToolCall(retried);
							} else {
								if (kept > 0) {
									// Retain the checkpoint before the rejected edit for the next turn.
									const restored = await rewindBackend(backend, at, true);
									if (isValidRewind(backend, restored, at)) setCommittedTokens(committedTokenIds.slice(0, restored));
									else resetKv();
									unfedTokenId = undefined;
									generatedTokenIds.length = 0;
									appendAll(generatedTokenIds, originalTokens);
								}
								turnState.stopReason = originalStop;
								for (const call of held) sendToolCall(call);
							}
						}
					}
					const decodeMs = nowMs(opts.now) - tDecodeStart;

					const fedCount = committedTokenIds.length - phaseKvStart;
					const emittedCount = generatedTokenIds.length - phaseOutputStart;
					if (
						!isEphemeral &&
						turnState.stopReason === "aborted" && params.signal.aborted && !params.sampling &&
						phaseOutputStart === 0 && fedCount === 0 && committedTokenIds.length === promptTokenIds.length &&
						safeCurrentPosition(backend) === promptTokenIds.length
					) {
						retryAnchor = { tokenizer, position: promptTokenIds.length, nextToken: pre.nextToken };
					}
					if (
						!isEphemeral &&
						turnState.stopReason === "length" && !params.signal.aborted &&
						emittedCount === fedCount + 1 &&
						committedTokenIds.slice(phaseKvStart).every((id, i) => id === generatedTokenIds[phaseOutputStart + i])
					) {
						unfedTokenId = generatedTokenIds.at(-1);
					}

					const decodeTokens = Math.max(0, generatedTokenIds.length - 1);
					const tokPerSec = decodeMs > 0 && decodeTokens > 0 ? (decodeTokens * 1000) / decodeMs : 0;
					if (!isGuestTurn) {
						lastTtftMs = ttftMs;
						lastDecodeGpuMs = decodeGpuMs;
						lastDraftStats = draftStats;
						if (tokPerSec > 0) lastTokPerSec = tokPerSec;
						lastError = undefined;
					}

					if (isGuestTurn && guestCtl?.signal.aborted && !callerSignal.aborted) {
						throw new VolunteerPreemptedError(
							`Volunteer preempted (${activeGuestPreemptReason || "local_user"})`,
							"preempted",
						);
					}

					if (!isEphemeral && turnState.stopReason !== "aborted" && !params.signal.aborted && backend.persistPrefixes) {
						const releaseAfterPersist = release;
						release = () => {};
						schedulePersist(backend, committedTokenIds.slice(), releaseAfterPersist);
					}

					const finishReason: "stop" | "tool_calls" | "length" =
						emittedToolCalls.length > 0 && (turnState.stopReason === "eos" || turnState.stopReason === "stop_seq")
							? "tool_calls"
							: turnState.stopReason === "length"
								? "length"
								: "stop";

					return {
						content: contentAcc,
						reasoningContent: reasoningAcc,
						toolCalls: emittedToolCalls,
						promptTokens: promptTokenIds.length,
						completionTokens: generatedTokenIds.length,
						reasoningTokens: reasoningTokensBefore + parser.reasoningTokens,
						reusedKvTokens: prefixMatch,
						unchangedPrefixTokens: Math.max(prefixMatch, Math.min(heldPrefixTokens, promptTokenIds.length)),
						prefixSource: turnPrefixSource,
						finishReason,
						aborted: turnState.stopReason === "aborted" || params.signal.aborted,
						tokPerSec,
						ttftMs,
						decodeGpuMs,
						draftStats,
						backendMode,
						effectiveSpecMode,
						effectiveSpecWidth,
						maxSpecWidth: backendMaxSpecWidth,
						effectiveDecodePipelined,
						...(params.includeTokenIds ? { completionTokenIds: generatedTokenIds.slice() } : {}),
						...(loopBreak ? { loopBreak } : {}),
					};
				} catch (err) {
					const isDeviceLoss =
						isWebGpuBufferOrDeviceError(err) || safeIsDeviceLost(attemptRuntime);
					const isGuestPreempted =
						!isDeviceLoss && isGuestTurn && Boolean(guestCtl?.signal.aborted && !callerSignal.aborted);
					const isAbort = !isDeviceLoss && !isGuestPreempted && isClientAbortError(err, params.signal);
					if (isDeviceLoss) {
						const errMsg = err instanceof Error ? err.message : String(err);
						discardRuntime();
						try {
							runtime.invalidate?.(errMsg, attemptRuntime);
						} catch {
							// Best-effort teardown of dead GPU device.
						}
						if (attempt === 0 && !isGuestTurn && !emittedAnyOutput && !params.signal.aborted && typeof runtime.invalidate === "function") {
							// Transparently recover once from transient WebGPU device loss (e.g. Metal watchdog/contention)
							// before any tokens were streamed to the caller.
							continue;
						}
						if (!isGuestTurn) lastError = errMsg;
						throw isWebGpuBufferOrDeviceError(err) ? err : new Error("WebGPU device lost", { cause: err });
					}
					if (isGuestPreempted) {
						resetKv();
						throw err instanceof VolunteerPreemptedError
							? err
							: new VolunteerPreemptedError(
									`Volunteer preempted (${activeGuestPreemptReason || "local_user"})`,
									"preempted",
								);
					}
					// Rewind a cancelled turn to the last completed checkpoint before the next request.
					// An interrupted prefill still publishes that checkpoint before the slot is released.
					// A cancelled decode does not start the normal prefix write, so the next chat is not queued behind it.
					if (isEphemeral) {
						resetKv();
					} else if (kvDirty) {
						const known = committedTokenIds.concat(pendingTokens);
						const backend = loadedRuntime?.backend;
						const kept = isAbort && backend ? await rewindBackend(backend, known.length) : 0;
						if (backend && isValidRewind(backend, kept, known.length)) {
							setCommittedTokens(known.slice(0, kept));
							// A stopped expert upload can throw before decode reports any fed tokens.
							// Only the exact prompt checkpoint has the original next-token prediction.
							if (
								interruptedDecode?.position === kept && kept === known.length &&
								params.signal.aborted && Object.is(err, params.signal.reason) &&
								backend === attemptRuntime?.backend && safeCurrentPosition(backend) === kept
							) retryAnchor = interruptedDecode;
							if (!initialPrefillDone && backend.persistPrefixes) {
								const releaseAfterPersist = release;
								release = () => {};
								await schedulePersist(backend, committedTokenIds.slice(), releaseAfterPersist, true);
							}
						} else resetKv();
					} else if (loadedRuntime?.backend.currentPosition) {
						const curPos = safeCurrentPosition(loadedRuntime.backend);
						if (curPos === undefined || curPos !== committedTokenIds.length) {
							resetKv();
						}
					}
					if (!isAbort && !isGuestTurn && !(err instanceof ContextLengthError) && !(err instanceof InvalidRequestParamError)) {
						lastError = err instanceof Error ? err.message : String(err);
						if (!kvDirty) resetKv();
					}
					throw err;
				}
			}
		} finally {
			// Ephemeral turns MUST wipe GPU/CPU KV cache synchronously on exit or abort so zero
			// prompt or completion tokens leak across guests or back into the volunteer's local session.
			if (isEphemeral) {
				resetKv();
			}
			if (isGuestTurn) {
				if (activeGuestAbort === guestCtl) activeGuestAbort = null;
				guestSignalCleanup?.();
				guestActiveRequests = Math.max(0, guestActiveRequests - 1);
			} else {
				activeRequests = Math.max(0, activeRequests - 1);
				activeRequestSource = null;
				activeRequestPriority = null;
			}
			release();
		}
	}

	async function handleChatCompletions(request: Request): Promise<Response> {
		const bodyRes = await readJsonObjectBody(request, maxBodyBytes, `Request body exceeds ${maxBodyBytes} bytes`);
		if (!bodyRes.ok) return bodyRes.response;
		const reqBody = bodyRes.value as OpenAIChatCompletionRequest;

		let messages: InklingChatMessage[];
		let tools: InklingToolDefinition[] | undefined;
		let stopSequences: string[];
		let generationPrefix: string | undefined;
		let suppressToolCalls = false;
		let reasoningEffort: InklingReasoningEffort | number;
		let maxNewTokens: number;
		let sampling: InklingSampling | null;
		let specWidth: number | undefined;
		let decodePipelined: boolean | undefined;
		let includeTokenIds: boolean;
		await ensurePowerStateReady();
		if (request.signal.aborted) {
			return turnErrorResponse(new DOMException("Aborted", "AbortError"), request.signal);
		}
		const powerPolicy = resolveCurrentPowerPolicy();
		const explicitEffort = reqBody.reasoning_effort !== undefined && reqBody.reasoning_effort !== null;
		const turnDefaultEffort = explicitEffort
			? defaultEffort
			: capDefaultReasoningEffort(defaultEffort, powerPolicy.defaultReasoningEffortCap);
		try {
			messages = normalizeMessages(reqBody.messages);
			const toolChoice = applyToolChoice(reqBody.tool_choice, normalizeTools(reqBody.tools));
			tools = toolChoice.tools;
			generationPrefix = toolChoice.generationPrefix;
			suppressToolCalls = toolChoice.suppressToolCalls === true;
			stopSequences = normalizeStopSequences(reqBody.stop);
			reasoningEffort = normalizeReasoningEffort(reqBody.reasoning_effort, turnDefaultEffort);
			const rawMax = reqBody.max_completion_tokens ?? reqBody.max_tokens;
			maxNewTokens = normalizeMaxTokens(rawMax, currentDefaultMaxTokens(), currentContextWindow());
			sampling = resolveSampling(reqBody.temperature, reqBody.seed);
			specWidth = normalizeSpecWidth(reqBody.spec_width);
			decodePipelined = normalizeDecodePipelined(reqBody.decode_pipelined);
			includeTokenIds = normalizeOptionalBoolean(reqBody.include_token_ids, "include_token_ids");
		} catch (err) {
			return errorResponse(400, err instanceof Error ? err.message : String(err));
		}

		const stream = reqBody.stream === true;
		const includeUsage = isPlainObject(reqBody.stream_options) && reqBody.stream_options.include_usage === true;
		const requestedModel = typeof reqBody.model === "string" && reqBody.model.trim() ? reqBody.model.trim() : modelId;
		const completionId = makeCompletionId(opts.idFactory);
		const created = Math.floor(Date.now() / 1000);
		const requestPriority = parseRequestPriority(request);
		const requestEphemeral = parseRequestEphemeral(request, requestPriority);
		const requestSource = parseRequestSource(request);

		if (requestPriority !== "guest" && isBackgroundTitleRequest(messages, suppressToolCalls ? undefined : tools)) {
			await waitForToolLoopPause(request.signal);
			if (request.signal.aborted) {
				return turnErrorResponse(new DOMException("Aborted", "AbortError"), request.signal);
			}
		}
		const finishToolTurn = requestPriority !== "guest" && !suppressToolCalls && tools && tools.length > 0 ? beginToolTurn() : null;

		if (!stream) {
			const { signal, cleanup } = combineSignals(request.signal);
			let calledTools = false;
			try {
				const turn = await executeTurn({
					messages,
					workloadKey: requestWorkload(messages, reqBody.prompt_cache_key),
					tools,
					reasoningEffort,
					maxNewTokens,
					stopSequences,
					generationPrefix,
					suppressToolCalls,
					allowEditRetry: reqBody.tool_choice == null || reqBody.tool_choice === "auto",
					powerPolicy,
					sampling,
					timeDraftGpu: reqBody.time_draft_gpu === true,
					...(specWidth !== undefined ? { specWidth } : {}),
					...(decodePipelined !== undefined ? { decodePipelined } : {}),
					...(includeTokenIds ? { includeTokenIds: true } : {}),
					priority: requestPriority,
					ephemeral: requestEphemeral,
					requestSource,
					signal,
				});
				if (turn.aborted) throw new DOMException("Aborted", "AbortError");
				calledTools = !signal.aborted && turn.finishReason === "tool_calls";
				const assistantMsg: Record<string, unknown> = {
					role: "assistant",
					content: turn.content.length > 0 || turn.toolCalls.length === 0 ? turn.content : null,
				};
				if (turn.reasoningContent.length > 0) assistantMsg.reasoning_content = turn.reasoningContent;
				if (turn.toolCalls.length > 0) assistantMsg.tool_calls = turn.toolCalls;

				return jsonResponse(
					{
						id: completionId,
						object: "chat.completion",
						created,
						model: requestedModel,
						choices: [
							{
								index: 0,
								message: assistantMsg,
								finish_reason: turn.finishReason,
							},
						],
					usage: completionUsage(turn),
					},
					200,
					{
						"x-inkling-reasoning-effort": String(reasoningEffort),
						"x-inkling-max-tokens": String(maxNewTokens),
						"x-inkling-power-profile": powerPolicy.profile,
						"x-inkling-backend-mode": turn.backendMode,
						"x-inkling-spec-mode": turn.effectiveSpecMode,
						"x-inkling-spec-width": String(turn.effectiveSpecWidth),
						"x-inkling-decode-pipelined": String(turn.effectiveDecodePipelined),
						"x-inkling-prompt-tokens": String(turn.promptTokens),
						"x-inkling-cached-tokens": String(turn.reusedKvTokens),
						"x-inkling-unchanged-prefix-tokens": String(turn.unchangedPrefixTokens),
						...(requestEphemeral ? { "x-inkling-ephemeral": "1" } : {}),
						"x-inkling-prefix-source": turn.prefixSource,
						...(lastKvMissReason && !requestEphemeral ? { "x-inkling-kv-status": lastKvMissReason } : {}),
					},
				);
			} catch (err) {
				return turnErrorResponse(err, signal);
			} finally {
				finishToolTurn?.(calledTools);
				cleanup();
			}
		}

		// Streaming SSE (`text/event-stream`)
		const streamAbort = new AbortController();
		const { signal, cleanup } = combineSignals(request.signal, streamAbort.signal);
		const preparation: { complete: boolean; meta?: PreparedTurnMeta; error?: unknown } = { complete: false };
		let resolvePrepared!: () => void;
		const whenPrepared = new Promise<void>((resolve) => { resolvePrepared = resolve; });
		let calledTools = false;
		let keepaliveTimer: ReturnType<typeof setInterval> | null = null;
		const stopKeepalive = () => {
			signal.removeEventListener("abort", stopKeepalive);
			if (keepaliveTimer !== null) {
				clearInterval(keepaliveTimer);
				keepaliveTimer = null;
			}
		};

		const sseStream = new ReadableStream<Uint8Array>({
			start(controller) {
				let closed = false;
				let sentSinceKeepalive = false;
				const enqueueSafe = (bytes: Uint8Array, isKeepalive = false) => {
					if (closed || signal.aborted) return;
					try {
						controller.enqueue(bytes);
						if (!isKeepalive) sentSinceKeepalive = true;
					} catch {
						closed = true;
						stopKeepalive();
						streamAbort.abort();
					}
				};
				const closeSafe = () => {
					stopKeepalive();
					if (closed) return;
					closed = true;
					try {
						controller.close();
					} catch {
						// Already closed or cancelled by consumer.
					}
				};
				const startKeepalive = () => {
					if (sseKeepaliveMs <= 0 || keepaliveTimer !== null || closed || signal.aborted) return;
					sentSinceKeepalive = false;
					signal.addEventListener("abort", stopKeepalive, { once: true });
					keepaliveTimer = setInterval(() => {
						if (closed || signal.aborted) {
							stopKeepalive();
							return;
						}
						if (sentSinceKeepalive) {
							sentSinceKeepalive = false;
							return;
						}
						enqueueSafe(SSE_KEEPALIVE_FRAME, true);
					}, sseKeepaliveMs);
				};

				const emitChunk = (delta: Record<string, unknown>, finishReason: string | null = null) => {
					enqueueSafe(
						toSseFrame({
							id: completionId,
							object: "chat.completion.chunk",
							created,
							model: requestedModel,
							choices: [{ index: 0, delta, finish_reason: finishReason }],
						}),
					);
				};

				// Initial assistant role chunk (standard OpenAI SSE contract)
				emitChunk({ role: "assistant", content: "" }, null);

				void executeTurn({
					messages,
					workloadKey: requestWorkload(messages, reqBody.prompt_cache_key),
					tools,
					reasoningEffort,
					maxNewTokens,
					stopSequences,
					generationPrefix,
					suppressToolCalls,
					allowEditRetry: reqBody.tool_choice == null || reqBody.tool_choice === "auto",
					powerPolicy,
					sampling,
					timeDraftGpu: reqBody.time_draft_gpu === true,
					...(specWidth !== undefined ? { specWidth } : {}),
					...(decodePipelined !== undefined ? { decodePipelined } : {}),
					...(includeTokenIds ? { includeTokenIds: true } : {}),
					priority: requestPriority,
					ephemeral: requestEphemeral,
					requestSource,
					signal,
					onPrepared: (meta) => {
						preparation.complete = true;
						preparation.meta = meta;
						resolvePrepared();
						// Send SSE comment heartbeats (`: ping`) while long cold prefills run so Bun/HTTP
						// clients do not drop idle connections before the first generated token (#11732).
						startKeepalive();
					},
					onReasoningDelta: (text) => emitChunk({ reasoning_content: text }, null),
					onContentDelta: (text) => emitChunk({ content: text }, null),
					onToolCall: (tc, idx) => {
						// Standard two-step OpenAI streaming delta: header (id/type/name) + JSON arguments chunk.
						emitChunk(
							{
								tool_calls: [
									{
										index: idx,
										id: tc.id,
										type: "function",
										function: { name: tc.function.name, arguments: "" },
									},
								],
							},
							null,
						);
						emitChunk(
							{
								tool_calls: [
									{
										index: idx,
										function: { arguments: tc.function.arguments },
									},
								],
							},
							null,
						);
					},
				})
					.then((turn) => {
						calledTools = !turn.aborted && !signal.aborted && turn.finishReason === "tool_calls";
						if (!turn.aborted && !signal.aborted) {
							emitChunk({}, turn.finishReason);
							if (includeUsage) {
								enqueueSafe(
									toSseFrame({
										id: completionId,
										object: "chat.completion.chunk",
										created,
										model: requestedModel,
										choices: [],
										usage: completionUsage(turn),
									}),
								);
							}
							enqueueSafe(TEXT_ENCODER.encode("data: [DONE]\n\n"));
						}
					})
					.catch((err) => {
						if (!preparation.complete) {
							preparation.error = err;
							resolvePrepared();
							return;
						}
						if (err instanceof VolunteerPreemptedError) {
							enqueueSafe(
								toSseFrame({
									error: {
										message: err.message,
										type: err.code,
										code: err.code,
									},
								}),
							);
							return;
						}
						if (!isClientAbortError(err, signal)) {
							enqueueSafe(
								toSseFrame({
									error: {
										message: err instanceof Error ? err.message : String(err),
										type: "server_error",
										code: isWebGpuBufferOrDeviceError(err) ? "gpu_device_lost" : "internal_error",
									},
								}),
							);
						}
					})
					.finally(() => {
						finishToolTurn?.(calledTools);
						cleanup();
						closeSafe();
					});
			},
			cancel() {
				stopKeepalive();
				streamAbort.abort();
				cleanup();
			},
		});

		// Keep lazy loading inside the FIFO slot, but do not send SSE headers until the
		// token budget is known. A context error must reach harnesses as an HTTP 400.
		await whenPrepared;
		if (!preparation.complete || signal.aborted) {
			const err = !preparation.complete ? preparation.error : new DOMException("Aborted", "AbortError");
			const response = turnErrorResponse(err, signal);
			await sseStream.cancel().catch(() => {});
			return response;
		}

		return new Response(sseStream, {
			status: 200,
			headers: {
				...CORS_HEADERS,
				"content-type": "text/event-stream; charset=utf-8",
				"cache-control": "no-cache, no-transform",
				connection: "keep-alive",
				"x-inkling-reasoning-effort": String(reasoningEffort),
				"x-inkling-max-tokens": String(maxNewTokens),
				"x-inkling-power-profile": powerPolicy.profile,
				...(requestEphemeral ? { "x-inkling-ephemeral": "1" } : {}),
				...(preparation.meta
					? {
						"x-inkling-backend-mode": preparation.meta.backendMode,
						"x-inkling-spec-mode": preparation.meta.effectiveSpecMode,
						"x-inkling-spec-width": String(preparation.meta.effectiveSpecWidth),
						"x-inkling-decode-pipelined": String(preparation.meta.effectiveDecodePipelined),
					}
					: {}),
			},
		});
	}

	async function runWarmPrefix(
		seq: number,
		mode: string,
		messages: InklingChatMessage[],
		tools: InklingToolDefinition[] | undefined,
		reasoningEffort: InklingReasoningEffort | number,
		generationPrefix: string | undefined,
	): Promise<void> {
		if (activeRequests > 0 || guestActiveRequests > 0) {
			setWarmStatus({ state: "skipped_busy", mode, seq, doneTokens: 0, totalTokens: 0, reusedTokens: 0, elapsedMs: 0 });
			return;
		}
		activeWarmAbort?.abort();
		const warmCtl = new AbortController();
		activeWarmAbort = warmCtl;
		const t0 = nowMs(opts.now);
		setWarmStatus({ state: "warming", mode, seq, doneTokens: 0, totalTokens: 0, reusedTokens: 0, elapsedMs: 0 });
		let release: (() => void) | null = null;
		let kvDirty = false;
		let pendingTokens: number[] = [];
		let attemptRuntime: InklingLoadedRuntime | undefined;
		try {
			release = await acquireTurnSlot(warmCtl.signal);
			if (activeRequests > 0 || guestActiveRequests > 0 || warmCtl.signal.aborted) {
				setWarmStatus({ state: activeRequests > 0 || guestActiveRequests > 0 ? "skipped_busy" : "aborted", mode, seq, doneTokens: 0, totalTokens: 0, reusedTokens: 0, elapsedMs: Math.round(nowMs(opts.now) - t0) });
				return;
			}
			const rt = await runtime.ensureReady(warmCtl.signal);
			attemptRuntime = rt;
			if (warmCtl.signal.aborted) {
				setWarmStatus({ state: "aborted", mode, seq, doneTokens: 0, totalTokens: 0, reusedTokens: 0, elapsedMs: Math.round(nowMs(opts.now) - t0) });
				return;
			}
			if (loadedRuntime && rt.backend !== loadedRuntime.backend) {
				const ownsWarm = activeWarmAbort === warmCtl;
				if (ownsWarm) activeWarmAbort = null;
				discardRuntime();
				if (ownsWarm) activeWarmAbort = warmCtl;
			}
			loadedRuntime = rt;
			const { tokenizer, backend } = rt;
			if (resetRequiredBackend === backend) resetBackendOrThrow(backend);
			const promptText = formatInklingChatPrompt(messages, {
				tools,
				reasoningEffort,
				generationPrefix,
				markers: inklingMarkers(tokenizer),
			});
			const fullIds = tokenizer.encode(promptText);
			const userStart = tokenizer.encode(INKLING_SPECIAL_TOKENS.messageUser);
			const preambleEnd = userStart.length === 1 ? fullIds.indexOf(userStart[0]!) : -1;
			if (preambleEnd < MIN_STORED_BRANCH_GAP) {
				setWarmStatus({ state: "ready", mode, seq, doneTokens: 0, totalTokens: 0, reusedTokens: 0, elapsedMs: Math.round(nowMs(opts.now) - t0) });
				return;
			}
			// Keep the leading `<|message_user|>` token in GPU KV so `preambleEnd` is strictly `< warmIds.length`
			// and Turn 1 immediately matches the full system prompt + `<fx-turn-context>` + `<|message_user|>`.
			const warmIds = fullIds.slice(0, Math.min(fullIds.length - 1, preambleEnd + 1));
			if (warmIds.length < MIN_STORED_BRANCH_GAP) {
				setWarmStatus({ state: "ready", mode, seq, doneTokens: 0, totalTokens: 0, reusedTokens: 0, elapsedMs: Math.round(nowMs(opts.now) - t0) });
				return;
			}
			const activeContextWindow = currentContextWindow();
			if (warmIds.length >= activeContextWindow) {
				setWarmStatus({
					state: "error",
					mode,
					seq,
					doneTokens: committedTokenIds.length,
					totalTokens: warmIds.length,
					reusedTokens: 0,
					elapsedMs: Math.round(nowMs(opts.now) - t0),
					error: `Warm prefix (${warmIds.length} tokens) exceeds context window (${activeContextWindow} tokens)`,
				});
				return;
			}
			// Already hot in GPU KV? Zero work!
			if (committedTokenIds.length >= warmIds.length && sharedLength(committedTokenIds, warmIds) === warmIds.length) {
				setWarmStatus({
					state: "ready",
					mode,
					seq,
					doneTokens: warmIds.length,
					totalTokens: warmIds.length,
					reusedTokens: warmIds.length,
					elapsedMs: Math.round(nowMs(opts.now) - t0),
				});
				return;
			}
			let prefixMatch = Math.min(sharedLength(committedTokenIds, warmIds), warmIds.length - 1);
			if (committedTokenIds.length - prefixMatch >= MIN_PARKED_TOKENS) {
				await parkChat(backend, tokenizer, activeWorkload, true);
				warmCtl.signal.throwIfAborted();
			}
			unfedTokenId = undefined;
			if (prefixMatch < committedTokenIds.length) {
				const kept = await rewindBackend(backend, prefixMatch, true);
				if (isValidRewind(backend, kept, prefixMatch)) {
					setCommittedTokens(committedTokenIds.slice(0, kept));
					prefixMatch = kept;
				} else {
					resetBackendOrThrow(backend);
					setCommittedTokens([]);
					prefixMatch = 0;
				}
				warmCtl.signal.throwIfAborted();
			}
			if (committedTokenIds.length === 0) {
				const warmCuts = computeCanonicalPrefixCuts(promptText, warmIds, tokenizer);
				const { restored } = await restoreBackendPrefix(backend, warmIds, warmCtl.signal, undefined, {
					candidateLengths: warmCuts,
				});
				if (restored > 0) {
					setCommittedTokens(warmIds.slice(0, restored));
					prefixMatch = restored;
				}
			}
			warmCtl.signal.throwIfAborted();
			const deltaTokens = warmIds.slice(prefixMatch);
			// Choose ONE durable branch checkpoint before `operating_system:` / `date_utc:` so the OPFS entry
			// survives daily UTC date flips AND future guest kernel upgrades while still restoring 99%+ of tokens.
			const userIdxText = promptText.indexOf(INKLING_SPECIAL_TOKENS.messageUser);
			const preambleText = userIdxText > 0 ? promptText.slice(0, userIdxText) : promptText;
			let stableCutPos = preambleEnd;
			const osIdx = preambleText.indexOf("\noperating_system:");
			const dateIdx = preambleText.indexOf("\ndate_utc:");
			const stableCharIdx = osIdx > 0 ? osIdx : dateIdx > 0 ? dateIdx : -1;
			if (stableCharIdx > 0) {
				const candidate = sharedLength(tokenizer.encode(preambleText.slice(0, stableCharIdx)), warmIds);
				if (candidate >= MIN_STORED_BRANCH_GAP && candidate < warmIds.length) {
					stableCutPos = candidate;
				}
			}
			const checkpointAt: number[] | undefined =
				stableCutPos >= prefixMatch + MIN_STORED_BRANCH_GAP && stableCutPos < warmIds.length
					? [stableCutPos]
					: undefined;
			setWarmStatus({
				state: "warming",
				mode,
				seq,
				doneTokens: prefixMatch,
				totalTokens: warmIds.length,
				reusedTokens: prefixMatch,
				elapsedMs: Math.round(nowMs(opts.now) - t0),
			});
			if (deltaTokens.length > 0) {
				const warmPowerPolicy = resolveCurrentPowerPolicy();
				const warmPacing: InklingGpuPacing | undefined = hasActiveGpuPacing(warmPowerPolicy)
					? {
							decodeBurstTokens: warmPowerPolicy.decodeBurstTokens,
							decodeBurstGapMs: warmPowerPolicy.decodeBurstGapMs,
							maxPrefillChunkTokens: warmPowerPolicy.maxPrefillChunkTokens,
							prefillChunkGapMs: warmPowerPolicy.prefillChunkGapMs,
							...(warmPowerPolicy.sleep ? { sleep: warmPowerPolicy.sleep } : {}),
						}
					: undefined;
				prefillMode = "warming";
				prefillDoneTokens = prefixMatch;
				prefillTotalTokens = warmIds.length;
				emitStatusChange();
				kvDirty = true;
				pendingTokens = deltaTokens;
				await backend.prefillDelta(deltaTokens, {
					signal: warmCtl.signal,
					...(checkpointAt ? { checkpointAt } : {}),
					...(warmPacing ? { pacing: warmPacing } : {}),
					onProgress: (done: number) => {
						const cur = prefixMatch + done;
						prefillDoneTokens = cur;
						prefillTotalTokens = warmIds.length;
						setWarmStatus({
							state: "warming",
							mode,
							seq,
							doneTokens: cur,
							totalTokens: warmIds.length,
							reusedTokens: prefixMatch,
							elapsedMs: Math.round(nowMs(opts.now) - t0),
						});
						emitStatusChange();
					},
				});
				appendAll(committedTokenIds, deltaTokens);
				pendingTokens = [];
				kvDirty = false;
				lastReusedKvTokens = prefixMatch;
			}
			setWarmStatus({
				state: "ready",
				mode,
				seq,
				doneTokens: warmIds.length,
				totalTokens: warmIds.length,
				reusedTokens: prefixMatch,
				elapsedMs: Math.round(nowMs(opts.now) - t0),
			});
			if (
				checkpointAt &&
				checkpointAt.length > 0 &&
				backend.persistPrefixes &&
				release &&
				!warmCtl.signal.aborted &&
				activeRequests === 0 &&
				guestActiveRequests === 0 &&
				queuedTurnCount() === 0
			) {
				const releaseAfterPersist = release;
				release = null;
				schedulePersist(backend, committedTokenIds.slice(), releaseAfterPersist);
			}
		} catch (err) {
			const isDeviceLoss =
				isWebGpuBufferOrDeviceError(err) || safeIsDeviceLost(attemptRuntime);
			const isAbort = !isDeviceLoss && isClientAbortError(err, warmCtl.signal);
			if (isDeviceLoss) {
				const errMsg = err instanceof Error ? err.message : String(err);
				if (activeWarmAbort === warmCtl) activeWarmAbort = null;
				discardRuntime();
				try {
					runtime.invalidate?.(errMsg, attemptRuntime);
				} catch {
					// Best-effort teardown of dead GPU device.
				}
				lastError = errMsg;
			} else if (kvDirty) {
				const known = committedTokenIds.concat(pendingTokens);
				const backend = loadedRuntime?.backend;
				const kept = isAbort && backend ? await rewindBackend(backend, known.length) : 0;
				if (backend && isValidRewind(backend, kept, known.length)) {
					setCommittedTokens(known.slice(0, kept));
				} else {
					resetKv();
				}
			} else if (loadedRuntime?.backend.currentPosition) {
				const curPos = safeCurrentPosition(loadedRuntime.backend);
				if (curPos === undefined || curPos !== committedTokenIds.length) {
					resetKv();
				}
			}
			setWarmStatus({
				state: isAbort ? "aborted" : "error",
				mode,
				seq,
				doneTokens: committedTokenIds.length,
				totalTokens: warmStatusByMode.get(mode)?.totalTokens ?? warmStatus.totalTokens,
				reusedTokens: warmStatusByMode.get(mode)?.reusedTokens ?? warmStatus.reusedTokens,
				elapsedMs: Math.round(nowMs(opts.now) - t0),
				...(isAbort ? {} : { error: err instanceof Error ? err.message : String(err) }),
			});
		} finally {
			if (activeWarmAbort === warmCtl) activeWarmAbort = null;
			if (prefillMode === "warming") {
				prefillMode = null;
				prefillDoneTokens = 0;
				prefillTotalTokens = 0;
				emitStatusChange();
			}
			release?.();
		}
	}

	const normalizeWarmMode = (raw: string): string =>
		raw.trim().toLowerCase().replace(/[^a-z0-9_-]/g, "").slice(0, 24) || "default";

	async function handleWarmPrefix(request: Request): Promise<Response> {
		const bodyRes = await readJsonObjectBody(request, maxBodyBytes, `Request body exceeds ${maxBodyBytes} bytes`);
		if (!bodyRes.ok) return bodyRes.response;
		const reqBody = bodyRes.value as OpenAIChatCompletionRequest;
		await ensurePowerStateReady();
		if (request.signal.aborted) {
			return turnErrorResponse(new DOMException("Aborted", "AbortError"), request.signal);
		}
		const powerPolicy = resolveCurrentPowerPolicy();
		const explicitEffort = reqBody.reasoning_effort !== undefined && reqBody.reasoning_effort !== null;
		const turnDefaultEffort = explicitEffort
			? defaultEffort
			: capDefaultReasoningEffort(defaultEffort, powerPolicy.defaultReasoningEffortCap);
		let messages: InklingChatMessage[];
		let tools: InklingToolDefinition[] | undefined;
		let generationPrefix: string | undefined;
		let reasoningEffort: InklingReasoningEffort | number;
		try {
			messages = normalizeMessages(reqBody.messages);
			const toolChoice = applyToolChoice(reqBody.tool_choice, normalizeTools(reqBody.tools));
			tools = toolChoice.tools;
			generationPrefix = toolChoice.generationPrefix;
			reasoningEffort = normalizeReasoningEffort(reqBody.reasoning_effort, turnDefaultEffort);
		} catch (err) {
			return errorResponse(400, err instanceof Error ? err.message : String(err));
		}
		let warmMode = "default";
		try {
			const u = new URL(request.url, "http://inkling.local");
			const rawMode = (u.searchParams.get("mode") || request.headers.get("x-inkling-mode") || "").trim();
			if (rawMode) warmMode = normalizeWarmMode(rawMode);
		} catch {
			// keep default
		}
		const mySeq = ++warmSeq;
		void runWarmPrefix(mySeq, warmMode, messages, tools, reasoningEffort, generationPrefix);
		const requestedModel = typeof reqBody.model === "string" && reqBody.model.trim() ? reqBody.model.trim() : modelId;
		const completionId = makeCompletionId(opts.idFactory);
		const created = Math.floor(Date.now() / 1000);
		if (reqBody.stream === true) {
			const sse =
				`data: ${JSON.stringify({
					id: completionId,
					object: "chat.completion.chunk",
					created,
					model: requestedModel,
					choices: [{ index: 0, delta: { role: "assistant", content: "OK" }, finish_reason: null }],
				})}\n\n` +
				`data: ${JSON.stringify({
					id: completionId,
					object: "chat.completion.chunk",
					created,
					model: requestedModel,
					choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
				})}\n\n` +
				"data: [DONE]\n\n";
			return new Response(sse, {
				status: 200,
				headers: {
					...CORS_HEADERS,
					"content-type": "text/event-stream; charset=utf-8",
					"cache-control": "no-cache, no-transform",
					"x-inkling-warm-seq": String(mySeq),
				},
			});
		}
		return jsonResponse({
			id: completionId,
			object: "chat.completion",
			created,
			model: requestedModel,
			choices: [{ index: 0, message: { role: "assistant", content: "OK" }, finish_reason: "stop" }],
			warm_seq: mySeq,
		});
	}

	async function handleRequest(request: Request): Promise<Response> {
		const method = request.method.toUpperCase();
		if (method === "OPTIONS") {
			return new Response(null, { status: 204, headers: CORS_HEADERS });
		}
		const url = new URL(request.url, "http://inkling.local");
		const path = url.pathname.replace(/\/+$/, "") || "/";

		if (path === "/health" || path === "/v1/health") {
			if (method !== "GET") return errorResponse(405, "Method not allowed");
			const st = getStatus();
			return jsonResponse({ ok: st.phase !== "error", status: st.phase, ready: st.ready, model: st.modelId });
		}

		if (path === "/v1/status" || path === "/status") {
			if (method !== "GET") return errorResponse(405, "Method not allowed");
			return jsonResponse(getStatus());
		}

		if (path === "/v1/power" || path === "/power") {
			if (method === "GET") {
				await ensurePowerStateReady();
				return jsonResponse({ ok: true, powerPolicy: getPowerPolicy() });
			}
			if (method === "POST") {
				const bodyRes = await readJsonObjectBody(request, 4096, "Power request body too large");
				if (!bodyRes.ok) return bodyRes.response;
				const nextMode = normalizeInklingPowerMode(bodyRes.value.mode);
				if (!nextMode) {
					return errorResponse(400, '`mode` must be "auto", "performance", or "battery-saver"');
				}
				setPowerMode(nextMode);
				await ensurePowerStateReady();
				return jsonResponse({ ok: true, powerPolicy: getPowerPolicy() });
			}
			return errorResponse(405, "Method not allowed");
		}

		if (path === "/v1/models") {
			if (method !== "GET") return errorResponse(405, "Method not allowed");
			return jsonResponse({ object: "list", data: [modelDescriptor()] });
		}

		if (path.startsWith("/v1/models/")) {
			if (method !== "GET") return errorResponse(405, "Method not allowed");
			let id: string;
			try {
				id = decodeURIComponent(path.slice("/v1/models/".length));
			} catch {
				return errorResponse(400, "Invalid model ID encoding");
			}
			if (id !== modelId) return errorResponse(404, `Model "${id}" not found`, "invalid_request_error", "model_not_found");
			return jsonResponse(modelDescriptor());
		}

		if (path === "/v1/reset") {
			if (method !== "POST") return errorResponse(405, "Method not allowed");
			let keepParked = false;
			try {
				const u = new URL(request.url, "http://inkling.local");
				keepParked = u.searchParams.get("keep_parked") === "1" || u.searchParams.get("keep_parked") === "true";
			} catch { /* default false */ }
			if (request.signal.aborted) {
				return turnErrorResponse(new DOMException("Aborted", "AbortError"), request.signal);
			}
			if (activeWarmAbort) {
				activeWarmAbort.abort();
				activeWarmAbort = null;
			}
			let release: () => void;
			try {
				release = await acquireTurnSlot(request.signal);
			} catch (err) {
				return turnErrorResponse(err, request.signal);
			}
			try {
				if (keepParked) resetKv();
				else forgetChats();
				return jsonResponse({ ok: true, committedKvTokens: 0, keepParked });
			} finally {
				release();
			}
		}

		if (path === "/v1/warm-prefix/status" || path === "/warm-prefix/status") {
			if (method !== "GET") return errorResponse(405, "Method not allowed");
			let reqMode = "";
			try {
				const u = new URL(request.url, "http://inkling.local");
				const rawMode = (u.searchParams.get("mode") || request.headers.get("x-inkling-mode") || "").trim();
				if (rawMode) reqMode = normalizeWarmMode(rawMode);
			} catch { /* ignore */ }
			if (reqMode) {
				const modeEntry = warmStatusByMode.get(reqMode) ?? {
					state: "idle" as const,
					mode: reqMode,
					seq: 0,
					doneTokens: 0,
					totalTokens: 0,
					reusedTokens: 0,
					elapsedMs: 0,
				};
				return jsonResponse(modeEntry);
			}
			return jsonResponse({ ...warmStatus, modes: Object.fromEntries(warmStatusByMode.entries()) });
		}

		if (path === "/v1/warm-prefix/models") {
			if (method !== "GET") return errorResponse(405, "Method not allowed");
			return jsonResponse({ object: "list", data: [modelDescriptor()] });
		}

		if (
			path === "/v1/warm-prefix" ||
			path === "/v1/warm-prefix/chat/completions" ||
			path === "/warm-prefix/chat/completions"
		) {
			if (method !== "POST") return errorResponse(405, "Method not allowed");
			return await handleWarmPrefix(request);
		}

		if (path === "/v1/chat/completions" || path === "/chat/completions") {
			if (method !== "POST") return errorResponse(405, "Method not allowed");
			return await handleChatCompletions(request);
		}

		return errorResponse(404, `Unknown route: ${method} ${path}`, "invalid_request_error", "route_not_found");
	}

	const handler = Object.assign(
		(request: Request) => handleRequest(request),
		{
			fetch: handleRequest,
			getStatus,
			getPowerPolicy,
			setPowerMode,
			resetKv: forgetChats,
			preemptGuest,
			releaseRuntime: () => {
				if (openTurns > 0) return false;
				discardRuntime();
				stopBatteryMonitor();
				return true;
			},
		},
	);
	return handler;
}
