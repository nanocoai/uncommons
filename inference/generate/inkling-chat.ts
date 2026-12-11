// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Published Inkling 2 Mini Chat Protocol, Streaming Response Parser & Multi-Turn Browser Session.
//
// Exact parity with `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`:
//   - `chat_template.jinja` formatting (thinking effort levels, tool declarations/calls, roles)
//   - `tokenizer_config.json` special tokens (`199999..200057`) & `response_template` stream parser
//   - Multi-turn KV-reusing `InklingChatSession` supporting both single-step `InklingRealEngine`
//     and batched K=1..8 speculative target+drafter backends with live streaming deltas.

import type { InklingRealEngine } from "../runtime/inkling-real-engine.ts";
import type { InklingGpuPacing } from "../runtime/inkling-power-policy.ts";
import type { InklingSampling } from "../webgpu/inkling-sampling.ts";
import {
	InklingKvCheckpoints,
	prefillWithCheckpoints,
	type InklingKvCheckpointOptions,
	type InklingExportedState,
} from "../runtime/inkling-kv-checkpoints.ts";
import { InklingKvPersistence, type InklingKvPersistOptions, type InklingKvPrefixStore } from "../runtime/inkling-kv-store.ts";

// Hosts that load this module for the chat backends also get the persistent prefix store from it.
export { InklingKvPrefixStore, createOpfsKvStorage, createMemoryKvStorage, seedKvPrefixStore } from "../runtime/inkling-kv-store.ts";
import { ByteLevelBpeTokenizer, type HfTokenizerJson } from "./tokenizer.ts";

// ---------------------------------------------------------------------------
// Published Inkling 2 Mini Special Tokens (revision fcd43a4)
// ---------------------------------------------------------------------------

export const INKLING_SPECIAL_TOKENS = {
	unused: "<|unused|>",
	endOfText: "<|endoftext|>",
	messageUser: "<|message_user|>",
	messageModel: "<|message_model|>",
	messageSystem: "<|message_system|>",
	messageTool: "<|message_tool|>",
	contentText: "<|content_text|>",
	contentImage: "<|content_image|>",
	contentModelEndSampling: "<|content_model_end_sampling|>",
	contentThinking: "<|content_thinking|>",
	endMessage: "<|end_message|>",
	contentToolError: "<|content_tool_error|>",
	contentXml: "<|content_xml|>",
	beginOfText: "<|begin_of_text|>",
	unusedImagePlaceholder: "<|unused_200054|>",
	contentInvokeToolJson: "<|content_invoke_tool_json|>",
	contentInvokeToolText: "<|content_invoke_tool_text|>",
} as const;

export const INKLING_SPECIAL_IDS = {
	unused: 199998,
	endOfText: 199999,
	messageUser: 200000,
	messageModel: 200001,
	messageSystem: 200002,
	messageTool: 200003,
	contentText: 200004,
	contentImage: 200005,
	contentModelEndSampling: 200006,
	contentThinking: 200008,
	endMessage: 200010,
	contentToolError: 200022,
	contentXml: 200024,
	beginOfText: 200028,
	contentInvokeToolJson: 200049,
	unusedImagePlaceholder: 200054,
	contentInvokeToolText: 200057,
} as const;

export const INKLING_EOS_TOKEN_ID = INKLING_SPECIAL_IDS.contentModelEndSampling;
export const INKLING_PAD_TOKEN_ID = INKLING_SPECIAL_IDS.endOfText;

export const INKLING_EFFORT_MAP = {
	none: 0.0,
	minimal: 0.1,
	low: 0.2,
	medium: 0.7,
	high: 0.9,
	xhigh: 0.99,
	max: 0.99,
} as const;

export type InklingReasoningEffort = keyof typeof INKLING_EFFORT_MAP;

/**
 * True when `err` looks like a WebGPU `GPUBuffer.mapAsync()` or `GPUDevice` loss failure.
 * Per the W3C WebGPU spec, `GPUBuffer.mapAsync()` rejects with a `DOMException` whose `name` is
 * `"AbortError"` when the `GPUDevice` is lost or the buffer is unmapped/destroyed — callers must
 * NOT mistake that for a client-initiated `AbortSignal` cancellation.
 */
export function isWebGpuBufferOrDeviceError(err: unknown): boolean {
	if (err === null || typeof err !== "object") return false;
	const tag = Object.prototype.toString.call(err);
	const name = (err as { name?: unknown }).name;
	const ctorName = (err as { constructor?: { name?: unknown } }).constructor?.name;
	if (tag === "[object GPUOutOfMemoryError]" || name === "GPUOutOfMemoryError" || ctorName === "GPUOutOfMemoryError") {
		return true;
	}
	const msg = (err as { message?: unknown }).message;
	if (typeof msg !== "string" || !msg) return false;
	return /mapAsync|GPUBuffer|GPUDevice|Device was lost|Device is lost|Buffer was unmapped|WebGPU device lost|WebGPU out of memory/i.test(msg);
}

// ---------------------------------------------------------------------------
// Chat & Tool Types (OpenAI-compatible + Inkling reasoning_content)
// ---------------------------------------------------------------------------

export type InklingChatRole = "system" | "user" | "assistant" | "tool";

export interface InklingToolDefinition {
	type?: string;
	name?: string;
	description?: string;
	parameters?: Record<string, unknown>;
	function?: {
		name: string;
		description?: string;
		parameters?: Record<string, unknown>;
	};
}

export interface InklingToolCall {
	id?: string;
	type?: "function";
	function: {
		name: string;
		arguments: Record<string, unknown>;
	};
}

export type InklingContentPart =
	| string
	| {
			type?: string;
			text?: string;
			image_url?: unknown;
	  };

export interface InklingChatMessage {
	role: InklingChatRole;
	content?: string | InklingContentPart[] | null;
	name?: string;
	reasoning_content?: string;
	tool_calls?: InklingToolCall[];
	tool_call_id?: string;
}

export interface FormatInklingChatOptions {
	tools?: InklingToolDefinition[];
	/** Named preset (`none..max`) or numeric effort in `[0.0, 0.99]`. Defaults to `0.9` (`high`). */
	reasoningEffort?: InklingReasoningEffort | number;
	/** Prepend `<|begin_of_text|>` (id 200028). Defaults to `false` to match `chat_template.jinja` verbatim. */
	includeBeginOfText?: boolean;
	/** Optional prefix appended after the formatted turns (e.g. `<|message_model|><|content_text|>`). */
	generationPrefix?: string;
	/** The tokenizer's marker strings (`inklingMarkers(tokenizer)`): only these are made inert in supplied text. Default: every `<|word|>`. */
	markers?: ReadonlySet<string>;
}

// ---------------------------------------------------------------------------
// Canonical JSON & Official `chat_template.jinja` Formatter
// ---------------------------------------------------------------------------

function isPlainObject(v: unknown): v is Record<string, unknown> {
	return v !== null && typeof v === "object" && !Array.isArray(v);
}

/** Matches Python/Jinja `tojson(sort_keys=..., separators=(",", ":"))` with ASCII code-point key order. */
export function canonicalJson(value: unknown, sortKeys: boolean): string {
	if (value === null || value === undefined) return "null";
	if (typeof value === "boolean") return value ? "true" : "false";
	if (typeof value === "number") {
		if (!Number.isFinite(value)) throw new RangeError("Non-finite number in canonical JSON");
		return JSON.stringify(value);
	}
	if (typeof value === "string") return JSON.stringify(value);
	if (Array.isArray(value)) {
		return `[${value.map((item) => canonicalJson(item, sortKeys)).join(",")}]`;
	}
	if (typeof value === "object") {
		const obj = value as Record<string, unknown>;
		const keys = Object.keys(obj);
		if (sortKeys) keys.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
		const parts: string[] = [];
		for (const k of keys) {
			if (obj[k] === undefined) continue;
			parts.push(`${JSON.stringify(k)}:${canonicalJson(obj[k], sortKeys)}`);
		}
		return `{${parts.join(",")}}`;
	}
	throw new TypeError(`Unsupported JSON value type: ${typeof value}`);
}

const ROLE_TOKEN: Record<InklingChatRole, string> = {
	user: INKLING_SPECIAL_TOKENS.messageUser,
	assistant: INKLING_SPECIAL_TOKENS.messageModel,
	system: INKLING_SPECIAL_TOKENS.messageSystem,
	tool: INKLING_SPECIAL_TOKENS.messageTool,
};

/** Text from callers, tools or MCP servers never forms a protocol marker: `<|word|>` becomes `<\u2060|word|>`. */
const MARKER_RE = /<\|([A-Za-z0-9_]+)\|>/g;
function inertText(text: string, markers: ReadonlySet<string> | undefined): string {
	return text.includes("<|") ? text.replace(MARKER_RE, (m, word: string) => (markers && !markers.has(m) ? m : `<\u2060|${word}|>`)) : text;
}

/** Inert markers in model output turn back into the text the model was shown: `<\u2060|` becomes `<|`. */
const INERT_START = "<\u2060|";
function plainText(text: string): string {
	return text.includes(INERT_START) ? text.replaceAll(INERT_START, "<|") : text;
}

const markerSets = new WeakMap<ByteLevelBpeTokenizer, ReadonlySet<string>>();
/** The tokenizer's special-token strings, such as `<|message_system|>`. Other `<|word|>` text is already plain text. */
export function inklingMarkers(tokenizer: ByteLevelBpeTokenizer): ReadonlySet<string> {
	let markers = markerSets.get(tokenizer);
	if (!markers) {
		markers = new Set([...tokenizer.specialIds].map((id) => tokenizer.decode([id])));
		markerSets.set(tokenizer, markers);
	}
	return markers;
}

function emitThinkingEffort(reasoningEffort?: InklingReasoningEffort | number): string {
	const eff = reasoningEffort === undefined || reasoningEffort === null ? 0.9 : reasoningEffort;
	let num: number;
	if (typeof eff === "string") {
		const key = eff.trim() as InklingReasoningEffort;
		if (!Object.hasOwn(INKLING_EFFORT_MAP, key)) {
			throw new RangeError(`Unknown reasoning_effort: ${eff}`);
		}
		num = INKLING_EFFORT_MAP[key];
	} else {
		num = Number(eff);
	}
	if (!Number.isFinite(num) || num < 0.0 || num > 0.99) {
		throw new RangeError("reasoning_effort must be in [0.0, 0.99]");
	}
	const rendered = num === 0.0 ? "0" : String(num);
	return `${INKLING_SPECIAL_TOKENS.messageSystem}${INKLING_SPECIAL_TOKENS.contentText}Thinking effort level: ${rendered}${INKLING_SPECIAL_TOKENS.endMessage}`;
}

/**
 * Format chat messages and optional tool schemas with exact parity to Inkling 2 Mini's
 * published `chat_template.jinja`.
 */
export function formatInklingChatPrompt(
	messages: readonly InklingChatMessage[],
	opts: FormatInklingChatOptions = {},
): string {
	const inert = (text: string) => inertText(text, opts.markers);
	let out = opts.includeBeginOfText ? INKLING_SPECIAL_TOKENS.beginOfText : "";

	if (opts.tools && opts.tools.length > 0) {
		const specs = opts.tools.map((tool) => {
			const fn = tool.function ?? tool;
			if (typeof fn.name !== "string" || !fn.name) {
				throw new TypeError("Tool definition must have a non-empty string name");
			}
			return {
				description: fn.description ?? "",
				name: fn.name,
				parameters: fn.parameters ?? {},
				type: tool.type ?? "function",
			};
		});
		out += `${INKLING_SPECIAL_TOKENS.messageSystem}tool_declare${INKLING_SPECIAL_TOKENS.contentXml}`;
		out += inert(canonicalJson(specs, true));
		out += INKLING_SPECIAL_TOKENS.endMessage;
	}

	let effortEmitted = false;
	for (let msgIdx = 0; msgIdx < messages.length; msgIdx++) {
		const message = messages[msgIdx]!;
		if (!(message.role in ROLE_TOKEN)) {
			throw new RangeError(`Unknown message role: ${String(message.role)}`);
		}
		if (!effortEmitted && message.role !== "system") {
			out += emitThinkingEffort(opts.reasoningEffort);
			effortEmitted = true;
		}

		let rtok = ROLE_TOKEN[message.role];
		if (message.role === "tool") {
			if (message.name) {
				rtok += inert(message.name);
			} else if (message.tool_call_id) {
				// Match the nearest preceding assistant tool_call with this id (and stop on first match)
				// so repeated ids across turns or resumed sessions never concatenate multiple names or mutate earlier KV prefixes.
				let matchedName = "";
				for (let j = msgIdx - 1; j >= 0 && !matchedName; j--) {
					const prev = messages[j]!;
					if (prev.role === "assistant" && prev.tool_calls) {
						for (let k = prev.tool_calls.length - 1; k >= 0; k--) {
							const tc = prev.tool_calls[k]!;
							if (tc.id && tc.id === message.tool_call_id && tc.function?.name) {
								matchedName = tc.function.name;
								break;
							}
						}
					}
				}
				if (!matchedName) {
					for (let j = msgIdx + 1; j < messages.length && !matchedName; j++) {
						const next = messages[j]!;
						if (next.role === "assistant" && next.tool_calls) {
							for (const tc of next.tool_calls) {
								if (tc.id && tc.id === message.tool_call_id && tc.function?.name) {
									matchedName = tc.function.name;
									break;
								}
							}
						}
					}
				}
				if (matchedName) rtok += inert(matchedName);
			}
		} else if (message.role === "assistant" && message.name) {
			rtok += inert(message.name);
		}

		const hasToolCalls = !!(message.tool_calls && message.tool_calls.length > 0);
		const hasReasoning = !!(message.reasoning_content && message.reasoning_content.length > 0);

		if (message.role === "assistant" && hasReasoning) {
			out += `${rtok}${INKLING_SPECIAL_TOKENS.contentThinking}${inert(message.reasoning_content!)}${INKLING_SPECIAL_TOKENS.endMessage}`;
		}

		if (
			typeof message.content === "string" &&
			(message.content.length > 0 || !(message.role === "assistant" && (hasToolCalls || hasReasoning)))
		) {
			out += `${rtok}${INKLING_SPECIAL_TOKENS.contentText}${inert(message.content)}${INKLING_SPECIAL_TOKENS.endMessage}`;
		} else if (Array.isArray(message.content) && message.content.length > 0) {
			for (const part of message.content) {
				if (typeof part === "string") {
					out += `${rtok}${INKLING_SPECIAL_TOKENS.contentText}${inert(part)}${INKLING_SPECIAL_TOKENS.endMessage}`;
				} else if (part.type === undefined || part.type === "text" || part.type === "input_text") {
					const textPart = typeof part.text === "string" ? part.text : "";
					out += `${rtok}${INKLING_SPECIAL_TOKENS.contentText}${inert(textPart)}${INKLING_SPECIAL_TOKENS.endMessage}`;
				} else if (part.type === "image" || part.type === "input_image" || part.type === "image_url") {
					if (message.role !== "user" && message.role !== "tool") {
						throw new RangeError("Image content is only supported for user and tool messages");
					}
					out += `${rtok}${INKLING_SPECIAL_TOKENS.contentImage}${INKLING_SPECIAL_TOKENS.unusedImagePlaceholder}${INKLING_SPECIAL_TOKENS.endMessage}`;
				} else if (part.type === "audio" || part.type === "input_audio" || part.type === "audio_url") {
					throw new RangeError("Inkling 2 does not accept audio input");
				} else {
					throw new RangeError(`Unsupported content part type: ${part.type}`);
				}
			}
		}

		if (message.role === "assistant" && hasToolCalls) {
			for (const tc of message.tool_calls!) {
				const fn = tc.function;
				if (!fn || typeof fn.name !== "string") {
					throw new TypeError("tool call function name must be a string");
				}
				if (message.name && message.name !== fn.name) {
					throw new RangeError(`assistant name ${message.name} does not match its tool call ${fn.name}`);
				}
				const args = fn.arguments ?? {};
				if (typeof args === "string") {
					throw new TypeError("tool call arguments must be a parsed object, not a JSON string; canonicalize upstream");
				}
				if (!isPlainObject(args)) {
					throw new TypeError("tool call arguments must be an object");
				}
				out += `${INKLING_SPECIAL_TOKENS.messageModel}${inert(fn.name)}${INKLING_SPECIAL_TOKENS.contentInvokeToolJson}`;
				out += `{"name":${inert(canonicalJson(fn.name, true))},"args":{`;
				const sortedKeys = Object.keys(args)
					.filter((k) => args[k] !== undefined)
					.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
				for (let i = 0; i < sortedKeys.length; i++) {
					const k = sortedKeys[i]!;
					out += inert(`${JSON.stringify(k)}:${canonicalJson(args[k], false)}`);
					if (i + 1 < sortedKeys.length) out += ",";
				}
				out += `}}${INKLING_SPECIAL_TOKENS.endMessage}`;
			}
		}

		if (message.role === "assistant") {
			out += INKLING_SPECIAL_TOKENS.contentModelEndSampling;
		}
	}

	if (!effortEmitted) {
		out += emitThinkingEffort(opts.reasoningEffort);
	}
	if (opts.generationPrefix) {
		out += opts.generationPrefix;
	}
	return out;
}

// ---------------------------------------------------------------------------
// Streaming Response Parser (matches published `tokenizer_config.json` response_template)
// ---------------------------------------------------------------------------

export type InklingStreamChannel = "thinking" | "text" | "tool_json";

export interface InklingStreamEvent {
	type: "thinking_delta" | "text_delta" | "tool_call" | "done";
	text?: string;
	toolCall?: InklingToolCall;
	stoppedByEos?: boolean;
}

export interface InklingParsedAssistantMessage {
	role: "assistant";
	reasoning_content: string;
	content: string;
	tool_calls: InklingToolCall[];
	raw: string;
	stoppedByEos: boolean;
}

const KNOWN_CONTROL_TAGS = [
	INKLING_SPECIAL_TOKENS.contentModelEndSampling,
	INKLING_SPECIAL_TOKENS.endOfText,
	INKLING_SPECIAL_TOKENS.endMessage,
	INKLING_SPECIAL_TOKENS.contentThinking,
	INKLING_SPECIAL_TOKENS.contentText,
	INKLING_SPECIAL_TOKENS.contentToolError,
	INKLING_SPECIAL_TOKENS.contentInvokeToolText,
	INKLING_SPECIAL_TOKENS.contentInvokeToolJson,
	INKLING_SPECIAL_TOKENS.messageModel,
] as const;

const MAX_TAG_LEN = Math.max(...KNOWN_CONTROL_TAGS.map((t) => t.length));

export interface InklingResponseParserOptions {
	/** Optional declared tool definitions used to safely repair stutter-nested `args` and recover bare tool-call JSON. */
	tools?: readonly InklingToolDefinition[];
	/** Optional custom tool-call ID generator (defaults to `call_1`, `call_2`, ...). */
	toolCallIdFactory?: (index: number) => string;
	/** When supplied, count generated reasoning IDs, excluding the tokenizer's special IDs. */
	specialTokenIds?: ReadonlySet<number>;
}

function buildDeclaredToolParamMap(tools?: readonly InklingToolDefinition[]): Map<string, Set<string>> | null {
	if (!tools || tools.length === 0) return null;
	const map = new Map<string, Set<string>>();
	for (const tool of tools) {
		const fn = tool.function ?? tool;
		if (typeof fn?.name !== "string" || !fn.name.trim()) continue;
		const params = fn.parameters;
		const props = isPlainObject(params) && isPlainObject(params.properties) ? Object.keys(params.properties) : [];
		map.set(fn.name, new Set(props));
	}
	return map.size > 0 ? map : null;
}

/**
 * Append up to 3 missing closing JSON delimiters (`}` / `]`) when a model drops a trailing brace
 * on a tool-call payload before `<|end_message|>` (e.g. `{"name":"shell","args":{"action":"run","command":"ls"}`).
 */
function balanceJsonClosingDelimiters(raw: string): string | null {
	if (!raw.startsWith("{")) return null;
	const stack: string[] = [];
	let inString = false;
	let escape = false;
	for (let i = 0; i < raw.length; i++) {
		const ch = raw[i]!;
		if (inString) {
			if (escape) {
				escape = false;
			} else if (ch === "\\") {
				escape = true;
			} else if (ch === '"') {
				inString = false;
			}
			continue;
		}
		if (ch === '"') {
			inString = true;
		} else if (ch === "{") {
			stack.push("}");
		} else if (ch === "[") {
			stack.push("]");
		} else if (ch === "}" || ch === "]") {
			if (stack.length === 0 || stack[stack.length - 1] !== ch) return null;
			stack.pop();
		}
	}
	if (inString || stack.length === 0 || stack.length > 3) return null;
	let suffix = "";
	for (let i = stack.length - 1; i >= 0; i--) suffix += stack[i]!;
	return raw + suffix;
}

function parseToolJsonObject(raw: string, allowBraceRepair = true): Record<string, unknown> | null {
	try {
		const parsed: unknown = JSON.parse(raw);
		if (isPlainObject(parsed)) return parsed;
	} catch {
		const repaired = allowBraceRepair && balanceJsonClosingDelimiters(raw);
		if (repaired) {
			try {
				const parsed: unknown = JSON.parse(repaired);
				if (isPlainObject(parsed)) return parsed;
			} catch {
				// Not recoverable as JSON.
			}
		}
	}
	return null;
}

/** Stack-safe array append (avoids `RangeError: Maximum call stack size exceeded` on >100K-token `.push(...arr)` in V8). */
function appendAll<T>(dst: T[], src: readonly T[]): void {
	for (let i = 0; i < src.length; i++) dst.push(src[i]!);
}

function unwrapStutterNestedArgs(
	name: string,
	args: Record<string, unknown>,
	declaredToolParams: ReadonlyMap<string, Set<string>> | null,
): Record<string, unknown> {
	const paramNames = declaredToolParams?.get(name);
	if (paramNames?.has("args")) return args;
	let current = args;
	while (isPlainObject(current.args)) {
		const { args: _nested, ...outer } = current;
		const inner = current.args;
		const hasOverlap = Object.keys(inner).some((k) => k !== "args" && k in outer);
		if (!paramNames && !hasOverlap) break;
		// Keep inner.args if there is one: the model sometimes nests twice, with the real arguments innermost.
		current = { ...outer, ...inner };
	}
	return current;
}

function tryParseInklingToolCallJson(
	rawJson: string,
	declaredToolParams: ReadonlyMap<string, Set<string>> | null,
	requireDeclaredAndArgsKey = false,
): { name: string; args: Record<string, unknown> } | null {
	const parsed = parseToolJsonObject(rawJson);
	if (!parsed || typeof parsed.name !== "string" || !parsed.name.trim()) return null;
	const name = parsed.name.trim();
	if (requireDeclaredAndArgsKey) {
		if (!declaredToolParams?.has(name)) return null;
		if (!("args" in parsed) && !("arguments" in parsed)) return null;
	}
	const rawArgs = parsed.args ?? parsed.arguments ?? {};
	let argsObj: Record<string, unknown>;
	if (isPlainObject(rawArgs)) {
		argsObj = rawArgs;
	} else if (typeof rawArgs === "string" && rawArgs.trim().startsWith("{")) {
		argsObj = parseToolJsonObject(rawArgs.trim()) ?? {};
	} else {
		argsObj = {};
	}
	return {
		name,
		args: unwrapStutterNestedArgs(name, argsObj, declaredToolParams),
	};
}

const MAX_RECOVERED_TOOL_JSON = 8192;

function couldBeDeclaredToolJsonPrefix(
	candidate: string,
	declaredToolParams: ReadonlyMap<string, Set<string>>,
): boolean {
	if (candidate.length > MAX_RECOVERED_TOOL_JSON) return false;
	const trimmed = candidate.trimStart();
	if (trimmed.length === 0) return true;
	if (!trimmed.startsWith("{")) return false;
	const afterBrace = trimmed.slice(1).trimStart();
	if (afterBrace.length === 0) return true;
	if (afterBrace.length < 6) return '"name"'.startsWith(afterBrace);
	if (!afterBrace.startsWith('"name"')) return false;
	const afterKey = afterBrace.slice(6).trimStart();
	if (afterKey.length === 0) return true;
	if (!afterKey.startsWith(":")) return false;
	const afterColon = afterKey.slice(1).trimStart();
	if (afterColon.length === 0) return true;
	if (!afterColon.startsWith('"')) return false;
	const closeQuote = afterColon.indexOf('"', 1);
	if (closeQuote === -1) {
		const partialName = afterColon.slice(1);
		if (partialName.length > 96) return false;
		for (const toolName of declaredToolParams.keys()) {
			if (toolName.startsWith(partialName)) return true;
		}
		return false;
	}
	const toolName = afterColon.slice(1, closeQuote);
	return declaredToolParams.has(toolName);
}

/**
 * Incremental parser for Inkling 2 Mini assistant output streams.
 * Supports both single-token decode and K=1..8 speculative bursts without splitting control tags
 * or multi-byte UTF-8 characters across chunk boundaries.
 */
export class InklingResponseStreamParser {
	private state: "idle" | "thinking" | "text" | "tool_json" | "done" = "idle";
	private pending = "";
	private droppedIdleChars = 0;
	private toolJsonBuf = "";
	private jsonInString = false;
	private jsonEscaped = false;
	private textToolBuf: string | null = null;
	private reasoning = "";
	private content = "";
	private readonly toolCalls: InklingToolCall[] = [];
	private raw = "";
	private stoppedByEos = false;
	private toolCallCounter = 0;
	private reasoningTokenCount = 0;
	private readonly declaredToolParams: Map<string, Set<string>> | null;
	private readonly toolCallIdFactory?: (index: number) => string;
	private readonly specialTokenIds?: ReadonlySet<number>;

	constructor(opts?: InklingResponseParserOptions) {
		this.declaredToolParams = buildDeclaredToolParamMap(opts?.tools);
		this.toolCallIdFactory = opts?.toolCallIdFactory;
		this.specialTokenIds = opts?.specialTokenIds;
	}

	get isDone(): boolean {
		return this.state === "done";
	}

	get isThinking(): boolean {
		return this.state === "thinking";
	}

	get reasoningTokens(): number {
		return this.reasoningTokenCount;
	}

	/** Push a decoded text chunk (preserving special tags) and return incremental stream events. */
	pushText(chunk: string): InklingStreamEvent[] {
		if (!chunk || this.state === "done") return [];
		this.pending += chunk;
		return this.drain(false);
	}

	/**
	 * Push 1..K token IDs (single-step or speculative burst) via `ByteLevelBpeTokenizer`'s
	 * `createStreamDecoder({ skipSpecialTokens: false })`.
	 * Stops on terminal token IDs outside quoted tool JSON strings.
	 */
	pushTokenIds(
		tokenIds: readonly number[],
		utf8Decoder: ReturnType<ByteLevelBpeTokenizer["createStreamDecoder"]>,
		stopIds?: ReadonlySet<number>,
	): { events: InklingStreamEvent[]; consumed: number; stoppedByEos: boolean } {
		const events: InklingStreamEvent[] = [];
		let consumed = 0;
		for (const id of tokenIds) {
			if (this.state === "done") break;
			consumed++;
			if (this.state === "thinking" && this.specialTokenIds && !this.specialTokenIds.has(id)) {
				this.reasoningTokenCount++;
			}
			const isStop = stopIds?.has(id) === true && !this.stoppedByEos;
			const piece = isStop
				? utf8Decoder.push(id, pending => events.push(...this.pushText(pending)))
				: utf8Decoder.push(id);
			const startedInJsonString =
				(this.state === "tool_json" || (this.state === "text" && this.textToolBuf !== null)) && this.jsonInString;
			const isBuiltInEos = isStop && (piece.endsWith(INKLING_SPECIAL_TOKENS.endOfText) ||
				piece.endsWith(INKLING_SPECIAL_TOKENS.contentModelEndSampling));
			const stopBeforePiece = isStop && !startedInJsonString && !isBuiltInEos;
			if (piece && !stopBeforePiece) events.push(...this.pushText(piece));
			if (isStop && !this.stoppedByEos && !((this.state === "tool_json" || (this.state === "text" && this.textToolBuf !== null)) && this.jsonInString)) {
				events.push(...this.drain(true));
				if (stopBeforePiece && piece) this.raw += piece;
				if (!this.stoppedByEos) {
					this.stoppedByEos = true;
					this.state = "done";
					events.push({ type: "done", stoppedByEos: true });
				}
				break;
			}
		}
		return { events, consumed, stoppedByEos: this.stoppedByEos };
	}

	/** Flush any remaining buffered characters at end-of-generation and return the structured message. */
	finish(): { events: InklingStreamEvent[]; message: InklingParsedAssistantMessage } {
		const events = this.drain(true);
		return {
			events,
			message: {
				role: "assistant",
				reasoning_content: this.reasoning,
				content: this.content,
				tool_calls: this.toolCalls.slice(),
				raw: this.raw,
				stoppedByEos: this.stoppedByEos,
			},
		};
	}

	/**
	 * A tool call cut off before its JSON parsed. A buffer that already parses is left for finish(),
	 * which returns the real arguments instead of the raw tail.
	 */
	takeCutOffToolCall(): { id: string; name: string; args: string } | null {
		if (this.state !== "tool_json") return null;
		const raw = (this.toolJsonBuf + this.pending).trim();
		if (raw.length > 0 && tryParseInklingToolCallJson(raw, this.declaredToolParams, false)) return null;
		return this.takeUnfinishedToolCall();
	}

	/** The tool call being written when output is cut off, with its arguments so far, or null. Ends parsing. */
	takeUnfinishedToolCall(): { id: string; name: string; args: string } | null {
		if (this.state !== "tool_json") return null;
		const raw = this.toolJsonBuf + this.pending;
		// Leave a complete JSON object for finish() to parse, even when the end tag hasn't arrived.
		if (parseToolJsonObject(raw, false)) return null;
		const m = /^\s*\{\s*"name"\s*:\s*"([^"\\]+)"(?:\s*,\s*"(?:args|arguments)"\s*:\s*(\{[^]*))?/.exec(raw);
		if (!m) return null;
		this.toolJsonBuf = "";
		this.pending = "";
		this.state = "done";
		// "{" when no arguments were written: AI SDK clients (opencode) read "" as {} and would run a tool needing none.
		const args = plainText(m[2] ?? "{");
		// If only the inner object closed, keep the interrupted call invalid for the client.
		const unfinishedArgs = parseToolJsonObject(args, false) ? `${args.trimEnd()}{` : args;
		return { id: this.nextToolCallId(), name: plainText(m[1]!), args: unfinishedArgs };
	}

	private nextToolCallId(): string {
		const idx = ++this.toolCallCounter;
		return this.toolCallIdFactory ? this.toolCallIdFactory(idx) : `call_${idx}`;
	}

	private drain(flush: boolean): InklingStreamEvent[] {
		const events: InklingStreamEvent[] = [];
		while (this.pending.length > 0 && this.state !== "done") {
			if (this.state === "idle") {
				// Look for the earliest complete tag in pending
				let bestIdx = -1;
				let bestTag = "";
				for (const tag of KNOWN_CONTROL_TAGS) {
					const idx = this.pending.indexOf(tag);
					if (idx !== -1 && (bestIdx === -1 || idx < bestIdx)) {
						bestIdx = idx;
						bestTag = tag;
					}
				}
				if (bestIdx === -1) {
					if (flush) {
						// No known control tags appeared at all: preserve as plain content text if non-empty
						const suffix = this.pending;
						const leftover = this.raw.slice(this.raw.length - this.droppedIdleChars) + suffix;
						this.droppedIdleChars = 0;
						this.pending = "";
						if (leftover && !leftover.startsWith("<|message_model|>")) {
							this.raw += suffix;
							this.emitContent(leftover, events);
						}
					} else if (this.pending.length > MAX_TAG_LEN * 4) {
						// Avoid unbounded growth on stray prefix bytes before a header tag
						const keep = this.pending.slice(-(MAX_TAG_LEN + 64));
						const drop = this.pending.slice(0, this.pending.length - keep.length);
						this.raw += drop;
						this.droppedIdleChars += drop.length;
						this.pending = keep;
					}
					break;
				}
				this.droppedIdleChars = 0;
				const consumed = this.pending.slice(0, bestIdx + bestTag.length);
				this.raw += consumed;
				this.pending = this.pending.slice(bestIdx + bestTag.length);

				if (bestTag === INKLING_SPECIAL_TOKENS.contentModelEndSampling || bestTag === INKLING_SPECIAL_TOKENS.endOfText) {
					this.stoppedByEos = true;
					this.state = "done";
					events.push({ type: "done", stoppedByEos: true });
					break;
				}
				if (bestTag === INKLING_SPECIAL_TOKENS.contentThinking) {
					this.state = "thinking";
				} else if (
					bestTag === INKLING_SPECIAL_TOKENS.contentText ||
					bestTag === INKLING_SPECIAL_TOKENS.contentToolError ||
					bestTag === INKLING_SPECIAL_TOKENS.contentInvokeToolText
				) {
					this.state = "text";
					this.jsonInString = false;
					this.jsonEscaped = false;
				} else if (bestTag === INKLING_SPECIAL_TOKENS.contentInvokeToolJson) {
					this.state = "tool_json";
					this.toolJsonBuf = "";
					this.jsonInString = false;
					this.jsonEscaped = false;
				}
				// `<|message_model|>` or `<|end_message|>` in idle simply advances past header/anchor
				continue;
			}

			// Quoted tool JSON closes only on tags outside strings, including declared calls recovered from text.
			const endTags = [
				INKLING_SPECIAL_TOKENS.endMessage,
				INKLING_SPECIAL_TOKENS.contentModelEndSampling,
				INKLING_SPECIAL_TOKENS.endOfText,
			];
			let closeIdx = -1;
			let closeTag = "";
			for (const t of endTags) {
				const idx = this.pending.indexOf(t);
				if (idx !== -1 && (closeIdx === -1 || idx < closeIdx)) {
					closeIdx = idx;
					closeTag = t;
				}
			}
			if (
				closeIdx !== -1 &&
				(this.state === "tool_json" ||
					(this.state === "text" &&
						this.content.length === 0 &&
						this.toolCalls.length === 0 &&
						this.declaredToolParams !== null &&
						couldBeDeclaredToolJsonPrefix(
							((this.textToolBuf ?? "") + this.pending).slice(0, MAX_RECOVERED_TOOL_JSON),
							this.declaredToolParams,
						)))
			) {
				closeIdx = -1;
				closeTag = "";
				let inString = this.jsonInString;
				let escaped = this.jsonEscaped;
				for (let i = 0; i < this.pending.length; i++) {
					const char = this.pending[i]!;
					if (inString) {
						if (escaped) escaped = false;
						else if (char === "\\") escaped = true;
						else if (char === '"') inString = false;
						continue;
					}
					if (char === '"') {
						inString = true;
						continue;
					}
					if (char !== "<") continue;
					const tag = endTags.find((t) => this.pending.startsWith(t, i));
					if (tag) {
						closeIdx = i;
						closeTag = tag;
						break;
					}
				}
			}

			if (closeIdx !== -1) {
				const body = this.pending.slice(0, closeIdx);
				this.raw += body + closeTag;
				this.pending = this.pending.slice(closeIdx + closeTag.length);
				this.emitActiveBody(body, events);
				if (this.state === "tool_json") this.finalizeToolCall(events);
				else if (this.state === "text" && this.textToolBuf !== null) this.finalizeBufferedText(events);
				if (closeTag === INKLING_SPECIAL_TOKENS.endMessage) {
					this.state = "idle";
				} else {
					this.stoppedByEos = true;
					this.state = "done";
					events.push({ type: "done", stoppedByEos: true });
				}
				continue;
			}

			// No complete closing tag yet: keep any trailing potential `<|...` prefix buffered
			let safeLen = this.pending.length;
			if (!flush) {
				const lastLt = this.pending.lastIndexOf("<");
				if (lastLt !== -1 && this.pending.length - lastLt < MAX_TAG_LEN) {
					const tail = this.pending.slice(lastLt);
					if (endTags.some((t) => t.startsWith(tail)) || INERT_START.startsWith(tail)) {
						safeLen = lastLt;
					}
				}
			}
			if (safeLen === 0) break;
			const safe = this.pending.slice(0, safeLen);
			this.raw += safe;
			this.pending = this.pending.slice(safeLen);
			this.emitActiveBody(safe, events);
			if (flush && this.state === "tool_json" && this.toolJsonBuf.length > 0) {
				this.finalizeToolCall(events);
				this.state = "idle";
			} else if (flush && this.state === "text" && this.textToolBuf !== null) {
				this.finalizeBufferedText(events);
				this.state = "idle";
			}
			break;
		}
		if (flush && this.state === "tool_json" && this.toolJsonBuf.length > 0) {
			this.finalizeToolCall(events);
			this.state = "idle";
		}
		if (flush && this.textToolBuf !== null) {
			this.finalizeBufferedText(events);
		}
		return events;
	}

	private emitActiveBody(body: string, events: InklingStreamEvent[]): void {
		if (!body) return;
		if (this.state === "thinking") {
			const text = plainText(body);
			this.reasoning += text;
			events.push({ type: "thinking_delta", text });
		} else if (this.state === "text") {
			if (this.declaredToolParams && this.content.length === 0 && this.toolCalls.length === 0) {
				const candidate = (this.textToolBuf ?? "") + body;
				if (couldBeDeclaredToolJsonPrefix(candidate, this.declaredToolParams)) {
					this.textToolBuf = candidate;
					for (const char of body) {
						if (this.jsonInString) {
							if (this.jsonEscaped) this.jsonEscaped = false;
							else if (char === "\\") this.jsonEscaped = true;
							else if (char === '"') this.jsonInString = false;
						} else if (char === '"') {
							this.jsonInString = true;
						}
					}
					return;
				}
				this.textToolBuf = null;
				this.jsonInString = false;
				this.jsonEscaped = false;
				this.emitContent(candidate, events);
				return;
			}
			this.emitContent(body, events);
		} else if (this.state === "tool_json") {
			this.toolJsonBuf += body;
			for (const char of body) {
				if (this.jsonInString) {
					if (this.jsonEscaped) this.jsonEscaped = false;
					else if (char === "\\") this.jsonEscaped = true;
					else if (char === '"') this.jsonInString = false;
				} else if (char === '"') {
					this.jsonInString = true;
				}
			}
		}
	}

	private emitContent(text: string, events: InklingStreamEvent[]): void {
		const plain = plainText(text);
		this.content += plain;
		events.push({ type: "text_delta", text: plain });
	}

	private emitParsedToolCall(name: string, args: Record<string, unknown>, events: InklingStreamEvent[]): void {
		const id = this.nextToolCallId();
		const json = JSON.stringify(args);
		const tc: InklingToolCall = {
			id,
			type: "function",
			function: { name: plainText(name), arguments: json.includes(INERT_START) ? JSON.parse(plainText(json)) : args },
		};
		this.toolCalls.push(tc);
		events.push({ type: "tool_call", toolCall: tc });
	}

	private finalizeBufferedText(events: InklingStreamEvent[]): void {
		const buffered = this.textToolBuf;
		this.textToolBuf = null;
		this.jsonInString = false;
		this.jsonEscaped = false;
		if (!buffered) return;
		const trimmed = buffered.trim();
		if (trimmed && this.declaredToolParams) {
			const recovered = tryParseInklingToolCallJson(trimmed, this.declaredToolParams, true);
			if (recovered) {
				this.emitParsedToolCall(recovered.name, recovered.args, events);
				return;
			}
		}
		this.emitContent(buffered, events);
	}

	private finalizeToolCall(events: InklingStreamEvent[]): void {
		const rawJson = this.toolJsonBuf.trim();
		this.toolJsonBuf = "";
		this.jsonInString = false;
		this.jsonEscaped = false;
		if (!rawJson) return;
		const parsed = tryParseInklingToolCallJson(rawJson, this.declaredToolParams, false);
		if (parsed) {
			this.emitParsedToolCall(parsed.name, parsed.args, events);
			return;
		}
		// Fall through to preserving unrecoverable output as raw text so no model output is silently lost.
		this.emitContent(rawJson, events);
	}
}

// ---------------------------------------------------------------------------
// Published Tokenizer Loader (Optional OPFS Cache)
// ---------------------------------------------------------------------------

/** Resolve `<|content_model_end_sampling|>` and `<|endoftext|>` token IDs for any Inkling-compatible tokenizer. */
export function resolveInklingStopIds(tokenizer: ByteLevelBpeTokenizer): number[] {
	const ids: number[] = [];
	for (const tok of [INKLING_SPECIAL_TOKENS.contentModelEndSampling, INKLING_SPECIAL_TOKENS.endOfText]) {
		const enc = tokenizer.encode(tok);
		if (enc.length === 1 && !ids.includes(enc[0]!)) ids.push(enc[0]!);
	}
	return ids.length > 0 ? ids : [INKLING_EOS_TOKEN_ID, INKLING_PAD_TOKEN_ID];
}

/** Build a compact (`vocabSize >= 288`) ByteLevel BPE tokenizer containing all 17 published Inkling special tokens. */
export function buildInklingParityTokenizerJson(vocabSize = 320): HfTokenizerJson {
	if (!Number.isInteger(vocabSize) || vocabSize < 288) {
		throw new RangeError("Inkling parity tokenizer requires vocabSize >= 288");
	}
	const bs: number[] = [];
	for (let b = 33; b <= 126; b++) bs.push(b);
	for (let b = 161; b <= 172; b++) bs.push(b);
	for (let b = 174; b <= 255; b++) bs.push(b);
	const cs = bs.slice();
	let n = 0;
	for (let b = 0; b < 256; b++) {
		if (!bs.includes(b)) {
			bs.push(b);
			cs.push(256 + n++);
		}
	}
	const vocab: Record<string, number> = {};
	for (let i = 0; i < bs.length; i++) vocab[String.fromCharCode(cs[i]!)] = bs[i]!;
	const specialList = Object.values(INKLING_SPECIAL_TOKENS);
	const added_tokens = specialList.map((content, idx) => ({ id: 256 + idx, content, special: true }));
	let nextId = 256 + specialList.length;
	while (nextId < vocabSize) {
		vocab[`<|pad_${nextId}|>`] = nextId++;
	}
	return {
		version: "1.0",
		added_tokens,
		model: { type: "BPE", vocab, merges: [] },
		pre_tokenizer: { type: "ByteLevel", add_prefix_space: false },
	};
}

export interface LoadedInklingTokenizer {
	tokenizer: ByteLevelBpeTokenizer;
	cached: boolean;
	bytes: number;
	fetchMs: number;
	buildMs: number;
}

async function readOpfsText(cacheKey: string): Promise<string | null> {
	try {
		const root = await navigator.storage?.getDirectory?.();
		if (!root) return null;
		const dir = await root.getDirectoryHandle("uncommons_tokenizers", { create: false });
		const fh = await dir.getFileHandle(`${cacheKey}.json`, { create: false });
		const file = await fh.getFile();
		return await file.text();
	} catch {
		return null;
	}
}

async function deleteOpfsText(cacheKey: string): Promise<void> {
	try {
		const root = await navigator.storage?.getDirectory?.();
		if (!root) return;
		const dir = await root.getDirectoryHandle("uncommons_tokenizers", { create: false });
		await dir.removeEntry(`${cacheKey}.json`);
	} catch {
		// Ignore missing or unavailable OPFS entry.
	}
}

async function writeOpfsText(cacheKey: string, text: string): Promise<void> {
	let dir: FileSystemDirectoryHandle | null = null;
	const fileName = `${cacheKey}.json`;
	let existed = false;
	let w: FileSystemWritableFileStream | null = null;
	try {
		const root = await navigator.storage?.getDirectory?.();
		if (!root) return;
		dir = await root.getDirectoryHandle("uncommons_tokenizers", { create: true });
		try {
			await dir.getFileHandle(fileName, { create: false });
			existed = true;
		} catch {
			existed = false;
		}
		const fh = await dir.getFileHandle(fileName, { create: true });
		w = await fh.createWritable();
		await w.write(text);
		await w.close();
		w = null;
	} catch {
		if (w) {
			try {
				await w.abort();
			} catch {
				// Best-effort abort.
			}
		}
		if (dir && !existed) {
			try {
				await dir.removeEntry(fileName);
			} catch {
				// Best-effort orphan cleanup.
			}
		}
		// OPFS unavailable or quota exceeded; fall back to in-memory without failing load.
	}
}

export async function loadInklingTokenizer(
	url: string,
	opts: { useOpfsCache?: boolean; cacheKey?: string; signal?: AbortSignal } = {},
): Promise<LoadedInklingTokenizer> {
	opts.signal?.throwIfAborted();
	const useOpfs = opts.useOpfsCache ?? true;
	const cacheKey = opts.cacheKey ?? "inkling2_mini_fcd43a4_tokenizer";
	if (useOpfs && (typeof cacheKey !== "string" || !cacheKey || cacheKey === "." || cacheKey === ".." || /[\/\\]/.test(cacheKey))) {
		throw new RangeError(`Unsafe tokenizer cacheKey: ${String(cacheKey)}`);
	}
	const utf8Len = (s: string) => new TextEncoder().encode(s).byteLength;
	const t0 = performance.now();
	const cachedText: string | null = useOpfs ? await readOpfsText(cacheKey) : null;
	opts.signal?.throwIfAborted();
	if (cachedText) {
		const fetchMs = performance.now() - t0;
		const t1 = performance.now();
		try {
			const json = JSON.parse(cachedText) as HfTokenizerJson;
			const tokenizer = new ByteLevelBpeTokenizer(json);
			const buildMs = performance.now() - t1;
			return { tokenizer, cached: true, bytes: utf8Len(cachedText), fetchMs, buildMs };
		} catch {
			// Corrupt or truncated OPFS cache entry: evict it and fall back cleanly to network.
			await deleteOpfsText(cacheKey);
			opts.signal?.throwIfAborted();
		}
	}
	const res = await fetch(url, { signal: opts.signal });
	if (!res.ok) {
		await res.body?.cancel().catch(() => {});
		throw new Error(`Failed to fetch tokenizer.json: HTTP ${res.status}`);
	}
	const text = await res.text();
	opts.signal?.throwIfAborted();
	const fetchMs = performance.now() - t0;
	const t1 = performance.now();
	const json = JSON.parse(text) as HfTokenizerJson;
	const tokenizer = new ByteLevelBpeTokenizer(json);
	const buildMs = performance.now() - t1;
	if (useOpfs) await writeOpfsText(cacheKey, text);
	return { tokenizer, cached: false, bytes: utf8Len(text), fetchMs, buildMs };
}

// ---------------------------------------------------------------------------
// Unified Decode Backend & Multi-Turn KV-Reusing Chat Session
// ---------------------------------------------------------------------------

export interface InklingBurstStepResult {
	emittedTokens: number[];
	nextAnchor: number;
	drafted: number;
	accepted: number;
	gpuMs: number | null;
}

export interface InklingDecodeBackend {
	readonly mode: "single" | "speculative";
	/** Optional current KV length, used to distinguish a missing restore from one that reset the engine. */
	currentPosition?(): number;
	/** `streamFromAnchor` can draft by copying from `copySource`. */
	readonly copiesText?: boolean;
	reset(): void;
	/** Optional: sample every next token (from `prefillDelta` on) until reset to `null`, which is greedy. */
	setSampling?(s: InklingSampling | null): Promise<void>;
	/** Prefill a non-empty delta slice of tokens into the current KV state and return the next greedy token. */
	/** A backend may stop early on `signal`; the caller then treats its KV cache as dirty and rewinds or resets it. */
	/** `checkpointAt`: absolute KV positions inside the delta worth a checkpoint (where an earlier prompt diverged). */
	/** `checkpoint`: for tokens no later prompt will contain, checkpoint only before them, or not at all. */
	prefillDelta(
		tokenIds: readonly number[],
		opts?: {
			signal?: AbortSignal;
			checkpointAt?: readonly number[];
			checkpoint?: "before" | "none";
			pacing?: InklingGpuPacing;
			onProgress?: (doneTokens: number, totalTokens: number) => void;
		},
	): Promise<{ nextToken: number; gpuMs: number | null }>;
	/**
	 * Optional (backends with KV checkpoints): restore the KV state to the latest checkpoint at or below `position`
	 * and resolve to its position, so the caller re-prefills only from there. Resolves 0 when no checkpoint is usable
	 * (the state is untouched; the caller resets).
	 */
	rewindTo?(position: number): Promise<number>;
	/** Optional: copy the whole decode state to the CPU, so that another chat can use the KV. */
	saveChat?(): Promise<InklingExportedState>;
	/** Optional: bytes `saveChat` would return now, without reading anything back. */
	saveChatBytes?(): number;
	/** Optional: most bytes of `saveChat` states worth keeping in RAM at once. */
	readonly maxSavedChatBytes?: number;
	/** Optional: load a state from `saveChat` that holds `tokens`, optionally preserving checkpoints <= `preservePrefixTokens`. After an error, the caller resets. */
	loadChat?(state: InklingExportedState, tokens: readonly number[], preservePrefixTokens?: number): Promise<void>;
	/** Optional (backends with a persistent prefix store): the token ids of each chat that `restorePrefix` can load. */
	savedChats?(): Promise<number[][]>;
	/**
	 * Optional (backends with a persistent prefix store): load the longest stored prefix of `promptTokens` into the KV
	 * and resolve to its length, or 0 when nothing matches (the caller then resets). When `activeTokens` describes the
	 * live KV state, valid checkpoints inside the shared leading prefix are preserved across the import.
	 */
	restorePrefix?(promptTokens: readonly number[], signal?: AbortSignal, activeTokens?: readonly number[]): Promise<number>;
	/**
	 * Optional (backends with a persistent prefix store): how many leading tokens `promptTokens` shares with any
	 * stored entry, even one that diverges from it part-way. A checkpoint there lets the next such prompt resume
	 * from the divergence instead of an earlier periodic checkpoint.
	 */
	sharedStoredPrefix?(promptTokens: readonly number[]): Promise<number>;
	/** Optional (with `restorePrefix`): the length of the stored prefix `restorePrefix` would load first, or 0, without loading it. */
	storedPrefixLength?(promptTokens: readonly number[]): Promise<number>;
	/** Store shared checkpoints, or only the exact retained checkpoint after interrupted prompt prefill. */
	persistPrefixes?(tokens: readonly number[], retainedCheckpoint?: boolean, opts?: InklingKvPersistOptions): Promise<void>;
	/** Advance by 1 token (single mode) or 1..K accepted tokens (speculative mode) starting from `anchorToken`. */
	stepFromAnchor(anchorToken: number, maxEmit: number): Promise<InklingBurstStepResult>;
	/**
	 * Optional streaming decode (single mode): emit up to `maxEmit` tokens from `anchorToken`, calling `onToken` for
	 * each as it arrives (return false to stop). When present, the session uses it instead of `stepFromAnchor`.
	 */
	streamFromAnchor?(anchorToken: number, maxEmit: number, opts: InklingStreamDecodeOptions): Promise<InklingStreamDecodeResult>;
}

export interface InklingStreamDecodeOptions {
	stopTokenIds: readonly number[];
	/** The token that usually ends a turn: a speculative backend keeps no drafts after it, so its cache stays reusable. */
	turnEndTokenId?: number;
	/** Text likely to be written, as tokens, for a backend that `copiesText`. Affects speed only. */
	copySource?: readonly number[];
	signal?: AbortSignal;
	/** Optional battery-aware GPU burst pacing forwarded to the underlying decode loop. */
	pacing?: InklingGpuPacing;
	/** Time a confidence draft on this turn. Ordinary chat leaves it off. */
	timeDraftGpu?: boolean;
	onToken: (tokenId: number) => boolean;
}

export interface InklingStreamDecodeResult {
	/** Verifier steps and draft counters, when reported by a speculative backend. */
	steps?: number;
	drafted?: number;
	accepted?: number;
	emittedTokens: number[];
	/** Tokens appended to the backend's KV cache, in order (the anchor first); may include the last emitted token. */
	fedTokens: number[];
	stopReason: "stop" | "callback" | "aborted" | "length";
	gpuMs: number | null;
}

/**
 * Longest chat this engine saves in full. It runs on 16 GB machines, and a full save briefly holds the chat's state
 * in RAM: ~0.55 GB at this size. Up to twice this, a chat is saved as deltas of at most half this size, and only into
 * free room in the prefix store. Past that, a switch or reload re-reads the chat from its last save (#11016).
 */
const REAL_MAX_CHAT_TOKENS = 65_536;
/** Growth saved as a delta on a chat's stored blocks. An fx turn adds ~500 tokens, so a switch back re-reads less. */
const REAL_DELTA_SAVE_TOKENS = 256;

/**
 * Wrap landed `InklingRealEngine` as a single-step `InklingDecodeBackend`. With `pipelined`, turns stream through
 * `engine.decodeStream` (two steps in flight, GPU token feedback; same tokens, no CPU round trip between steps).
 */
export function createRealEngineBackend(
	engine: InklingRealEngine,
	opts: {
		pipelined?: boolean;
		/** Keep KV checkpoints so a diverging prompt resumes from the latest one inside the shared prefix (`rewindTo`). */
		checkpoints?: InklingKvCheckpointOptions;
		/** With `checkpoints`: persist shared-prefix checkpoints here and load them on a cold start (`restorePrefix`). */
		prefixStore?: InklingKvPrefixStore;
	} = {},
): InklingDecodeBackend {
	const checkpoints = opts.checkpoints ? new InklingKvCheckpoints(engine, opts.checkpoints) : null;
	const persistence =
		checkpoints && opts.prefixStore
			? new InklingKvPersistence(engine, checkpoints, opts.prefixStore, true, REAL_MAX_CHAT_TOKENS, REAL_MAX_CHAT_TOKENS, undefined, REAL_DELTA_SAVE_TOKENS)
			: null;
	const streamFromAnchor = async (
		anchorToken: number,
		maxEmit: number,
		o: InklingStreamDecodeOptions,
	): Promise<InklingStreamDecodeResult> => {
		const res = await engine.decodeStream(anchorToken, {
			maxNewTokens: maxEmit,
			// Ids the engine can never emit cannot stop it, and its decodeStream rejects them.
			stopTokenIds: o.stopTokenIds.filter((id) => id < engine.config.unpaddedVocabSize),
			signal: o.signal,
			...(o.pacing ? { pacing: o.pacing } : {}),
			onToken: (tokenId) => o.onToken(tokenId),
			pipelined: true,
		});
		return { emittedTokens: res.tokenIds, fedTokens: res.fedTokenIds, stopReason: res.stopReason, gpuMs: res.gpuMs };
	};
	return {
		mode: "single",
		currentPosition: () => engine.currentPosition,
		setSampling: (s) => engine.setSampling(s),
		...(opts.pipelined ? { streamFromAnchor } : {}),
		reset() {
			checkpoints?.clear();
			persistence?.onReset();
			engine.reset();
		},
		async prefillDelta(tokenIds: readonly number[], o?: Parameters<InklingDecodeBackend["prefillDelta"]>[1]) {
			const stepOpts = {
				...(o?.signal ? { signal: o.signal } : {}),
				...(o?.pacing ? { pacing: o.pacing } : {}),
			};
			const results = await prefillWithCheckpoints(checkpoints, engine.currentPosition, tokenIds, o?.checkpointAt, (seg) =>
				engine.prefill(seg, stepOpts),
				o?.checkpoint,
				o?.onProgress,
			);
			persistence?.onPrefill();
			const last = results[results.length - 1]!;
			const gpuMs = results.every((r) => r.gpuMs !== null) ? results.reduce((sum, r) => sum + r.gpuMs!, 0) : null;
			return { nextToken: last.nextToken, gpuMs };
		},
		...(checkpoints
			? {
					rewindTo: async (position: number) => {
						const kept = await checkpoints.rewindTo(position);
						if (kept > 0) persistence?.onRewind(kept);
						return kept;
					},
				}
			: {}),
		saveChatBytes: () => engine.exportBytes(engine.currentPosition),
		// Saved chats get the GPU checkpoint budget, so the 16 GB profile keeps them to 256 MiB of RAM.
		...(opts.checkpoints?.maxBytes !== undefined ? { maxSavedChatBytes: opts.checkpoints.maxBytes } : {}),
		async saveChat() {
			const snapshot = engine.captureState();
			try {
				await snapshot.ready;
				return await engine.exportState(snapshot);
			} finally {
				snapshot.destroy();
			}
		},
		async loadChat(state: InklingExportedState, tokens: readonly number[], preservePrefixTokens?: number) {
			const posBefore = engine.currentPosition;
			const keep =
				preservePrefixTokens !== undefined && Number.isSafeInteger(preservePrefixTokens) && preservePrefixTokens > 0
					? Math.min(preservePrefixTokens, posBefore, state.position)
					: 0;
			try {
				await engine.importState(state, tokens, keep);
			} catch (err) {
				if (engine.currentPosition !== posBefore) {
					checkpoints?.clear();
					persistence?.onReset();
				}
				throw err;
			}
			if (keep > 0) checkpoints?.clearAbove(keep, state.position);
			else checkpoints?.clear();
			checkpoints?.save("turn");
			persistence?.onChatLoaded();
		},
		...(persistence
			? {
					restorePrefix: (promptTokens: readonly number[], signal?: AbortSignal, activeTokens?: readonly number[]) =>
						persistence.restorePrefix(promptTokens, signal, activeTokens),
					savedChats: () => persistence.store.chats(),
					sharedStoredPrefix: (promptTokens: readonly number[]) => persistence.sharedStoredPrefix(promptTokens),
					storedPrefixLength: (promptTokens: readonly number[]) => persistence.storedPrefixLength(promptTokens),
					persistPrefixes: (tokens: readonly number[], retainedCheckpoint?: boolean, persistOpts?: InklingKvPersistOptions) => persistence.persist(tokens, retainedCheckpoint, persistOpts),
				}
			: {}),
		async stepFromAnchor(anchorToken: number) {
			const res = await engine.forwardToken(anchorToken);
			return {
				emittedTokens: [res.nextToken],
				nextAnchor: res.nextToken,
				drafted: 0,
				accepted: 0,
				gpuMs: res.gpuMs,
			};
		},
	};
}

export interface InklingChatTurnOptions {
	maxNewTokens?: number;
	reasoningEffort?: InklingReasoningEffort | number;
	tools?: InklingToolDefinition[];
	includeBeginOfText?: boolean;
	generationPrefix?: string;
	stopTokenIds?: readonly number[];
	signal?: AbortSignal;
	onEvent?: (event: InklingStreamEvent) => void;
}

export interface InklingChatTurnResult {
	message: InklingParsedAssistantMessage;
	promptTokenIds: number[];
	generatedTokenIds: number[];
	reusedKvTokens: number;
	prefilledTokens: number;
	prefillMs: number;
	ttftMs: number;
	decodeMs: number;
	tokPerSec: number;
	steps: number;
	draftedTokens: number;
	acceptedTokens: number;
	meanTokensPerStep: number;
	stopReason: "eos" | "length" | "aborted";
}

/**
 * Multi-turn browser chat session with automatic KV-cache prefix reuse.
 * On turn 2+, computes the longest exact prefix match against tokens already committed to the
 * engine KV cache and prefills ONLY the newly appended user/tool delta tokens.
 */
export class InklingChatSession {
	readonly tokenizer: ByteLevelBpeTokenizer;
	readonly backend: InklingDecodeBackend;
	private history: InklingChatMessage[] = [];
	private committedTokenIds: number[] = [];
	private streamCacheUnknown = false;

	constructor(tokenizer: ByteLevelBpeTokenizer, backend: InklingDecodeBackend, systemPrompt?: string) {
		this.tokenizer = tokenizer;
		this.backend = backend;
		if (systemPrompt) {
			this.history.push({ role: "system", content: systemPrompt });
		}
	}

	get messages(): readonly InklingChatMessage[] {
		return this.history;
	}

	get committedLength(): number {
		return this.committedTokenIds.length;
	}

	reset(systemPrompt?: string): void {
		this.backend.reset();
		this.streamCacheUnknown = false;
		this.committedTokenIds = [];
		this.history = systemPrompt ? [{ role: "system", content: systemPrompt }] : [];
	}

	/** `backend.rewindTo(position)`, or 0 when the backend has no checkpoints or the rewind fails. */
	private async rewindBackend(position: number): Promise<number> {
		if (!this.backend.rewindTo || position <= 0) return 0;
		try {
			return await this.backend.rewindTo(position);
		} catch {
			return 0;
		}
	}

	appendMessage(message: InklingChatMessage): void {
		this.history.push(message);
	}

	async sendUserMessage(content: string, opts: InklingChatTurnOptions = {}): Promise<InklingChatTurnResult> {
		this.history.push({ role: "user", content });
		return await this.generateAssistantTurn(opts);
	}

	async generateAssistantTurn(opts: InklingChatTurnOptions = {}): Promise<InklingChatTurnResult> {
		const maxNewTokens = opts.maxNewTokens ?? 256;
		if (!Number.isSafeInteger(maxNewTokens) || maxNewTokens < 1) {
			throw new RangeError(`maxNewTokens must be a positive integer (got ${maxNewTokens})`);
		}
		opts.signal?.throwIfAborted();
		const stopSet = new Set<number>(opts.stopTokenIds ?? resolveInklingStopIds(this.tokenizer));
		const hardStops = opts.stopTokenIds === undefined ? undefined : stopSet;
		const [turnEndTokenId] = stopSet;

		const promptText = formatInklingChatPrompt(this.history, {
			tools: opts.tools,
			reasoningEffort: opts.reasoningEffort,
			includeBeginOfText: opts.includeBeginOfText,
			generationPrefix: opts.generationPrefix,
			markers: inklingMarkers(this.tokenizer),
		});
		const promptTokenIds = this.tokenizer.encode(promptText);
		if (promptTokenIds.length === 0) throw new Error("Formatted chat prompt encoded to 0 tokens");

		if (this.streamCacheUnknown) {
			this.backend.reset();
			this.streamCacheUnknown = false;
		}

		// Determine reusable KV prefix (must leave >= 1 token to prefill so the backend produces the next anchor).
		let prefixMatch = 0;
		const maxReusable = Math.min(this.committedTokenIds.length, promptTokenIds.length - 1);
		while (prefixMatch < maxReusable && this.committedTokenIds[prefixMatch] === promptTokenIds[prefixMatch]) {
			prefixMatch++;
		}
		// A diverging prompt resumes from the latest KV checkpoint inside the shared prefix when the backend keeps them.
		let checkpointAt: number[] | undefined;
		if (prefixMatch < this.committedTokenIds.length) {
			const kept = await this.rewindBackend(prefixMatch);
			if (kept > 0) {
				if (kept < prefixMatch && prefixMatch < promptTokenIds.length - 1) checkpointAt = [prefixMatch];
				this.committedTokenIds = this.committedTokenIds.slice(0, kept);
				prefixMatch = kept;
			} else {
				this.backend.reset();
				this.committedTokenIds = [];
				prefixMatch = 0;
			}
		}

		const deltaTokens = promptTokenIds.slice(prefixMatch);
		const tTurnStart = performance.now();
		let pre: { nextToken: number; gpuMs: number | null };
		try {
			pre = await this.backend.prefillDelta(deltaTokens, {
				...(opts.signal ? { signal: opts.signal } : {}),
				...(checkpointAt ? { checkpointAt } : {}),
			});
			opts.signal?.throwIfAborted();
		} catch (err) {
			// A failed or cancelled prefill leaves part of the delta in KV: a cancelled one rewinds to the latest
			// checkpoint (keeping the prompt read so far), anything else resets so the next turn starts clean.
			const known = this.committedTokenIds.concat(deltaTokens);
			const aborted =
				!isWebGpuBufferOrDeviceError(err) &&
				(opts.signal?.aborted === true ||
					(err !== null && typeof err === "object" && (err as { name?: unknown }).name === "AbortError"));
			const kept = aborted ? await this.rewindBackend(known.length) : 0;
			if (kept > 0) {
				this.committedTokenIds = known.slice(0, kept);
			} else {
				this.backend.reset();
				this.committedTokenIds = [];
			}
			throw err;
		}
		const prefillMs = performance.now() - tTurnStart;
		appendAll(this.committedTokenIds, deltaTokens);

		const parser = new InklingResponseStreamParser({ tools: opts.tools });
		const utf8 = this.tokenizer.createStreamDecoder({ skipSpecialTokens: false });
		const generatedTokenIds: number[] = [];
		let stopReason: "eos" | "length" | "aborted" = "length";
		let ttftMs = prefillMs;
		let steps = 0;
		let draftedTokens = 0;
		let acceptedTokens = 0;

		const emitEvents = (evts: InklingStreamEvent[]) => {
			if (!opts.onEvent) return;
			for (const e of evts) opts.onEvent(e);
		};
		if (opts.generationPrefix) {
			emitEvents(parser.pushText(opts.generationPrefix));
		}

		const processBurst = (tokens: readonly number[]): boolean => {
			let limit = tokens.length;
			let hitStop = false;
			for (let i = 0; i < tokens.length; i++) {
				if (hardStops?.has(tokens[i]!)) {
					limit = i + 1;
					hitStop = true;
					break;
				}
				if (generatedTokenIds.length + i + 1 >= maxNewTokens) {
					limit = i + 1;
					break;
				}
			}
			const slice = tokens.slice(0, limit);
			const parsed = parser.pushTokenIds(slice, utf8, stopSet);
			emitEvents(parsed.events);
			for (let i = 0; i < parsed.consumed; i++) {
				generatedTokenIds.push(slice[i]!);
			}
			if (hitStop || parsed.stoppedByEos) {
				stopReason = "eos";
				return true;
			}
			return generatedTokenIds.length >= maxNewTokens;
		};

		// First generated token comes directly from prefill logits!
		ttftMs = performance.now() - tTurnStart;
		let finished = parser.isDone ? ((stopReason = "eos"), true) : processBurst([pre.nextToken]);
		let anchor = pre.nextToken;

		const tDecodeStart = performance.now();
		if (!finished && opts.signal?.aborted) {
			stopReason = "aborted";
			finished = true;
		}
		if (!finished && this.backend.streamFromAnchor) {
			let emittedSteps = 0;
			let stream: InklingStreamDecodeResult;
			try {
				stream = await this.backend.streamFromAnchor(anchor, maxNewTokens - generatedTokenIds.length, {
					stopTokenIds: hardStops ? [...hardStops] : [],
					...(turnEndTokenId !== undefined ? { turnEndTokenId } : {}),
					signal: opts.signal,
					onToken: (tokenId) => {
						emittedSteps++;
						finished = processBurst([tokenId]);
						return !finished;
					},
				});
			} catch (error) {
				// A rejected stream may have advanced KV without returning its fed tokens.
				this.streamCacheUnknown = true;
				this.committedTokenIds = [];
				throw error;
			}
			steps += stream.steps ?? emittedSteps;
			draftedTokens += stream.drafted ?? 0;
			acceptedTokens += stream.accepted ?? 0;
			// The KV cache holds exactly the fed tokens, which may include the last emitted one.
			appendAll(this.committedTokenIds, stream.fedTokens);
			if (stream.stopReason === "aborted" && !finished) stopReason = "aborted";
			finished = true;
		}
		while (!finished && generatedTokenIds.length < maxNewTokens) {
			if (opts.signal?.aborted) {
				stopReason = "aborted";
				break;
			}
			const remaining = maxNewTokens - generatedTokenIds.length;
			let step: InklingBurstStepResult;
			try {
				step = await this.backend.stepFromAnchor(anchor, remaining);
			} catch (error) {
				// Like a rejected stream, a failed burst may already have advanced KV.
				this.streamCacheUnknown = true;
				this.committedTokenIds = [];
				throw error;
			}
			steps++;
			draftedTokens += step.drafted;
			acceptedTokens += step.accepted;
			// Anchor was just forwarded through the backend, so commit it to KV tracking.
			this.committedTokenIds.push(anchor);
			if (step.emittedTokens.length > 1) {
				// All emitted tokens except the final bonus token were also verified & committed in KV.
				for (let i = 0; i < step.emittedTokens.length - 1; i++) {
					this.committedTokenIds.push(step.emittedTokens[i]!);
				}
			}
			if (opts.signal?.aborted) {
				stopReason = "aborted";
				break;
			}
			finished = processBurst(step.emittedTokens);
			anchor = step.nextAnchor;
		}
		const decodeMs = performance.now() - tDecodeStart;

		const tailText = utf8.flush();
		if (tailText) emitEvents(parser.pushText(tailText));
		const { events: finalEvents, message } = parser.finish();
		emitEvents(finalEvents);

		// Note: if generation ended without feeding the final emitted token back into the backend
		// (the common case for single-step decode), committedTokenIds accurately reflects ONLY
		// tokens actually evaluated by the backend, so the next turn automatically prefills any
		// remaining assistant closing token + new user turn!
		this.history.push({
			role: "assistant",
			reasoning_content: message.reasoning_content || undefined,
			content: message.content,
			tool_calls: message.tool_calls.length > 0 ? message.tool_calls : undefined,
		});

		const decodeTokens = Math.max(0, generatedTokenIds.length - 1);
		const tokPerSec = decodeMs > 0 && decodeTokens > 0 ? (decodeTokens * 1000) / decodeMs : 0;
		const meanTokensPerStep = steps > 0 ? decodeTokens / steps : generatedTokenIds.length;

		return {
			message,
			promptTokenIds,
			generatedTokenIds,
			reusedKvTokens: prefixMatch,
			prefilledTokens: deltaTokens.length,
			prefillMs,
			ttftMs,
			decodeMs,
			tokPerSec,
			steps,
			draftedTokens,
			acceptedTokens,
			meanTokensPerStep,
			stopReason,
		};
	}
}
