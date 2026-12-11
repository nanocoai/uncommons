// OpenAI Responses API (`POST /v1/responses`) on top of the local chat-completions handler.
//
// codex (0.17x) only speaks the Responses API; fx and opencode speak chat completions. This wrapper
// translates a Responses request into a chat-completions request for the existing handler
// (`createInklingOpenAIHandler`) and translates the answer back, as JSON or as Responses SSE events.
// Every other route goes to the handler unchanged. Stateless: `previous_response_id` is not
// supported (codex sends the full input each turn with `store: false`).
//
// Supported input items: `message` (system/developer/user/assistant; string, text parts, or images),
// `function_call`, `function_call_output`. `reasoning` items (fed back as reasoning_content so KV prefix reuse works); non-function tools are ignored.
// Text-only content stays one string. An image stays between those texts so the chat handler can insert its placeholder. Audio is rejected.

type ChatHandler = (request: Request) => Promise<Response>;

interface ChatToolCall {
	id: string;
	type: "function";
	function: { name: string; arguments: string };
}
interface ChatContentPart {
	type: string;
	text?: string;
	image_url?: unknown;
}
interface ChatMessage {
	role: "system" | "user" | "assistant" | "tool";
	content: string | ChatContentPart[] | null;
	tool_calls?: ChatToolCall[];
	tool_call_id?: string;
	reasoning_content?: string;
}
interface OutputItem {
	type: "message" | "function_call" | "reasoning";
	id: string;
	[k: string]: unknown;
}

/** How long after a turn ends in tool calls its task counts as still running, and the longest a title waits for it. */
const NEXT_STEP_MS = 10_000;
const TITLE_WAIT_MS = 30_000;
/** Sessions whose tool list is remembered for their chat-summary request. */
const MAX_TOOL_SESSIONS = 16;
/** Default raw-byte ceiling for `POST /v1/responses` bodies (matches `createInklingOpenAIHandler`). */
const DEFAULT_MAX_BODY_BYTES = 4 * 1024 * 1024;

const ENC = new TextEncoder();
const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** Codex labels its chat-summary request in client_metadata and sends it without tools. */
function isCodexCompaction(body: Record<string, unknown>): boolean {
	const meta = isObj(body.client_metadata) ? body.client_metadata["x-codex-turn-metadata"] : undefined;
	if (typeof meta !== "string") return false;
	try {
		const parsed: unknown = JSON.parse(meta);
		return isObj(parsed) && parsed.request_kind === "compaction";
	} catch {
		return false;
	}
}

/** Keep a string as sent. Parsed arguments must be encoded once for chat. */
function toolArguments(raw: unknown): string {
	if (typeof raw === "string") return raw;
	if (isObj(raw) || Array.isArray(raw)) return JSON.stringify(raw);
	return "{}";
}

const IMAGE_PART = new Set(["image", "input_image", "image_url"]);
const AUDIO_PART = new Set(["audio", "input_audio", "audio_url"]);

/**
 * Chat content for a Responses `content` value.
 * Text-only parts stay one string, joined with newlines, so existing prompts do not change.
 * An image stays between those texts. Audio is rejected, matching the chat handler.
 */
function contentForModel(content: unknown, role: ChatMessage["role"]): string | ChatContentPart[] {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	const parts: ChatContentPart[] = [];
	let text: string[] = [];
	const flush = () => {
		if (text.length === 0) return;
		parts.push({ type: "text", text: text.join("\n") });
		text = [];
	};
	for (const p of content) {
		if (!isObj(p)) continue;
		const type = typeof p.type === "string" ? p.type : "";
		if (AUDIO_PART.has(type)) throw new TypeError("Inkling 2 does not accept audio input");
		if (IMAGE_PART.has(type)) {
			if (role !== "user" && role !== "tool") {
				throw new TypeError("Image content is only supported for user and tool messages");
			}
			flush();
			const part: ChatContentPart = { type };
			if ("image_url" in p) part.image_url = p.image_url;
			parts.push(part);
			continue;
		}
		if (typeof p.text === "string" && p.text.length > 0) text.push(p.text);
	}
	flush();
	if (parts.length === 0) return "";
	if (parts.length === 1 && parts[0]!.type === "text") return parts[0]!.text ?? "";
	return parts;
}

function reasoningTextOf(item: Record<string, unknown>): string {
	for (const candidate of [item.content, item.summary]) {
		if (!Array.isArray(candidate) || candidate.length === 0) continue;
		const text = candidate.map((p) => (isObj(p) && typeof p.text === "string" ? p.text : "")).join("");
		if (text.length > 0) return text;
	}
	return "";
}

function orderToolResults(messages: ChatMessage[]): void {
	for (const [index, message] of messages.entries()) {
		const calls = message.tool_calls;
		if (!calls || calls.length < 2) continue;

		const results: ChatMessage[] = [];
		for (let next = index + 1; messages[next]?.role === "tool"; next++) {
			results.push(messages[next]!);
		}
		if (results.length !== calls.length) continue;

		// The model sees tool names, but not call IDs. Match a complete batch by ID
		// before rendering so repeated calls to the same tool line up with their results.
		const byId = new Map(results.map((result) => [result.tool_call_id, result]));
		const ordered = calls.map((call) => byId.get(call.id));
		if (ordered.some((result) => !result) || new Set(ordered).size !== results.length) continue;
		for (const [offset, result] of ordered.entries()) {
			messages[index + 1 + offset] = result!;
		}
	}
}

/** Translate a Responses request body into a chat-completions body. Throws TypeError on bad input. */
export function responsesToChatBody(body: Record<string, unknown>): Record<string, unknown> {
	const messages: ChatMessage[] = [];
	if (typeof body.instructions === "string" && body.instructions.length > 0) {
		messages.push({ role: "system", content: body.instructions });
	}
	const input = typeof body.input === "string" ? [{ type: "message", role: "user", content: body.input }] : body.input;
	if (!Array.isArray(input)) throw new TypeError("input must be a string or an array of items");
	// Reasoning goes back into the prompt so it re-renders exactly as generated; otherwise the
	// handler's KV prefix check fails at the first assistant turn and every turn re-reads the prompt.
	let pendingReasoning: string | undefined;
	for (const [i, item] of input.entries()) {
		if (!isObj(item)) throw new TypeError(`input[${i}] must be an object`);
		const type = item.type ?? (item.role !== undefined ? "message" : undefined);
		if (type === "message") {
			const role: ChatMessage["role"] | undefined =
				item.role === "developer" || item.role === "system" ? "system" :
				item.role === "user" ? "user" :
				item.role === "assistant" ? "assistant" :
				undefined;
			if (role === undefined) {
				throw new TypeError(`input[${i}].role must be system, developer, user or assistant`);
			}
			const content = contentForModel(item.content, role);
			// A call can finish before its sentence, without starting a new assistant turn.
			const openCall = messages.at(-1);
			if (role === "assistant" && openCall?.role === "assistant" && openCall.tool_calls?.length) {
				if (pendingReasoning !== undefined) {
					openCall.reasoning_content = (openCall.reasoning_content ?? "") + pendingReasoning;
				}
				pendingReasoning = undefined;
				if (typeof content === "string" && content.length > 0) {
					openCall.content = (typeof openCall.content === "string" ? openCall.content : "") + content;
				}
				continue;
			}
			const msg: ChatMessage = { role, content };
			if (pendingReasoning !== undefined) {
				// At a turn boundary, reasoning after visible text still belongs to that answer.
				const assistant = role === "assistant" ? msg : messages.at(-1);
				if (assistant?.role === "assistant") assistant.reasoning_content = (assistant.reasoning_content ?? "") + pendingReasoning;
				else messages.push({ role: "assistant", content: null, reasoning_content: pendingReasoning });
			}
			pendingReasoning = undefined;
			messages.push(msg);
		} else if (type === "function_call") {
			if (typeof item.name !== "string" || item.name.length === 0) {
				throw new TypeError(`input[${i}].name must be a non-empty string`);
			}
			const call: ChatToolCall = {
				id: typeof item.call_id === "string" ? item.call_id : `call_${i}`,
				type: "function",
				function: { name: item.name, arguments: toolArguments(item.arguments) },
			};
			// Consecutive calls and any surrounding assistant text belong to one turn.
			const last = messages[messages.length - 1];
			if (last?.role === "assistant") {
				(last.tool_calls ??= []).push(call);
				if (pendingReasoning !== undefined) last.reasoning_content = (last.reasoning_content ?? "") + pendingReasoning;
			} else {
				const msg: ChatMessage = { role: "assistant", content: null, tool_calls: [call] };
				if (pendingReasoning !== undefined) msg.reasoning_content = pendingReasoning;
				messages.push(msg);
			}
			pendingReasoning = undefined;
		} else if (type === "function_call_output") {
			// A tool result ends the assistant turn. Keep any reasoning streamed after its calls.
			const last = messages[messages.length - 1];
			if (pendingReasoning !== undefined && last?.role === "assistant" && last.tool_calls?.length) {
				last.reasoning_content = (last.reasoning_content ?? "") + pendingReasoning;
			}
			const out = typeof item.output === "string" ? item.output : contentForModel(item.output, "tool");
			messages.push({ role: "tool", tool_call_id: typeof item.call_id === "string" ? item.call_id : "", content: out });
			pendingReasoning = undefined;
		} else if (type === "reasoning") {
			const r = reasoningTextOf(item);
			const last = messages[messages.length - 1];
			// Histories from older builds listed reasoning after its turn's calls; attach it to that turn.
			if (r && last?.role === "assistant" && last.reasoning_content === undefined) last.reasoning_content = r;
			else if (r) pendingReasoning = pendingReasoning === undefined ? r : pendingReasoning + r;
		}
		// `custom_tool_call`, `web_search_call`, ... carry nothing the local model can use.
	}
	if (pendingReasoning !== undefined) {
		const last = messages[messages.length - 1];
		if (last?.role === "assistant") {
			last.reasoning_content = (last.reasoning_content ?? "") + pendingReasoning;
		} else {
			messages.push({ role: "assistant", content: null, reasoning_content: pendingReasoning });
		}
	}
	orderToolResults(messages);
	const tools = Array.isArray(body.tools)
		? body.tools
				.filter((t): t is Record<string, unknown> => isObj(t) && t.type === "function" && typeof t.name === "string")
				.map((t) => ({
					type: "function",
					function: {
						name: t.name,
						...(typeof t.description === "string" ? { description: t.description } : {}),
						parameters: isObj(t.parameters) ? t.parameters : { type: "object", properties: {} },
					},
				}))
		: [];
	const chat: Record<string, unknown> = { model: body.model, messages, stream: body.stream === true };
	if (typeof body.prompt_cache_key === "string") chat.prompt_cache_key = body.prompt_cache_key;
	if (tools.length > 0) chat.tools = tools;
	if (body.tool_choice !== undefined && body.tool_choice !== null) {
		if (body.tool_choice === "none" || body.tool_choice === "auto" || body.tool_choice === "required") {
			chat.tool_choice = body.tool_choice;
		} else if (isObj(body.tool_choice) && body.tool_choice.type === "function" && typeof body.tool_choice.name === "string" && body.tool_choice.name.trim()) {
			chat.tool_choice = { type: "function", function: { name: body.tool_choice.name } };
		} else {
			throw new TypeError('tool_choice must be "none", "auto", "required", or { type: "function", name }');
		}
	}
	if (typeof body.max_output_tokens === "number") chat.max_completion_tokens = body.max_output_tokens;
	if (typeof body.temperature === "number") chat.temperature = body.temperature;
	if (typeof body.top_p === "number") chat.top_p = body.top_p;
	if (isObj(body.reasoning) && typeof body.reasoning.effort === "string") chat.reasoning_effort = body.reasoning.effort;
	if (chat.stream) chat.stream_options = { include_usage: true };
	return chat;
}

function usageOf(u: unknown) {
	const o = isObj(u) ? u : {};
	const input = typeof o.prompt_tokens === "number" ? o.prompt_tokens : 0;
	const output = typeof o.completion_tokens === "number" ? o.completion_tokens : 0;
	const promptDetails = isObj(o.prompt_tokens_details) ? o.prompt_tokens_details : {};
	const completionDetails = isObj(o.completion_tokens_details) ? o.completion_tokens_details : {};
	return {
		input_tokens: input,
		input_tokens_details: { cached_tokens: typeof promptDetails.cached_tokens === "number" ? promptDetails.cached_tokens : 0 },
		output_tokens: output,
		output_tokens_details: { reasoning_tokens: typeof completionDetails.reasoning_tokens === "number" ? completionDetails.reasoning_tokens : 0 },
		total_tokens: input + output,
	};
}

function responseObject(id: string, created: number, model: unknown, status: string, output: OutputItem[], usage: unknown) {
	return {
		id,
		object: "response",
		created_at: created,
		status,
		model,
		output,
		usage: usage === null ? null : usageOf(usage),
		...(status === "incomplete" ? { incomplete_details: { reason: "max_output_tokens" } } : {}),
	};
}

function errorResponse(
	status: number,
	message: string,
	headers: Headers,
	type = "invalid_request_error",
	code?: string,
): Response {
	headers.set("content-type", "application/json");
	return new Response(JSON.stringify({ error: { message, type, ...(code ? { code } : {}) } }), { status, headers });
}

function isAbortError(err: unknown, signal?: AbortSignal): boolean {
	if (signal?.aborted) return true;
	if (err instanceof DOMException && err.name === "AbortError") return true;
	return err instanceof Error && err.name === "AbortError";
}

function bodyReadErrorResponse(err: unknown, signal: AbortSignal | undefined, headers: Headers): Response {
	if (isAbortError(err, signal)) {
		return errorResponse(499, "Request aborted by client", headers, "request_cancelled", "aborted");
	}
	return errorResponse(500, err instanceof Error ? err.message : String(err), headers, "server_error", "internal_error");
}

/** Stream-read a JSON object body with a hard raw-byte ceiling and abort-safe 499 mapping. */
async function readJsonObjectBody(
	req: Request,
	maxBytes: number,
	headers: Headers,
): Promise<{ ok: true; value: Record<string, unknown> } | { ok: false; response: Response }> {
	const signal = req.signal;
	if (signal?.aborted) {
		void req.body?.cancel().catch(() => {});
		return { ok: false, response: errorResponse(499, "Request aborted by client", headers, "request_cancelled", "aborted") };
	}
	const tooLarge = () =>
		errorResponse(413, `Request body exceeds ${maxBytes} bytes`, headers, "invalid_request_error", "payload_too_large");

	let rawText = "";
	if (req.body) {
		let reader: ReadableStreamDefaultReader<Uint8Array>;
		try {
			reader = req.body.getReader();
		} catch (err) {
			return { ok: false, response: bodyReadErrorResponse(err, signal, headers) };
		}
		const decoder = new TextDecoder();
		let totalBytes = 0;
		const onAbort = () => {
			void reader.cancel().catch(() => {});
		};
		signal?.addEventListener("abort", onAbort, { once: true });
		try {
			if (signal?.aborted) {
				void reader.cancel().catch(() => {});
				return { ok: false, response: errorResponse(499, "Request aborted by client", headers, "request_cancelled", "aborted") };
			}
			for (;;) {
				const { done, value } = await reader.read();
				if (signal?.aborted) {
					return { ok: false, response: errorResponse(499, "Request aborted by client", headers, "request_cancelled", "aborted") };
				}
				if (done) break;
				totalBytes += value.byteLength;
				if (totalBytes > maxBytes) {
					void reader.cancel().catch(() => {});
					return { ok: false, response: tooLarge() };
				}
				rawText += decoder.decode(value, { stream: true });
			}
			rawText += decoder.decode();
		} catch (err) {
			return { ok: false, response: bodyReadErrorResponse(err, signal, headers) };
		} finally {
			signal?.removeEventListener("abort", onAbort);
			try {
				reader.releaseLock();
			} catch {
				// Already released or stream errored.
			}
		}
	} else if (req.body === undefined && typeof req.text === "function") {
		try {
			rawText = await req.text();
		} catch (err) {
			return { ok: false, response: bodyReadErrorResponse(err, signal, headers) };
		}
		if (signal?.aborted) {
			return { ok: false, response: errorResponse(499, "Request aborted by client", headers, "request_cancelled", "aborted") };
		}
		if (ENC.encode(rawText).byteLength > maxBytes) {
			return { ok: false, response: tooLarge() };
		}
	} else if (req.body === undefined && typeof req.json === "function") {
		let parsed: unknown;
		try {
			parsed = await req.json();
		} catch (err) {
			if (isAbortError(err, signal)) {
				return { ok: false, response: errorResponse(499, "Request aborted by client", headers, "request_cancelled", "aborted") };
			}
			if (err instanceof SyntaxError) {
				return { ok: false, response: errorResponse(400, "request body must be JSON", headers) };
			}
			return { ok: false, response: bodyReadErrorResponse(err, signal, headers) };
		}
		if (signal?.aborted) {
			return { ok: false, response: errorResponse(499, "Request aborted by client", headers, "request_cancelled", "aborted") };
		}
		if (!isObj(parsed)) return { ok: false, response: errorResponse(400, "request body must be a JSON object", headers) };
		if (ENC.encode(JSON.stringify(parsed)).byteLength > maxBytes) {
			return { ok: false, response: tooLarge() };
		}
		return { ok: true, value: parsed };
	}

	let parsed: unknown;
	try {
		parsed = JSON.parse(rawText);
	} catch {
		return { ok: false, response: errorResponse(400, "request body must be JSON", headers) };
	}
	if (!isObj(parsed)) return { ok: false, response: errorResponse(400, "request body must be a JSON object", headers) };
	return { ok: true, value: parsed };
}

export interface ResponsesApiOptions {
	/** Maximum raw request body bytes accepted on `POST /v1/responses` (default 4 MiB). */
	maxBodyBytes?: number;
}

/**
 * Wrap a chat-completions handler so it also serves `POST /v1/responses` (and `/responses`).
 * Other requests are passed through untouched.
 */
export function withResponsesApi(chat: ChatHandler, opts?: ResponsesApiOptions): ChatHandler {
	const maxBodyBytes =
		typeof opts?.maxBodyBytes === "number" && Number.isFinite(opts.maxBodyBytes) && opts.maxBodyBytes > 0
			? Math.floor(opts.maxBodyBytes)
			: DEFAULT_MAX_BODY_BYTES;
	let seq = 0;
	const newId = (p: string) => `${p}_${Date.now().toString(36)}${(seq++).toString(36)}`;
	// codex names each new chat with its own long request, which would otherwise run between the task's first two
	// steps and delay the second by 5-24 s. Hold it until the task pauses; codex gives up on it after 30 s.
	let runningTurns = 0;
	const nextSteps = new Map<string, number>();
	// The tool list is the start of the prompt, so a summary request without it rereads the whole chat (~125K tokens
	// at codex's limit). Sending the session's last tool list again keeps the saved prompt.
	const sessionTools = new Map<string, unknown>();
	const hasPendingStep = () => {
		const now = Date.now();
		for (const [session, deadline] of nextSteps) {
			if (deadline <= now) nextSteps.delete(session);
		}
		return nextSteps.size > 0;
	};
	const untilTaskPauses = async (signal: AbortSignal) => {
		const giveUpAt = Date.now() + TITLE_WAIT_MS;
		while (!signal.aborted && Date.now() < giveUpAt && (runningTurns > 0 || hasPendingStep())) {
			const delay = Math.min(100, Math.max(1, giveUpAt - Date.now()));
			await new Promise<void>((resolve) => {
				const onAbort = () => {
					clearTimeout(timer);
					resolve();
				};
				const timer = setTimeout(() => {
					signal.removeEventListener("abort", onAbort);
					resolve();
				}, delay);
				signal.addEventListener("abort", onAbort, { once: true });
			});
		}
	};
	const isTitleRequest = (body: Record<string, unknown>) => {
		const format = isObj(body.text) ? body.text.format : undefined;
		if (!isObj(format) || format.type !== "json_schema" || format.name !== "codex_output_schema" || !isObj(format.schema)) return false;
		const { properties, required, type } = format.schema;
		if (type !== "object" || !isObj(properties) || !Array.isArray(required)) return false;
		const fields = Object.keys(properties);
		return fields.includes("title") && fields.every((key) => key === "title" || key === "description") &&
			fields.every((key) => isObj(properties[key]) && properties[key].type === "string") &&
			required.includes("title");
	};

	return async (req: Request): Promise<Response> => {
		const url = new URL(req.url);
		if (req.method !== "POST" || !/^\/(?:v1\/)?responses\/?$/.test(url.pathname)) return chat(req);

		const headers = new Headers({ "access-control-allow-origin": "*" });
		const bodyRes = await readJsonObjectBody(req, maxBodyBytes, headers);
		if (!bodyRes.ok) return bodyRes.response;
		const body = bodyRes.value;
		if (typeof body.previous_response_id === "string") {
			return errorResponse(400, "previous_response_id is not supported: send the full input", headers);
		}
		let chatBody: Record<string, unknown>;
		try {
			chatBody = responsesToChatBody(body);
		} catch (e) {
			return errorResponse(400, (e as Error).message, headers);
		}

		const hasTools = chatBody.tools !== undefined;
		// Codex sends the same prompt cache key on each step of a session.
		const session = typeof body.prompt_cache_key === "string" ? body.prompt_cache_key : "";
		const isCompaction = session !== "" && isCodexCompaction(body);
		const awaitsContinuation = isCompaction && chatBody.stream === true;
		// Codex offered no tools for its summary, so a call the model makes anyway is dropped.
		let summaryTools = false;
		if (session && hasTools) {
			sessionTools.delete(session);
			sessionTools.set(session, chatBody.tools);
			if (sessionTools.size > MAX_TOOL_SESSIONS) sessionTools.delete(sessionTools.keys().next().value!);
		} else if (isCompaction && sessionTools.has(session)) {
			chatBody.tools = sessionTools.get(session);
			summaryTools = true;
		}

		const chatUrl = new URL(`${url.pathname.replace(/responses\/?$/, "chat/completions")}${url.search}`, url);
		const chatReq = new Request(chatUrl, {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(chatBody),
			signal: req.signal,
		});
		if (!hasTools && isTitleRequest(body)) {
			await untilTaskPauses(req.signal);
			if (req.signal.aborted) {
				return errorResponse(499, "Request aborted by client", headers, "request_cancelled", "aborted");
			}
		}
		const tracksTurn = hasTools || awaitsContinuation;
		let turnEnded = !tracksTurn;
		const endTurn = (expectsNextStep: boolean) => {
			if (turnEnded) return;
			turnEnded = true;
			runningTurns--;
			if (expectsNextStep) nextSteps.set(session, Date.now() + NEXT_STEP_MS);
		};
		if (tracksTurn) {
			hasPendingStep();
			nextSteps.delete(session);
			runningTurns++;
		}
		let res: Response;
		try {
			res = await chat(chatReq);
		} catch (e) {
			endTurn(false);
			throw e;
		}
		if (!res.ok || !res.body) {
			endTurn(!req.signal.aborted && !res.ok && res.status >= 500);
			return res; // chat's own error JSON (400 context_length_exceeded, 499, ...)
		}
		const powerProfile = res.headers.get("x-inkling-power-profile");
		if (powerProfile !== null) headers.set("x-inkling-power-profile", powerProfile);

		const id = newId("resp");
		const created = Math.floor(Date.now() / 1000);
		if (!chatBody.stream) {
			let calledTools = false;
			try {
				const j = (await res.json()) as Record<string, unknown>;
				const choice = Array.isArray(j.choices) && isObj(j.choices[0]) ? j.choices[0] : {};
				const status = choice.finish_reason === "length" ? "incomplete" : "completed";
				const msg = isObj(choice.message) ? choice.message : {};
				const output: OutputItem[] = [];
				if (typeof msg.reasoning_content === "string" && msg.reasoning_content.length > 0) {
					output.push({ type: "reasoning", id: newId("rs"), summary: [{ type: "summary_text", text: msg.reasoning_content }] });
				}
				if (typeof msg.content === "string" && msg.content.length > 0) output.push(messageItem(newId("msg"), msg.content, status));
				let callIdx = 0;
				for (const tc of Array.isArray(msg.tool_calls) && !summaryTools ? msg.tool_calls : []) {
					if (isObj(tc) && isObj(tc.function)) {
						const callId = typeof tc.id === "string" && tc.id.length > 0 ? tc.id : `call_${callIdx}`;
						output.push({ ...callItem(newId("fc"), callId, tc.function), status });
						calledTools = status === "completed";
						callIdx++;
					}
				}
				headers.set("content-type", "application/json");
				const resolvedModel = typeof body.model === "string" && body.model.length > 0 ? body.model : j.model ?? body.model;
				return new Response(JSON.stringify(responseObject(id, created, resolvedModel, status, output, j.usage)), { headers });
			} finally {
				endTurn(calledTools && !req.signal.aborted);
			}
		}

		headers.set("content-type", "text/event-stream");
		headers.set("cache-control", "no-cache");
		const reader = res.body.getReader();
		let model = body.model;
		let cancelled = false;
		const stream = new ReadableStream<Uint8Array>({
			async start(ctrl) {
				const onAbort = () => {
					void reader.cancel().catch(() => {});
				};
				if (req.signal.aborted) onAbort();
				else req.signal.addEventListener("abort", onAbort, { once: true });
				try {
				let n = 0;
				const send = (type: string, data: Record<string, unknown>) => {
					try {
						ctrl.enqueue(ENC.encode(`event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: n++, ...data })}\n\n`));
					} catch {
						// consumer went away; cancel() has already stopped the chat stream
					}
				};
				const output: OutputItem[] = [];
				let reasoning: { id: string; index: number; text: string } | null = null;
				const reasoningItem = (r: { id: string; text: string }): OutputItem => ({ type: "reasoning", id: r.id, summary: [{ type: "summary_text", text: r.text }] });
				const closeReasoning = (completed = true) => {
					if (!reasoning) return;
					const item = reasoningItem(reasoning);
					output[reasoning.index] = item;
					if (completed) {
						const part = { item_id: reasoning.id, output_index: reasoning.index, summary_index: 0 };
						send("response.reasoning_summary_text.done", { ...part, text: reasoning.text });
						send("response.reasoning_summary_part.done", {
							...part, part: { type: "summary_text", text: reasoning.text },
						});
						send("response.output_item.done", { output_index: reasoning.index, item });
					}
					reasoning = null;
				};
				let text: { id: string; index: number; text: string } | null = null;
				const calls = new Map<number, { item: OutputItem; index: number; added: boolean; hasCallId: boolean; pendingDeltas: string[] }>();
				const emitCallAdded = (c: { item: OutputItem; index: number; added: boolean; pendingDeltas: string[] }) => {
					if (c.added) return;
					c.added = true;
					send("response.output_item.added", { output_index: c.index, item: { ...c.item, arguments: "", status: "in_progress" } });
					for (const delta of c.pendingDeltas.splice(0)) {
						send("response.function_call_arguments.delta", { item_id: c.item.id, output_index: c.index, delta });
					}
				};
				let finish: unknown = null;
				let sawDone = false;
				let usage: unknown = undefined;
				let failure: { code: string; message: string } | null = null;

				const closeText = (status: "completed" | "incomplete" = "completed", emitDone = true) => {
					if (!text) return;
					const item = messageItem(text.id, text.text, status);
					if (!emitDone) {
						output[text.index] = item;
						text = null;
						return;
					}
					send("response.output_text.done", { item_id: text.id, output_index: text.index, content_index: 0, text: text.text });
					send("response.content_part.done", { item_id: text.id, output_index: text.index, content_index: 0, part: item.content[0] });
					send("response.output_item.done", { output_index: text.index, item });
					output[text.index] = item;
					text = null;
				};
				const onDelta = (d: Record<string, unknown>) => {
					// Reasoning is reported first, as OpenAI does: codex replays items in the order they finish.
					if (typeof d.reasoning_content === "string" && d.reasoning_content.length > 0) {
						if (!reasoning) {
							closeText();
							reasoning = { id: newId("rs"), index: output.length, text: "" };
							output.push(reasoningItem(reasoning));
							send("response.output_item.added", { output_index: reasoning.index, item: { ...reasoningItem(reasoning), summary: [] } });
							send("response.reasoning_summary_part.added", {
								item_id: reasoning.id, output_index: reasoning.index, summary_index: 0,
								part: { type: "summary_text", text: "" },
							});
						}
						reasoning.text += d.reasoning_content;
						send("response.reasoning_summary_text.delta", {
							item_id: reasoning.id, output_index: reasoning.index, summary_index: 0, delta: d.reasoning_content,
						});
					}
					if (typeof d.content === "string" && d.content.length > 0) {
						if (!text) {
							closeReasoning();
							text = { id: newId("msg"), index: output.length, text: "" };
							output.push(messageItem(text.id, ""));
							send("response.output_item.added", { output_index: text.index, item: { ...messageItem(text.id, ""), status: "in_progress", content: [] } });
							send("response.content_part.added", { item_id: text.id, output_index: text.index, content_index: 0, part: { type: "output_text", text: "", annotations: [] } });
						}
						text.text += d.content;
						send("response.output_text.delta", { item_id: text.id, output_index: text.index, content_index: 0, delta: d.content });
					}
					for (const tc of Array.isArray(d.tool_calls) && !summaryTools ? d.tool_calls : []) {
						if (!isObj(tc)) continue;
						const k = typeof tc.index === "number" ? tc.index : 0;
						const fn = isObj(tc.function) ? tc.function : {};
						const callId = typeof tc.id === "string" && tc.id.length > 0 ? tc.id : undefined;
						let c = calls.get(k);
						if (!c) {
							closeReasoning();
							// Text can resume after a tool call. Finish its item once, before the calls.
							closeText();
							c = { item: callItem(newId("fc"), callId ?? `call_${k}`, { name: fn.name, arguments: "" }), index: output.length, added: false, hasCallId: callId !== undefined, pendingDeltas: [] };
							calls.set(k, c);
							output.push(c.item);
						} else if (!c.added) {
							if (callId !== undefined && !c.hasCallId) {
								c.item.call_id = callId;
								c.hasCallId = true;
							}
							if (typeof fn.name === "string" && fn.name.length > 0 && c.item.name === "") {
								c.item.name = fn.name;
							}
						}
						// Publish the fallback ID only at completion, after all upstream deltas.
						if (!c.added && c.hasCallId && typeof c.item.name === "string" && c.item.name.length > 0) {
							emitCallAdded(c);
						}
						if (typeof fn.arguments === "string" && fn.arguments.length > 0) {
							c.item.arguments = String(c.item.arguments) + fn.arguments;
							if (c.added) {
								send("response.function_call_arguments.delta", { item_id: c.item.id, output_index: c.index, delta: fn.arguments });
							} else {
								c.pendingDeltas.push(fn.arguments);
							}
						}
					}
				};
				const onFrame = (data: string) => {
					if (data === "[DONE]") { sawDone = true; return; }
					let j: unknown;
					try {
						j = JSON.parse(data);
					} catch {
						return;
					}
					if (!isObj(j)) return;
					if ((typeof model !== "string" || model.length === 0) && typeof j.model === "string" && j.model.length > 0) {
						model = j.model;
					}
					if (isObj(j.error)) {
						failure ??= {
							code: typeof j.error.code === "string" && j.error.code.length > 0 ? j.error.code : "server_error",
							message: typeof j.error.message === "string" ? j.error.message : "inference failed",
						};
					}
					if (j.usage !== undefined && j.usage !== null) usage = j.usage;
					const choice = Array.isArray(j.choices) && isObj(j.choices[0]) ? j.choices[0] : null;
					if (!choice) return;
					if (isObj(choice.delta)) onDelta(choice.delta);
					if (choice.finish_reason !== null && choice.finish_reason !== undefined) finish = choice.finish_reason;
				};

				const closeStream = () => {
					try {
						ctrl.close();
					} catch {
						// consumer went away
					}
				};
				const processFrame = (frame: string) => {
					const lines = frame.split(/\r?\n/);
					const data = lines
						.filter((l) => l.startsWith("data:"))
						.map((l) => l.slice(5).trimStart())
						.join("\n");
					if (data) onFrame(data);
					else if (lines.some((l) => l.startsWith(":"))) {
						try {
							ctrl.enqueue(ENC.encode(": ping\n\n"));
						} catch {
							// consumer went away
						}
					}
				};

				send("response.created", { response: responseObject(id, created, model, "in_progress", [], null) });
				send("response.in_progress", { response: responseObject(id, created, model, "in_progress", [], null) });
				const dec = new TextDecoder();
				let buf = "";
				try {
					for (;;) {
						const { value, done } = await reader.read();
						if (done) break;
						buf += dec.decode(value, { stream: true });
						let separator: RegExpExecArray | null;
						while ((separator = /\r?\n\r?\n/.exec(buf))) {
							const frame = buf.slice(0, separator.index);
							buf = buf.slice(separator.index + separator[0].length);
							processFrame(frame);
						}
					}
					buf += dec.decode();
					if (buf.length > 0) processFrame(buf);
				} catch (e) {
					failure ??= { code: "server_error", message: (e as Error).message || "stream error" };
				}
				const failedStream = failure !== null || finish === null || !sawDone;
				const status = finish === "length" ? "incomplete" : "completed";
				// A completed compaction, like a completed tool call, is followed by another Codex request.
				const continues = status === "completed" && (calls.size > 0 || awaitsContinuation);
				endTurn(!cancelled && !req.signal.aborted && (failedStream || continues));

				if (cancelled) return;
				if (req.signal.aborted) {
					closeStream();
					return;
				}
				if (failedStream) {
					closeReasoning(false);
					closeText("incomplete", false);
					for (const c of calls.values()) c.item.status = "incomplete";
					const response = responseObject(id, created, model, "failed", output, usage ?? null);
					send("response.failed", { response: {
						...response,
						error: failure ?? { code: "server_error", message: "stream ended early" },
					} });
					closeStream();
					return;
				}

				closeReasoning();
				closeText(status);
				for (const c of calls.values()) {
					c.item.status = status;
					// Codex executes a call as soon as its item is done, before seeing the turn status.
					if (status === "incomplete") continue;
					emitCallAdded(c);
					send("response.function_call_arguments.done", { item_id: c.item.id, output_index: c.index, arguments: c.item.arguments });
					send("response.output_item.done", { output_index: c.index, item: c.item });
				}
				send(status === "completed" ? "response.completed" : "response.incomplete", {
					response: responseObject(id, created, model, status, output, usage ?? {}),
				});
				closeStream();
				} finally {
					req.signal.removeEventListener("abort", onAbort);
					endTurn(false);
				}
			},
			cancel() {
				cancelled = true;
				return reader.cancel();
			},
		});
		return new Response(stream, { headers });
	};
}

function messageItem(id: string, text: string, status: "completed" | "incomplete" = "completed") {
	return {
		type: "message" as const,
		id,
		status,
		role: "assistant",
		content: [{ type: "output_text", text, annotations: [] as unknown[] }],
	};
}

function callItem(id: string, callId: string, fn: Record<string, unknown>): OutputItem {
	return {
		type: "function_call",
		id,
		call_id: callId,
		name: typeof fn.name === "string" ? fn.name : "",
		arguments: typeof fn.arguments === "string" ? fn.arguments : "",
		status: "completed",
	};
}
