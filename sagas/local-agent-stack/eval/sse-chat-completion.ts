// SPDX-License-Identifier: MIT
// Fold a streamed chat completion back into the JSON object the eval runners grade.
//
// A guest fetch through the browser dies if the TCP connection stays quiet for about
// 73 seconds. A non-streaming reply is silent until the whole turn finishes. Streaming
// replies already send `: ping` every 15 seconds after the first byte, so the runners
// ask for that stream and assemble it here. A silence before the first byte is still open.

export function withLiveStream(body: Record<string, unknown>): Record<string, unknown> {
	return {
		...body,
		stream: true,
		stream_options: { include_usage: true },
	};
}

interface ToolAcc {
	id: string;
	name: string;
	arguments: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return value !== null && typeof value === "object" && !Array.isArray(value);
}

function sseDataPayloads(text: string): string[] {
	const payloads: string[] = [];
	let dataLines: string[] = [];
	let sawData = false;
	const flush = () => {
		if (!sawData) return;
		payloads.push(dataLines.join("\n"));
		dataLines = [];
		sawData = false;
	};
	for (const rawLine of text.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n")) {
		if (rawLine === "") {
			flush();
			continue;
		}
		// Comment heartbeats (`: ping`) and other SSE fields are not completion data.
		if (rawLine.startsWith(":") || !rawLine.startsWith("data:")) continue;
		sawData = true;
		const value = rawLine.slice(5);
		dataLines.push(value.startsWith(" ") ? value.slice(1) : value);
	}
	flush();
	return payloads;
}

function errorText(error: unknown): string {
	if (typeof error === "string" && error.trim()) return error.trim();
	if (isRecord(error) && typeof error.message === "string" && error.message.trim()) return error.message.trim();
	return "endpoint returned an SSE error frame";
}

/** Assemble Inkling's OpenAI SSE stream into the non-streaming chat completion shape. */
export function assembleSseCompletion(text: string): Record<string, unknown> {
	let content = "";
	let reasoning = "";
	let finishReason: string | null = null;
	let usage: Record<string, unknown> | undefined;
	let sawChoice = false;
	let sawDone = false;
	const tools = new Map<number, ToolAcc>();
	let nextToolIndex = 0;

	for (const payload of sseDataPayloads(text)) {
		if (payload.trim() === "[DONE]") {
			sawDone = true;
			break;
		}
		let frame: unknown;
		try {
			frame = JSON.parse(payload);
		} catch {
			throw new Error("SSE data frame was not JSON");
		}
		if (!isRecord(frame)) throw new Error("SSE data frame must be a JSON object");
		if (frame.error != null && finishReason === null) {
			throw new Error(`SSE error: ${errorText(frame.error)}`);
		}
		if (isRecord(frame.usage)) usage = frame.usage;
		const choice = Array.isArray(frame.choices) ? frame.choices[0] : undefined;
		if (!isRecord(choice)) continue;
		if (typeof choice.finish_reason === "string" && choice.finish_reason.trim()) {
			finishReason = choice.finish_reason;
		}
		const delta = choice.delta;
		if (!isRecord(delta) && finishReason === null) continue;
		sawChoice = true;
		if (isRecord(delta)) {
			if (typeof delta.content === "string") content += delta.content;
			if (typeof delta.reasoning_content === "string") reasoning += delta.reasoning_content;
			if (Array.isArray(delta.tool_calls)) {
				for (const part of delta.tool_calls) {
					if (!isRecord(part)) continue;
					const index = typeof part.index === "number" && Number.isInteger(part.index) && part.index >= 0
						? part.index
						: nextToolIndex;
					nextToolIndex = Math.max(nextToolIndex, index + 1);
					const acc = tools.get(index) ?? { id: "", name: "", arguments: "" };
					if (typeof part.id === "string" && part.id) acc.id = part.id;
					const fn = part.function;
					if (isRecord(fn)) {
						if (typeof fn.name === "string" && fn.name) acc.name = fn.name;
						if (typeof fn.arguments === "string") acc.arguments += fn.arguments;
					}
					tools.set(index, acc);
				}
			}
		}
	}

	if (!sawChoice) throw new Error("SSE stream ended without a chat completion");
	if (finishReason === null && !sawDone) throw new Error("SSE stream ended before the completion finished");

	const toolCalls = [...tools.entries()]
		.sort((a, b) => a[0] - b[0])
		.map(([, call]) => ({
			id: call.id,
			type: "function" as const,
			function: { name: call.name, arguments: call.arguments },
		}));
	// Match the non-streaming server: an empty role chunk plus tool calls stays null.
	const message: Record<string, unknown> = {
		role: "assistant",
		content: content.length > 0 || toolCalls.length === 0 ? content : null,
	};
	if (reasoning.length > 0) message.reasoning_content = reasoning;
	if (toolCalls.length > 0) message.tool_calls = toolCalls;

	const completion: Record<string, unknown> = {
		object: "chat.completion",
		choices: [{ index: 0, message, finish_reason: finishReason }],
	};
	if (usage) completion.usage = usage;
	return completion;
}

/** Read either a JSON chat completion or an SSE stream from one fetch response. */
export async function readChatCompletion(resp: Response): Promise<Record<string, unknown>> {
	const contentType = (resp.headers.get("content-type") ?? "").toLowerCase();
	if (contentType.includes("application/json")) {
		return (await resp.json()) as Record<string, unknown>;
	}
	const text = await resp.text();
	if (text.trimStart().startsWith("{")) {
		return JSON.parse(text) as Record<string, unknown>;
	}
	return assembleSseCompletion(text);
}

function dataLine(value: unknown): string {
	return `data: ${JSON.stringify(value)}`;
}

function assertToolFixture(completion: Record<string, unknown>, label: string): void {
	const choice = (completion.choices as Array<Record<string, unknown>>)[0];
	const message = choice?.message as Record<string, unknown>;
	const calls = message?.tool_calls as Array<{ function: { name: string; arguments: string } }>;
	const usage = completion.usage as { prompt_tokens?: number; prompt_tokens_details?: { cached_tokens?: number } };
	if (message?.content !== null) throw new Error(`${label}: tool-only content must stay null`);
	if (calls?.length !== 1 || calls[0]?.function.name !== "read_file" || calls[0]?.function.arguments !== '{"path":"a.ts"}') {
		throw new Error(`${label}: split tool-call arguments were not reassembled`);
	}
	if (choice?.finish_reason !== "tool_calls") throw new Error(`${label}: missing finish_reason`);
	if (usage?.prompt_tokens !== 10 || usage.prompt_tokens_details?.cached_tokens !== 2) {
		throw new Error(`${label}: usage chunk was dropped`);
	}
}

/** Prove the assembler against heartbeats, split tool calls, JSON fallback, and a delayed stream. */
export async function assertLiveStreamReader(): Promise<void> {
	const wrapped = withLiveStream({ model: "m", stream: false });
	const options = wrapped.stream_options as { include_usage?: boolean };
	if (wrapped.stream !== true || options.include_usage !== true) {
		throw new Error("withLiveStream must force stream and usage");
	}

	const toolStream = [
		": ping",
		"",
		dataLine({ choices: [{ index: 0, delta: { role: "assistant", content: "" }, finish_reason: null }] }),
		"",
		dataLine({
			choices: [{
				index: 0,
				delta: { tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "read_file", arguments: "" } }] },
				finish_reason: null,
			}],
		}),
		"",
		": ping",
		"",
		dataLine({
			choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '{"path":' } }] }, finish_reason: null }],
		}),
		"",
		dataLine({
			choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '"a.ts"}' } }] }, finish_reason: null }],
		}),
		"",
		dataLine({ choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }] }),
		"",
		dataLine({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 4, prompt_tokens_details: { cached_tokens: 2 } } }),
		"",
		"data: [DONE]",
		"",
	].join("\n");
	assertToolFixture(assembleSseCompletion(toolStream), "fixture");

	const textCompletion = assembleSseCompletion([
		dataLine({ choices: [{ delta: { role: "assistant", content: "" }, finish_reason: null }] }),
		"",
		dataLine({ choices: [{ delta: { content: "hel", reasoning_content: "ab" }, finish_reason: null }] }),
		"",
		dataLine({ choices: [{ delta: { content: "lo", reasoning_content: "c" }, finish_reason: null }] }),
		"",
		dataLine({ choices: [{ delta: {}, finish_reason: "stop" }] }),
		"",
		"data: [DONE]",
		"",
	].join("\n"));
	const textMessage = (textCompletion.choices as Array<{ message: Record<string, unknown> }>)[0]!.message;
	if (textMessage.content !== "hello" || textMessage.reasoning_content !== "abc") {
		throw new Error("text deltas were not concatenated");
	}

	const mixed = assembleSseCompletion([
		dataLine({ choices: [{ delta: { content: "note" }, finish_reason: null }] }),
		"",
		dataLine({
			choices: [{
				delta: {
					tool_calls: [
						{ index: 1, id: "b", function: { name: "grep_search", arguments: "B" } },
						{ index: 0, id: "a", function: { name: "read_file", arguments: "A" } },
					],
				},
				finish_reason: null,
			}],
		}),
		"",
		dataLine({ choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: "C" } }] }, finish_reason: "tool_calls" }] }),
		"",
		"data: [DONE]",
		"",
	].join("\n"));
	const mixedMessage = (mixed.choices as Array<{ message: { content: string; tool_calls: Array<{ function: { arguments: string } }> } }>)[0]!.message;
	if (mixedMessage.content !== "note" || mixedMessage.tool_calls.map((call) => call.function.arguments).join(",") !== "AC,B") {
		throw new Error("mixed content and tool-call indexes were reassembled out of order");
	}

	let errorThrown = false;
	try {
		assembleSseCompletion('data: {"error":{"message":"gpu lost","type":"server_error"}}\n\n');
	} catch (err) {
		errorThrown = err instanceof Error && err.message.includes("gpu lost");
	}
	if (!errorThrown) throw new Error("an SSE error frame must fail the round");

	let cutThrown = false;
	try {
		assembleSseCompletion('data: {"choices":[{"delta":{"content":"partial"},"finish_reason":null}]}\n\n');
	} catch (err) {
		cutThrown = err instanceof Error && err.message.includes("before the completion finished");
	}
	if (!cutThrown) throw new Error("a stream that stops before finish must fail the round");

	const jsonBody = { choices: [{ message: { role: "assistant", content: "ok" }, finish_reason: "stop" }] };
	const jsonResp = new Response(JSON.stringify(jsonBody), { headers: { "content-type": "application/json" } });
	const fromJson = await readChatCompletion(jsonResp);
	if ((fromJson.choices as Array<{ message: { content: string } }>)[0]?.message.content !== "ok") {
		throw new Error("JSON chat completions must still be accepted");
	}
	const plain = await readChatCompletion(new Response(`\n${JSON.stringify(jsonBody)}`, { headers: { "content-type": "text/plain" } }));
	if ((plain.choices as Array<{ message: { content: string } }>)[0]?.message.content !== "ok") {
		throw new Error("a JSON body without a JSON content type must still be accepted");
	}

	const server = Bun.serve({
		port: 0,
		hostname: "127.0.0.1",
		async fetch() {
			const encoder = new TextEncoder();
			const body = new ReadableStream<Uint8Array>({
				async start(controller) {
					await Bun.sleep(30);
					controller.enqueue(encoder.encode(": ping\n\n"));
					await Bun.sleep(20);
					controller.enqueue(encoder.encode(toolStream));
					controller.close();
				},
			});
			return new Response(body, { headers: { "content-type": "text/event-stream; charset=utf-8" } });
		},
	});
	try {
		const resp = await fetch(`http://127.0.0.1:${server.port}/v1/chat/completions`, { method: "POST" });
		assertToolFixture(await readChatCompletion(resp), "delayed stream");
	} finally {
		server.stop(true);
	}
}
