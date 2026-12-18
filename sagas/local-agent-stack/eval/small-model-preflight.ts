#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Usage:
//   bun sagas/local-agent-stack/eval/small-model-preflight.ts --self-check
//   bun sagas/local-agent-stack/eval/small-model-preflight.ts --manifest-out preflight-manifest.json
//   bun sagas/local-agent-stack/eval/small-model-preflight.ts --audit --base-url http://127.0.0.1:8000/v1 --model raon --out audit.json

import fs from "node:fs";
import path from "node:path";
import { readChatCompletion, withLiveStream } from "./sse-chat-completion.ts";

export interface SmallModelArm {
	arm: string;
	baseModel: string;
	quantRepo: string;
	file: string;
	quantization: "Q4_K_M";
	expectedBytes: number;
	license: string;
}

export const SMALL_MODEL_ARMS: readonly SmallModelArm[] = [
	{
		arm: "raon-1-nano",
		baseModel: "KRAFTON/Raon-1-nano",
		quantRepo: "KRAFTON/Raon-1-nano-gguf",
		file: "raon-1-nano-Q4_K_M.gguf",
		quantization: "Q4_K_M",
		expectedBytes: 2_082_677_632,
		license: "apache-2.0",
	},
	{
		arm: "qwen3.5-0.8b",
		baseModel: "Qwen/Qwen3.5-0.8B",
		quantRepo: "unsloth/Qwen3.5-0.8B-GGUF",
		file: "Qwen3.5-0.8B-Q4_K_M.gguf",
		quantization: "Q4_K_M",
		expectedBytes: 532_517_120,
		license: "apache-2.0",
	},
	{
		arm: "aion-1.0-instruct-2.3b",
		baseModel: "microsoft/Aion-1.0-Instruct-2.3B",
		quantRepo: "Xylolabs/Aion-1.0-Instruct-2.3B-GGUF",
		file: "Aion-1.0-Instruct-2.3B-Q4_K_M.gguf",
		quantization: "Q4_K_M",
		expectedBytes: 1_573_133_856,
		license: "mit",
	},
];

interface ParserAudit {
	arm: string;
	model: string;
	status: "pass" | "fail" | "inconclusive";
	structuredToolCalls: number;
	unparsedToolCallRounds: number;
	detail: string;
}

interface ChatResponse {
	choices?: Array<{
		message?: {
			content?: string | null;
			tool_calls?: unknown[];
		};
	}>;
}

// Raon and Qwen emit <tool_call><function=...><parameter=...>. Aion emits <|tool_call|>{"name","arguments"}.
// Match an unclosed outer tag, and a leftover inner block after a server strips the wrapper.
const TOOL_CALL_MARKER = /<\|?tool_call\b/;
const XML_FUNCTION_MARKER = /<function=|<parameter=/;
const BARE_TOOL_CALL_JSON = /^\s*(?:```(?:json)?\s*)?\[?\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:/;

export function looksLikeUnparsedToolCall(content: string): boolean {
	return TOOL_CALL_MARKER.test(content) || XML_FUNCTION_MARKER.test(content) || BARE_TOOL_CALL_JSON.test(content);
}

// With structured calls present, require a complete raw block rather than a marker mention.
// This narrower rule belongs to the one-read preflight, not the shared Wave 1 detector.
const COMPLETE_XML_CALL = /<tool_call>\s*<function=[\w.-]+>(?:[^<]|<(?!\/?tool_call>))*<\/function>\s*<\/tool_call>/;
const COMPLETE_PIPE_CALL = /<\|tool_call\|>\s*(\{(?:[^<]|<(?!\|\/?tool_call\|>))*\})\s*<\|\/tool_call\|>/g;

function hasCompleteRawToolCall(content: string): boolean {
	if (COMPLETE_XML_CALL.test(content)) return true;
	for (const [, body] of content.matchAll(COMPLETE_PIPE_CALL)) {
		if (body && BARE_TOOL_CALL_JSON.test(body)) return true;
	}
	return false;
}

const AUDIT_READ_PATH = "inference/models.json";

function isRequestedReadFileCall(call: unknown): boolean {
	if (!call || typeof call !== "object") return false;
	const fn = (call as { function?: { name?: unknown; arguments?: unknown } }).function;
	if (fn?.name !== "read_file") return false;
	let args = fn.arguments;
	if (typeof args === "string") {
		try { args = JSON.parse(args); } catch { return false; }
	}
	const filePath = args && typeof args === "object" && !Array.isArray(args) ? (args as { path?: unknown }).path : undefined;
	return filePath === AUDIT_READ_PATH;
}

export function auditParserPayload(arm: string, model: string, payload: ChatResponse): ParserAudit {
	const message = payload.choices?.[0]?.message;
	const calls = Array.isArray(message?.tool_calls) ? message.tool_calls : [];
	const content = typeof message?.content === "string" ? message.content : "";
	const unparsedToolCallRounds = (calls.length === 0 ? looksLikeUnparsedToolCall(content) : hasCompleteRawToolCall(content)) ? 1 : 0;
	if (unparsedToolCallRounds > 0) {
		return {
			arm,
			model,
			status: "fail",
			structuredToolCalls: calls.length,
			unparsedToolCallRounds,
			detail: calls.length === 0
				? "Tool call markup remained in content with empty structured tool_calls; fix the server parser before scoring."
				: "A raw tool call remained in content alongside structured tool_calls; fix the server parser before scoring.",
		};
	}
	if (calls.length > 0) {
		const matches = calls.length === 1 && isRequestedReadFileCall(calls[0]);
		return {
			arm,
			model,
			status: matches ? "pass" : "fail",
			structuredToolCalls: calls.length,
			unparsedToolCallRounds: 0,
			detail: matches
				? `Received one read_file call for ${AUDIT_READ_PATH}.`
				: `Expected one read_file call with path ${AUDIT_READ_PATH}; received ${calls.length} structured call(s).`,
		};
	}
	return {
		arm,
		model,
		status: "inconclusive",
		structuredToolCalls: 0,
		unparsedToolCallRounds: 0,
		detail: "No tool call was attempted; rerun the preflight before scoring.",
	};
}

export async function auditEndpoint(opts: {
	arm: string;
	baseUrl: string;
	model: string;
	apiKey?: string;
	timeoutMs?: number;
}): Promise<ParserAudit> {
	const headers: Record<string, string> = { "content-type": "application/json" };
	if (opts.apiKey) headers.authorization = `Bearer ${opts.apiKey}`;
	const response = await fetch(`${opts.baseUrl.replace(/\/+$/, "")}/chat/completions`, {
		method: "POST",
		headers,
		body: JSON.stringify(withLiveStream({
			model: opts.model,
			messages: [
				{ role: "system", content: "You are a precise repository assistant. Use the available tool when asked." },
				{ role: "user", content: `Call read_file once for ${AUDIT_READ_PATH}. Do not answer in prose.` },
			],
			tools: [{
				type: "function",
				function: {
					name: "read_file",
					description: "Read a repository file.",
					parameters: {
						type: "object",
						properties: { path: { type: "string" } },
						required: ["path"],
					},
				},
			}],
			tool_choice: "auto",
			temperature: 0,
			max_tokens: 512,
		})),
		signal: AbortSignal.timeout(opts.timeoutMs ?? 120_000),
		// timeout:false disables Bun's idle timer. Streaming keeps a quiet guest
		// connection alive the same way the Pass 0 and Wave 1 runners do.
		timeout: false,
	} as RequestInit & { timeout?: boolean });
	if (!response.ok) throw new Error(`Parser audit HTTP ${response.status}: ${(await response.text()).slice(0, 240)}`);
	return auditParserPayload(opts.arm, opts.model, await readChatCompletion(response) as ChatResponse);
}

export async function fetchManifest(checkedAt = new Date().toISOString()) {
	const arms = [];
	for (const arm of SMALL_MODEL_ARMS) {
		const sourceUrl = `https://huggingface.co/api/models/${arm.quantRepo}/tree/main?recursive=true&expand=true`;
		const response = await fetch(sourceUrl);
		if (!response.ok) throw new Error(`${arm.quantRepo}: HF API HTTP ${response.status}`);
		const files = await response.json() as Array<{ path: string; size?: number }>;
		const selected = files.find((file) => file.path === arm.file);
		if (!selected) throw new Error(`${arm.quantRepo}: missing ${arm.file}`);
		if (selected.size !== arm.expectedBytes) {
			throw new Error(`${arm.quantRepo}/${arm.file}: expected ${arm.expectedBytes} bytes, got ${selected.size}`);
		}
		arms.push({ ...arm, downloadBytes: selected.size, sourceUrl });
	}
	return { checkedAt, quantization: "Q4_K_M", arms };
}

function writeJson(outPath: string, value: unknown): void {
	fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
	fs.writeFileSync(outPath, JSON.stringify(value, null, 2) + "\n", "utf8");
}

async function selfCheck(): Promise<void> {
	const server = Bun.serve({
		hostname: "127.0.0.1",
		port: 0,
		async fetch(request: Request) {
			const payload = await request.json() as { stream?: boolean; stream_options?: { include_usage?: boolean } };
			if (payload.stream !== true || payload.stream_options?.include_usage !== true) {
				return Response.json({ error: "preflight must request a live stream" }, { status: 400 });
			}
			const [, mode, argument] = new URL(request.url).pathname.split("/");
			if (mode === "sse") {
				const frames = [
					": ping",
					"",
					`data: ${JSON.stringify({ choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: "call_sse", type: "function", function: { name: "read_file", arguments: "" } }] }, finish_reason: null }] })}`,
					"",
					`data: ${JSON.stringify({ choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '{"path":"inference/models.json"}' } }] }, finish_reason: null }] })}`,
					"",
					`data: ${JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }] })}`,
					"",
					"data: [DONE]",
					"",
				].join("\n");
				return new Response(frames, { headers: { "content-type": "text/event-stream" } });
			}
			if (mode === "invalid-entry") {
				const value = JSON.parse(decodeURIComponent(argument!));
				return Response.json({ choices: [{ message: { tool_calls: [value] } }] });
			}
			if (mode === "structured" || mode === "wrongpath" || mode === "duplicate") {
				const call = { function: { name: "read_file", arguments: JSON.stringify({
					path: mode === "wrongpath" ? "README.md" : "inference/models.json",
				}) } };
				return Response.json({ choices: [{ message: { content: null, tool_calls: mode === "duplicate" ? [call, call] : [call] } }] });
			}
			if (mode === "broken") {
				return Response.json({ choices: [{ message: { content: null, tool_calls: [{ function: { name: "read_file", arguments: "{broken json" } }] } }] });
			}
			if (mode === "wrongname") {
				return Response.json({ choices: [{ message: { content: null, tool_calls: [{ function: { name: "", arguments: "{\"path\":\"inference/models.json\"}" } }] } }] });
			}
			if (mode === "objargs") {
				return Response.json({ choices: [{ message: { content: null, tool_calls: [{ function: { name: "read_file", arguments: { path: "inference/models.json" } } }] } }] });
			}
			if (mode === "xml") {
				return Response.json({ choices: [{ message: { content: "<tool_call><function=read_file></tool_call>", tool_calls: [] } }] });
			}
			if (mode === "pipe") {
				return Response.json({ choices: [{ message: { content: "<|tool_call|>{\"name\": \"read_file\", \"arguments\": {\"path\": \"inference/models.json\"}}<|/tool_call|>", tool_calls: [] } }] });
			}
			if (mode === "bare") {
				return Response.json({ choices: [{ message: { content: "{\"name\": \"read_file\", \"arguments\": {\"path\": \"inference/models.json\"}}", tool_calls: [] } }] });
			}
			if (mode === "functionxml") {
				return Response.json({ choices: [{ message: { content: "<function=read_file>\n<parameter=path>\ninference/models.json\n</parameter>\n</function>", tool_calls: [] } }] });
			}
			if (mode === "partial") {
				return Response.json({ choices: [{ message: { content: "<tool_call", tool_calls: [] } }] });
			}
			return Response.json({ choices: [{ message: { content: "I can inspect that file.", tool_calls: [] } }] });
		},
	});
	try {
		const origin = `http://127.0.0.1:${server.port}`;
		const structured = await auditEndpoint({ arm: "structured", baseUrl: `${origin}/structured/v1`, model: "mock" });
		const objArgs = await auditEndpoint({ arm: "objargs", baseUrl: `${origin}/objargs/v1`, model: "mock" });
		const broken = await auditEndpoint({ arm: "broken", baseUrl: `${origin}/broken/v1`, model: "mock" });
		const wrongName = await auditEndpoint({ arm: "wrongname", baseUrl: `${origin}/wrongname/v1`, model: "mock" });
		const xml = await auditEndpoint({ arm: "xml", baseUrl: `${origin}/xml/v1`, model: "mock" });
		const pipe = await auditEndpoint({ arm: "pipe", baseUrl: `${origin}/pipe/v1`, model: "mock" });
		const bare = await auditEndpoint({ arm: "bare", baseUrl: `${origin}/bare/v1`, model: "mock" });
		const functionXml = await auditEndpoint({ arm: "functionxml", baseUrl: `${origin}/functionxml/v1`, model: "mock" });
		const partial = await auditEndpoint({ arm: "partial", baseUrl: `${origin}/partial/v1`, model: "mock" });
		const plain = await auditEndpoint({ arm: "plain", baseUrl: `${origin}/plain/v1`, model: "mock" });
		if (structured.status !== "pass" || structured.structuredToolCalls !== 1) throw new Error("Structured call rejected");
		if (objArgs.status !== "pass") throw new Error("Object-valued arguments rejected");
		const wrongPath = await auditEndpoint({ arm: "wrongpath", baseUrl: `${origin}/wrongpath/v1`, model: "mock" });
		const duplicate = await auditEndpoint({ arm: "duplicate", baseUrl: `${origin}/duplicate/v1`, model: "mock" });
		if (wrongPath.status !== "fail" || wrongPath.structuredToolCalls !== 1) throw new Error("Wrong path accepted");
		if (duplicate.status !== "fail" || duplicate.structuredToolCalls !== 2) throw new Error("Duplicate read accepted");
		if (broken.status !== "fail" || wrongName.status !== "fail") throw new Error("Malformed structured call not rejected");
		for (const value of [false, 0, "", null]) {
			const encoded = encodeURIComponent(JSON.stringify(value));
			const invalid = await auditEndpoint({ arm: "invalid-entry", baseUrl: `${origin}/invalid-entry/${encoded}/v1`, model: "mock" });
			if (invalid.status !== "fail") throw new Error(`Invalid structured call accepted: ${JSON.stringify(value)}`);
		}
		if (xml.status !== "fail" || xml.unparsedToolCallRounds !== 1) throw new Error("XML leak not rejected");
		if (pipe.status !== "fail" || bare.status !== "fail") throw new Error("Aion-style or bare JSON leak not rejected");
		if (functionXml.status !== "fail" || functionXml.unparsedToolCallRounds !== 1) throw new Error("Leftover function tag not rejected");
		if (partial.status !== "fail" || partial.unparsedToolCallRounds !== 1) throw new Error("Unclosed tool_call tag not rejected");
		if (plain.status !== "inconclusive" || plain.unparsedToolCallRounds !== 0) throw new Error("Plain response misclassified");
		const streamed = await auditEndpoint({ arm: "sse", baseUrl: `${origin}/sse/v1`, model: "mock" });
		if (streamed.status !== "pass" || streamed.structuredToolCalls !== 1) throw new Error("Streamed tool call rejected");
		console.log(JSON.stringify({ self_check: "PASS", structured: "PASS", object_args: "PASS", broken_args: "REJECTED", wrong_name: "REJECTED", wrong_path: "REJECTED", duplicate: "REJECTED", xml_leak: "REJECTED", pipe_leak: "REJECTED", bare_json_leak: "REJECTED", function_xml_leak: "REJECTED", partial_tag: "REJECTED", plain: "INCONCLUSIVE", streamed_tool_call: "PASS" }, null, 2));
	} finally {
		server.stop(true);
	}
}

async function main(): Promise<void> {
	const args = process.argv.slice(2);
	const opt = (flag: string) => {
		const index = args.indexOf(flag);
		return index >= 0 ? args[index + 1] : undefined;
	};
	if (args.includes("--self-check")) {
		await selfCheck();
		return;
	}
	const manifestOut = opt("--manifest-out");
	if (manifestOut) {
		const manifest = await fetchManifest();
		writeJson(manifestOut, manifest);
		console.log(JSON.stringify(manifest, null, 2));
		return;
	}
	if (args.includes("--audit")) {
		const baseUrl = opt("--base-url");
		const model = opt("--model");
		if (!baseUrl || !model) throw new Error("--audit requires --base-url and --model");
		const audit = await auditEndpoint({
			arm: opt("--arm") ?? model,
			baseUrl,
			model,
			apiKey: opt("--api-key") ?? process.env.OPENAI_API_KEY,
			timeoutMs: opt("--timeout-ms") ? Number(opt("--timeout-ms")) : undefined,
		});
		const out = opt("--out");
		if (out) writeJson(out, audit);
		console.log(JSON.stringify(audit, null, 2));
		if (audit.status !== "pass") process.exitCode = 1;
		return;
	}
	throw new Error("Use --self-check, --manifest-out <file>, or --audit --base-url <url> --model <id>");
}

if (import.meta.main) {
	main().catch((error) => {
		console.error(error instanceof Error ? error.message : String(error));
		process.exit(1);
	});
}
