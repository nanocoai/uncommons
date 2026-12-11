// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Live Chrome WebGPU verification suite for Published Inkling 2 Mini Chat Protocol,
// 200,058-token `tokenizer.json`, Streaming Thinking/Tool Parser, and Multi-Turn KV Reuse Session.

import { InklingRealEngine } from "../runtime/inkling-real-engine.ts";
import { ByteLevelBpeTokenizer } from "./tokenizer.ts";
import {
	INKLING_EOS_TOKEN_ID,
	INKLING_PAD_TOKEN_ID,
	INKLING_SPECIAL_IDS,
	INKLING_SPECIAL_TOKENS,
	InklingChatSession,
	InklingResponseStreamParser,
	buildInklingParityTokenizerJson,
	createRealEngineBackend,
	formatInklingChatPrompt,
	loadInklingTokenizer,
	type InklingDecodeBackend,
	type InklingStreamEvent,
} from "./inkling-chat.ts";

interface CheckResult {
	name: string;
	pass: boolean;
	detail: string;
}

function el(tag: string, text?: string, cls?: string): HTMLElement {
	const e = document.createElement(tag);
	if (text !== undefined) e.textContent = text;
	if (cls) e.className = cls;
	return e;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
	if (a.length !== b.length) return Number.POSITIVE_INFINITY;
	let worst = 0;
	for (let i = 0; i < a.length; i++) {
		const av = a[i]!;
		const bv = b[i]!;
		if (!Number.isFinite(av) || !Number.isFinite(bv)) return Number.POSITIVE_INFINITY;
		const d = Math.abs(av - bv);
		if (d > worst) worst = d;
	}
	return worst;
}

function postProgress(msg: string): void {
	const s = document.getElementById("status");
	if (s) s.textContent = msg;
	void fetch("./api/progress", {
		method: "POST",
		headers: { "content-type": "text/plain" },
		body: msg,
	}).catch(() => {});
}

async function main(): Promise<void> {
	const root = document.getElementById("root")!;
	const checks: CheckResult[] = [];
	const gpuErrors: string[] = [];
	let devicesCreated = 0;
	let devicesDestroyed = 0;
	let device: GPUDevice | null = null;
	let adapterLabel = "unknown";
	let tokenizerMetrics: Record<string, number | boolean> = {};

	const releaseDevice = () => {
		if (device) {
			device.destroy();
			device = null;
			devicesDestroyed++;
		}
	};

	try {
		// 1. Exact chat_template.jinja parity: effort levels, system/user/assistant roles, validation guards
		postProgress("1/4 Checking Inkling 2 Mini chat_template.jinja formatting & tool protocol...");
		{
			const basic = formatInklingChatPrompt(
				[
					{ role: "system", content: "Be concise." },
					{ role: "user", content: "What is 2+2?" },
					{ role: "assistant", reasoning_content: "2+2=4", content: "4" },
					{ role: "user", content: "Multiply by 3." },
				],
				{ reasoningEffort: "none" },
			);
			const expectedBasic =
				"<|message_system|><|content_text|>Be concise.<|end_message|>" +
				"<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>" +
				"<|message_user|><|content_text|>What is 2+2?<|end_message|>" +
				"<|message_model|><|content_thinking|>2+2=4<|end_message|>" +
				"<|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>" +
				"<|message_user|><|content_text|>Multiply by 3.<|end_message|>";

			const effortOk =
				formatInklingChatPrompt([{ role: "user", content: "hi" }], { reasoningEffort: "max" }).includes("Thinking effort level: 0.99") &&
				formatInklingChatPrompt([{ role: "user", content: "hi" }], { reasoningEffort: "medium" }).includes("Thinking effort level: 0.7") &&
				formatInklingChatPrompt([], { reasoningEffort: 0.25 }) === "<|message_system|><|content_text|>Thinking effort level: 0.25<|end_message|>";

			let rejectedAudio = false;
			try {
				formatInklingChatPrompt([{ role: "user", content: [{ type: "input_audio" }] }]);
			} catch {
				rejectedAudio = true;
			}
			let rejectedBadEffort = false;
			try {
				formatInklingChatPrompt([{ role: "user", content: "x" }], { reasoningEffort: 1.5 });
			} catch {
				rejectedBadEffort = true;
			}

			const pass = basic === expectedBasic && effortOk && rejectedAudio && rejectedBadEffort;
			checks.push({
				name: "chat-template-effort-and-roles",
				pass,
				detail: `exact=${basic === expectedBasic} effortPresets=${effortOk} rejectAudio=${rejectedAudio} rejectEffort=${rejectedBadEffort}`,
			});
		}

		// 2. Exact chat_template.jinja tool_declare XML + canonical sorted tool_calls + tool_call_id lookup
		{
			const formatted = formatInklingChatPrompt(
				[
					{ role: "user", content: "Check weather in TLV" },
					{
						role: "assistant",
						reasoning_content: "Call weather tool",
						tool_calls: [
							{
								id: "tc_1",
								function: { name: "get_weather", arguments: { unit: "c", city: "Tel Aviv" } },
							},
						],
					},
					{ role: "tool", tool_call_id: "tc_1", content: '{"temp":24}' },
				],
				{
					reasoningEffort: "high",
					tools: [
						{
							type: "function",
							function: {
								name: "get_weather",
								description: "Fetch forecast",
								parameters: { type: "object", properties: { city: { type: "string" } } },
							},
						},
					],
				},
			);
			const expectedTools =
				'<|message_system|>tool_declare<|content_xml|>[{"description":"Fetch forecast","name":"get_weather","parameters":{"properties":{"city":{"type":"string"}},"type":"object"},"type":"function"}]<|end_message|>' +
				"<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" +
				"<|message_user|><|content_text|>Check weather in TLV<|end_message|>" +
				"<|message_model|><|content_thinking|>Call weather tool<|end_message|>" +
				'<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Tel Aviv","unit":"c"}}<|end_message|>' +
				"<|content_model_end_sampling|>" +
				'<|message_tool|>get_weather<|content_text|>{"temp":24}<|end_message|>';

			const pass = formatted === expectedTools;
			checks.push({
				name: "chat-template-tools-and-canonical-json",
				pass,
				detail: pass ? "exact tool_declare + sorted args + tool_call_id resolution" : `mismatch len=${formatted.length} vs ${expectedTools.length}`,
			});
		}

		// 3. Real 25 MB published thinkingmachines/Inkling-2-Mini@fcd43a4 tokenizer.json (200,058 tokens)
		postProgress("2/4 Loading real 200,058-token published Inkling tokenizer.json in Chrome...");
		const loadedTok = await loadInklingTokenizer("./fixture/published-tokenizer.json", {
			useOpfsCache: false,
		});
		const pubTok = loadedTok.tokenizer;
		{
			const specialMismatches: string[] = [];
			const pairs: [string, number][] = [
				[INKLING_SPECIAL_TOKENS.endOfText, INKLING_SPECIAL_IDS.endOfText],
				[INKLING_SPECIAL_TOKENS.messageUser, INKLING_SPECIAL_IDS.messageUser],
				[INKLING_SPECIAL_TOKENS.messageModel, INKLING_SPECIAL_IDS.messageModel],
				[INKLING_SPECIAL_TOKENS.messageSystem, INKLING_SPECIAL_IDS.messageSystem],
				[INKLING_SPECIAL_TOKENS.messageTool, INKLING_SPECIAL_IDS.messageTool],
				[INKLING_SPECIAL_TOKENS.contentText, INKLING_SPECIAL_IDS.contentText],
				[INKLING_SPECIAL_TOKENS.contentImage, INKLING_SPECIAL_IDS.contentImage],
				[INKLING_SPECIAL_TOKENS.contentModelEndSampling, INKLING_SPECIAL_IDS.contentModelEndSampling],
				[INKLING_SPECIAL_TOKENS.contentThinking, INKLING_SPECIAL_IDS.contentThinking],
				[INKLING_SPECIAL_TOKENS.endMessage, INKLING_SPECIAL_IDS.endMessage],
				[INKLING_SPECIAL_TOKENS.contentToolError, INKLING_SPECIAL_IDS.contentToolError],
				[INKLING_SPECIAL_TOKENS.contentXml, INKLING_SPECIAL_IDS.contentXml],
				[INKLING_SPECIAL_TOKENS.beginOfText, INKLING_SPECIAL_IDS.beginOfText],
				[INKLING_SPECIAL_TOKENS.contentInvokeToolJson, INKLING_SPECIAL_IDS.contentInvokeToolJson],
				[INKLING_SPECIAL_TOKENS.contentInvokeToolText, INKLING_SPECIAL_IDS.contentInvokeToolText],
			];
			for (const [tokStr, expectedId] of pairs) {
				const enc = pubTok.encode(tokStr);
				if (enc.length !== 1 || enc[0] !== expectedId) {
					specialMismatches.push(`${tokStr}:${JSON.stringify(enc)}!=${expectedId}`);
				}
			}
			const sample =
				"<|begin_of_text|>" +
				formatInklingChatPrompt([{ role: "user", content: "Hello 🚀 世界! Write `fn main() -> u32 { 40 }`." }], {
					reasoningEffort: "high",
				});
			const ids = pubTok.encode(sample);
			const rt = pubTok.decode(ids, { skipSpecialTokens: false });
			tokenizerMetrics = {
				vocabSize: pubTok.vocabSize,
				bytes: loadedTok.bytes,
				fetchMs: Number(loadedTok.fetchMs.toFixed(1)),
				buildMs: Number(loadedTok.buildMs.toFixed(1)),
				encodedLen: ids.length,
			};
			const pass = pubTok.vocabSize === 200058 && specialMismatches.length === 0 && rt === sample;
			checks.push({
				name: "published-tokenizer-200k-roundtrip",
				pass,
				detail: `vocab=${pubTok.vocabSize} specials=15/15 (${specialMismatches.length} mm) rt=${rt === sample} buildMs=${loadedTok.buildMs.toFixed(0)}`,
			});
		}

		// 4. Streaming parser parity: single-token vs random 1..8 speculative bursts + multi-byte UTF-8 + EOS truncation
		postProgress("3/4 Verifying streaming thinking/tool/text parser (1-tok vs K=1..8 bursts)...");
		{
			const fullStream =
				"<|message_model|><|content_thinking|>Step 1: check 🚀.<|end_message|>" +
				'<|message_model|>search<|content_invoke_tool_json|>{"name":"search","args":{"q":"WebGPU 40 tok/s","k":3}}<|end_message|>' +
				"<|message_model|><|content_thinking|> Step 2: summarize 世界.<|end_message|>" +
				"<|message_model|><|content_text|>Done: 40+ tok/s 🚀!<|end_message|>" +
				"<|content_model_end_sampling|><|message_model|><|content_text|>TRAILING_JUNK_MUST_DROP<|end_message|>";
			const streamIds = pubTok.encode(fullStream);

			// Single-token feed
			const p1 = new InklingResponseStreamParser();
			const d1 = pubTok.createStreamDecoder({ skipSpecialTokens: false });
			const stopSet = new Set([INKLING_EOS_TOKEN_ID, INKLING_PAD_TOKEN_ID]);
			const e1: InklingStreamEvent[] = [];
			for (const id of streamIds) {
				const r = p1.pushTokenIds([id], d1, stopSet);
				e1.push(...r.events);
				if (r.stoppedByEos) break;
			}
			const m1 = p1.finish().message;

			// Speculative burst feed (chunks of 3, 7, 2, 8, 5...)
			const pB = new InklingResponseStreamParser();
			const dB = pubTok.createStreamDecoder({ skipSpecialTokens: false });
			const burstSizes = [3, 7, 2, 8, 5, 4, 6, 8];
			let pos = 0;
			let bi = 0;
			while (pos < streamIds.length) {
				const sz = burstSizes[bi++ % burstSizes.length]!;
				const r = pB.pushTokenIds(streamIds.slice(pos, pos + sz), dB, stopSet);
				pos += r.consumed;
				if (r.stoppedByEos) break;
			}
			const mB = pB.finish().message;

			const expectedReasoning = "Step 1: check 🚀. Step 2: summarize 世界.";
			const expectedContent = "Done: 40+ tok/s 🚀!";
			const pass =
				m1.stoppedByEos &&
				mB.stoppedByEos &&
				m1.reasoning_content === expectedReasoning &&
				mB.reasoning_content === expectedReasoning &&
				m1.content === expectedContent &&
				mB.content === expectedContent &&
				m1.tool_calls.length === 1 &&
				mB.tool_calls.length === 1 &&
				m1.tool_calls[0]!.function.name === "search" &&
				JSON.stringify(m1.tool_calls[0]!.function.arguments) === '{"q":"WebGPU 40 tok/s","k":3}' &&
				JSON.stringify(mB.tool_calls[0]!.function.arguments) === '{"q":"WebGPU 40 tok/s","k":3}' &&
				!m1.content.includes("TRAILING_JUNK") &&
				!mB.content.includes("TRAILING_JUNK") &&
				e1.some((e) => e.type === "thinking_delta") &&
				e1.some((e) => e.type === "tool_call") &&
				e1.some((e) => e.type === "text_delta");
			checks.push({
				name: "stream-parser-single-vs-burst",
				pass,
				detail: `tokens=${streamIds.length} thinking="${m1.reasoning_content.slice(0, 18)}.." tools=${m1.tool_calls.length} eosTrunc=${mB.stoppedByEos && !mB.content.includes("TRAILING")}`,
			});
		}

		// 5. Speculative burst session backend + multi-turn KV reuse + EOS/Abort guards
		{
			const turn1Out = pubTok.encode(
				"<|message_model|><|content_thinking|>Think.<|end_message|><|message_model|><|content_text|>Answer A<|end_message|><|content_model_end_sampling|>",
			);
			const turn2Out = pubTok.encode(
				"<|message_model|><|content_text|>Answer B<|end_message|><|content_model_end_sampling|>",
			);
			let turnIdx = 0;
			let outCursor = 0;
			let resets = 0;
			const mockSpecBackend: InklingDecodeBackend = {
				mode: "speculative",
				reset() {
					resets++;
				},
				async prefillDelta() {
					outCursor = 0;
					const seq = turnIdx === 0 ? turn1Out : turn2Out;
					turnIdx++;
					return { nextToken: seq[outCursor++]!, gpuMs: 1.0 };
				},
				async stepFromAnchor(_anchor, maxEmit) {
					const seq = turnIdx === 1 ? turn1Out : turn2Out;
					const take = Math.min(4, maxEmit, seq.length - outCursor);
					const emitted = seq.slice(outCursor, outCursor + take);
					outCursor += take;
					return {
						emittedTokens: emitted,
						nextAnchor: emitted[emitted.length - 1] ?? INKLING_EOS_TOKEN_ID,
						drafted: 4,
						accepted: Math.max(0, emitted.length - 1),
						gpuMs: 2.0,
					};
				},
			};

			const sess = new InklingChatSession(pubTok, mockSpecBackend, "System rules");
			const deltas: string[] = [];
			const r1 = await sess.sendUserMessage("Question 1", {
				maxNewTokens: 64,
				onEvent: (e) => {
					if (e.text) deltas.push(e.text);
				},
			});
			const r2 = await sess.sendUserMessage("Question 2", { maxNewTokens: 64 });
			const pass =
				resets === 0 &&
				r1.stopReason === "eos" &&
				r1.message.reasoning_content === "Think." &&
				r1.message.content === "Answer A" &&
				r1.draftedTokens > 0 &&
				r2.stopReason === "eos" &&
				r2.message.content === "Answer B" &&
				r2.reusedKvTokens > r1.promptTokenIds.length &&
				r2.prefilledTokens < r2.promptTokenIds.length &&
				deltas.join("") === "Think.Answer A";
			checks.push({
				name: "speculative-burst-session-backend",
				pass,
				detail: `turn2 reusedKV=${r2.reusedKvTokens}/${r2.promptTokenIds.length} (delta=${r2.prefilledTokens}, resets=${resets}) acc=${r1.acceptedTokens}/${r1.draftedTokens}`,
			});
		}

		// 6. EOS, maxNewTokens, and AbortSignal guards
		{
			const ac = new AbortController();
			const seq = pubTok.encode("<|message_model|><|content_text|>alpha beta gamma delta epsilon<|end_message|><|content_model_end_sampling|>");
			let idx = 0;
			const slowBackend: InklingDecodeBackend = {
				mode: "single",
				reset() {
					idx = 0;
				},
				async prefillDelta() {
					idx = 0;
					return { nextToken: seq[idx++]!, gpuMs: 0.1 };
				},
				async stepFromAnchor() {
					if (idx === 3) ac.abort();
					const tok = seq[idx++] ?? INKLING_EOS_TOKEN_ID;
					return { emittedTokens: [tok], nextAnchor: tok, drafted: 0, accepted: 0, gpuMs: 0.1 };
				},
			};
			const sLen = new InklingChatSession(pubTok, slowBackend);
			const rLen = await sLen.sendUserMessage("hi", { maxNewTokens: 2 });
			const sAbort = new InklingChatSession(pubTok, slowBackend);
			const rAbort = await sAbort.sendUserMessage("hi", { maxNewTokens: 32, signal: ac.signal });
			const pass = rLen.stopReason === "length" && rLen.generatedTokenIds.length === 2 && rAbort.stopReason === "aborted" && rAbort.generatedTokenIds.length < seq.length;
			checks.push({
				name: "eos-max-tokens-and-abort-guards",
				pass,
				detail: `lenStop=${rLen.stopReason}(${rLen.generatedTokenIds.length}) abortStop=${rAbort.stopReason}(${rAbort.generatedTokenIds.length})`,
			});
		}

		// 7. Live Chrome WebGPU 48-Visit InklingRealEngine Multi-Turn KV Prefix Reuse Parity
		postProgress("4/4 Running live Chrome WebGPU 48-visit InklingRealEngine multi-turn KV reuse parity...");
		{
			const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
			if (!adapter) throw new Error("WebGPU adapter unavailable");
			adapterLabel = `${adapter.info.vendor || "gpu"} / ${adapter.info.architecture || "webgpu"}`;
			const features: GPUFeatureName[] = [];
			if (adapter.features.has("subgroups")) features.push("subgroups");
			if (adapter.features.has("timestamp-query")) features.push("timestamp-query");
			device = await adapter.requestDevice({ requiredFeatures: features });
			devicesCreated++;
			device.addEventListener("uncapturederror", (ev) => gpuErrors.push(ev.error.message));

			const compactTok = new ByteLevelBpeTokenizer(buildInklingParityTokenizerJson(320));
			const engineUrls = {
				safetensorsUrl: "./fixture/model.safetensors",
				configUrl: "./fixture/config.json",
				quantConfigUrl: "./fixture/hf_quant_config.json",
			};
			const engSess = await InklingRealEngine.fromUrl(device, engineUrls, {
				kvFormat: "f16",
				maxGlobalPositions: 256,
				maxBankBytes: 4 * 1024 * 1024,
			});
			const engRef = await InklingRealEngine.fromUrl(device, engineUrls, {
				kvFormat: "f16",
				maxGlobalPositions: 256,
				maxBankBytes: 4 * 1024 * 1024,
			});
			try {
				const sess = new InklingChatSession(compactTok, createRealEngineBackend(engSess));
				const turn1 = await sess.sendUserMessage("Hi!", { maxNewTokens: 1, reasoningEffort: "none" });
				const turn2 = await sess.sendUserMessage("Go", { maxNewTokens: 3, reasoningEffort: "none" });

				// Compare Turn 2 incremental KV-reusing decode against fresh full-prompt prefill from pos 0
				const refPre = await engRef.prefill(turn2.promptTokenIds, { readLogits: true });
				const refGen = [refPre.nextToken];
				let refNext = refPre.nextToken;
				for (let s = 1; s < turn2.generatedTokenIds.length; s++) {
					const step = await engRef.forwardToken(refNext);
					refGen.push(step.nextToken);
					refNext = step.nextToken;
				}

				// Verify Turn 2 next-token logits after incremental KV reuse match fresh full-history prefill to < 1e-4
				const lastTok = turn2.generatedTokenIds[turn2.generatedTokenIds.length - 1]!;
				const sessLogitStep = await engSess.forwardToken(lastTok, { readLogits: true });
				const refLogitStep = await engRef.forwardToken(lastTok, { readLogits: true });
				let tokenMismatches = 0;
				for (let i = 0; i < turn2.generatedTokenIds.length; i++) {
					if (turn2.generatedTokenIds[i] !== refGen[i]) tokenMismatches++;
				}
				if (sessLogitStep.nextToken !== refLogitStep.nextToken) tokenMismatches++;
				const logitDiff = maxAbsDiff(sessLogitStep.logits!, refLogitStep.logits!);
				const kvReused = turn2.reusedKvTokens === turn1.promptTokenIds.length && turn2.prefilledTokens < turn2.promptTokenIds.length;
				const pass = kvReused && tokenMismatches === 0 && logitDiff < 1e-4 && turn2.ttftMs > 0;
				checks.push({
					name: "multiturn-kv-delta-prefill-parity",
					pass,
					detail: `turn2 reusedKV=${turn2.reusedKvTokens}/${turn2.promptTokenIds.length} (delta=${turn2.prefilledTokens}) logitΔ=${logitDiff.toExponential(2)} mm=${tokenMismatches}/${turn2.generatedTokenIds.length + 1}`,
				});
			} finally {
				engSess.destroy();
				engRef.destroy();
			}

			// 7b. Pipelined streaming decode: decodeStream stop bookkeeping and the pipelined chat backend, both
			// checked against the serial path on separate engines (an independent token stream).
			postProgress("4/4 Checking pipelined streaming decode against serial decode...");
			const engPipe = await InklingRealEngine.fromUrl(device, engineUrls, {
				kvFormat: "f16",
				maxGlobalPositions: 256,
				maxBankBytes: 4 * 1024 * 1024,
			});
			const engSerial = await InklingRealEngine.fromUrl(device, engineUrls, {
				kvFormat: "f16",
				maxGlobalPositions: 256,
				maxBankBytes: 4 * 1024 * 1024,
			});
			try {
				const prompt = [3, 17, 42, 108];
				const problems: string[] = [];
				// Serial reference: 9 tokens after the prompt's prediction.
				const refAnchor = (await engSerial.prefill(prompt)).nextToken;
				const ref = await engSerial.decodeStream(refAnchor, { maxNewTokens: 9, stopTokenIds: [], pipelined: false });
				if (ref.tokenIds.length !== 9 || ref.fedTokenIds.length !== 9) problems.push("serial reference length");
				// Each stop rule ends the first stream after 3 tokens; continuing from nextAnchor must rebuild the reference.
				const stopRules = [
					{ name: "callback", make: () => ({ onToken: (_t: number, i: number) => i < 2 }) },
					{ name: "stop-id", make: () => ({ stopTokenIds: [ref.tokenIds[2]!] }) },
					{
						name: "abort",
						make: () => {
							const ctl = new AbortController();
							return { signal: ctl.signal, onToken: (_t: number, i: number) => { if (i === 2) ctl.abort(); } };
						},
					},
				];
				const extraFed: number[] = [];
				const expectReason = { callback: "callback", "stop-id": "stop", abort: "aborted" } as const;
				const firstStopAt = (ids: number[]) => ids.indexOf(ref.tokenIds[2]!);
				for (const rule of stopRules) {
					engPipe.reset();
					const anchor = (await engPipe.prefill(prompt)).nextToken;
					const first = await engPipe.decodeStream(anchor, { maxNewTokens: 9, stopTokenIds: [], ...rule.make() });
					const extra = first.fedTokenIds.length - first.tokenIds.length;
					extraFed.push(extra);
					const delivered = extra === 1 ? [...first.tokenIds, first.nextAnchor] : [...first.tokenIds];
					const rest = await engPipe.decodeStream(first.nextAnchor, {
						maxNewTokens: 9 - delivered.length,
						stopTokenIds: [],
					});
					const joined = [...delivered, ...rest.tokenIds];
					const expectedLen = rule.name === "stop-id" ? firstStopAt(ref.tokenIds) + 1 : 3;
					const fedOk = first.fedTokenIds[0] === anchor &&
						first.fedTokenIds.slice(1).every((t, i) => t === first.tokenIds[i]) && (extra === 0 || extra === 1);
					if (first.tokenIds.length !== expectedLen || first.stopReason !== expectReason[rule.name as keyof typeof expectReason]) {
						problems.push(`${rule.name}: emitted ${first.tokenIds.length} (${first.stopReason})`);
					}
					if (!fedOk) problems.push(`${rule.name}: fed tokens`);
					if (joined.join() !== ref.tokenIds.join()) problems.push(`${rule.name}: continuation differs`);
				}
				// The pipelined chat backend over three turns must match the serial backend token for token.
				const sessPipe = new InklingChatSession(compactTok, createRealEngineBackend(engPipe, { pipelined: true }));
				const sessSerial = new InklingChatSession(compactTok, createRealEngineBackend(engSerial));
				engPipe.reset();
				engSerial.reset();
				const reused: string[] = [];
				const turns: Array<[string, number]> = [["Hi!", 6], ["Go", 5], ["More", 7]];
				for (const [i, [text, max]] of turns.entries()) {
					const a = await sessPipe.sendUserMessage(text, { maxNewTokens: max, reasoningEffort: "none" });
					const b = await sessSerial.sendUserMessage(text, { maxNewTokens: max, reasoningEffort: "none" });
					if (a.generatedTokenIds.join() !== b.generatedTokenIds.join() || a.stopReason !== b.stopReason) {
						problems.push(`turn ${i + 1}: pipelined ${a.generatedTokenIds.join("/")} vs serial ${b.generatedTokenIds.join("/")}`);
					}
					const lag = sessPipe.committedLength - sessSerial.committedLength;
					if (lag !== 0 && lag !== 1) problems.push(`turn ${i + 1}: committed ${sessPipe.committedLength} vs ${sessSerial.committedLength}`);
					// Reuse depends on the template re-encoding the random fixture output, so it is reported, not required.
					if (i > 0) reused.push(`${a.reusedKvTokens}/${b.reusedKvTokens}`);
				}
				checks.push({
					name: "pipelined-stream-decode-parity",
					pass: problems.length === 0,
					detail: problems.length
						? problems.join("; ")
						: `3 stop rules rebuild the serial stream (extra fed ${extraFed.join("/")}), 3 pipelined chat turns = serial, reusedKV pipelined/serial ${reused.join(" ")}`,
				});
			} finally {
				engPipe.destroy();
				engSerial.destroy();
			}
			releaseDevice();
		}

		// 8. GPU lifecycle & zero error check
		checks.push({
			name: "gpu-lifecycle-zero-errors",
			pass: devicesCreated === 1 && devicesDestroyed === 1 && gpuErrors.length === 0,
			detail: `devices=${devicesCreated}/${devicesDestroyed} gpuErrors=${gpuErrors.length}`,
		});

		const passed = checks.filter((c) => c.pass).length;
		const ok = passed === checks.length && gpuErrors.length === 0;
		const payload = {
			ok,
			adapter: adapterLabel,
			checksPassed: passed,
			checksTotal: checks.length,
			tokenizerMetrics,
			gpuLifecycle: { devicesCreated, devicesDestroyed },
			gpuErrors,
			checks,
		};

		const statusEl = document.getElementById("status")!;
		statusEl.textContent = `${adapterLabel} · ${passed}/${checks.length} ${ok ? "PASS" : "FAIL"} · 200K published tokenizer (${tokenizerMetrics.buildMs}ms) · devices ${devicesCreated}/${devicesDestroyed} · GPU errs=${gpuErrors.length}`;
		statusEl.className = ok ? "sub ok" : "sub fail";

		const tbl = el("table");
		const thead = el("thead");
		const hr = el("tr");
		for (const h of ["Check", "Status", "Detail"]) hr.append(el("th", h));
		thead.append(hr);
		const tbody = el("tbody");
		for (const c of checks) {
			const tr = el("tr");
			tr.append(el("td", c.name), el("td", c.pass ? "PASS" : "FAIL", c.pass ? "ok" : "fail"), el("td", c.detail));
			tbody.append(tr);
		}
		tbl.append(thead, tbody);
		root.append(tbl);

		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(payload),
		});
	} catch (err: unknown) {
		releaseDevice();
		const msg = err instanceof Error ? err.stack || err.message : String(err);
		const statusEl = document.getElementById("status");
		if (statusEl) {
			statusEl.textContent = `ERROR: ${err instanceof Error ? err.message : String(err)}`;
			statusEl.className = "sub fail";
		}
		await fetch("./api/result", {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify({
				ok: false,
				error: msg,
				gpuLifecycle: { devicesCreated, devicesDestroyed },
				gpuErrors,
				checks,
			}),
		}).catch(() => {});
	}
}

void main();
