#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Deterministic behavioral oracles for the 18 code-edit tasks in Local Commoner Pass 0.
// Executed as a clean short-lived subprocess against an isolated git worktree so module
// caches never bleed between base_sha, candidate edits, and reference_sha.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { pathToFileURL } from "node:url";

function assert(cond: unknown, msg: string): asserts cond {
	if (!cond) throw new Error(msg);
}

function importFrom(worktree: string, relPath: string): Promise<Record<string, unknown>> {
	return import(pathToFileURL(path.join(worktree, relPath)).href) as Promise<Record<string, unknown>>;
}

function makeMockTokenizer() {
	const vocab = new Map<string, number>();
	const rev = new Map<number, string>();
	const specials: Array<[number, string]> = [
		[1, "<|endoftext|>"],
		[2, "<|end_message|>"],
		[3, "<|begin_of_text|>"],
		[4, "<|message_system|>"],
		[5, "<|message_user|>"],
		[6, "<|message_assistant|>"],
		[7, "<|message_tool|>"],
		[8, "<|content_text|>"],
		[9, "<|content_thinking|>"],
		[10, "<|content_tool_call|>"],
		[11, "<|tool_call_end|>"],
	];
	const specialIds = new Set<number>();
	for (const [id, tok] of specials) {
		vocab.set(tok, id);
		rev.set(id, tok);
		specialIds.add(id);
	}
	let nextId = 100;
	const ensure = (tok: string): number => {
		let id = vocab.get(tok);
		if (id === undefined) {
			id = nextId++;
			vocab.set(tok, id);
			rev.set(id, tok);
		}
		return id;
	};
	const tokenRegex = /<\|[a-z_]+\|>|\S+|\s+/g;
	return {
		specialIds,
		encode(text: string): number[] {
			const parts = text.match(tokenRegex) ?? [];
			return parts.map(ensure);
		},
		decode(ids: readonly number[]): string {
			return ids.map((id) => rev.get(id) ?? `<${id}>`).join("");
		},
		getTokenId(token: string): number | undefined {
			return vocab.get(token);
		},
		tokenToId(token: string): number | undefined {
			return vocab.get(token);
		},
		createStreamDecoder() {
			return {
				push(id: number): string {
					return rev.get(id) ?? "";
				},
				flush(): string {
					return "";
				},
			};
		},
	};
}

function makeMockGpuDevice(opts?: { onWorkDone?: () => void }) {
	const g = globalThis as Record<string, unknown>;
	if (!g.GPUBufferUsage) {
		g.GPUBufferUsage = {
			MAP_READ: 0x0001,
			MAP_WRITE: 0x0002,
			COPY_SRC: 0x0004,
			COPY_DST: 0x0008,
			INDEX: 0x0010,
			VERTEX: 0x0020,
			UNIFORM: 0x0040,
			STORAGE: 0x0080,
			INDIRECT: 0x0100,
			QUERY_RESOLVE: 0x0200,
		};
	}
	const makeBuffer = (size: number, label = "buf") => ({
		size,
		label,
		usage: 0x000c,
		destroyed: false,
		destroy() {
			this.destroyed = true;
		},
	});
	return {
		limits: { minStorageBufferOffsetAlignment: 256, maxBufferSize: 1 << 30 },
		pushErrorScope() {},
		async popErrorScope() {
			return null;
		},
		createBuffer(desc: { size: number; label?: string }) {
			return makeBuffer(desc.size, desc.label);
		},
		createCommandEncoder() {
			return {
				copyBufferToBuffer() {},
				finish() {
					return {};
				},
			};
		},
		queue: {
			submit() {},
			writeBuffer() {},
			async onSubmittedWorkDone() {
				opts?.onWorkDone?.();
			},
		},
	};
}

type OracleFn = (worktree: string) => Promise<void>;

export const PASS0_ORACLES: Record<string, OracleFn> = {
	// T01: AggregateError recursive WebGPU error detection
	"pass0-01": async (worktree) => {
		const mod = await importFrom(worktree, "inference/generate/inkling-chat.ts");
		const fn = mod.isWebGpuBufferOrDeviceError as (err: unknown) => boolean;
		assert(typeof fn === "function", "Missing export isWebGpuBufferOrDeviceError");

		const direct = new Error("GPUDevice was lost during mapAsync");
		assert(fn(direct) === true, "Expected direct GPU error to match");

		const wrapped = new AggregateError([new Error("callback failed"), direct], "both failed");
		assert(fn(wrapped) === true, "Expected flat AggregateError wrapping GPU error to return true");

		const nested = new AggregateError(
			[new Error("outer"), new AggregateError([new Error("inner"), new Error("Device is lost")])],
			"nested",
		);
		assert(fn(nested) === true, "Expected nested AggregateError wrapping GPU error to return true");

		const benign = new AggregateError([new Error("network timeout"), new Error("json syntax")], "benign");
		assert(fn(benign) === false, "Expected non-GPU AggregateError to return false");

		const cyclic = new AggregateError([], "cycle");
		cyclic.errors.push(cyclic);
		assert(fn(cyclic) === false, "Expected cyclic non-GPU AggregateError to terminate and return false");
	},

	// T02: Keep resolved model ID consistent in Responses API (JSON + SSE)
	"pass0-02": async (worktree) => {
		const mod = await importFrom(worktree, "inference/serve/inkling-responses-adapter.ts");
		const withResponsesApi = mod.withResponsesApi as (
			chat: (req: Request) => Promise<Response>,
		) => (req: Request) => Promise<Response>;
		assert(typeof withResponsesApi === "function", "Missing export withResponsesApi");

		const RESOLVED = "inkling-2-mini-canonical";
		const mockChat = async (req: Request): Promise<Response> => {
			const body = (await req.json()) as { stream?: boolean };
			if (!body.stream) {
				return new Response(
					JSON.stringify({
						id: "chatcmpl_1",
						object: "chat.completion",
						created: 1700000000,
						model: RESOLVED,
						choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
						usage: { prompt_tokens: 4, completion_tokens: 2, total_tokens: 6 },
					}),
					{ headers: { "content-type": "application/json" } },
				);
			}
			const enc = new TextEncoder();
			const chunks = [
				`data: ${JSON.stringify({
					id: "chatcmpl_2",
					object: "chat.completion.chunk",
					created: 1700000001,
					model: RESOLVED,
					choices: [{ index: 0, delta: { role: "assistant", content: "hi" }, finish_reason: null }],
				})}\n\n`,
				`data: ${JSON.stringify({
					id: "chatcmpl_2",
					object: "chat.completion.chunk",
					created: 1700000001,
					model: RESOLVED,
					choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
					usage: { prompt_tokens: 4, completion_tokens: 1, total_tokens: 5 },
				})}\n\n`,
				"data: [DONE]\n\n",
			];
			const stream = new ReadableStream({
				start(controller) {
					for (const c of chunks) controller.enqueue(enc.encode(c));
					controller.close();
				},
			});
			return new Response(stream, { headers: { "content-type": "text/event-stream" } });
		};

		const handler = withResponsesApi(mockChat);

		// Non-streaming check
		const jsonRes = await handler(
			new Request("http://inkling.local/v1/responses", {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify({ model: "gpt-4o-alias", input: "hello", stream: false }),
			}),
		);
		assert(jsonRes.status === 200, `Expected 200 for JSON response, got ${jsonRes.status}`);
		const jsonBody = (await jsonRes.json()) as { model?: string };
		assert(jsonBody.model === RESOLVED, `Expected JSON response.model=${RESOLVED}, got ${String(jsonBody.model)}`);

		// Streaming SSE check
		const sseRes = await handler(
			new Request("http://inkling.local/v1/responses", {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify({ model: "gpt-4o-alias", input: "hello", stream: true }),
			}),
		);
		assert(sseRes.status === 200, `Expected 200 for SSE response, got ${sseRes.status}`);
		const sseText = await sseRes.text();
		const events: Array<{ event: string; data: Record<string, unknown> }> = [];
		for (const block of sseText.split("\n\n")) {
			const evMatch = /^event:\s*(.+)$/m.exec(block);
			const dataMatch = /^data:\s*(.+)$/m.exec(block);
			if (evMatch && dataMatch) {
				events.push({ event: evMatch[1]!.trim(), data: JSON.parse(dataMatch[1]!) as Record<string, unknown> });
			}
		}
		const created = events.find((e) => e.event === "response.created");
		const inProgress = events.find((e) => e.event === "response.in_progress");
		const completed = events.find((e) => e.event === "response.completed");
		assert(created && inProgress && completed, "Missing expected lifecycle SSE events");
		const createdModel = (created.data.response as { model?: string } | undefined)?.model;
		const inProgressModel = (inProgress.data.response as { model?: string } | undefined)?.model;
		const completedModel = (completed.data.response as { model?: string } | undefined)?.model;
		assert(createdModel === RESOLVED, `Expected response.created model=${RESOLVED}, got ${String(createdModel)}`);
		assert(inProgressModel === RESOLVED, `Expected response.in_progress model=${RESOLVED}, got ${String(inProgressModel)}`);
		assert(completedModel === RESOLVED, `Expected response.completed model=${RESOLVED}, got ${String(completedModel)}`);
	},

	// T03: Hide 3-times-repeated trailing tool calls instead of forcing a prose sentence
	"pass0-03": async (worktree) => {
		const mod = await importFrom(worktree, "inference/serve/inkling-openai-handler.ts");
		const createHandler = mod.createInklingOpenAIHandler as (opts: Record<string, unknown>) => {
			fetch(req: Request): Promise<Response>;
		};
		assert(typeof createHandler === "function", "Missing export createInklingOpenAIHandler");

		const tok = makeMockTokenizer();
		let capturedPromptText = "";
		const eosId = tok.getTokenId("<|end_message|>")!;
		const handler = createHandler({
			modelId: "inkling-2-mini",
			contextWindow: 4096,
			stopTokenIds: [eosId],
			runtime: {
				async ensureReady() {
					return {
						tokenizer: tok,
						backend: {
							mode: "single",
							reset() {},
							async prefillDelta(tokenIds: readonly number[]) {
								capturedPromptText = tok.decode(tokenIds);
								return { nextToken: eosId, gpuMs: 1 };
							},
							async stepFromAnchor() {
								return { emittedTokens: [eosId], fedTokens: [], nextAnchor: eosId, gpuMs: 1 };
							},
							async streamFromAnchor(anchorToken: number, _maxEmit: number, opts: { onToken: (id: number) => boolean }) {
								opts.onToken(anchorToken);
								return { emittedTokens: [anchorToken], fedTokens: [], stopReason: "stop", gpuMs: 1 };
							},
						},
					};
				},
			},
		});

		const repeatToolMessages = [
			{ role: "user", content: "Inspect the file and fix the bug." },
			{
				role: "assistant",
				content: null,
				tool_calls: [{ id: "c1", type: "function", function: { name: "read_file", arguments: "{\"path\":\"a.ts\"}" } }],
			},
			{ role: "tool", tool_call_id: "c1", name: "read_file", content: "line 1: ok" },
			{
				role: "assistant",
				content: null,
				tool_calls: [{ id: "c2", type: "function", function: { name: "read_file", arguments: "{\"path\":\"a.ts\"}" } }],
			},
			{ role: "tool", tool_call_id: "c2", name: "read_file", content: "line 1: ok" },
			{
				role: "assistant",
				content: null,
				tool_calls: [{ id: "c3", type: "function", function: { name: "read_file", arguments: "{\"path\":\"a.ts\"}" } }],
			},
			{ role: "tool", tool_call_id: "c3", name: "read_file", content: "line 1: ok" },
		];

		const res = await handler.fetch(
			new Request("http://inkling.local/v1/chat/completions", {
				method: "POST",
				headers: { "content-type": "application/json" },
				body: JSON.stringify({
					model: "inkling-2-mini",
					stream: false,
					max_tokens: 16,
					messages: repeatToolMessages,
					tools: [
						{
							type: "function",
							function: {
								name: "read_file",
								description: "Read a file",
								parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
							},
						},
					],
				}),
			}),
		);
		assert(res.status === 200, `Expected HTTP 200, got ${res.status}`);
		assert(
			!capturedPromptText.includes("You already ran that exact tool call 3 times in a row with the same result, so don't repeat it"),
			"Handler still appended the redundant 3-repeat user prompt instead of collapsing repeats via hideRepeatedSteps",
		);
		assert(
			!capturedPromptText.endsWith("<|content_text|>"),
			"Handler still forced a <|content_text|> generationPrefix when giveUp is false, preventing tool calls",
		);
		const occurrences = capturedPromptText.split("line 1: ok").length - 1;
		assert(
			occurrences === 1,
			`Expected 3-times-repeated trailing tool call to be hidden (1 occurrence of tool result in prompt), saw ${occurrences}`,
		);
	},

	// T04: Propagate WebGPU device loss during next-turn prefix rewind
	"pass0-04": async (worktree) => {
		const mod = await importFrom(worktree, "inference/serve/inkling-openai-handler.ts");
		const createHandler = mod.createInklingOpenAIHandler as (opts: Record<string, unknown>) => {
			fetch(req: Request): Promise<Response>;
		};
		assert(typeof createHandler === "function", "Missing export createInklingOpenAIHandler");

		const tok = makeMockTokenizer();
		const eosId = tok.getTokenId("<|end_message|>")!;
		for (const outcome of ["loss", "ordinary", "success"]) {
			let loads = 0;
			let shared = 0;
			const prefills: number[] = [];
			const lengths: number[] = [];
			let cached: Record<string, unknown> | undefined;
			const handler = createHandler({
				contextWindow: 4096,
				stopTokenIds: [eosId],
				runtime: {
					invalidate() { cached = undefined; },
					async ensureReady() {
						if (cached) return cached;
						const instance = ++loads;
						cached = {
							tokenizer: tok,
							backend: {
								mode: "single",
								reset() {},
								async rewindTo(position: number) {
									shared = position;
									if (outcome === "success") return position;
									throw new Error(outcome === "loss" ? "GPUDevice was lost during rewind" : "checkpoint unavailable");
								},
								async prefillDelta(ids: readonly number[]) {
									prefills.push(instance);
									lengths.push(ids.length);
									return { nextToken: eosId, gpuMs: 1 };
								},
							},
						};
						return cached;
					},
				},
			});
			// Both prompts have equal token counts. Only a successful rewind may skip their common prefix.
			for (const content of ["First question alpha beta gamma", "Different question delta epsilon zeta"]) {
				const res = await handler.fetch(new Request("http://inkling.local/v1/chat/completions", {
					method: "POST",
					headers: { "content-type": "application/json" },
					body: JSON.stringify({
						max_tokens: 8,
						messages: [{ role: "system", content: "You are helpful." }, { role: "user", content }],
					}),
				}));
				assert(res.status === 200, `Chat failed with ${res.status} (${outcome})`);
			}
			assert(shared > 0, "Test setup did not rewind a shared prefix on turn 2");
			assert(
				prefills.join() === (outcome === "loss" ? "1,2" : "1,1"),
				`Expected only device loss to replace the backend (${outcome}, prefill instances: ${prefills})`,
			);
			assert(lengths[1] === lengths[0]! - (outcome === "success" ? shared : 0), `Wrong prefix reuse after ${outcome}`);
		}
	},

	// T05: Preserve exact shared-prefix rewind checkpoint across KV35 imports (no floor-to-8)
	"pass0-05": async (worktree) => {
		const mod = await importFrom(worktree, "inference/runtime/inkling-kv-checkpoints.ts");
		const InklingStateSnapshots = mod.InklingStateSnapshots as new (
			device: unknown,
			label: string,
		) => {
			capture(position: number, sources: readonly unknown[]): { position: number; valid: boolean; ready: Promise<void> };
			importState(
				state: { engine: string; layout: string; position: number; parts: Uint8Array[] },
				layout: string,
				globals: readonly unknown[],
				snapshotSources: readonly unknown[],
				geometry: { slots: number; blockedBy8: boolean },
				preserveSnapshotsThrough?: number,
			): number;
		};
		assert(typeof InklingStateSnapshots === "function", "Missing export InklingStateSnapshots");

		const device = makeMockGpuDevice();
		const snaps = new InklingStateSnapshots(device, "test");
		const globalBuf = device.createBuffer({ size: 64 * 4, label: "kv" });
		const snapSrc = device.createBuffer({ size: 16, label: "state" });

		// Capture a checkpoint at position 19 (not a multiple of 8)
		const cp19 = snaps.capture(19, [snapSrc]);
		await cp19.ready;
		assert(cp19.valid === true, "Checkpoint at 19 should start valid");

		// Import a KV35 (blockedBy8=true) state at position 37 preserving through exact shared prefix 19
		// kvPrefixBytes(globalBuf[256B], 64 slots, pos 37, blockedBy8=true) = ceil(37/8)*8 * 4 = 40 * 4 = 160 bytes
		snaps.importState(
			{
				engine: "test",
				layout: "kv35",
				position: 37,
				parts: [new Uint8Array(40 * 4), new Uint8Array(16)],
			},
			"kv35",
			[globalBuf],
			[snapSrc],
			{ slots: 64, blockedBy8: true },
			19,
		);
		assert(
			cp19.valid === true,
			"Expected KV35 import with preserveSnapshotsThrough=19 to keep checkpoint at exact position 19 valid (not floored to 16)",
		);

		// A checkpoint strictly above 19 must still be invalidated
		const cp23 = snaps.capture(23, [snapSrc]);
		await cp23.ready;
		snaps.importState(
			{
				engine: "test",
				layout: "kv35",
				position: 37,
				parts: [new Uint8Array(40 * 4), new Uint8Array(16)],
			},
			"kv35",
			[globalBuf],
			[snapSrc],
			{ slots: 64, blockedBy8: true },
			19,
		);
		assert(cp23.valid === false, "Checkpoint above preserveSnapshotsThrough must still be invalidated");
	},

	// T06: Enforce InklingSpecEngine limits in resolveSpecHostConfig
	"pass0-06": async (worktree) => {
		const engMod = await importFrom(worktree, "inference/runtime/inkling-spec-engine.ts");
		const loopMod = await importFrom(worktree, "inference/runtime/inkling-spec-loop.ts");
		const InklingSpecEngine = engMod.InklingSpecEngine as {
			MAX_VERIFY_SUBMIT_CHUNKS?: number;
			MAX_WIDE_PREFILL_TOKENS?: number;
		};
		const resolveSpecHostConfig = loopMod.resolveSpecHostConfig as (ctx: {
			drafter: string;
			search?: string;
			deviceLostCount?: number;
		}) => {
			widePrefillTokens: number;
			verifySubmitChunks: number;
		};
		assert(InklingSpecEngine?.MAX_VERIFY_SUBMIT_CHUNKS === 16, "Expected InklingSpecEngine.MAX_VERIFY_SUBMIT_CHUNKS === 16");
		assert(typeof resolveSpecHostConfig === "function", "Missing resolveSpecHostConfig");

		// Exceeding MAX_VERIFY_SUBMIT_CHUNKS (24 > 16) must fall back to default 8
		const overChunks = resolveSpecHostConfig({ drafter: "dspark", search: "?inkling_verify_submit_chunks=24" });
		assert(
			overChunks.verifySubmitChunks === 8,
			`Expected verifySubmitChunks=24 to fall back to 8, got ${overChunks.verifySubmitChunks}`,
		);

		// Valid chunk count 16 must be accepted
		const maxChunks = resolveSpecHostConfig({ drafter: "dspark", search: "?inkling_verify_submit_chunks=16" });
		assert(maxChunks.verifySubmitChunks === 16, `Expected verifySubmitChunks=16 to be accepted, got ${maxChunks.verifySubmitChunks}`);

		// Non-multiple-of-8 wide prefill (100) must fall back to default (512)
		const badWide = resolveSpecHostConfig({ drafter: "dspark", search: "?inkling_wide_prefill=100" });
		assert(badWide.widePrefillTokens === 512, `Expected non-multiple-of-8 widePrefill=100 to fall back to 512, got ${badWide.widePrefillTokens}`);

		// Exceeding MAX_WIDE_PREFILL_TOKENS must fall back to default (512)
		const maxWide = InklingSpecEngine.MAX_WIDE_PREFILL_TOKENS ?? 1024;
		const overWide = resolveSpecHostConfig({ drafter: "dspark", search: `?inkling_wide_prefill=${maxWide + 64}` });
		assert(
			overWide.widePrefillTokens === 512,
			`Expected widePrefill=${maxWide + 64} (> ${maxWide}) to fall back to 512, got ${overWide.widePrefillTokens}`,
		);

		// Valid multiple-of-8 wide prefill (256) must be accepted
		const okWide = resolveSpecHostConfig({ drafter: "dspark", search: "?inkling_wide_prefill=256" });
		assert(okWide.widePrefillTokens === 256, `Expected widePrefill=256 to be accepted, got ${okWide.widePrefillTokens}`);
	},

	// T07: Enforce parked-chat RAM budget for composed speculative states
	"pass0-07": async (worktree) => {
		const loopMod = await importFrom(worktree, "inference/runtime/inkling-spec-loop.ts");
		const handlerMod = await importFrom(worktree, "inference/serve/inkling-openai-handler.ts");
		const createSpecLoopBackend = loopMod.createSpecLoopBackend as (
			loop: Record<string, unknown>,
			opts?: Record<string, unknown>,
		) => {
			maxSavedChatBytes?: number;
			saveChatBytes?: () => number;
			saveChat: () => Promise<Record<string, unknown>>;
			loadChat: (state: Record<string, unknown>, tokens: number[]) => Promise<void>;
		};
		const createHandler = handlerMod.createInklingOpenAIHandler as (opts: Record<string, unknown>) => {
			fetch(req: Request): Promise<Response>;
		};
		assert(typeof createSpecLoopBackend === "function", "Missing createSpecLoopBackend");

		let observedExportMaxBytes: number | undefined;
		const fakeSnap = {
			position: 10,
			bytes: 100,
			valid: true,
			ready: Promise.resolve(),
			destroy() {},
		};
		const backend = createSpecLoopBackend(
			{
				currentPosition: 10,
				reset() {},
				captureState: () => fakeSnap,
				restoreState() {},
				exportSnapshotBytes: () => 4096,
				exportState: async (_snap: unknown, maxBytes?: number) => {
					observedExportMaxBytes = maxBytes;
					return {
						engine: "spec",
						layout: "composed",
						position: 10,
						parts: [],
						children: [
							{ engine: "target", layout: "kv35", position: 10, parts: [new Uint8Array(3000)] },
							{ engine: "drafter", layout: "kv", position: 10, parts: [new Uint8Array(1096)] },
						],
					};
				},
				importState() {},
				prefillChunk: async () => ({ anchorToken: 1 }),
				decodeStream: async () => ({ emittedTokens: [2], stopReason: "stop" }),
			},
			{ checkpoints: { maxBytes: 8192 } },
		);
		assert(backend.maxSavedChatBytes === 8192, `Expected maxSavedChatBytes=8192, got ${String(backend.maxSavedChatBytes)}`);
		assert(typeof backend.saveChatBytes === "function", "Expected createSpecLoopBackend to expose saveChatBytes()");
		const saved = await backend.saveChat();
		await backend.loadChat(saved, Array(10).fill(0));
		assert(backend.saveChatBytes() === 4096, "Expected the saved checkpoint to report 4096 bytes");
		assert(
			observedExportMaxBytes === 8192,
			`Expected exportState to receive maxStateBytes=8192, got ${String(observedExportMaxBytes)}`,
		);

		// Keep the same backend across A → B → A. A new backend discards every parked chat.
		const tok = makeMockTokenizer();
		const eosId = tok.getTokenId("<|end_message|>")!;
		const alpha = { role: "user", content: "alpha ".repeat(600) };
		const beta = { role: "user", content: "beta ".repeat(600) };
		const switchBack = async (bytes: number, estimate: number, resumeAfterBoth?: typeof alpha) => {
			let position = 0;
			let saves = 0;
			let restores = 0;
			const handler = createHandler({
				tokenizer: tok,
				contextWindow: 8192,
				stopTokenIds: [eosId],
				backend: {
					mode: "single",
					maxSavedChatBytes: 8192,
					saveChatBytes: () => estimate,
					reset() { position = 0; },
					async prefillDelta(ids: readonly number[]) {
						position += ids.length;
						return { nextToken: eosId, gpuMs: 1 };
					},
					async saveChat() {
						saves++;
						return {
							engine: "spec", layout: "composed", position, parts: [new Uint8Array(1024)],
							children: [
								{ engine: "target", layout: "kv35", position, parts: [new Uint8Array(3072)] },
								{
									engine: "drafter", layout: "nested", position, parts: [],
									children: [{ engine: "draft", layout: "kv", position, parts: [new Uint8Array(bytes - 4096)] }],
								},
							],
						};
					},
					async loadChat(state: { position: number }) {
						restores++;
						position = state.position;
					},
				},
			});
			const turns = [[alpha]];
			if (resumeAfterBoth) turns.push([beta]);
			turns.push([{ role: "user", content: "Short" }]);
			turns.push([resumeAfterBoth ?? alpha, { role: "assistant", content: "" }, { role: "user", content: "Followup" }]);
			for (const messages of turns) {
				const res = await handler.fetch(new Request("http://inkling.local/v1/chat/completions", {
					method: "POST", headers: { "content-type": "application/json" },
					body: JSON.stringify({ max_tokens: 8, messages }),
				}));
				assert(res.status === 200, `Chat switch failed with ${res.status}`);
			}
			const expectedSaves = estimate > 8192 ? 0 : resumeAfterBoth ? 2 : 1;
			assert(saves === expectedSaves, `Unexpected saves for estimate ${estimate}: ${saves}`);
			return restores;
		};
		assert(await switchBack(5000, 2000) === 1, "Failed to restore an in-budget chat");
		assert(await switchBack(8192, 2000) === 1, "Failed to restore a chat exactly at the limit");
		assert(await switchBack(8193, 2000) === 0, "Restored a chat whose export exceeded the limit");
		assert(await switchBack(8193, 8193) === 0, "Restored a chat whose estimate exceeded the limit");
		// A plus the estimate for B fits, but the two exports do not. Allow either eviction choice.
		const keptA = await switchBack(5000, 2000, alpha);
		const keptB = await switchBack(5000, 2000, beta);
		assert(keptA + keptB <= 1, "Both chats could be restored despite their combined size");
	},

	// T08: Drain queued GPU work before speculative decode cooldown sleep
	"pass0-08": async (worktree) => {
		const mod = await importFrom(worktree, "inference/runtime/inkling-spec-loop.ts");
		const InklingSpecLoop = mod.InklingSpecLoop as new (
			target: Record<string, unknown>,
			drafter: Record<string, unknown>,
			opts?: Record<string, unknown>,
		) => {
			streamDecode(
				anchor: number,
				maxEmit: number,
				opts: Record<string, unknown>,
			): Promise<{ emittedTokens: number[]; stopReason: string }>;
		};
		assert(typeof InklingSpecLoop === "function", "Missing export InklingSpecLoop");

		const events: string[] = [];
		const targetDev = makeMockGpuDevice({ onWorkDone: () => events.push("drain:target") });
		const drafterDev = makeMockGpuDevice({ onWorkDone: () => events.push("drain:drafter") });

		const fakeTarget = {
			device: targetDev,
			config: { eosTokenId: 2, vocabSize: 128, hiddenSize: 64, unpaddedVocabSize: 128, targetLayerIds: [0, 1] },
			maxGlobalPositions: 128,
			globalPositionCapacity: 128,
			currentPosition: 2,
			taps: [0, 1],
			reset() {},
		};
		const fakeDrafter = {
			device: drafterDev,
			config: {
				hiddenSize: 64,
				numTaps: 2,
				targetLayerIds: [0, 1],
				unpaddedVocabSize: 128,
				blockSize: 4,
				localLayerIds: [],
				slidingWindowSize: 0,
			},
			contextLength: 2,
			maxGlobalPositions: 128,
			globalPositionCapacity: 128,
			reset() {},
		};

		const loop = new InklingSpecLoop(fakeTarget, fakeDrafter, {});
		// Stub stepInternal so we exercise streamDecode's exact pacing cooldown path without full WebGPU internals
		(loop as unknown as Record<string, unknown>).stepInternal = async () => ({
			chosenK: 1,
			draftedTokens: [10],
			numDrafted: 1,
			accepted: 1,
			committed: 1,
			emittedTokens: [10],
			nextAnchor: 10,
			targetPosition: 3,
			drafterContextLength: 3,
			draftWallMs: 0.5,
			draftGpuMs: 0.5,
			verifyWallMs: 1,
			verifyGpuMs: 1,
			commitWallMs: 0.1,
			stepWallMs: 1.6,
		});

		await loop.streamDecode(5, 3, {
			stopTokenIds: [2],
			pacing: {
				decodeBurstTokens: 1,
				decodeBurstGapMs: 5,
				sleep: async () => {
					events.push("sleep");
				},
			},
		});

		const firstSleepIdx = events.indexOf("sleep");
		assert(firstSleepIdx > 0, `Expected decode cooldown sleep to run after GPU drains, events=${JSON.stringify(events)}`);
		const beforeSleep = events.slice(0, firstSleepIdx);
		assert(
			beforeSleep.includes("drain:target") && beforeSleep.includes("drain:drafter"),
			`Expected both target and drafter GPU queues drained before decode cooldown sleep, saw beforeSleep=${JSON.stringify(beforeSleep)}`,
		);
	},

	// T09: Preserve repeated keys and validate readMs in OPFS expert batch reads
	"pass0-09": async (worktree) => {
		const mod = await importFrom(worktree, "inference/loader/inkling-expert-cache.ts");
		const createOpfsSyncExpertStore = mod.createOpfsSyncExpertStore as (opts: Record<string, unknown>) => Promise<{
			readExpertsBatch(reqs: ReadonlyArray<{ key: string; offset: number; byteLength: number }>): Promise<Map<string, Uint8Array>>;
			close?: () => void;
		}>;
		assert(typeof createOpfsSyncExpertStore === "function", "Missing createOpfsSyncExpertStore");

		const g = globalThis as Record<string, unknown>;
		const origWorker = g.Worker;
		const origUrlCreate = URL.createObjectURL;
		const origUrlRevoke = URL.revokeObjectURL;

		let nextReadMs: unknown = 1.5;
		class FakeWorker {
			onmessage: ((ev: { data: unknown }) => void) | null = null;
			onerror: ((ev: unknown) => void) | null = null;
			onmessageerror: ((ev: unknown) => void) | null = null;
			postMessage(msg: Record<string, unknown>) {
				queueMicrotask(() => {
					const emit = (data: Record<string, unknown>) => {
						this.onmessage?.({ data });
					};
					if (msg.cmd === "open") {
						emit({ id: msg.id, ok: true, payload: { opened: true } });
					} else if (msg.cmd === "readBatch") {
						const reqs = msg.reqs as Array<{ key: string; offset: number; byteLength: number }>;
						emit({
							id: msg.id,
							ok: true,
							payload: {
								readMs: nextReadMs,
								results: reqs.map((r) => ({ key: r.key, buffer: new Uint8Array(r.byteLength).fill(7).buffer })),
							},
						});
					} else if (msg.cmd === "close") {
						emit({ id: msg.id, ok: true, payload: {} });
					}
				});
			}
			terminate() {}
		}

		g.Worker = FakeWorker;
		URL.createObjectURL = () => "blob:fake-expert-worker";
		URL.revokeObjectURL = () => {};
		try {
			const store = await createOpfsSyncExpertStore({
				fileName: "experts.bin",
				totalBytes: 4096,
				expertCount: 4,
			});

			// Repeated keys in a single batch must succeed!
			const map = await store.readExpertsBatch([
				{ key: "L0_E1", offset: 0, byteLength: 16 },
				{ key: "L0_E1", offset: 16, byteLength: 16 },
			]);
			assert(map.get("L0_E1")?.byteLength === 16, "Expected repeated key batch read to succeed");

			// Invalid readMs (-1) must throw!
			nextReadMs = -1;
			let threwInvalidTiming = false;
			try {
				await store.readExpertsBatch([{ key: "L0_E2", offset: 0, byteLength: 16 }]);
			} catch {
				threwInvalidTiming = true;
			}
			assert(threwInvalidTiming, "Expected negative readMs to throw an error");
			store.close?.();
		} finally {
			g.Worker = origWorker;
			URL.createObjectURL = origUrlCreate;
			URL.revokeObjectURL = origUrlRevoke;
		}
	},

	// T10: Strictly validate checkpoint bridge Content-Range size probes
	"pass0-10": async (worktree) => {
		const mod = await importFrom(worktree, "inference/loader/checkpoint-bridge-client.ts");
		const createStorage = mod.createReadOnlyCheckpointBridgeStorage as (
			profile: string,
			opts?: Record<string, unknown>,
		) => {
			size(digest: string): Promise<number | undefined>;
		};
		assert(typeof createStorage === "function", "Missing createReadOnlyCheckpointBridgeStorage");

		const dValid206 = "a".repeat(64);
		const dValid416 = "b".repeat(64);
		const dBad206Range = "c".repeat(64);
		const dBad416NonZero = "d".repeat(64);

		const mockFetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
			const url = String(input);
			const method = (init?.method ?? "GET").toUpperCase();
			if (method === "HEAD") {
				return new Response(null, { status: 200 });
			}
			if (url.includes(dValid206)) {
				return new Response(new Uint8Array([1]), {
					status: 206,
					headers: { "content-range": "bytes 0-0/4096" },
				});
			}
			if (url.includes(dValid416)) {
				return new Response(null, { status: 416, headers: { "content-range": "bytes */0" } });
			}
			if (url.includes(dBad206Range)) {
				return new Response(new Uint8Array([1]), {
					status: 206,
					headers: { "content-range": "bytes 5-5/4096" },
				});
			}
			if (url.includes(dBad416NonZero)) {
				return new Response(null, { status: 416, headers: { "content-range": "bytes */4096" } });
			}
			return new Response(null, { status: 404 });
		};

		const storage = createStorage("16gb", { baseUrl: "http://127.0.0.1:9999/bridge", fetch: mockFetch });
		assert((await storage.size(dValid206)) === 4096, "Expected valid 206 bytes 0-0/4096 to return 4096");
		assert((await storage.size(dValid416)) === 0, "Expected valid 416 bytes */0 to return 0");
		assert(
			(await storage.size(dBad206Range)) === undefined,
			"Expected mismatched 206 bytes 5-5/4096 probe to be rejected as undefined",
		);
		assert(
			(await storage.size(dBad416NonZero)) === undefined,
			"Expected 416 bytes */4096 probe to be rejected as undefined",
		);
	},

	// T11: Default bounded expert slots to loop-weighted at/above 75% residency
	"pass0-11": async (worktree) => {
		const mod = await importFrom(worktree, "inference/loader/inkling-bounded-expert-cache.ts");
		const planBoundedExpertSlots = mod.planBoundedExpertSlots as (opts: Record<string, unknown>) => {
			policy: string;
			slotsByLayer: number[];
		};
		assert(typeof planBoundedExpertSlots === "function", "Missing planBoundedExpertSlots");

		const numLayers = 24;
		const expertsPerLayer = 64;
		const bytesPerExpert = 1024 * 1024; // 1 MiB -> full residency = 1536 MiB
		const bytesPerExpertByLayer = new Array<number>(numLayers).fill(bytesPerExpert);
		const fullBytes = numLayers * expertsPerLayer * bytesPerExpert;

		// At 83% of full residency with no explicit policy -> must default to "loop-weighted"
		const highPlan = planBoundedExpertSlots({
			numLayers,
			expertsPerLayer,
			topK: 4,
			bytesPerExpertByLayer,
			maxExpertGpuBytes: Math.floor(fullBytes * 0.83),
			loopStart: 6,
			loopEnd: 18,
		});
		assert(
			highPlan.policy === "loop-weighted",
			`Expected default policy at 83% residency to be "loop-weighted", got "${highPlan.policy}"`,
		);
		for (let l = 6; l < 18; l++) {
			assert(highPlan.slotsByLayer[l] === expertsPerLayer, `Expected looped layer ${l} to be fully resident`);
		}

		// At 70% of full residency with no explicit policy -> stays "weighted"
		const lowPlan = planBoundedExpertSlots({
			numLayers,
			expertsPerLayer,
			topK: 4,
			bytesPerExpertByLayer,
			maxExpertGpuBytes: Math.floor(fullBytes * 0.70),
			loopStart: 6,
			loopEnd: 18,
		});
		assert(
			lowPlan.policy === "weighted",
			`Expected default policy at 70% residency to be "weighted", got "${lowPlan.policy}"`,
		);

		// Explicit "loop-resident" at 83% must still win
		const explicitPlan = planBoundedExpertSlots({
			numLayers,
			expertsPerLayer,
			topK: 4,
			bytesPerExpertByLayer,
			maxExpertGpuBytes: Math.floor(fullBytes * 0.83),
			loopStart: 6,
			loopEnd: 18,
			policy: "loop-resident",
		});
		assert(
			explicitPlan.policy === "loop-resident",
			`Expected explicit policy "loop-resident" to win, got "${explicitPlan.policy}"`,
		);
	},

	// T12: Reject conflicting expectedBytes for same digest in OPFS batch range reads
	"pass0-12": async (worktree) => {
		const mod = await importFrom(worktree, "inference/loader/inkling-opfs-store.ts");
		const openOpfsChunkStorage = mod.openOpfsChunkStorage as (
			model: string,
			profile: string,
			root?: Record<string, unknown>,
			opts?: Record<string, unknown>,
		) => Promise<{
			readRanges?(
				requests: ReadonlyArray<{ digest: string; offset: number; length: number; expectedBytes?: number }>,
			): Promise<Uint8Array[]>;
		}>;
		assert(typeof openOpfsChunkStorage === "function", "Missing openOpfsChunkStorage");

		let fileReads = 0;
		const fakeDir = (): Record<string, unknown> => ({
			async getDirectoryHandle() {
				return fakeDir();
			},
			async getFileHandle() {
				fileReads += 1;
				return {
					async getFile() {
						const buf = new Uint8Array(1024);
						return {
							size: 1024,
							slice: (a: number, b: number) => ({
								async arrayBuffer() {
									return buf.slice(a, b).buffer;
								},
							}),
						};
					},
				};
			},
		});

		const store = await openOpfsChunkStorage("inkling", "16gb", fakeDir(), { sharedLock: false });
		assert(typeof store.readRanges === "function", "Missing readRanges on OPFS chunk storage");

		const digest = "e".repeat(64);
		let threwRangeError = false;
		try {
			await store.readRanges([
				{ digest, offset: 0, length: 16, expectedBytes: 1024 },
				{ digest, offset: 16, length: 16, expectedBytes: 2048 },
			]);
		} catch (err) {
			threwRangeError = err instanceof RangeError;
		}
		assert(threwRangeError, "Expected conflicting expectedBytes for same digest to throw RangeError");
		assert(fileReads === 0, `Expected validation failure before any OPFS I/O, saw ${fileReads} file lookups`);
	},

	// T13: Preserve AbortError priority when OPFS disk space runs out
	"pass0-13": async (worktree) => {
		const mod = await importFrom(worktree, "inference/loader/inkling-opfs-store.ts");
		const ensureInklingPack = mod.ensureInklingPack as (opts: Record<string, unknown>) => Promise<unknown>;
		assert(typeof ensureInklingPack === "function", "Missing ensureInklingPack");

		const digestA = "1".repeat(64);
		const digestB = "2".repeat(64);
		const manifest = {
			schemaVersion: 1,
			modelId: "inkling-test",
			profile: "16gb",
			shardBytes: 1024,
			files: {
				config: { file: "config.json", bytes: 16, sha256: digestA },
			},
			shards: [{ index: 0, file: "shards/shard-0.bin", bytes: 1024, sha256: digestB }],
		};

		const ctrl = new AbortController();
		let caught: unknown = null;
		try {
			await ensureInklingPack({
				sources: [{ base: "https://example.invalid/pack/" }],
				signal: ctrl.signal,
				fetch: async () =>
					new Response(JSON.stringify(manifest), {
						status: 200,
						headers: { "content-type": "application/json" },
					}),
				storage: {
					async size() {
						return undefined;
					},
					async read() {
						return new Uint8Array(0);
					},
					async write() {},
					async freeBytes() {
						// Abort while freeBytes() is pending, AND report 0 free bytes!
						ctrl.abort(new DOMException("Cancelled by user", "AbortError"));
						return 0;
					},
				},
			});
		} catch (err) {
			caught = err;
		}
		assert(caught !== null, "Expected ensureInklingPack to reject");
		const errName = (caught as { name?: string })?.name;
		assert(
			errName === "AbortError",
			`Expected AbortError when signal aborted during freeBytes(), got ${String(errName)}: ${String(caught)}`,
		);
	},

	// T14: Stop rewarding silent separation outputs in siSdr
	"pass0-14": async (worktree) => {
		const mod = await importFrom(worktree, "sagas/live-voice/data/sep-bench.ts");
		const siSdr = mod.siSdr as (est: Float32Array, ref: Float32Array) => number;
		assert(typeof siSdr === "function", "Missing export siSdr");

		const ref = new Float32Array([0.5, -0.5, 0.25, -0.25, 0.75, -0.75]);
		const silent = new Float32Array(ref.length);
		const silentDb = siSdr(silent, ref);
		assert(silentDb === -120, `Expected silent estimate siSdr === -120 dB, got ${silentDb}`);

		const exactDb = siSdr(ref, ref);
		assert(Number.isFinite(exactDb) && exactDb === 120, `Expected exact estimate clamped to 120 dB, got ${exactDb}`);

		const noisy = new Float32Array([0.52, -0.47, 0.21, -0.28, 0.71, -0.78]);
		const scaledDown = new Float32Array(noisy.map((x) => x * 1e-4));
		const db1 = siSdr(noisy, ref);
		const db2 = siSdr(scaledDown, ref);
		assert(
			Math.abs(db1 - db2) < 1e-4,
			`Expected siSdr to be scale-invariant across 1e-4 gain scaling: ${db1} vs ${db2}`,
		);
	},

	// T15: Reject truncated FLAC streams and prevent unary infinite loops
	"pass0-15": async (worktree) => {
		const mod = await importFrom(worktree, "sagas/live-voice/data/flac.ts");
		const decodeFlac = mod.decodeFlac as (buf: Uint8Array) => unknown;
		assert(typeof decodeFlac === "function", "Missing export decodeFlac");

		const mustThrow = (label: string, bytes: Uint8Array) => {
			let threw = false;
			try {
				decodeFlac(bytes);
			} catch {
				threw = true;
			}
			assert(threw, `Expected decodeFlac to throw on ${label}`);
		};

		// 1. Truncated metadata header
		mustThrow("truncated metadata header", new Uint8Array([0x66, 0x4c, 0x61, 0x43, 0x80, 0x00]));

		// 2. Truncated metadata block
		mustThrow("truncated metadata block", new Uint8Array([0x66, 0x4c, 0x61, 0x43, 0x80, 0x00, 0x00, 0x22, 0x00, 0x00]));

		// 3. Invalid STREAMINFO size (10 instead of 34)
		const badSi = new Uint8Array(4 + 4 + 10);
		badSi.set([0x66, 0x4c, 0x61, 0x43, 0x80, 0x00, 0x00, 0x0a]);
		mustThrow("invalid STREAMINFO length != 34", badSi);

		// 4. Valid STREAMINFO (16-bit, 1ch, 16000Hz, blockSize=16, 16 total samples) + truncated LPC/fixed frame ending in all zeros (triggers Bits.unary infinite loop pre-fix!)
		const framePayload = new Uint8Array(4 + 4 + 34 + 16);
		framePayload.set([0x66, 0x4c, 0x61, 0x43, 0x80, 0x00, 0x00, 0x22], 0);
		const si = framePayload.subarray(8, 42);
		si[0] = 0; si[1] = 16; // min block size 16
		si[2] = 0; si[3] = 16; // max block size 16
		// 16000 Hz (0x03e80): 20 bits at si[10..12], channels=0 (1ch), bps=15 (16-bit), totalSamples=16
		si[10] = 0x03; si[11] = 0xe8; si[12] = 0x01; si[13] = 0xe0; si[17] = 16;
		// Frame header at offset 42: sync 0xfff8, blockSize=0x1 (192) / rate=0 (from STREAMINFO), ch=0, bps=0, frameNum=0, crc=0
		// Subframe: 0 bit + type=0x08 (FIXED order 0) + wasted=0 + residual method=0 + partitionOrder=0 + riceParam=0 + ALL ZEROS -> unary() loops forever pre-fix!
		framePayload.set([0xff, 0xf8, 0x10, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00], 42);
		mustThrow("truncated frame with all-zero unary residual", framePayload);
	},

	// T16: Stop cancelled speechSynthesis callbacks from ending the next turn early
	"pass0-16": async (worktree) => {
		const mod = await importFrom(worktree, "sagas/live-voice/app/speech-io.ts");
		const createOnDeviceSpeech = mod.createOnDeviceSpeech as (onNote: (n: string) => void) => Promise<{
			feed(delta: string): void;
			finish(done: () => void): void;
			cancel(): void;
			close(): void;
		}>;
		assert(typeof createOnDeviceSpeech === "function", "Missing export createOnDeviceSpeech");

		const g = globalThis as Record<string, unknown>;
		const origRec = g.SpeechRecognition;
		const origSynth = g.speechSynthesis;
		const origUtter = g.SpeechSynthesisUtterance;

		const spoken: Array<{ text: string; onend?: () => void; onerror?: () => void }> = [];
		class FakeRec extends EventTarget {
			static async available() {
				return "available";
			}
			lang = "";
			continuous = false;
			interimResults = false;
			processLocally = false;
			onresult = null;
			onend = null;
			onerror = null;
			start() {}
			stop() {}
			abort() {}
		}
		class FakeUtterance {
			text: string;
			voice: unknown;
			lang = "";
			onend?: () => void;
			onerror?: () => void;
			constructor(text: string) {
				this.text = text;
			}
		}
		g.SpeechRecognition = FakeRec;
		g.SpeechSynthesisUtterance = FakeUtterance;
		g.speechSynthesis = {
			getVoices: () => [{ localService: true, lang: "en-US", name: "LocalVoice" }],
			speak: (u: FakeUtterance) => {
				spoken.push(u);
			},
			cancel: () => {},
		};

		try {
			const io = await createOnDeviceSpeech(() => {});
			// Turn 1: queue utterance 1
			io.feed("Hello there.");
			assert(spoken.length === 1, "Expected turn 1 utterance to be queued");
			const turn1Utter = spoken[0]!;

			// Cancel turn 1 (simulates barge-in)
			io.cancel();

			// Turn 2: queue utterance 2 and attach finish callback
			let turn2DoneCount = 0;
			io.feed("Second reply.");
			io.finish(() => {
				turn2DoneCount += 1;
			});
			assert((spoken.length as number) === 2, "Expected turn 2 utterance to be queued");
			const turn2Utter = spoken[1]!;

			// Stale async onerror from cancelled turn 1 fires during turn 2!
			turn1Utter.onerror?.();
			assert(turn2DoneCount === 0, "Stale onerror from cancelled turn 1 prematurely ended turn 2!");

			// Now real turn 2 finishes
			turn2Utter.onend?.();
			assert((turn2DoneCount as number) === 1, `Expected turn 2 onIdle to fire once on real onend, got ${turn2DoneCount}`);
			io.close();
		} finally {
			g.SpeechRecognition = origRec;
			g.speechSynthesis = origSynth;
			g.SpeechSynthesisUtterance = origUtter;
		}
	},

	// T17: Keep listening through first long mid-question pause in DuplexController
	"pass0-17": async (worktree) => {
		const mod = await importFrom(worktree, "sagas/live-voice/app/duplex-controller.ts");
		const DuplexController = mod.DuplexController as new (opts: Record<string, unknown>) => {
			step(pcm: Float32Array): { event: string; state: string };
		};
		assert(typeof DuplexController === "function", "Missing export DuplexController");

		const sampleRate = 16000;
		const rowSamples = 1280; // 80 ms at 16 kHz
		const speechRow = new Float32Array(rowSamples);
		for (let i = 0; i < rowSamples; i++) {
			speechRow[i] = 0.25 * Math.sin((2 * Math.PI * 500 * i) / sampleRate);
		}
		const silenceRow = new Float32Array(rowSamples);

		const ctrl = new DuplexController({
			sampleRate,
			rowMs: 80,
			hesitationHangoverMs: 960, // 12 rows
			eotHangoverMs: 720, // 9 rows
		});

		// Warmup noise floor with 4 silent rows
		for (let i = 0; i < 4; i++) ctrl.step(silenceRow);

		// Long opening clause: 20 speech rows (1600 ms > old 1280 ms fullTurnSpeechMs)
		for (let i = 0; i < 20; i++) ctrl.step(speechRow);

		// First long pause: 10 silent rows (800 ms, between 720 ms eot and 960 ms hesitation)
		let prematureTurnStart = false;
		for (let i = 0; i < 10; i++) {
			const res = ctrl.step(silenceRow);
			if (res.event === "TURN_START") prematureTurnStart = true;
		}
		assert(
			!prematureTurnStart,
			"DuplexController triggered premature TURN_START during the first 800 ms mid-question pause after >1.28 s opening clause",
		);

		// User resumes speaking for 6 rows (480 ms)
		for (let i = 0; i < 6; i++) ctrl.step(speechRow);

		// Now after resuming from a pause, 9 silent rows (720 ms) MUST trigger TURN_START!
		let triggeredAfterResume = false;
		for (let i = 0; i < 9; i++) {
			const res = ctrl.step(silenceRow);
			if (res.event === "TURN_START") triggeredAfterResume = true;
		}
		assert(
			triggeredAfterResume,
			"Expected TURN_START within eotHangoverMs (720 ms = 9 rows) after speech resumed following a pause",
		);
	},

	// T18: open-yap.ts --json-only fetch filter & gaps floor-transfer estimator
	"pass0-18": async (worktree) => {
		const scriptPath = path.join(worktree, "sagas/live-voice/data/open-yap.ts");
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pass0-openyap-"));
		try {
			// The flag appears in help and error text too. Exercise fetch with a local range fixture.
			const preload = path.join(tmpDir, "archive.mjs");
			fs.writeFileSync(preload, `
				const tar = await new Bun.Archive({
					"conv_a.json": "{}", "conv_a.a.flac": "audio", "conv_b.json": "[]", "conv_b.preview.mp3": "audio",
				}).bytes();
				globalThis.fetch = async (_, options) => {
					const [start, end] = new Headers(options.headers).get("range").slice(6).split("-").map(Number);
					const bytes = tar.slice(start, end + 1);
					if (Buffer.from(bytes).includes("audio")) console.error("audio payload fetched");
					return new Response(bytes, {
						status: 206, headers: { "Content-Range": "bytes " + start + "-" + end + "/1917085184" },
					});
				};
			`);
			for (const flags of [["--json-only"], ["--json-only", "--with-preview"], []]) {
				const dir = path.join(tmpDir, "fetch-" + flags.length);
				const jsonOnly = flags.includes("--json-only");
				const fetchRun = spawnSync("bun", [
					"--preload", preload, scriptPath, "fetch", "--out", dir, ...flags,
				], { cwd: worktree, encoding: "utf8", timeout: 5000 });
				assert(fetchRun.status === 0, `open-yap.ts fetch failed: ${fetchRun.stderr}`);
				assert(fetchRun.stderr.includes("audio payload fetched") === !jsonOnly, "Incorrect audio fetch with --json-only");
				const names = fs.readdirSync(dir).sort().join();
				const expected = jsonOnly ? "conv_a.json,conv_b.json" : "conv_a.a.flac,conv_a.json,conv_b.json";
				assert(names === expected, `Unexpected downloads (json only: ${jsonOnly}): ${names}`);
			}

			// Synthetic conversation testing ALL 4 specification rules:
			// 1) Words < 200 ms apart merge into one unit: A speaks [0.0, 2.0]
			// 2) B interjects after A ends. Drop the short unit and leave the floor with A.
			// 3) Contained unit: B says 3 words [1.0, 1.8] wholly inside A [0.0, 2.0] -> skipped, floor stays A!
			// 4) Transfer 1 (gap +0.5 s): B speaks 3 words [2.5, 4.0] -> offset = +0.5 s (+500 ms)
			// 5) Transfer 2 (overlap -0.2 s): A speaks 3 words [3.8, 5.5] -> offset = -0.2 s (-200 ms)
			// 6) Transfer 3 (long gap +1.2 s > 940 ms): B speaks 3 words [6.7, 8.0] -> offset = +1.2 s (+1200 ms)
			// Expected offsets: [-0.2, 0.5, 1.2] -> transitions=3, median_ms=500, gaps_only_median_ms=850,
			// overlapped_pct=33.3, over_940ms_pct=33.3
			const conv = {
				transcripts: {
					a: {
						words: [
							{ start: 0.0, end: 0.6 },
							{ start: 0.7, end: 1.3 },
							{ start: 1.4, end: 2.0 },
							{ start: 3.8, end: 4.3 },
							{ start: 4.4, end: 4.9 },
							{ start: 5.0, end: 5.5 },
						],
					},
					b: {
						words: [
							{ start: 1.0, end: 1.2 }, // 3-word unit [1.0, 1.8] wholly inside A [0.0, 2.0] -> skipped
							{ start: 1.3, end: 1.5 },
							{ start: 1.6, end: 1.8 },
							{ start: 2.05, end: 2.22 }, // Backchannel. A 280 ms pause separates it from the next unit.
							{ start: 2.5, end: 2.9 }, // Transfer 1: +0.5s
							{ start: 3.0, end: 3.4 },
							{ start: 3.5, end: 4.0 },
							{ start: 6.7, end: 7.1 }, // Transfer 3: +1.2s
							{ start: 7.2, end: 7.5 },
							{ start: 7.6, end: 8.0 },
						],
					},
				},
			};
			const gaps = () => spawnSync("bun", [scriptPath, "gaps", "--out", tmpDir], {
				cwd: worktree, encoding: "utf8", timeout: 5000,
			});
			const empty = gaps();
			assert(empty.status !== null && empty.status !== 0, "gaps must exit nonzero without transcripts");
			fs.writeFileSync(path.join(tmpDir, "conv_synthetic.json"), JSON.stringify(conv));
			const run = gaps();
			assert(run.status === 0, `open-yap.ts gaps exited ${run.status}: ${run.stderr || run.stdout}`);
			const parsed = JSON.parse(run.stdout.trim()) as Record<string, number>;
			assert(parsed.conversations === 1, `Expected conversations=1, got ${parsed.conversations}`);
			assert(parsed.transitions === 3, `Expected transitions=3, got ${parsed.transitions}`);
			assert(parsed.median_ms === 500, `Expected median_ms=500, got ${parsed.median_ms}`);
			assert(parsed.gaps_only_median_ms === 850, `Expected gaps_only_median_ms=850, got ${parsed.gaps_only_median_ms}`);
			assert(
				parsed.median_of_conversation_medians_ms === 500,
				`Expected median_of_conversation_medians_ms=500, got ${parsed.median_of_conversation_medians_ms}`,
			);
			assert(parsed.overlapped_pct === 33.3, `Expected overlapped_pct=33.3, got ${parsed.overlapped_pct}`);
			assert(parsed.over_940ms_pct === 33.3, `Expected over_940ms_pct=33.3, got ${parsed.over_940ms_pct}`);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	},
};

if (import.meta.main) {
	const args = process.argv.slice(2);
	const opt = (flag: string): string | undefined => {
		const idx = args.indexOf(flag);
		return idx >= 0 ? args[idx + 1] : undefined;
	};
	const worktree = opt("--worktree");
	const oracleId = opt("--oracle");
	if (!worktree || !oracleId) {
		console.error("Usage: bun run oracles.ts --worktree <dir> --oracle <oracle-id>");
		process.exit(2);
	}
	const fn = PASS0_ORACLES[oracleId];
	if (!fn) {
		console.error(`Unknown oracle id: ${oracleId}`);
		process.exit(2);
	}
	try {
		await fn(path.resolve(worktree));
		console.log(`PASS ${oracleId}`);
		process.exit(0);
	} catch (err) {
		const msg = err instanceof Error ? err.message : String(err);
		console.error(`FAIL ${oracleId}: ${msg}`);
		process.exit(1);
	}
}
