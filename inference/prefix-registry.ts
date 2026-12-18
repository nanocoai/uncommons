// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Pure, zero-DOM, runtime-neutral Canonical Prefix Registry contract, content-addressed CDN URL
// resolver helpers, dynamic prefix cut extraction, and Layer 1 -> Layer 2 BPE invariance verifier.
// Shared identically across browser WebGPU, Cloudflare Edge Workers, headless Bun bakers, and eval/training runners.

import {
	verifyFixedExpertSubsetPin,
	type FixedExpertSubsetPinInput,
} from "./expert-subset.ts";
import {
	formatInklingChatPrompt,
	INKLING_SPECIAL_TOKENS,
	inklingMarkers,
	type InklingReasoningEffort,
	type InklingToolDefinition,
} from "./generate/inkling-chat.ts";
import type { ByteLevelBpeTokenizer } from "./generate/tokenizer.ts";

export interface CanonicalPrefixSpec {
	/** Stable logical prefix ID including version and effort variant, e.g. `"playground-studio-v2:minimal"`. */
	readonly prefixId: string;
	/** Effort or profile variant tag, e.g. `"minimal"`, `"none"`, `"low"`. */
	readonly variant: string;
	/** Logical Commons surface identifier, e.g. `"playground-studio"`, `"companion"`, `"eval-wave1"`. */
	readonly surface: string;
	/** Exact Inkling reasoning effort formatted into Layer 1. */
	readonly reasoningEffort: InklingReasoningEffort;
	/** Frozen, strictly immutable Layer 1 system prompt (zero timestamps, zero user/session state). */
	readonly systemPrompt: string;
	/** Frozen OpenAI tool definitions serialized verbatim in Layer 1 (if any). */
	readonly tools?: readonly InklingToolDefinition[];
	/**
	 * At least two Layer 2 user-turn probes whose VERY FIRST token diverges after `<|message_user|>`.
	 * Used both to verify zero BPE boundary merges and to bake exact Layer 1 boundaries without shadowing.
	 */
	readonly probes: readonly [string, string, ...string[]];
}

export interface VerifiedPrefixDigest {
	readonly prefixId: string;
	readonly variant: string;
	readonly surface: string;
	readonly reasoningEffort: InklingReasoningEffort;
	readonly systemPromptSha256: string;
	readonly toolsSchemaSha256: string;
	readonly formattedPrefixSha256: string;
	readonly promptTokensSha256: string;
	readonly formattedLayer1: string;
	readonly layer1Tokens: number[];
	readonly tokenCount: number;
	readonly endsWithSpecialDelimiter: string;
	readonly bpeBoundaryMergeSafe: boolean;
	readonly probesDivergeAtFirstUserToken: boolean;
	readonly layer1BlockAlignedTokens: number;
	readonly layer1TailTokens: number;
}

const TEXT_ENCODER = new TextEncoder();

async function sha256HexBytes(bytes: Uint8Array): Promise<string> {
	const buf = bytes.buffer instanceof ArrayBuffer
		? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
		: bytes.slice();
	const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", buf));
	let out = "";
	for (let i = 0; i < digest.length; i++) out += digest[i]!.toString(16).padStart(2, "0");
	return out;
}

export async function sha256HexText(text: string): Promise<string> {
	return sha256HexBytes(TEXT_ENCODER.encode(text));
}

export async function sha256HexTokenIds(tokens: readonly number[]): Promise<string> {
	const u32 = new Uint32Array(tokens.length);
	for (let i = 0; i < tokens.length; i++) u32[i] = tokens[i]!;
	return sha256HexBytes(new Uint8Array(u32.buffer, u32.byteOffset, u32.byteLength));
}

const MODEL_KEY_HEX_RE = /^[0-9a-f]{16,64}$/;
const PINNED_MODELS_CDN_ORIGIN = "https://models.uncommons-sandbox.dev";

export type PrefixModelKeyExpertSubsetBinding =
	| FixedExpertSubsetPinInput
	| { readonly baseManifestSha256: string; readonly subsetSha256: string }
	| { readonly base_manifest_sha256: string; readonly subset_sha256: string };

/**
 * Compute the browser/WebGPU runtime prefix-store `modelKey` (`"inkling-kv-v2:<64hex>"`)
 * from a pack's inner manifest (`shards[*].sha256` & `files[*].sha256`), engine kind, active
 * context window, and runtime format key. Matches the key surfaced live on `prefixModelKey`
 * and recorded as `runtime_model_key` in `platform-prefixes.lock.json`.
 *
 * When `opts.expertSubset` is omitted/null (full-model runs), the hashed payload is unchanged.
 * When `opts.expertSubset` is provided (#27947), BOTH the original manifest digest
 * (`baseManifestSha256`) and the subset digest (`subsetSha256`) are validated and hashed into
 * the returned `inkling-kv-v2:<64hex>` key so subset caches stay isolated from full-model caches.
 *
 * See `inference/prefix-model-keys.md` for when runtimes use `inkling-kv-v2` (inner manifest)
 * vs catalog-only `uc-model-kv-v0` (`computeKvAffectingModelKey` in `inference/models-schema.ts`).
 */
export async function buildInnerManifestPrefixModelKey(
	manifest: unknown,
	engineKind: "spec" | "real",
	contextWindow: number,
	formatKey: string,
	opts?: {
		readonly baseManifestSha256?: string | null;
		readonly expertSubset?: PrefixModelKeyExpertSubsetBinding | null;
	},
): Promise<string | undefined> {
	if (!manifest || typeof manifest !== "object") return undefined;
	const m = manifest as {
		modelId?: unknown;
		profile?: unknown;
		shards?: Array<{ sha256?: unknown }>;
		files?: Record<string, { sha256?: unknown }>;
	};
	const validDigest = (v: unknown) => typeof v === "string" && /^[0-9a-f]{64}$/i.test(v);
	if (!Array.isArray(m.shards) || !m.shards.length || m.shards.some((s) => !validDigest(s?.sha256))) return undefined;
	if (!m.files || typeof m.files !== "object" || Array.isArray(m.files) || !Object.keys(m.files).length) return undefined;
	if (Object.values(m.files).some((f) => !validDigest(f?.sha256))) return undefined;

	let subsetBinding: { baseManifestSha256: string; subsetSha256: string } | undefined;
	if (opts?.expertSubset !== undefined && opts.expertSubset !== null) {
		const raw = opts.expertSubset as Record<string, unknown>;
		const hasLayers =
			Object.prototype.hasOwnProperty.call(raw, "experts_by_layer") ||
			Object.prototype.hasOwnProperty.call(raw, "expertsByLayer");
		if (hasLayers) {
			const verified = await verifyFixedExpertSubsetPin(raw, {
				expectedModelId: typeof m.modelId === "string" ? m.modelId : undefined,
				expectedProfileId: typeof m.profile === "string" ? m.profile : undefined,
				expectedBaseManifestSha256: opts.baseManifestSha256 ?? undefined,
			});
			subsetBinding = {
				baseManifestSha256: verified.identity.base_manifest_sha256,
				subsetSha256: verified.identity.subset_sha256,
			};
		} else {
			const rawBase =
				typeof raw.baseManifestSha256 === "string"
					? raw.baseManifestSha256
					: typeof raw.base_manifest_sha256 === "string"
						? raw.base_manifest_sha256
						: "";
			const rawSub =
				typeof raw.subsetSha256 === "string"
					? raw.subsetSha256
					: typeof raw.subset_sha256 === "string"
						? raw.subset_sha256
						: "";
			const baseManifestSha256 = rawBase.trim().toLowerCase();
			const subsetSha256 = rawSub.trim().toLowerCase();
			if (!/^[0-9a-f]{64}$/.test(baseManifestSha256) || !/^[0-9a-f]{64}$/.test(subsetSha256)) {
				throw new RangeError("expertSubset model cache key requires 64-hex baseManifestSha256 and subsetSha256");
			}
			if (opts.baseManifestSha256) {
				const expectedBase = opts.baseManifestSha256.trim().toLowerCase();
				if (baseManifestSha256 !== expectedBase) {
					throw new RangeError(
						`expertSubset baseManifestSha256 (${baseManifestSha256.slice(0, 12)}) does not match pack manifest (${expectedBase.slice(0, 12)})`,
					);
				}
			}
			subsetBinding = { baseManifestSha256, subsetSha256 };
		}
	}

	const payload = subsetBinding
		? { v: 2, manifest, engineKind, contextWindow, formatKey, expertSubset: subsetBinding }
		: { v: 2, manifest, engineKind, contextWindow, formatKey };
	const hex = await sha256HexText(JSON.stringify(payload));
	return `inkling-kv-v2:${hex}`;
}

/**
 * Extract a strict lowercase hex path segment (`^[0-9a-f]{16,64}$`) from a store `modelKey`
 * (e.g. `"inkling-kv-v2:<64hex>"` -> `"<64hex>"`, `"uc-model-kv-v0:<64hex>"` -> `"<64hex>"`).
 * Fails closed on any non-hex input so remote prefix paths can never carry colons, traversal,
 * or untrusted path fragments.
 */
export function prefixModelKeyPathSegment(modelKey: string): string {
	const trimmed = modelKey.trim().toLowerCase();
	const colonIdx = trimmed.lastIndexOf(":");
	const candidate = colonIdx >= 0 ? trimmed.slice(colonIdx + 1) : trimmed;
	if (!MODEL_KEY_HEX_RE.test(candidate)) {
		throw new RangeError(`Invalid modelKey hex segment for CDN prefix path: "${modelKey}"`);
	}
	return candidate;
}

/**
 * Ordered, query-free, immutable base URLs for content-addressed `<40hex>.ikvp` prefix lookup:
 * 1. Model-agnostic canonical content-addressed bucket path: `<base>/prefixes/<modelKeyHex>`
 * 2. Optional legacy profile seed directory: `<base>/inkling-2-mini/<profile>/kv-prefix`
 *
 * Production origins are strictly pinned to `https://models.uncommons-sandbox.dev`.
 */
export function canonicalPrefixCdnBaseUrls(
	origin: string,
	modelKey: string,
	opts?: { legacyModelId?: string; legacyProfile?: string },
): string[] {
	const seg = prefixModelKeyPathSegment(modelKey);
	const legacyModel = opts?.legacyModelId && /^[a-z0-9-]+$/.test(opts.legacyModelId) ? opts.legacyModelId : "inkling-2-mini";
	const legacyProfile = opts?.legacyProfile && /^[a-z0-9-]+$/.test(opts.legacyProfile) ? opts.legacyProfile : undefined;

	let useDedicatedCdn = false;
	try {
		const u = new URL(origin);
		const h = u.hostname.toLowerCase();
		if (u.protocol === "https:" && (h === "uncommons.dev" || h === "uncommons-sandbox.dev" || h.endsWith(".uncommons-sandbox.dev"))) {
			useDedicatedCdn = true;
		}
	} catch {
		useDedicatedCdn = false;
	}

	const urls: string[] = [];
	if (useDedicatedCdn) {
		urls.push(`${PINNED_MODELS_CDN_ORIGIN}/prefixes/${seg}`);
		if (legacyProfile) {
			urls.push(`${PINNED_MODELS_CDN_ORIGIN}/${legacyModel}/${legacyProfile}/kv-prefix`);
		}
		return urls;
	}

	const cleanOrigin = origin.replace(/\/+$/, "");
	if (cleanOrigin) {
		urls.push(`${cleanOrigin}/mirror/models/prefixes/${seg}`);
		if (legacyProfile) {
			urls.push(`${cleanOrigin}/mirror/models/${legacyModel}/${legacyProfile}/kv-prefix`);
		}
	}
	return urls;
}

function sharedPrefixCount(a: readonly number[], b: readonly number[]): number {
	const n = Math.min(a.length, b.length);
	let i = 0;
	while (i < n && a[i] === b[i]) i++;
	return i;
}

/**
 * Extract deterministic, surface-agnostic Layer 1 prefix cut lengths (sorted descending) from any
 * tokenized Inkling chat prompt:
 * 1. Exact `preambleEnd`: index of the first `<|message_user|>` token (end of static system + tools).
 * 2. Date/OS-invariant `stableCutPos`: right before `\noperating_system:` or `\ndate_utc:` inside the
 *    system preamble (for autonomous CLI harnesses like `fx` or `codex` that append runtime env lines).
 */
export function computeCanonicalPrefixCuts(
	promptText: string,
	promptTokenIds: readonly number[],
	tokenizer: { encode(text: string): number[] },
	opts?: { minTokens?: number },
): number[] {
	const minTokens = opts?.minTokens ?? 1;
	const maxLen = promptTokenIds.length - 1;
	if (maxLen < minTokens) return [];

	const cuts = new Set<number>();
	const userStart = tokenizer.encode(INKLING_SPECIAL_TOKENS.messageUser);
	const preambleEnd = userStart.length === 1 ? promptTokenIds.indexOf(userStart[0]!) : -1;
	if (preambleEnd >= minTokens && preambleEnd <= maxLen) {
		cuts.add(preambleEnd);
	}

	const userIdxText = promptText.indexOf(INKLING_SPECIAL_TOKENS.messageUser);
	const preambleText = userIdxText > 0 ? promptText.slice(0, userIdxText) : promptText;
	const osIdx = preambleText.indexOf("\noperating_system:");
	const dateIdx = preambleText.indexOf("\ndate_utc:");
	const stableCharIdx = osIdx > 0 && dateIdx > 0 ? Math.min(osIdx, dateIdx) : osIdx > 0 ? osIdx : dateIdx;
	if (stableCharIdx > 0) {
		const candidate = sharedPrefixCount(tokenizer.encode(preambleText.slice(0, stableCharIdx)), promptTokenIds);
		if (candidate >= minTokens && candidate <= maxLen) {
			cuts.add(candidate);
		}
	}

	return [...cuts].sort((a, b) => b - a);
}

/**
 * Cryptographically verify a `CanonicalPrefixSpec`:
 * - Layer 1 terminates cleanly on `<|end_message|>` (special token boundary).
 * - Zero BPE boundary merges occur when appending any Layer 2 user-turn probe.
 * - Probes diverge at the very first token of the user message so automated baking produces an exact
 *   Layer 1 `.ikvp` at `tokenCount` without shadowing it with a shared probe prefix.
 */
export async function verifyPrefixSpecBpeInvariance(
	spec: CanonicalPrefixSpec,
	tokenizer: { encode(text: string): number[]; specialIds?: ReadonlySet<number>; decode?(ids: readonly number[]): string },
	blockTokens = 64,
): Promise<VerifiedPrefixDigest> {
	const tools = spec.tools ? ([...spec.tools] as InklingToolDefinition[]) : undefined;
	const markers =
		tokenizer.specialIds && typeof tokenizer.decode === "function"
			? inklingMarkers(tokenizer as ByteLevelBpeTokenizer)
			: undefined;
	// Match `inkling-openai-handler.ts` verbatim: `includeBeginOfText` stays `false` (default) and
	// tokenizer special markers are passed through so offline lockfile hashes equal runtime KV hashes bit-for-bit.
	const formattedLayer1 = formatInklingChatPrompt(
		[{ role: "system", content: spec.systemPrompt }],
		{
			tools,
			reasoningEffort: spec.reasoningEffort,
			...(markers ? { markers } : {}),
		},
	);
	const endTok = INKLING_SPECIAL_TOKENS.endMessage;
	if (!formattedLayer1.endsWith(endTok)) {
		throw new Error(`Layer 1 prefix (${spec.prefixId}) does not terminate on special token ${endTok}`);
	}

	const layer1Tokens = tokenizer.encode(formattedLayer1);
	const combinedProbes: number[][] = [];
	let mergeSafe = true;

	for (const probe of spec.probes) {
		const combinedText = formatInklingChatPrompt(
			[
				{ role: "system", content: spec.systemPrompt },
				{ role: "user", content: probe },
			],
			{
				tools,
				reasoningEffort: spec.reasoningEffort,
				generationPrefix: INKLING_SPECIAL_TOKENS.messageModel,
				...(markers ? { markers } : {}),
			},
		);
		const combinedTokens = tokenizer.encode(combinedText);
		combinedProbes.push(combinedTokens);
		if (combinedTokens.length <= layer1Tokens.length) {
			mergeSafe = false;
			break;
		}
		for (let i = 0; i < layer1Tokens.length; i++) {
			if (combinedTokens[i] !== layer1Tokens[i]) {
				mergeSafe = false;
				break;
			}
		}
		if (!mergeSafe) break;
	}
	if (!mergeSafe) {
		throw new Error(`BPE boundary merge detected at Layer 1 -> Layer 2 boundary for ${spec.prefixId}`);
	}

	// Verify the first two probes diverge immediately after `<|message_user|>` (at index `layer1Tokens.length + 1`,
	// skipping `<|message_user|>` itself and any fixed role header token).
	let probesDivergeAtFirstUserToken = false;
	if (combinedProbes.length >= 2) {
		const shared = sharedPrefixCount(combinedProbes[0]!, combinedProbes[1]!);
		// `<|message_user|>` (and `<|content_text|>` if present) occupy at most 2 header tokens after Layer 1.
		probesDivergeAtFirstUserToken = shared <= layer1Tokens.length + 2;
	}

	const safeBlock = Number.isSafeInteger(blockTokens) && blockTokens > 0 ? blockTokens : 64;
	const layer1BlockAlignedTokens = Math.floor(layer1Tokens.length / safeBlock) * safeBlock;
	const layer1TailTokens = layer1Tokens.length - layer1BlockAlignedTokens;

	const [systemPromptSha256, toolsSchemaSha256, formattedPrefixSha256, promptTokensSha256] = await Promise.all([
		sha256HexText(spec.systemPrompt),
		sha256HexText(JSON.stringify(spec.tools ?? [])),
		sha256HexText(formattedLayer1),
		sha256HexTokenIds(layer1Tokens),
	]);

	return {
		prefixId: spec.prefixId,
		variant: spec.variant,
		surface: spec.surface,
		reasoningEffort: spec.reasoningEffort,
		systemPromptSha256,
		toolsSchemaSha256,
		formattedPrefixSha256,
		promptTokensSha256,
		formattedLayer1,
		layer1Tokens,
		tokenCount: layer1Tokens.length,
		endsWithSpecialDelimiter: endTok,
		bpeBoundaryMergeSafe: mergeSafe,
		probesDivergeAtFirstUserToken,
		layer1BlockAlignedTokens,
		layer1TailTokens,
	};
}
