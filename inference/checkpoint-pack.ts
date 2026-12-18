// SPDX-License-Identifier: MIT
// Pure, zero-DOM, zero-Node contract for Loop #4 (#17415):
// Training-Compute Receipt & Content-Addressed Browser-OPFS Checkpoint-Pack Manifest (v1).
// Bridges external training workers (MLX, Tinker LoRA, Unsloth, PyTorch, burst GPUs)
// to R2/CDN (`models.uncommons-sandbox.dev/packs/<pack_id>/...`) and browser OPFS loaders.

import type { ModelAdapterSpecV0, ModelComponentV0, ModelProfileV0 } from "./models-schema.ts";

export type CheckpointPackKind = "quantized_model" | "lora_adapter" | "prefix_pack" | "model_component";

export type CheckpointPackFileRole =
	| "config"
	| "tokenizer"
	| "quant_config"
	| "weights_shard"
	| "lora_adapter"
	| "audio_codec"
	| "prefix_seed"
	| "manifest"
	| "other";

export interface CheckpointPackFileEntry {
	path: string;
	role: CheckpointPackFileRole;
	bytes: number;
	sha256: string;
	chunk_index?: number;
	total_chunks?: number;
}

export interface CheckpointPackAdapterSpec {
	format: string;
	rank: number;
	alpha: number;
	target_modules: string[];
	/** True if the adapter modifies attention/KV projections (breaks raw Layer-0 KV cache sharing; see #15843). */
	affects_kv_state: boolean;
}

export interface TrainingReceiptV1 {
	trainer: string;
	base_model_repo?: string;
	base_model_revision?: string;
	dataset_manifest_sha256?: string;
	train_examples?: number;
	val_examples?: number;
	steps?: number;
	final_train_loss?: number;
	final_val_loss?: number;
	hyperparams?: Record<string, string | number | boolean>;
	hardware?: Record<string, string | number | boolean>;
	eval_metrics?: Record<string, string | number | boolean>;
	source_commit_sha?: string;
	notes?: string;
}

export interface CheckpointPackManifestV1 {
	schema_version: 1;
	pack_kind: CheckpointPackKind;
	model_id: string;
	profile_id: string;
	runtime: string;
	display_name?: string;
	base_model?: {
		repo: string;
		revision?: string;
		model_id?: string;
	};
	adapter?: CheckpointPackAdapterSpec;
	files: CheckpointPackFileEntry[];
	training_receipt: TrainingReceiptV1;
}

export interface PublishedCheckpointPackManifestV1 extends CheckpointPackManifestV1 {
	pack_id: string;
	manifest_sha256: string;
}

export const CHECKPOINT_PACK_MAX_FILES = 256;
export const CHECKPOINT_PACK_MAX_FILE_BYTES = 64 * 1024 * 1024;
export const DEFAULT_CHECKPOINT_CDN_BASE = "https://models.uncommons-sandbox.dev";

const HEX64_RE = /^[0-9a-f]{64}$/;
const SLUG_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;
const PATH_SEG_RE = /^[A-Za-z0-9._-]+$/;
const PACK_ID_RE = /^pack_[0-9a-f]{12}$/;
const SAFE_PARAM_KEY_RE = /^[a-z0-9_.-]{1,40}$/;
const SENSITIVE_KEY_RE =
	/(^|[._-])(token|secret|password|key|cookie|auth|email|ip|ip_addr|ipv4|ipv6|mac_addr|serial|uuid)($|[._-])|(token|secret|password|cookie|auth_key|api_key)/i;
const VALID_KINDS = new Set<CheckpointPackKind>(["quantized_model", "lora_adapter", "prefix_pack", "model_component"]);
const VALID_ROLES = new Set<CheckpointPackFileRole>([
	"config",
	"tokenizer",
	"quant_config",
	"weights_shard",
	"lora_adapter",
	"audio_codec",
	"prefix_seed",
	"manifest",
	"other",
]);

export function validateCheckpointPackRelPath(rawPath: string): string | null {
	if (typeof rawPath !== "string" || !rawPath || rawPath.length > 240) return null;
	if (rawPath.startsWith("/") || rawPath.endsWith("/") || rawPath.includes("\\") || rawPath.includes("\0") || rawPath.includes("//")) {
		return null;
	}
	const segs = rawPath.split("/");
	if (segs.length < 1 || segs.length > 6) return null;
	for (const seg of segs) {
		if (!seg || seg === "." || seg === ".." || !PATH_SEG_RE.test(seg)) return null;
	}
	return segs.join("/");
}

/**
 * Normalize receipt flat-map keys (`hyperparams`, `hardware`, `eval_metrics`) to match server sanitization
 * and fail closed on case/normalization collisions before upload (#24735).
 */
export function normalizeReceiptFlatMap(
	raw: unknown,
	fieldName: string,
	opts?: { maxKeys?: number; maxStrLen?: number },
): Record<string, string | number | boolean> {
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
	const maxKeys = opts?.maxKeys ?? 24;
	const maxStrLen = opts?.maxStrLen ?? 120;
	const out: Record<string, string | number | boolean> = {};
	const seenRawByNorm = new Map<string, string>();
	let count = 0;
	for (const [rawKey, v] of Object.entries(raw as Record<string, unknown>)) {
		const key = String(rawKey || "")
			.trim()
			.toLowerCase()
			.replace(/[^a-z0-9_.-]/g, "_")
			.slice(0, 40);
		if (!key || !SAFE_PARAM_KEY_RE.test(key) || SENSITIVE_KEY_RE.test(key)) continue;
		const prevRaw = seenRawByNorm.get(key);
		if (prevRaw !== undefined) {
			throw new Error(
				`training_receipt.${fieldName} key "${rawKey}" collides with "${prevRaw}" after lowercase/character normalization ("${key}"). Deduplicate or rename keys before upload.`,
			);
		}
		seenRawByNorm.set(key, rawKey);
		if (count >= maxKeys) continue;
		if (typeof v === "number" && Number.isFinite(v)) {
			out[key] = v;
			count++;
		} else if (typeof v === "boolean") {
			out[key] = v;
			count++;
		} else if (typeof v === "string") {
			const clean = v.trim().replace(/[\r\n\t]+/g, " ").slice(0, maxStrLen);
			if (clean) {
				out[key] = clean;
				count++;
			}
		}
	}
	return out;
}

export function validateCheckpointPackManifestV1(raw: unknown): CheckpointPackManifestV1 {
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
		throw new Error("CheckpointPackManifestV1 must be a JSON object");
	}
	const m = raw as Record<string, unknown>;
	if (m.schema_version !== 1) {
		throw new Error(`CheckpointPackManifestV1 schema_version must be 1 (got ${String(m.schema_version)})`);
	}
	const packKind = String(m.pack_kind || "").trim().toLowerCase() as CheckpointPackKind;
	if (!VALID_KINDS.has(packKind)) {
		throw new Error(`Invalid pack_kind: ${String(m.pack_kind)}`);
	}
	if (typeof m.model_id !== "string" || !SLUG_RE.test(m.model_id)) {
		throw new Error(`Invalid model_id: ${String(m.model_id)}`);
	}
	if (typeof m.profile_id !== "string" || !SLUG_RE.test(m.profile_id)) {
		throw new Error(`Invalid profile_id: ${String(m.profile_id)}`);
	}
	if (typeof m.runtime !== "string" || !SLUG_RE.test(m.runtime)) {
		throw new Error(`Invalid runtime: ${String(m.runtime)}`);
	}
	if (m.base_model !== undefined && m.base_model !== null) {
		const bm = m.base_model as Record<string, unknown>;
		if (typeof bm !== "object" || Array.isArray(bm) || typeof bm.repo !== "string" || !bm.repo.trim()) {
			throw new Error("base_model.repo must be a non-empty string");
		}
	}
	if (packKind === "model_component") {
		const bm = m.base_model as Record<string, unknown> | undefined;
		if (!bm || typeof bm !== "object" || Array.isArray(bm) || typeof bm.repo !== "string" || !bm.repo.trim()) {
			throw new Error("model_component pack requires base_model.repo");
		}
	}
	if (packKind === "lora_adapter" || (m.adapter !== undefined && m.adapter !== null)) {
		const a = m.adapter as Record<string, unknown> | undefined;
		if (!a || typeof a !== "object" || Array.isArray(a)) {
			throw new Error("lora_adapter pack requires adapter spec");
		}
		if (typeof a.format !== "string" || !a.format) throw new Error("adapter.format is required");
		if (!Number.isSafeInteger(a.rank) || (a.rank as number) < 1 || (a.rank as number) > 512) {
			throw new Error("adapter.rank must be an integer between 1 and 512");
		}
		if (typeof a.alpha !== "number" || !Number.isFinite(a.alpha) || a.alpha <= 0 || a.alpha > 4096) {
			throw new Error("adapter.alpha must be a positive number <= 4096");
		}
		if (!Array.isArray(a.target_modules) || a.target_modules.length === 0) throw new Error("adapter.target_modules must be non-empty");
		if (typeof a.affects_kv_state !== "boolean") throw new Error("adapter.affects_kv_state must be boolean");
	}
	if (!Array.isArray(m.files) || m.files.length === 0 || m.files.length > CHECKPOINT_PACK_MAX_FILES) {
		throw new Error(`files must have 1..${CHECKPOINT_PACK_MAX_FILES} entries`);
	}
	const seenPaths = new Set<string>();
	const files: CheckpointPackFileEntry[] = [];
	for (const rawF of m.files) {
		if (!rawF || typeof rawF !== "object" || Array.isArray(rawF)) throw new Error("Invalid file entry");
		const f = rawF as Record<string, unknown>;
		const cleanPath = validateCheckpointPackRelPath(String(f.path || ""));
		if (!cleanPath) throw new Error(`Invalid file path: ${String(f.path)}`);
		if (seenPaths.has(cleanPath)) throw new Error(`Duplicate file path: ${cleanPath}`);
		seenPaths.add(cleanPath);
		const role = String(f.role || "other").trim().toLowerCase() as CheckpointPackFileRole;
		if (!VALID_ROLES.has(role)) throw new Error(`Invalid file role: ${role}`);
		if (!Number.isSafeInteger(f.bytes) || (f.bytes as number) <= 0 || (f.bytes as number) > CHECKPOINT_PACK_MAX_FILE_BYTES) {
			throw new Error(`Invalid file bytes for ${cleanPath}`);
		}
		const sha = String(f.sha256 || "").trim().toLowerCase();
		if (!HEX64_RE.test(sha)) throw new Error(`Invalid sha256 for ${cleanPath}`);
		const entry: CheckpointPackFileEntry = { path: cleanPath, role, bytes: f.bytes as number, sha256: sha };
		if (f.chunk_index !== undefined) {
			if (!Number.isSafeInteger(f.chunk_index) || (f.chunk_index as number) < 0) throw new Error(`Invalid chunk_index for ${cleanPath}`);
			entry.chunk_index = f.chunk_index as number;
		}
		if (f.total_chunks !== undefined) {
			if (!Number.isSafeInteger(f.total_chunks) || (f.total_chunks as number) < 1) throw new Error(`Invalid total_chunks for ${cleanPath}`);
			entry.total_chunks = f.total_chunks as number;
		}
		files.push(entry);
	}
	const rec = m.training_receipt as Record<string, unknown> | undefined;
	if (!rec || typeof rec !== "object" || Array.isArray(rec) || typeof rec.trainer !== "string" || !rec.trainer.trim()) {
		throw new Error("training_receipt.trainer is required");
	}
	let normalizedBaseModel: CheckpointPackManifestV1["base_model"] | undefined;
	if (m.base_model && typeof m.base_model === "object" && !Array.isArray(m.base_model)) {
		const bm = m.base_model as Record<string, unknown>;
		normalizedBaseModel = {
			repo: String(bm.repo).trim(),
			...(typeof bm.revision === "string" && bm.revision.trim() ? { revision: bm.revision.trim() } : {}),
			...(typeof bm.model_id === "string" && bm.model_id.trim() ? { model_id: bm.model_id.trim() } : {}),
		};
	}
	let normalizedAdapter: CheckpointPackAdapterSpec | undefined;
	if (m.adapter && typeof m.adapter === "object" && !Array.isArray(m.adapter)) {
		const a = m.adapter as Record<string, unknown>;
		normalizedAdapter = {
			format: String(a.format).trim(),
			rank: Number(a.rank),
			alpha: Number(a.alpha),
			target_modules: [...(a.target_modules as string[])],
			affects_kv_state: Boolean(a.affects_kv_state),
		};
	}
	// Normalize training_receipt field insertion order to match server validation so client & server
	// compute identical manifest_sha256 regardless of caller key order (e.g. notes before/after fields; #24649).
	const normalizedReceipt: TrainingReceiptV1 = {
		trainer: String(rec.trainer).trim().toLowerCase().replace(/[^a-z0-9._-]/g, "-").slice(0, 48) || "custom",
		...(typeof rec.base_model_repo === "string" && rec.base_model_repo.trim()
			? { base_model_repo: rec.base_model_repo.trim() }
			: {}),
		...(typeof rec.base_model_revision === "string" && rec.base_model_revision.trim()
			? { base_model_revision: rec.base_model_revision.trim() }
			: {}),
		...(typeof rec.dataset_manifest_sha256 === "string" && rec.dataset_manifest_sha256.trim()
			? { dataset_manifest_sha256: rec.dataset_manifest_sha256.trim().toLowerCase() }
			: {}),
		...(typeof rec.train_examples === "number" ? { train_examples: rec.train_examples } : {}),
		...(typeof rec.val_examples === "number" ? { val_examples: rec.val_examples } : {}),
		...(typeof rec.steps === "number" ? { steps: rec.steps } : {}),
		...(typeof rec.final_train_loss === "number" ? { final_train_loss: rec.final_train_loss } : {}),
		...(typeof rec.final_val_loss === "number" ? { final_val_loss: rec.final_val_loss } : {}),
		...(() => {
			const hp = normalizeReceiptFlatMap(rec.hyperparams, "hyperparams", { maxKeys: 24, maxStrLen: 120 });
			return Object.keys(hp).length > 0 ? { hyperparams: hp } : {};
		})(),
		...(() => {
			const hw = normalizeReceiptFlatMap(rec.hardware, "hardware", { maxKeys: 16, maxStrLen: 120 });
			return Object.keys(hw).length > 0 ? { hardware: hw } : {};
		})(),
		...(() => {
			const em = normalizeReceiptFlatMap(rec.eval_metrics, "eval_metrics", { maxKeys: 24, maxStrLen: 120 });
			return Object.keys(em).length > 0 ? { eval_metrics: em } : {};
		})(),
		...(typeof rec.source_commit_sha === "string" && rec.source_commit_sha.trim()
			? { source_commit_sha: rec.source_commit_sha.trim().toLowerCase() }
			: {}),
		...(typeof rec.notes === "string" && rec.notes.trim() ? { notes: rec.notes.trim() } : {}),
	};
	return {
		schema_version: 1,
		pack_kind: packKind,
		model_id: m.model_id,
		profile_id: m.profile_id,
		runtime: m.runtime,
		...(typeof m.display_name === "string" && m.display_name.trim() ? { display_name: m.display_name.trim() } : {}),
		...(normalizedBaseModel ? { base_model: normalizedBaseModel } : {}),
		...(normalizedAdapter ? { adapter: normalizedAdapter } : {}),
		files,
		training_receipt: normalizedReceipt,
	};
}

/** Deterministic deep-key-sorted JSON serialization for order-invariant manifest comparison (#24649). */
export function canonicalJsonStringify(value: unknown): string {
	if (value === null || typeof value !== "object") return JSON.stringify(value);
	if (Array.isArray(value)) return `[${value.map((v) => canonicalJsonStringify(v)).join(",")}]`;
	const rec = value as Record<string, unknown>;
	const keys = Object.keys(rec)
		.filter((k) => rec[k] !== undefined)
		.sort();
	return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalJsonStringify(rec[k])}`).join(",")}}`;
}

export async function computeCheckpointPackDigest(manifest: CheckpointPackManifestV1): Promise<string> {
	const validated = validateCheckpointPackManifestV1(manifest);
	const encoded = new TextEncoder().encode(JSON.stringify(validated));
	const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", encoded));
	let hex = "";
	for (let i = 0; i < digest.length; i++) hex += digest[i]!.toString(16).padStart(2, "0");
	return hex;
}

export async function computeCheckpointPackCanonicalDigest(manifest: CheckpointPackManifestV1): Promise<string> {
	const validated = validateCheckpointPackManifestV1(manifest);
	const encoded = new TextEncoder().encode(canonicalJsonStringify(validated));
	const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", encoded));
	let hex = "";
	for (let i = 0; i < digest.length; i++) hex += digest[i]!.toString(16).padStart(2, "0");
	return hex;
}

export function resolveCheckpointPackUrls(
	packId: string,
	opts?: { cdnBaseUrl?: string; fallbackMirrorOrigin?: string },
): {
	packId: string;
	manifestUrl: string;
	fallbackManifestUrl: string | null;
	objectUrl: (sha256: string) => string;
	fallbackObjectUrl: (sha256: string) => string | null;
} {
	const cleanId = String(packId || "").trim();
	if (!PACK_ID_RE.test(cleanId)) {
		throw new Error(`Invalid checkpoint pack id: "${packId}"`);
	}
	const cdnBase = (opts?.cdnBaseUrl || DEFAULT_CHECKPOINT_CDN_BASE).replace(/\/+$/, "");
	const fallbackOrigin = opts?.fallbackMirrorOrigin ? opts.fallbackMirrorOrigin.replace(/\/+$/, "") : null;
	const checkSha = (sha256: string) => {
		const s = String(sha256 || "").trim().toLowerCase();
		if (!HEX64_RE.test(s)) throw new Error(`Invalid object sha256: "${sha256}"`);
		return s;
	};
	return {
		packId: cleanId,
		manifestUrl: `${cdnBase}/packs/${cleanId}/manifest.json`,
		fallbackManifestUrl: fallbackOrigin ? `${fallbackOrigin}/mirror/models/packs/${cleanId}/manifest.json` : null,
		objectUrl: (sha256) => `${cdnBase}/packs/${cleanId}/chunks/${checkSha(sha256)}`,
		fallbackObjectUrl: (sha256) =>
			fallbackOrigin ? `${fallbackOrigin}/mirror/models/packs/${cleanId}/chunks/${checkSha(sha256)}` : null,
	};
}

/**
 * Expand-and-contract bridge: project a published `CheckpointPackManifestV1` directly into a
 * `models.json` (`ModelProfileV0` or `ModelAdapterSpecV0`) entry without breaking v0 validators.
 */
export async function checkpointPackToModelProfileV0(
	manifest: CheckpointPackManifestV1,
	packId: string,
	opts?: {
		minRamGb?: number;
		defaultContextWindow?: number;
		maxContextWindow?: number;
		engineKind?: string;
		shardBytes?: number;
	},
): Promise<ModelProfileV0> {
	const validated = validateCheckpointPackManifestV1(manifest);
	if (!PACK_ID_RE.test(packId)) throw new Error(`Invalid packId: ${packId}`);
	const manifestSha256 = await computeCheckpointPackDigest(validated);
	const receiptBytes = new TextEncoder().encode(JSON.stringify(validated.training_receipt));
	const receiptDigestArr = new Uint8Array(await crypto.subtle.digest("SHA-256", receiptBytes));
	let receiptSha256 = "";
	for (let i = 0; i < receiptDigestArr.length; i++) receiptSha256 += receiptDigestArr[i]!.toString(16).padStart(2, "0");

	const totalBytes = validated.files.reduce((acc, f) => acc + f.bytes, 0);
	const components: ModelComponentV0[] = validated.files.map((f, idx) => ({
		slot: `${f.role}_${idx}`,
		role: f.role,
		path: `models/packs/${packId}/chunks/${f.sha256}`,
		bytes: f.bytes,
		sha256: f.sha256,
		required_for_boot: f.role !== "prefix_seed",
		affects_kv_state:
			f.role === "lora_adapter"
				? Boolean(validated.adapter?.affects_kv_state ?? true)
				: f.role !== "prefix_seed" && f.role !== "other",
	}));

	const adapters: ModelAdapterSpecV0[] | undefined =
		validated.pack_kind === "lora_adapter" && validated.adapter
			? [
					{
						adapter_id: `${validated.model_id}:${validated.profile_id}`,
						pack_id: packId,
						format: validated.adapter.format,
						rank: validated.adapter.rank,
						alpha: validated.adapter.alpha,
						target_modules: [...validated.adapter.target_modules],
						affects_kv_state: validated.adapter.affects_kv_state,
						manifest_path: `models/packs/${packId}/manifest.json`,
						manifest_sha256: manifestSha256,
						bytes: totalBytes,
					},
				]
			: undefined;

	return {
		profile_id: validated.profile_id,
		display_name: validated.display_name || `${validated.model_id} (${validated.profile_id})`,
		engine_kind: opts?.engineKind ?? validated.runtime,
		min_ram_gb: opts?.minRamGb ?? 8,
		recommended_expert_cap_gib: null,
		default_context_window: opts?.defaultContextWindow ?? 32768,
		max_context_window: opts?.maxContextWindow ?? 32768,
		pack_manifest_path: `models/packs/${packId}/manifest.json`,
		pack_manifest_sha256: manifestSha256,
		boot_storage_bytes: totalBytes,
		full_storage_bytes: totalBytes,
		shard_bytes: opts?.shardBytes ?? CHECKPOINT_PACK_MAX_FILE_BYTES,
		shard_count: validated.files.length,
		components,
		prefix_state: {
			supported: false,
			state_format: "none",
			kv_format_key: "none",
			replay_semantics: "none",
			block_tokens: 0,
			max_entry_bytes: 0,
		},
		checkpoint_pack_id: packId,
		training_receipt_sha256: receiptSha256,
		...(adapters ? { adapters } : {}),
	};
}
