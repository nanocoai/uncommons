// SPDX-License-Identifier: MIT
// Pure, zero-DOM schema validator and KV-only model_key helper for `inference/models.json` (v0).
// Kept deliberately minimal and Inkling-grounded for Wave 1; v1 will be derived once Runtime #2 runs end-to-end.

import {
	parseFixedExpertSubsetPinSync,
	verifyFixedExpertSubsetPin,
	type FixedExpertSubsetPinInput,
	type FixedExpertSubsetPinV1,
} from "./expert-subset.ts";

export type PrefixReplaySemantics = "causal_blocks" | "exact_snapshot" | "hybrid_block_checkpoints" | "none";

export interface ModelComponentV0 {
	slot: string;
	role: string;
	path: string;
	bytes: number;
	sha256: string;
	required_for_boot: boolean;
	/** Only components with `affects_kv_state === true` enter `computeKvAffectingModelKey()`. */
	affects_kv_state: boolean;
}

export interface ModelPrefixStateSpecV0 {
	supported: boolean;
	state_format: string;
	kv_format_key: string;
	replay_semantics: PrefixReplaySemantics;
	block_tokens: number;
	/** Per-format entry cap in bytes (never hardcoded globally across formats). */
	max_entry_bytes: number;
	seed_index_path?: string;
}

export interface ModelAdapterSpecV0 {
	adapter_id: string;
	pack_id?: string;
	format: string;
	rank: number;
	alpha: number;
	target_modules: string[];
	affects_kv_state: boolean;
	manifest_path: string;
	manifest_sha256: string;
	bytes: number;
}

export interface ModelProfileV0 {
	profile_id: string;
	display_name: string;
	engine_kind: string;
	min_ram_gb: number;
	recommended_expert_cap_gib: number | null;
	default_context_window: number;
	max_context_window: number;
	pack_manifest_path: string;
	pack_manifest_sha256: string;
	boot_storage_bytes: number;
	full_storage_bytes: number;
	shard_bytes: number;
	shard_count: number;
	components: ModelComponentV0[];
	prefix_state: ModelPrefixStateSpecV0;
	/** Optional expand-and-contract Loop #4 checkpoint pack pointer (`pack_<12hex>`). */
	checkpoint_pack_id?: string;
	/** Optional SHA-256 digest of the canonical training receipt for provenance. */
	training_receipt_sha256?: string;
	/** Optional LoRA / sidecar adapters compatible with this base profile. */
	adapters?: ModelAdapterSpecV0[];
	/** Optional digest-pinned per-layer fixed expert subset binding this profile (#27947). */
	expert_subset?: FixedExpertSubsetPinV1;
}

export interface ModelCatalogEntryV0 {
	model_id: string;
	display_name: string;
	family: string;
	runtime: string;
	architecture: string;
	modalities: string[];
	languages: string[];
	hf_source?: string;
	hf_revision?: string;
	profiles: ModelProfileV0[];
}

export interface ModelCatalogV0 {
	schema_version: 0;
	note?: string;
	cdn_base_url: string;
	fallback_mirror_prefix: string;
	models: ModelCatalogEntryV0[];
}

const HEX64 = /^[0-9a-f]{64}$/;
const VALID_REPLAY = new Set<PrefixReplaySemantics>(["causal_blocks", "exact_snapshot", "hybrid_block_checkpoints", "none"]);

export function validateModelCatalogV0(raw: unknown): ModelCatalogV0 {
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
		throw new Error("models.json must be a JSON object");
	}
	const c = raw as Record<string, unknown>;
	if (c.schema_version !== 0) {
		throw new Error(`models.json schema_version must be 0 (got ${String(c.schema_version)})`);
	}
	if (typeof c.cdn_base_url !== "string" || !c.cdn_base_url.startsWith("https://")) {
		throw new Error("models.json cdn_base_url must be an https:// URL");
	}
	if (typeof c.fallback_mirror_prefix !== "string" || !c.fallback_mirror_prefix.startsWith("/")) {
		throw new Error("models.json fallback_mirror_prefix must start with /");
	}
	if (!Array.isArray(c.models) || c.models.length === 0) {
		throw new Error("models.json must declare at least one model");
	}
	const seenModels = new Set<string>();
	for (const mRaw of c.models) {
		if (!mRaw || typeof mRaw !== "object" || Array.isArray(mRaw)) throw new Error("Invalid model entry");
		const m = mRaw as Record<string, unknown>;
		if (typeof m.model_id !== "string" || !m.model_id) throw new Error("Model entry missing model_id");
		if (seenModels.has(m.model_id)) throw new Error(`Duplicate model_id: ${m.model_id}`);
		seenModels.add(m.model_id);
		if (typeof m.runtime !== "string" || !m.runtime) throw new Error(`Model ${m.model_id} missing runtime`);
		if (!Array.isArray(m.profiles) || m.profiles.length === 0) {
			throw new Error(`Model ${m.model_id} must declare at least one profile`);
		}
		const seenProfiles = new Set<string>();
		for (const pRaw of m.profiles) {
			if (!pRaw || typeof pRaw !== "object" || Array.isArray(pRaw)) throw new Error("Invalid profile entry");
			const p = pRaw as Record<string, unknown>;
			if (typeof p.profile_id !== "string" || !p.profile_id) throw new Error("Profile missing profile_id");
			if (seenProfiles.has(p.profile_id)) throw new Error(`Duplicate profile_id ${p.profile_id} in ${m.model_id}`);
			seenProfiles.add(p.profile_id);
			if (typeof p.pack_manifest_sha256 !== "string" || !HEX64.test(p.pack_manifest_sha256)) {
				throw new Error(`Profile ${p.profile_id} has invalid pack_manifest_sha256`);
			}
			if (
				!Number.isSafeInteger(p.boot_storage_bytes) ||
				!Number.isSafeInteger(p.full_storage_bytes) ||
				(p.boot_storage_bytes as number) <= 0 ||
				(p.full_storage_bytes as number) < (p.boot_storage_bytes as number)
			) {
				throw new Error(`Profile ${p.profile_id} boot_storage_bytes/full_storage_bytes invalid`);
			}
			if (!Array.isArray(p.components) || p.components.length === 0) {
				throw new Error(`Profile ${p.profile_id} must declare components[]`);
			}
			const seenSlots = new Set<string>();
			for (const compRaw of p.components) {
				const comp = compRaw as Record<string, unknown>;
				if (typeof comp?.slot !== "string" || !comp.slot) throw new Error(`Component in ${p.profile_id} missing slot`);
				if (seenSlots.has(comp.slot)) throw new Error(`Duplicate slot ${comp.slot} in ${p.profile_id}`);
				seenSlots.add(comp.slot);
				if (typeof comp.sha256 !== "string" || !HEX64.test(comp.sha256)) {
					throw new Error(`Component ${comp.slot} in ${p.profile_id} has invalid sha256`);
				}
				if (!Number.isSafeInteger(comp.bytes) || (comp.bytes as number) <= 0) {
					throw new Error(`Component ${comp.slot} in ${p.profile_id} has invalid bytes`);
				}
				if (typeof comp.required_for_boot !== "boolean" || typeof comp.affects_kv_state !== "boolean") {
					throw new Error(`Component ${comp.slot} in ${p.profile_id} missing boolean flags`);
				}
			}
			const ps = p.prefix_state as Record<string, unknown> | undefined;
			if (!ps || typeof ps.supported !== "boolean") {
				throw new Error(`Profile ${p.profile_id} missing prefix_state`);
			}
			if (!VALID_REPLAY.has(ps.replay_semantics as PrefixReplaySemantics)) {
				throw new Error(`Profile ${p.profile_id} invalid replay_semantics: ${String(ps.replay_semantics)}`);
			}
			if (!Number.isSafeInteger(ps.max_entry_bytes) || (ps.max_entry_bytes as number) < 0) {
				throw new Error(`Profile ${p.profile_id} invalid prefix_state.max_entry_bytes`);
			}
			if (p.checkpoint_pack_id !== undefined && (typeof p.checkpoint_pack_id !== "string" || !/^pack_[0-9a-f]{12}$/.test(p.checkpoint_pack_id))) {
				throw new Error(`Profile ${p.profile_id} invalid checkpoint_pack_id`);
			}
			if (p.training_receipt_sha256 !== undefined && (typeof p.training_receipt_sha256 !== "string" || !HEX64.test(p.training_receipt_sha256))) {
				throw new Error(`Profile ${p.profile_id} invalid training_receipt_sha256`);
			}
			if (p.adapters !== undefined) {
				if (!Array.isArray(p.adapters)) throw new Error(`Profile ${p.profile_id} adapters must be an array`);
				for (const rawA of p.adapters) {
					const a = rawA as Record<string, unknown>;
					if (!a || typeof a !== "object" || typeof a.adapter_id !== "string" || !a.adapter_id) {
						throw new Error(`Profile ${p.profile_id} adapter missing adapter_id`);
					}
					if (typeof a.manifest_sha256 !== "string" || !HEX64.test(a.manifest_sha256)) {
						throw new Error(`Adapter ${a.adapter_id} invalid manifest_sha256`);
					}
					if (!Number.isSafeInteger(a.bytes) || (a.bytes as number) <= 0) {
						throw new Error(`Adapter ${a.adapter_id} invalid bytes`);
					}
					if (typeof a.affects_kv_state !== "boolean") {
						throw new Error(`Adapter ${a.adapter_id} missing boolean affects_kv_state`);
					}
				}
			}
			if (p.expert_subset !== undefined) {
				parseFixedExpertSubsetPinSync(p.expert_subset, {
					expectedModelId: m.model_id,
					expectedProfileId: p.profile_id,
					expectedBaseManifestSha256: p.pack_manifest_sha256,
				});
			}
		}
	}
	return raw as ModelCatalogV0;
}

/**
 * Compute an order-preserving, KV-only catalog `model_key` (`"uc-model-kv-v0:<64hex>"`, stored as
 * `kv_model_key` in `platform-prefixes.lock.json`). Non-KV components (such as optional speculative
 * drafters or external speech codecs with `affects_kv_state: false`) are excluded so toggling them
 * never invalidates catalog KV equivalence, while slot ordering among KV-affecting components is preserved.
 *
 * Note: the live browser/WebGPU runtime currently keys OPFS/CDN prefix lookups and host `prefixModelKey`
 * by `"inkling-kv-v2:<64hex>"` (`buildInnerManifestPrefixModelKey` in `inference/prefix-registry.ts`),
 * NOT `uc-model-kv-v0`. See `inference/prefix-model-keys.md` for full key selection guidance.
 */
export async function computeKvAffectingModelKey(
	modelId: string,
	profile: ModelProfileV0,
	opts?: {
		contextWindow?: number;
		stateFormatKey?: string;
		activeAdapters?: readonly ModelAdapterSpecV0[];
		/** Optional digest-pinned fixed expert subset bound to this profile (omitted on full-model runs, #27947). */
		expertSubset?: FixedExpertSubsetPinInput | null;
	},
): Promise<string> {
	const kvComponents = profile.components
		.filter((c) => c.affects_kv_state)
		.map((c) => ({ slot: c.slot, role: c.role, sha256: c.sha256, bytes: c.bytes }));
	const kvAdapters = (opts?.activeAdapters ?? [])
		.filter((a) => a.affects_kv_state)
		.map((a) => ({ adapter_id: a.adapter_id, manifest_sha256: a.manifest_sha256, bytes: a.bytes }));
	const rawSubset = opts?.expertSubset !== undefined ? opts.expertSubset : profile.expert_subset;
	const verifiedSubset = rawSubset
		? await verifyFixedExpertSubsetPin(rawSubset, {
				expectedModelId: modelId,
				expectedProfileId: profile.profile_id,
				expectedBaseManifestSha256: profile.pack_manifest_sha256,
			})
		: null;
	const payload = JSON.stringify({
		v: 0,
		model_id: modelId,
		profile_id: profile.profile_id,
		engine_kind: profile.engine_kind,
		context_window: opts?.contextWindow ?? profile.default_context_window,
		state_format: profile.prefix_state.state_format,
		kv_format_key: opts?.stateFormatKey ?? profile.prefix_state.kv_format_key,
		kv_components: kvComponents,
		...(kvAdapters.length > 0 ? { kv_adapters: kvAdapters } : {}),
		...(verifiedSubset
			? {
					expert_subset: {
						base_manifest_sha256: verifiedSubset.identity.base_manifest_sha256,
						subset_sha256: verifiedSubset.identity.subset_sha256,
					},
				}
			: {}),
	});
	const buf = new TextEncoder().encode(payload);
	const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", buf));
	let hex = "";
	for (let i = 0; i < digest.length; i++) hex += digest[i]!.toString(16).padStart(2, "0");
	return `uc-model-kv-v0:${hex}`;
}
