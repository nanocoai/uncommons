// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Pure, zero-DOM, runtime-neutral contract for binding a public model profile to a small,
// digest-pinned per-layer fixed expert subset (`uncommons.expert_subset.v1`, #27947).
//
// Design invariants:
// - Strictly validates, hashes, and carries subset identity (original manifest digest +
//   subset digest + composite run identity key) through local model runs and cache keys.
// - Rejects unknown keys, invalid digests, non-integer/negative/out-of-range expert IDs,
//   duplicated IDs within a layer, empty or sub-topK layers, non-MoE models, and mismatched
//   base profile or manifest digests.
// - Leaves full-model runs (`expertSubset == null`) completely unchanged.
// - Selection heuristics, slot remapping, and masked-routing validation remain owned by
//   OSS inference implementations.

export const FIXED_EXPERT_SUBSET_SCHEMA = "uncommons.expert_subset.v1" as const;

/** Bounded caps preventing DoS while remaining generous for future MoE architectures. */
export const MAX_EXPERT_SUBSET_LAYERS = 512;
export const MAX_EXPERT_SUBSET_EXPERTS_PER_LAYER = 1024;
export const MAX_EXPERT_SUBSET_TOTAL_EXPERTS = 65_536;
export const MAX_EXPERT_SUBSET_JSON_BYTES = 262_144;

export interface FixedExpertSubsetGeometry {
	readonly numLayers: number;
	readonly expertsPerLayer: number;
	readonly topK: number;
}

/**
 * Canonical digest-pinned per-layer fixed expert subset binding a public model profile
 * (identified by `base_manifest_sha256`, the SHA-256 of its original pack `manifest.json`)
 * to an ordered per-layer list of distinct expert IDs.
 */
export interface FixedExpertSubsetPinV1 {
	readonly schema: typeof FIXED_EXPERT_SUBSET_SCHEMA;
	readonly model_id?: string;
	readonly profile_id?: string;
	readonly base_manifest_sha256: string;
	readonly subset_sha256: string;
	/** Per-layer distinct integer expert IDs in `[0, expertsPerLayer - 1]`, preserving caller order. */
	readonly experts_by_layer: readonly (readonly number[])[];
	readonly label?: string;
}

/** Accepted input shape (supports canonical snake_case or camelCase JS fields; rejects unknown keys or conflicting aliases). */
export interface FixedExpertSubsetPinInput {
	readonly schema?: string;
	readonly model_id?: string;
	readonly modelId?: string;
	readonly profile_id?: string;
	readonly profileId?: string;
	readonly base_manifest_sha256?: string;
	readonly baseManifestSha256?: string;
	readonly subset_sha256?: string;
	readonly subsetSha256?: string;
	readonly experts_by_layer?: readonly (readonly number[])[];
	readonly expertsByLayer?: readonly (readonly number[])[];
	readonly label?: string;
}

/** Compact resolved run-identity descriptor carried in runtime status, cache keys, and receipts. */
export interface ResolvedFixedExpertSubsetIdentity {
	readonly schema: typeof FIXED_EXPERT_SUBSET_SCHEMA;
	readonly model_id: string | null;
	readonly profile_id: string | null;
	readonly base_manifest_sha256: string;
	readonly subset_sha256: string;
	/** Composite digest key binding original manifest digest + subset digest (`uc-expert-subset-v1:<64hex>`). */
	readonly run_identity_key: string;
	readonly layer_count: number;
	readonly total_experts: number;
	readonly min_layer_experts: number;
	readonly max_layer_experts: number;
	readonly per_layer_counts: readonly number[];
	readonly label: string | null;
}

/** Complete resolved local model run identity for both full-model and fixed-expert-subset runs. */
export interface ResolvedLocalModelRunIdentity {
	readonly model_id: string;
	readonly profile_id: string;
	readonly base_manifest_sha256: string | null;
	readonly subset_sha256: string | null;
	readonly run_identity_key: string | null;
	readonly model_cache_key: string | null;
	readonly expert_subset: ResolvedFixedExpertSubsetIdentity | null;
}

export interface VerifyFixedExpertSubsetOptions {
	readonly expectedModelId?: string | null;
	readonly expectedProfileId?: string | null;
	readonly expectedBaseManifestSha256?: string | null;
	readonly geometry?: FixedExpertSubsetGeometry | null;
}

const HEX64_RE = /^[0-9a-f]{64}$/;
const SLUG_RE = /^[a-z0-9][a-z0-9._-]{0,63}$/i;
const LABEL_RE = /^[A-Za-z0-9][A-Za-z0-9._:/-]{0,63}$/;
const TEXT_ENCODER = new TextEncoder();

const ALLOWED_INPUT_KEYS = new Set<string>([
	"schema",
	"model_id",
	"modelId",
	"profile_id",
	"profileId",
	"base_manifest_sha256",
	"baseManifestSha256",
	"subset_sha256",
	"subsetSha256",
	"experts_by_layer",
	"expertsByLayer",
	"label",
]);

async function sha256HexText(text: string): Promise<string> {
	const bytes = TEXT_ENCODER.encode(text);
	const copy = new Uint8Array(bytes.byteLength);
	copy.set(bytes);
	const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", copy.buffer));
	let out = "";
	for (let i = 0; i < digest.length; i++) out += digest[i]!.toString(16).padStart(2, "0");
	return out;
}

function normalizeDigestStrict(raw: unknown, field: string): string {
	if (typeof raw !== "string") {
		throw new RangeError(`Fixed expert subset ${field} must be a 64-hex SHA-256 string`);
	}
	const clean = raw.trim().toLowerCase();
	if (!HEX64_RE.test(clean)) {
		throw new RangeError(`Fixed expert subset ${field} is not a valid 64-hex SHA-256 digest`);
	}
	return clean;
}

function normalizeOptionalSlug(raw: unknown, field: string): string | undefined {
	if (raw === undefined || raw === null) return undefined;
	if (typeof raw !== "string") {
		throw new RangeError(`Fixed expert subset ${field} must be a string`);
	}
	const clean = raw.trim();
	if (!clean || !SLUG_RE.test(clean)) {
		throw new RangeError(`Fixed expert subset ${field} "${clean}" is invalid`);
	}
	return clean;
}

function normalizeOptionalLabel(raw: unknown): string | undefined {
	if (raw === undefined || raw === null) return undefined;
	if (typeof raw !== "string") {
		throw new RangeError("Fixed expert subset label must be a string");
	}
	const clean = raw.trim();
	if (!clean || !LABEL_RE.test(clean)) {
		throw new RangeError(`Fixed expert subset label "${clean}" is invalid (expected 1..64 safe token chars)`);
	}
	return clean;
}

function readAliasField(
	obj: Record<string, unknown>,
	snakeKey: string,
	camelKey: string,
): unknown {
	const hasSnake = Object.prototype.hasOwnProperty.call(obj, snakeKey) && obj[snakeKey] !== undefined;
	const hasCamel = Object.prototype.hasOwnProperty.call(obj, camelKey) && obj[camelKey] !== undefined;
	if (hasSnake && hasCamel) {
		if (JSON.stringify(obj[snakeKey]) !== JSON.stringify(obj[camelKey])) {
			throw new RangeError(`Conflicting fixed expert subset fields "${snakeKey}" and "${camelKey}"`);
		}
		return obj[snakeKey];
	}
	return hasSnake ? obj[snakeKey] : hasCamel ? obj[camelKey] : undefined;
}

function validateGeometry(geometry: FixedExpertSubsetGeometry): void {
	if (
		!Number.isSafeInteger(geometry.numLayers) ||
		geometry.numLayers < 1 ||
		geometry.numLayers > MAX_EXPERT_SUBSET_LAYERS
	) {
		throw new RangeError(`Invalid MoE geometry numLayers=${String(geometry.numLayers)}`);
	}
	if (
		!Number.isSafeInteger(geometry.expertsPerLayer) ||
		geometry.expertsPerLayer < 1 ||
		geometry.expertsPerLayer > MAX_EXPERT_SUBSET_EXPERTS_PER_LAYER
	) {
		throw new RangeError(
			`Model geometry is incompatible with fixed expert subsets (expertsPerLayer=${String(geometry.expertsPerLayer)})`,
		);
	}
	if (
		!Number.isSafeInteger(geometry.topK) ||
		geometry.topK < 1 ||
		geometry.topK > geometry.expertsPerLayer
	) {
		throw new RangeError(
			`Invalid MoE geometry topK=${String(geometry.topK)} for expertsPerLayer=${geometry.expertsPerLayer}`,
		);
	}
}

/**
 * Validate and normalize a per-layer expert ID list synchronously, rejecting empty lists,
 * non-integers, negative/out-of-range IDs, duplicates within any layer, or geometry incompatibilities.
 */
export function normalizeExpertsByLayer(
	raw: unknown,
	geometry?: FixedExpertSubsetGeometry | null,
): readonly (readonly number[])[] {
	if (geometry) validateGeometry(geometry);
	if (!Array.isArray(raw) || raw.length === 0) {
		throw new RangeError("Fixed expert subset experts_by_layer must be a non-empty array of per-layer ID lists");
	}
	if (raw.length > MAX_EXPERT_SUBSET_LAYERS) {
		throw new RangeError(`Fixed expert subset has ${raw.length} layers, exceeding max ${MAX_EXPERT_SUBSET_LAYERS}`);
	}
	if (geometry && raw.length !== geometry.numLayers) {
		throw new RangeError(
			`Fixed expert subset layer count (${raw.length}) is incompatible with model numLayers (${geometry.numLayers})`,
		);
	}
	const maxExpertsPerLayer = geometry ? geometry.expertsPerLayer : MAX_EXPERT_SUBSET_EXPERTS_PER_LAYER;
	const minExpertsPerLayer = geometry ? geometry.topK : 1;
	const normalizedLayers: (readonly number[])[] = [];
	let totalExperts = 0;

	for (let layerIdx = 0; layerIdx < raw.length; layerIdx++) {
		const rawLayer = raw[layerIdx];
		if (!Array.isArray(rawLayer) || rawLayer.length === 0) {
			throw new RangeError(`Fixed expert subset layer ${layerIdx} must be a non-empty array of expert IDs`);
		}
		if (rawLayer.length < minExpertsPerLayer) {
			throw new RangeError(
				`Fixed expert subset layer ${layerIdx} has ${rawLayer.length} experts, below required topK (${minExpertsPerLayer})`,
			);
		}
		if (rawLayer.length > maxExpertsPerLayer) {
			throw new RangeError(
				`Fixed expert subset layer ${layerIdx} has ${rawLayer.length} experts, exceeding max ${maxExpertsPerLayer}`,
			);
		}
		const seen = new Set<number>();
		const layerIds: number[] = [];
		for (let i = 0; i < rawLayer.length; i++) {
			const id = rawLayer[i];
			if (typeof id !== "number" || !Number.isSafeInteger(id) || id < 0) {
				throw new RangeError(
					`Fixed expert subset layer ${layerIdx}[${i}] has invalid expert ID "${String(id)}" (expected non-negative integer)`,
				);
			}
			if (id >= maxExpertsPerLayer) {
				throw new RangeError(
					`Fixed expert subset layer ${layerIdx} contains unknown/out-of-range expert ID ${id} (valid range: 0..${maxExpertsPerLayer - 1})`,
				);
			}
			if (seen.has(id)) {
				throw new RangeError(`Fixed expert subset layer ${layerIdx} contains duplicate expert ID ${id}`);
			}
			seen.add(id);
			layerIds.push(id);
		}
		totalExperts += layerIds.length;
		if (totalExperts > MAX_EXPERT_SUBSET_TOTAL_EXPERTS) {
			throw new RangeError(
				`Fixed expert subset total experts (${totalExperts}) exceeds max ${MAX_EXPERT_SUBSET_TOTAL_EXPERTS}`,
			);
		}
		normalizedLayers.push(Object.freeze(layerIds));
	}

	return Object.freeze(normalizedLayers);
}

/**
 * Compute the canonical SHA-256 digest of a per-layer expert ID list (`subset_sha256`).
 * Preserves per-layer ordering so slot-ordered remapping plans stay cryptographically pinned.
 */
export async function computeFixedExpertSubsetDigest(
	expertsByLayer: readonly (readonly number[])[],
	geometry?: FixedExpertSubsetGeometry | null,
): Promise<string> {
	const normalized = normalizeExpertsByLayer(expertsByLayer, geometry);
	return sha256HexText(
		JSON.stringify({
			schema: FIXED_EXPERT_SUBSET_SCHEMA,
			experts_by_layer: normalized,
		}),
	);
}

/**
 * Construct a digest-pinned `FixedExpertSubsetPinV1` bound to a public profile's original manifest SHA-256.
 */
export async function createFixedExpertSubsetPin(input: {
	readonly baseManifestSha256: string;
	readonly expertsByLayer: readonly (readonly number[])[];
	readonly modelId?: string;
	readonly profileId?: string;
	readonly label?: string;
	readonly geometry?: FixedExpertSubsetGeometry | null;
}): Promise<FixedExpertSubsetPinV1> {
	const base_manifest_sha256 = normalizeDigestStrict(input.baseManifestSha256, "base_manifest_sha256");
	const model_id = normalizeOptionalSlug(input.modelId, "model_id");
	const profile_id = normalizeOptionalSlug(input.profileId, "profile_id");
	const label = normalizeOptionalLabel(input.label);
	const experts_by_layer = normalizeExpertsByLayer(input.expertsByLayer, input.geometry);
	const subset_sha256 = await computeFixedExpertSubsetDigest(experts_by_layer, input.geometry);
	return Object.freeze({
		schema: FIXED_EXPERT_SUBSET_SCHEMA,
		...(model_id !== undefined ? { model_id } : {}),
		...(profile_id !== undefined ? { profile_id } : {}),
		base_manifest_sha256,
		subset_sha256,
		experts_by_layer,
		...(label !== undefined ? { label } : {}),
	});
}

/**
 * Synchronously parse and validate a `FixedExpertSubsetPinV1` object or JSON string (everything except
 * the async `crypto.subtle` digest check). Rejects unknown keys, invalid digests, unknown/duplicated/
 * incompatible IDs, and base profile/manifest mismatches.
 */
export function parseFixedExpertSubsetPinSync(
	raw: unknown,
	opts?: VerifyFixedExpertSubsetOptions,
): FixedExpertSubsetPinV1 {
	let parsedRaw: unknown = raw;
	if (typeof raw === "string") {
		const trimmed = raw.trim();
		if (!trimmed) {
			throw new RangeError("Fixed expert subset JSON string is empty");
		}
		if (TEXT_ENCODER.encode(trimmed).byteLength > MAX_EXPERT_SUBSET_JSON_BYTES) {
			throw new RangeError(`Fixed expert subset JSON exceeds ${MAX_EXPERT_SUBSET_JSON_BYTES} bytes`);
		}
		try {
			parsedRaw = JSON.parse(trimmed);
		} catch {
			throw new RangeError("Invalid JSON in fixed expert subset");
		}
	}
	if (!parsedRaw || typeof parsedRaw !== "object" || Array.isArray(parsedRaw)) {
		throw new RangeError("Fixed expert subset must be a JSON object");
	}
	const obj = parsedRaw as Record<string, unknown>;
	for (const key of Object.keys(obj)) {
		if (!ALLOWED_INPUT_KEYS.has(key)) {
			throw new RangeError(`Unknown fixed expert subset field "${key}"`);
		}
	}
	if (obj.schema !== undefined && obj.schema !== FIXED_EXPERT_SUBSET_SCHEMA) {
		throw new RangeError(
			`Unsupported fixed expert subset schema "${String(obj.schema)}" (expected "${FIXED_EXPERT_SUBSET_SCHEMA}")`,
		);
	}
	const model_id = normalizeOptionalSlug(readAliasField(obj, "model_id", "modelId"), "model_id");
	const profile_id = normalizeOptionalSlug(readAliasField(obj, "profile_id", "profileId"), "profile_id");
	const base_manifest_sha256 = normalizeDigestStrict(
		readAliasField(obj, "base_manifest_sha256", "baseManifestSha256"),
		"base_manifest_sha256",
	);
	const subset_sha256 = normalizeDigestStrict(
		readAliasField(obj, "subset_sha256", "subsetSha256"),
		"subset_sha256",
	);
	const label = normalizeOptionalLabel(obj.label);
	const experts_by_layer = normalizeExpertsByLayer(
		readAliasField(obj, "experts_by_layer", "expertsByLayer"),
		opts?.geometry,
	);

	if (opts?.expectedModelId && model_id && model_id !== opts.expectedModelId) {
		throw new RangeError(
			`Fixed expert subset model_id "${model_id}" does not match target model "${opts.expectedModelId}"`,
		);
	}
	if (opts?.expectedProfileId && profile_id && profile_id !== opts.expectedProfileId) {
		throw new RangeError(
			`Fixed expert subset profile_id "${profile_id}" does not match target profile "${opts.expectedProfileId}"`,
		);
	}
	if (opts?.expectedBaseManifestSha256) {
		const expectedSha = normalizeDigestStrict(opts.expectedBaseManifestSha256, "expectedBaseManifestSha256");
		if (base_manifest_sha256 !== expectedSha) {
			throw new RangeError(
				`Fixed expert subset base_manifest_sha256 (${base_manifest_sha256.slice(0, 12)}) does not match bound profile manifest (${expectedSha.slice(0, 12)})`,
			);
		}
	}

	return Object.freeze({
		schema: FIXED_EXPERT_SUBSET_SCHEMA,
		...(model_id !== undefined ? { model_id } : {}),
		...(profile_id !== undefined ? { profile_id } : {}),
		base_manifest_sha256,
		subset_sha256,
		experts_by_layer,
		...(label !== undefined ? { label } : {}),
	});
}

/**
 * Compute the composite run-identity key (`uc-expert-subset-v1:<64hex>`) binding BOTH the original
 * pack manifest digest and the subset digest (plus model/profile when known).
 */
export async function computeFixedExpertSubsetRunIdentityKey(input: {
	readonly modelId?: string | null;
	readonly profileId?: string | null;
	readonly baseManifestSha256: string;
	readonly subsetSha256: string;
}): Promise<string> {
	const base_manifest_sha256 = normalizeDigestStrict(input.baseManifestSha256, "base_manifest_sha256");
	const subset_sha256 = normalizeDigestStrict(input.subsetSha256, "subset_sha256");
	const hex = await sha256HexText(
		JSON.stringify({
			schema: FIXED_EXPERT_SUBSET_SCHEMA,
			model_id: input.modelId ?? null,
			profile_id: input.profileId ?? null,
			base_manifest_sha256,
			subset_sha256,
		}),
	);
	return `uc-expert-subset-v1:${hex}`;
}

/** Format a compact string tag carrying both original manifest digest and subset digest for cache keys. */
export function formatFixedExpertSubsetCacheTag(identity: {
	readonly base_manifest_sha256: string;
	readonly subset_sha256: string;
}): string {
	const base = normalizeDigestStrict(identity.base_manifest_sha256, "base_manifest_sha256");
	const subset = normalizeDigestStrict(identity.subset_sha256, "subset_sha256");
	return `expert-subset-v1:${base}:${subset}`;
}

/**
 * Parse, structurally validate, and cryptographically verify a `FixedExpertSubsetPinV1`.
 * Fails closed on any digest mismatch, unknown/duplicate/incompatible expert ID, or profile mismatch.
 */
export async function verifyFixedExpertSubsetPin(
	raw: unknown,
	opts?: VerifyFixedExpertSubsetOptions,
): Promise<{ readonly pin: FixedExpertSubsetPinV1; readonly identity: ResolvedFixedExpertSubsetIdentity }> {
	const pin = parseFixedExpertSubsetPinSync(raw, opts);
	const computedDigest = await computeFixedExpertSubsetDigest(pin.experts_by_layer, opts?.geometry);
	if (computedDigest !== pin.subset_sha256) {
		throw new RangeError(
			`Fixed expert subset digest mismatch: computed ${computedDigest.slice(0, 12)}, expected ${pin.subset_sha256.slice(0, 12)}`,
		);
	}
	const model_id = pin.model_id ?? opts?.expectedModelId ?? null;
	const profile_id = pin.profile_id ?? opts?.expectedProfileId ?? null;
	const run_identity_key = await computeFixedExpertSubsetRunIdentityKey({
		modelId: model_id,
		profileId: profile_id,
		baseManifestSha256: pin.base_manifest_sha256,
		subsetSha256: pin.subset_sha256,
	});
	const per_layer_counts = pin.experts_by_layer.map((layer) => layer.length);
	let total_experts = 0;
	let min_layer_experts = Infinity;
	let max_layer_experts = 0;
	for (const c of per_layer_counts) {
		total_experts += c;
		if (c < min_layer_experts) min_layer_experts = c;
		if (c > max_layer_experts) max_layer_experts = c;
	}
	const identity: ResolvedFixedExpertSubsetIdentity = Object.freeze({
		schema: FIXED_EXPERT_SUBSET_SCHEMA,
		model_id,
		profile_id,
		base_manifest_sha256: pin.base_manifest_sha256,
		subset_sha256: pin.subset_sha256,
		run_identity_key,
		layer_count: pin.experts_by_layer.length,
		total_experts,
		min_layer_experts: Number.isFinite(min_layer_experts) ? min_layer_experts : 0,
		max_layer_experts,
		per_layer_counts: Object.freeze(per_layer_counts),
		label: pin.label ?? null,
	});
	return { pin, identity };
}

/** Structural equality check for two normalized pins (or null/undefined). */
export function fixedExpertSubsetPinsEqual(
	a: FixedExpertSubsetPinV1 | null | undefined,
	b: FixedExpertSubsetPinV1 | null | undefined,
): boolean {
	if (!a && !b) return true;
	if (!a || !b) return false;
	if (
		a.base_manifest_sha256 !== b.base_manifest_sha256 ||
		a.subset_sha256 !== b.subset_sha256 ||
		(a.model_id ?? null) !== (b.model_id ?? null) ||
		(a.profile_id ?? null) !== (b.profile_id ?? null) ||
		(a.label ?? null) !== (b.label ?? null) ||
		a.experts_by_layer.length !== b.experts_by_layer.length
	) {
		return false;
	}
	for (let l = 0; l < a.experts_by_layer.length; l++) {
		const la = a.experts_by_layer[l]!;
		const lb = b.experts_by_layer[l]!;
		if (la.length !== lb.length) return false;
		for (let i = 0; i < la.length; i++) {
			if (la[i] !== lb[i]) return false;
		}
	}
	return true;
}

/** Check whether a resolved engine's reported subset identity matches the expected verified subset. */
export function matchesResolvedFixedExpertSubsetIdentity(
	actual: ResolvedFixedExpertSubsetIdentity | null | undefined,
	expected: Pick<ResolvedFixedExpertSubsetIdentity, "base_manifest_sha256" | "subset_sha256" | "layer_count" | "total_experts">,
): boolean {
	if (!actual) return false;
	return (
		actual.schema === FIXED_EXPERT_SUBSET_SCHEMA &&
		actual.base_manifest_sha256 === expected.base_manifest_sha256 &&
		actual.subset_sha256 === expected.subset_sha256 &&
		actual.layer_count === expected.layer_count &&
		actual.total_experts === expected.total_experts
	);
}
