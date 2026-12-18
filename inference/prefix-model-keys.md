# Prefix Store Model Keys (`inkling-kv-v2` vs `uc-model-kv-v0`)

Uncommons exposes two distinct SHA-256 `modelKey` formats across prefix-caching tools and runtime metadata. Both normalize to a lowercase `<64hex>` path segment via [`prefixModelKeyPathSegment`](./prefix-registry.ts) for CDN prefix lookups (`https://models.uncommons-sandbox.dev/prefixes/<64hex>/<40hex>.ikvp`), and both appear together in `platform-prefixes.lock.json` profile slots (`runtime_model_key` vs `kv_model_key`). Use the table below to choose the right key for pack comparisons and runtime verification.

| Key scheme | Where it is used | Inputs hashed | Public helper |
| --- | --- | --- | --- |
| `inkling-kv-v2:<64hex>` | **Live browser / WebGPU runtime** (`prefixModelKey` status field, OPFS `InklingKvPrefixStore`, CDN `.ikvp` resolution, and `runtime_model_key` in `platform-prefixes.lock.json`) for both `"real"` and `"spec"` engines | Inner pack `manifest` (`shards[*].sha256` & `files[*].sha256`), `engineKind`, active `contextWindow`, and runtime `formatKey` | `buildInnerManifestPrefixModelKey` in [`inference/prefix-registry.ts`](./prefix-registry.ts) |
| `uc-model-kv-v0:<64hex>` | **Catalog KV-equivalence identity** (`kv_model_key` in `platform-prefixes.lock.json` and catalog-level pack comparisons across `inference/models.json` component changes where `affects_kv_state === false`) | `inference/models.json` profile metadata (`model_id`, `profile_id`, `engine_kind`, `context_window`, `state_format`, `kv_format_key`, `kv_components`, optional `kv_adapters`) | `computeKvAffectingModelKey` in [`inference/models-schema.ts`](./models-schema.ts) |

---

## 1. When to Check `inkling-kv-v2` (Inner Pack Manifest)

The **browser / WebGPU host runtime** keys its OPFS prefix cache, remote CDN prefix lookups, and live `prefixModelKey` readout by **`inkling-kv-v2:<64hex>`** (also stored as `runtime_model_key` in `platform-prefixes.lock.json`).

**Exact canonical JSON hashed with SHA-256:**

```ts
JSON.stringify({ v: 2, manifest, engineKind, contextWindow, formatKey })
```

- `manifest`: Parsed inner pack manifest JSON. Requires non-empty `shards` (each with a 64-hex `sha256`) and a non-empty `files` map (each entry with a 64-hex `sha256`); otherwise runtime persistence returns `undefined`.
- `engineKind`: `"real"` (for `16gb-q25-v1` and real-engine profiles) or `"spec"` (for `m5-spec-v1` speculative engine profiles).
- `contextWindow`: Effective runtime context window in tokens (e.g. `131072` for `16gb-q25-v1`, `1048576` for `m5-spec-v1`, or the `?inkling_ctx=...` override).
- `formatKey`: Exact runtime format string:
  - **Real engine (`engineKind: "real"`):**
    `dense=<denseFormat>,lm=<lmHeadFormat>,moe=<moeFormat>,kv=<kvFormat>,embed=<embedPlacement>[,prefill=q3f32]`
    (Stock `16gb-q25-v1` with GPU Q4 embed enabled: `dense=q3a,lm=q4,moe=q25,kv=kv35_hadamard,embed=gpu-q4`; `,prefill=q3f32` is appended when `moeFormat === "q3"`).
  - **Speculative engine (`engineKind: "spec"`):**
    `kv=<kv>,draft=q4,fa2=shader-f16,smem=<maxComputeWorkgroupStorageSize>,prefill=q3f32` when `shader-f16` is supported (else `kv=<kv>,draft=q4`), where `<kv>` is `"f16"` for `contextWindow <= 262144` or `"kv35_hadamard"` for larger windows.
    When the DFlash 2 drafter is active, the runtime appends `,drafter=dflash2-ring-v1:<weightsId>` (standard) or `,drafter=dflash2-ring-v2-q8:<weightsId>` (low-memory Q8) so stock DSpark and DFlash 2 prefix caches stay isolated.

To reproduce `prefixModelKey` directly from public tooling, import and call `buildInnerManifestPrefixModelKey(manifest, engineKind, contextWindow, formatKey)` from [`inference/prefix-registry.ts`](./prefix-registry.ts). Note that non-stock host overrides disable the shared OPFS prefix store (`prefixModelKey` stays `null`).

---

## 2. When to Check `uc-model-kv-v0` (Catalog Components)

The **catalog helper** `computeKvAffectingModelKey()` in [`inference/models-schema.ts`](./models-schema.ts) produces **`uc-model-kv-v0:<64hex>`** (`kv_model_key` in `platform-prefixes.lock.json`) strictly from `inference/models.json` entries:

```ts
JSON.stringify({
  v: 0,
  model_id: modelId,
  profile_id: profile.profile_id,
  engine_kind: profile.engine_kind,
  context_window: contextWindow,
  state_format: profile.prefix_state.state_format,
  kv_format_key: stateFormatKey,
  kv_components: kvComponents, // profile.components.filter(c => c.affects_kv_state)
  // plus kv_adapters when activeAdapters includes any with affects_kv_state === true
})
```

- **Important:** The live browser/WebGPU runtime does **not** currently key OPFS/CDN prefix lookups or `prefixModelKey` by `uc-model-kv-v0`. `uc-model-kv-v0` exists as the catalog-level KV-affecting identity (ignoring optional non-KV components such as drafters or speech codecs with `affects_kv_state: false`).
- **Rule of thumb for pack comparisons:**
  - Comparing against live browser `prefixModelKey`, `runtime_model_key`, OPFS prefix entries, or CDN `prefixes/<hex>/<entry>.ikvp` paths? Use **`inkling-kv-v2`** (`buildInnerManifestPrefixModelKey`).
  - Checking whether two catalog profiles in `inference/models.json` share identical KV-affecting weight/format definitions regardless of non-KV components? Use **`uc-model-kv-v0`** (`computeKvAffectingModelKey` / `kv_model_key`).

---

## 3. Fixed Expert Subset Binding (`uncommons.expert_subset.v1`)

When a research run binds a public model profile to a digest-pinned per-layer fixed expert ID list ([`inference/expert-subset.ts`](./expert-subset.ts)):

- **Full-model runs (`expertSubset` omitted/`null`) are unchanged** — both `inkling-kv-v2` and `uc-model-kv-v0` hash the exact payloads documented above.
- **Subset runs** validate both the original manifest digest (`base_manifest_sha256`) and the canonical per-layer expert ID list digest (`subset_sha256`) and include both digests in:
  - `inkling-kv-v2`: `JSON.stringify({ v: 2, manifest, engineKind, contextWindow, formatKey, expertSubset: { baseManifestSha256, subsetSha256 } })`
  - `uc-model-kv-v0`: adds `expert_subset: { base_manifest_sha256, subset_sha256 }`
  - Composite run identity key (`uc-expert-subset-v1:<64hex>` via `computeFixedExpertSubsetRunIdentityKey`)
- Unkeyed stock legacy prefix directories are skipped whenever a fixed expert subset is active so subset caches and scores remain strictly isolated from the original full checkpoint.
