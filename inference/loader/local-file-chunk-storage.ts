// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Public, manifest-pinned read-only File/Blob-backed `ChunkStorage` adapter (#22553).
// Allows callers (browser local model folder reuse, headless WebGPU benchmarks, or Bun tests)
// to serve an already-verified local checkpoint directly to `ensureInklingPack()` +
// `loadPreQuantizedPackToGpu()` + `InklingRealEngine.fromPack()` using zero-copy bounded
// `Blob.slice()` reads with zero OPFS duplication, zero directory exposure, and fail-closed
// rejection of unlisted digests, out-of-bounds slices, or write attempts.

import { canonicalJsonStringify } from "../checkpoint-pack.ts";
import {
	MAX_MANIFEST_BYTES,
	validatePackManifest,
	type ChunkBulkReader,
	type ChunkByteRangeRequest,
	type ChunkStorage,
	type PackManifest,
	type PackObject,
} from "./inkling-opfs-store.ts";

export interface TrustedManifestPin {
	readonly modelId: string;
	readonly profile: string;
	readonly manifestSha256: string;
	readonly totalBytes?: number;
	readonly objectCount?: number;
}

/**
 * Trusted SHA-256 pins for published Inkling 2 Mini pack manifests on `models.uncommons-sandbox.dev`.
 * Callers may also supply any custom `TrustedManifestPin` for other models/profiles.
 */
export const TRUSTED_INKLING_MANIFEST_PINS: Readonly<Record<string, TrustedManifestPin>> = {
	"16gb-q25-v1": {
		modelId: "inkling-2-mini",
		profile: "16gb-q25-v1",
		manifestSha256: "9b0a2c6ac9240dbe2605d5dcd2c3d938ae4dc914d13c929b3807a0350228e9c4",
		totalBytes: 9_978_503_276,
		objectCount: 152,
	},
	"m5-spec-v1": {
		modelId: "inkling-2-mini",
		profile: "m5-spec-v1",
		manifestSha256: "a418f5de74072a9dc860f2f61380783faafabd92bb08ba4e0c6c8f13755e56e0",
		totalBytes: 11_847_418_476,
		objectCount: 180,
	},
};

export interface ReadOnlyBlobLike {
	readonly size: number;
	slice(start?: number, end?: number, contentType?: string): Pick<Blob, "size" | "arrayBuffer" | "slice">;
	arrayBuffer(): Promise<ArrayBuffer>;
}

export interface ReadOnlyFileChunkStorageOptions {
	manifestBytes: Uint8Array;
	expectedManifestSha256: string;
	expectedModelId?: string;
	expectedProfile?: string;
	/** Map from lowercase 64-hex SHA-256 digest to a read-only Blob/File snapshot. */
	blobsByDigest: ReadonlyMap<string, ReadOnlyBlobLike>;
	/** Cryptographically verify SHA-256 of every `manifest.files.*` metadata file (default `true`). */
	verifyMetadataSha256?: boolean;
	/** Cryptographically verify SHA-256 of every weight shard up front (default `false`). */
	verifyAllShardsSha256?: boolean;
	onVerifyProgress?: (info: { verifiedObjects: number; totalObjects: number; verifiedBytes: number; totalBytes: number }) => void;
	signal?: AbortSignal;
}

export interface VerifiedFileChunkStorageResult {
	readonly storage: ChunkStorage;
	readonly manifest: PackManifest;
	readonly manifestSha256: string;
	readonly objectCount: number;
	readonly shardCount: number;
	readonly totalBytes: number;
	readonly verifiedMetadataCount: number;
	readonly verifiedAllShards: boolean;
}

export interface ReadOnlyDirectoryEntry {
	readonly relativePath: string;
	readonly file: ReadOnlyBlobLike;
}

/** Convert a browser `<input type="file" webkitdirectory>` `FileList` (or array of Files) into directory entries. */
export function entriesFromFileList(files: ArrayLike<File & { webkitRelativePath?: string }>): ReadOnlyDirectoryEntry[] {
	const out: ReadOnlyDirectoryEntry[] = [];
	for (let i = 0; i < files.length; i++) {
		const f = files[i];
		if (!f) continue;
		const rel = (typeof f.webkitRelativePath === "string" && f.webkitRelativePath.trim()) || f.name || "";
		if (!rel) continue;
		out.push({ relativePath: rel, file: f });
	}
	return out;
}

const HEX64_RE = /^[0-9a-f]{64}$/;
const MAX_SINGLE_RANGE_BYTES = 64 * 1024 * 1024;
const MAX_BATCH_RANGE_COUNT = 4096;
const MAX_BATCH_TOTAL_BYTES = 64 * 1024 * 1024;

function makeReadOnlyError(op: string): DOMException {
	return new DOMException(`Read-only verified local checkpoint storage forbids ${op}.`, "NoModificationAllowedError");
}

function normalizeDigest(raw: string): string | null {
	const s = typeof raw === "string" ? raw.trim().toLowerCase() : "";
	return HEX64_RE.test(s) ? s : null;
}

async function sha256HexBytes(bytes: Uint8Array): Promise<string> {
	if (typeof crypto === "undefined" || !crypto.subtle || typeof crypto.subtle.digest !== "function") {
		throw new Error("crypto.subtle.digest is unavailable for checkpoint verification.");
	}
	const copy = new Uint8Array(bytes.byteLength);
	copy.set(bytes);
	const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", copy.buffer));
	let out = "";
	for (let i = 0; i < digest.length; i++) out += digest[i]!.toString(16).padStart(2, "0");
	return out;
}

async function sha256HexBlob(blob: ReadOnlyBlobLike, signal?: AbortSignal): Promise<string> {
	signal?.throwIfAborted();
	const buf = await blob.arrayBuffer();
	signal?.throwIfAborted();
	return await sha256HexBytes(new Uint8Array(buf));
}

function stripBlobMetadata(blob: ReadOnlyBlobLike): ReadOnlyBlobLike {
	if (typeof blob.slice === "function") {
		return blob.slice(0, blob.size, "application/octet-stream");
	}
	return blob;
}

function sanitizeRelativePath(raw: string): string | null {
	if (typeof raw !== "string") return null;
	const norm = raw.replaceAll("\\", "/").replace(/^\/+/, "");
	if (!norm || norm.length > 512) return null;
	const parts = norm.split("/").filter(Boolean);
	if (parts.length === 0 || parts.length > 8) return null;
	for (const seg of parts) {
		if (seg === "." || seg === ".." || seg.includes("\0")) return null;
	}
	return parts.join("/");
}

/**
 * Create a strict, manifest-pinned, read-only `ChunkStorage` backed by verified local `File`/`Blob`
 * snapshots. Works directly with `ensureInklingPack()`, `loadPreQuantizedPackToGpu()`, and
 * `InklingRealEngine.fromPack()` with zero OPFS writes and zero network requests.
 */
export async function createReadOnlyFileChunkStorage(
	opts: ReadOnlyFileChunkStorageOptions,
): Promise<VerifiedFileChunkStorageResult> {
	opts.signal?.throwIfAborted();
	const expectedManifestSha = normalizeDigest(opts.expectedManifestSha256);
	if (!expectedManifestSha) {
		throw new RangeError("expectedManifestSha256 must be a 64-character lowercase hex SHA-256 digest.");
	}
	if (!(opts.manifestBytes instanceof Uint8Array) || opts.manifestBytes.byteLength === 0) {
		throw new RangeError("manifestBytes must be a non-empty Uint8Array.");
	}
	if (opts.manifestBytes.byteLength > MAX_MANIFEST_BYTES) {
		throw new RangeError(`manifestBytes (${opts.manifestBytes.byteLength} B) exceeds MAX_MANIFEST_BYTES (${MAX_MANIFEST_BYTES} B).`);
	}

	const pinnedManifestCopy = new Uint8Array(opts.manifestBytes.byteLength);
	pinnedManifestCopy.set(opts.manifestBytes);

	const actualManifestSha = await sha256HexBytes(pinnedManifestCopy);
	opts.signal?.throwIfAborted();
	if (actualManifestSha !== expectedManifestSha) {
		throw new Error(
			`Manifest SHA-256 mismatch: got ${actualManifestSha.slice(0, 12)}, expected trusted pin ${expectedManifestSha.slice(0, 12)}.`,
		);
	}

	const manifest = validatePackManifest(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(pinnedManifestCopy)));
	if (opts.expectedModelId && manifest.modelId !== opts.expectedModelId) {
		throw new Error(`Manifest modelId "${manifest.modelId}" does not match requested "${opts.expectedModelId}".`);
	}
	if (opts.expectedProfile && manifest.profile !== opts.expectedProfile) {
		throw new Error(`Manifest profile "${manifest.profile}" does not match requested "${opts.expectedProfile}".`);
	}

	const fileObjects: PackObject[] = Object.values(manifest.files);
	const allObjects: PackObject[] = [...fileObjects, ...manifest.shards];
	const metadataDigests = new Set<string>(fileObjects.map((o) => o.sha256.toLowerCase()));

	const allowlist = new Map<string, { readonly bytes: number; readonly blob: ReadOnlyBlobLike }>();
	for (const obj of allObjects) {
		const digest = normalizeDigest(obj.sha256);
		if (!digest) throw new Error(`Manifest object ${obj.file} has an invalid SHA-256 digest.`);
		if (allowlist.has(digest)) {
			if (allowlist.get(digest)!.bytes !== obj.bytes) {
				throw new Error(`Conflicting manifest byte length for digest ${digest.slice(0, 12)}.`);
			}
			continue;
		}
		const rawBlob = opts.blobsByDigest.get(digest);
		if (!rawBlob) {
			throw new Error(`Missing verified checkpoint object ${obj.file} (${digest.slice(0, 12)}).`);
		}
		if (!Number.isSafeInteger(rawBlob.size) || rawBlob.size !== obj.bytes) {
			throw new Error(`Checkpoint object ${obj.file} has ${rawBlob.size} bytes, expected ${obj.bytes}.`);
		}
		allowlist.set(digest, { bytes: obj.bytes, blob: stripBlobMetadata(rawBlob) });
	}

	const verifyMeta = opts.verifyMetadataSha256 !== false;
	const verifyShards = opts.verifyAllShardsSha256 === true;
	const toVerify: Array<{ digest: string; bytes: number; blob: ReadOnlyBlobLike }> = [];
	for (const [digest, entry] of allowlist.entries()) {
		if (verifyShards || (verifyMeta && metadataDigests.has(digest))) {
			toVerify.push({ digest, bytes: entry.bytes, blob: entry.blob });
		}
	}
	const totalVerifyBytes = toVerify.reduce((s, item) => s + item.bytes, 0);
	let verifiedObjects = 0;
	let verifiedBytes = 0;
	for (const item of toVerify) {
		opts.signal?.throwIfAborted();
		const gotSha = await sha256HexBlob(item.blob, opts.signal);
		if (gotSha !== item.digest) {
			throw new Error(
				`Checkpoint object SHA-256 mismatch: got ${gotSha.slice(0, 12)}, expected ${item.digest.slice(0, 12)}.`,
			);
		}
		verifiedObjects++;
		verifiedBytes += item.bytes;
		opts.onVerifyProgress?.({
			verifiedObjects,
			totalObjects: toVerify.length,
			verifiedBytes,
			totalBytes: totalVerifyBytes,
		});
	}

	const readVerifiedRange = async (
		digestRaw: string,
		expectedBytes: number | undefined,
		offset: number,
		length: number,
		signal?: AbortSignal,
	): Promise<Uint8Array> => {
		signal?.throwIfAborted();
		const digest = normalizeDigest(digestRaw);
		const entry = digest ? allowlist.get(digest) : undefined;
		if (!entry) {
			throw new DOMException(`Digest not present in verified manifest allowlist.`, "NotFoundError");
		}
		if (expectedBytes !== undefined && (!Number.isSafeInteger(expectedBytes) || expectedBytes !== entry.bytes)) {
			throw new RangeError(`Expected byte length ${expectedBytes} does not match verified object size ${entry.bytes}.`);
		}
		if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(length) || offset < 0 || length < 0) {
			throw new RangeError(`Invalid slice bounds [${offset}, +${length}).`);
		}
		if (offset + length > entry.bytes) {
			throw new RangeError(`Slice [${offset}, ${offset + length}) exceeds verified object size ${entry.bytes}.`);
		}
		if (length > MAX_SINGLE_RANGE_BYTES) {
			throw new RangeError(`Slice length ${length} exceeds ${MAX_SINGLE_RANGE_BYTES} B cap.`);
		}
		if (entry.blob.size !== entry.bytes) {
			throw new Error(`Local checkpoint file size changed (${entry.blob.size} !== ${entry.bytes}); re-select folder.`);
		}
		if (length === 0) return new Uint8Array(0);
		const sliceBlob = entry.blob.slice(offset, offset + length, "application/octet-stream");
		const buf = await sliceBlob.arrayBuffer();
		signal?.throwIfAborted();
		if (buf.byteLength !== length) {
			throw new Error(`Short read from local checkpoint file (${buf.byteLength} !== ${length}).`);
		}
		return new Uint8Array(buf);
	};

	const readVerifiedRanges = async (
		requests: readonly ChunkByteRangeRequest[],
		readOpts?: { signal?: AbortSignal },
	): Promise<Uint8Array[]> => {
		readOpts?.signal?.throwIfAborted();
		if (requests.length === 0) return [];
		if (requests.length > MAX_BATCH_RANGE_COUNT) {
			throw new RangeError(`Batch range count ${requests.length} exceeds ${MAX_BATCH_RANGE_COUNT}.`);
		}
		let total = 0;
		for (const req of requests) {
			if (!Number.isSafeInteger(req.length) || req.length < 0) {
				throw new RangeError(`Invalid batch range length ${String(req.length)}.`);
			}
			total += req.length;
			if (total > MAX_BATCH_TOTAL_BYTES) {
				throw new RangeError(`Batch total bytes ${total} exceeds ${MAX_BATCH_TOTAL_BYTES} B cap.`);
			}
		}
		return await Promise.all(
			requests.map((req) => readVerifiedRange(req.digest, req.expectedBytes, req.offset, req.length, readOpts?.signal)),
		);
	};

	const storage: ChunkStorage = {
		manifestIdentity: Object.freeze({ modelId: manifest.modelId, profile: manifest.profile }),
		preferStoredManifest: true,
		async readManifest(readOpts) {
			readOpts?.signal?.throwIfAborted();
			const out = new Uint8Array(pinnedManifestCopy.byteLength);
			out.set(pinnedManifestCopy);
			return out;
		},
		async size(digestRaw, signal) {
			signal?.throwIfAborted();
			const digest = normalizeDigest(digestRaw);
			if (!digest) return undefined;
			const entry = allowlist.get(digest);
			if (!entry || entry.blob.size !== entry.bytes) return undefined;
			return entry.bytes;
		},
		async read(digestRaw, signal) {
			signal?.throwIfAborted();
			const digest = normalizeDigest(digestRaw);
			const entry = digest ? allowlist.get(digest) : undefined;
			if (!entry) {
				throw new DOMException(`Digest not present in verified manifest allowlist.`, "NotFoundError");
			}
			if (entry.blob.size !== entry.bytes) {
				throw new Error(`Local checkpoint file size changed (${entry.blob.size} !== ${entry.bytes}); re-select folder.`);
			}
			const buf = await entry.blob.arrayBuffer();
			signal?.throwIfAborted();
			if (buf.byteLength !== entry.bytes) {
				throw new Error(`Short read from local checkpoint file (${buf.byteLength} !== ${entry.bytes}).`);
			}
			return new Uint8Array(buf);
		},
		async readSlice(digest, offset, length, signal) {
			return await readVerifiedRange(digest, undefined, offset, length, signal);
		},
		async readRange(digest, expectedBytes, offset, length, readOpts) {
			return await readVerifiedRange(digest, expectedBytes, offset, length, readOpts?.signal);
		},
		async readRanges(requests, readOpts) {
			return await readVerifiedRanges(requests, readOpts);
		},
		openBulkReader(): ChunkBulkReader {
			let closed = false;
			const assertOpen = () => {
				if (closed) throw new Error("Read-only local checkpoint bulk reader is closed.");
			};
			return {
				fallbackRangeCount: () => 0,
				async readRange(digest, expectedBytes, offset, length, readOpts) {
					assertOpen();
					return await readVerifiedRange(digest, expectedBytes, offset, length, readOpts?.signal);
				},
				async readRanges(requests, readOpts) {
					assertOpen();
					return await readVerifiedRanges(requests, readOpts);
				},
				close() {
					closed = true;
				},
			};
		},
		async write() {
			throw makeReadOnlyError("write()");
		},
		async freeBytes() {
			return undefined;
		},
	};

	const totalBytes = allObjects.reduce((s, o) => s + o.bytes, 0);
	return {
		storage,
		manifest,
		manifestSha256: actualManifestSha,
		objectCount: allowlist.size,
		shardCount: manifest.shards.length,
		totalBytes,
		verifiedMetadataCount: verifyMeta ? metadataDigests.size : 0,
		verifiedAllShards: verifyShards,
	};
}

/**
 * Resolve a manifest-pinned local directory (supporting either standard pack layout such as
 * `manifest.json` + `config.json` + `shards/shard-0000-*.bin` OR content-addressed OPFS chunk
 * layout `manifest.json` + `chunks/<sha256>`) into a verified read-only `ChunkStorage`.
 */
export async function createReadOnlyFileChunkStorageFromDirectory(
	entries: Iterable<ReadOnlyDirectoryEntry>,
	pin: TrustedManifestPin,
	opts?: {
		verifyMetadataSha256?: boolean;
		verifyAllShardsSha256?: boolean;
		onVerifyProgress?: ReadOnlyFileChunkStorageOptions["onVerifyProgress"];
		signal?: AbortSignal;
	},
): Promise<VerifiedFileChunkStorageResult> {
	opts?.signal?.throwIfAborted();
	const expectedManifestSha = normalizeDigest(pin.manifestSha256);
	if (!expectedManifestSha) {
		throw new RangeError("pin.manifestSha256 must be a 64-character lowercase hex SHA-256 digest.");
	}

	const byRelPath = new Map<string, ReadOnlyBlobLike>();
	for (const item of entries) {
		const rel = sanitizeRelativePath(item.relativePath);
		if (!rel) continue;
		byRelPath.set(rel, item.file);
	}
	if (byRelPath.size === 0) {
		throw new Error("Selected folder is empty.");
	}

	// Support picking either the profile folder itself (manifest.json at depth 0 or 1 via webkitdirectory root prefix)
	// or a parent folder containing `<profile>/manifest.json` or `<modelId>/<profile>/manifest.json`.
	const manifestCandidates: Array<{ rel: string; prefix: string; file: ReadOnlyBlobLike }> = [];
	for (const [rel, file] of byRelPath.entries()) {
		if (rel === "manifest.json" || rel.endsWith("/manifest.json")) {
			const depth = rel.split("/").length - 1;
			if (depth <= 4) {
				const prefix = rel === "manifest.json" ? "" : rel.slice(0, rel.length - "manifest.json".length);
				manifestCandidates.push({ rel, prefix, file });
			}
		}
	}
	if (manifestCandidates.length === 0) {
		throw new Error("No manifest.json found in the selected folder.");
	}

	let matchedManifestBytes: Uint8Array | null = null;
	let matchedPrefix = "";
	for (const cand of manifestCandidates) {
		opts?.signal?.throwIfAborted();
		if (cand.file.size <= 0 || cand.file.size > MAX_MANIFEST_BYTES) continue;
		const bytes = new Uint8Array(await cand.file.arrayBuffer());
		const sha = await sha256HexBytes(bytes);
		if (sha === expectedManifestSha) {
			matchedManifestBytes = bytes;
			matchedPrefix = cand.prefix;
			break;
		}
	}
	if (!matchedManifestBytes) {
		throw new Error(
			`No manifest.json in the selected folder matched trusted pin ${pin.modelId}/${pin.profile} (${expectedManifestSha.slice(0, 12)}).`,
		);
	}

	const manifest = validatePackManifest(
		JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(matchedManifestBytes)),
	);
	if (manifest.modelId !== pin.modelId || manifest.profile !== pin.profile) {
		throw new Error(
			`Manifest identity ${manifest.modelId}/${manifest.profile} does not match requested ${pin.modelId}/${pin.profile}.`,
		);
	}

	// Optional sibling shared-metadata/chunks/<sha256> when the user selected the model parent folder
	const parentPrefix = matchedPrefix.endsWith("/")
		? (() => {
				const trimmed = matchedPrefix.slice(0, -1);
				const slash = trimmed.lastIndexOf("/");
				return slash >= 0 ? trimmed.slice(0, slash + 1) : "";
			})()
		: "";

	const blobsByDigest = new Map<string, ReadOnlyBlobLike>();
	const allObjects: PackObject[] = [...Object.values(manifest.files), ...manifest.shards];
	for (const obj of allObjects) {
		const digest = normalizeDigest(obj.sha256);
		if (!digest || blobsByDigest.has(digest)) continue;
		const cleanObjPath = sanitizeRelativePath(obj.file);
		const candidatePaths = [
			...(cleanObjPath ? [`${matchedPrefix}${cleanObjPath}`] : []),
			`${matchedPrefix}chunks/${digest}`,
			...(parentPrefix ? [`${parentPrefix}shared-metadata/chunks/${digest}`] : []),
			...(matchedPrefix === "" ? [`shared-metadata/chunks/${digest}`] : []),
		];
		for (const p of candidatePaths) {
			const hit = byRelPath.get(p);
			if (hit) {
				blobsByDigest.set(digest, hit);
				break;
			}
		}
	}

	return await createReadOnlyFileChunkStorage({
		manifestBytes: matchedManifestBytes,
		expectedManifestSha256: expectedManifestSha,
		expectedModelId: pin.modelId,
		expectedProfile: pin.profile,
		blobsByDigest,
		verifyMetadataSha256: opts?.verifyMetadataSha256,
		verifyAllShardsSha256: opts?.verifyAllShardsSha256,
		onVerifyProgress: opts?.onVerifyProgress,
		signal: opts?.signal,
	});
}

export type LocalAttachmentManifestFormat =
	| "checkpoint_pack_v1"
	| "pack_manifest_v1"
	| "pinned_object_manifest";

export interface LocalAttachmentDeclaredObject {
	readonly sha256: string;
	readonly bytes: number;
}

export interface ReadOnlyLocalAttachmentStorageOptions {
	expectedManifestSha256: string;
	/** Optional already-in-memory manifest bytes (still verified against expectedManifestSha256). */
	manifestBytes?: Uint8Array;
	maxObjectBytes?: number;
	onVerifyProgress?: (info: {
		verifiedObjects: number;
		totalObjects: number;
		verifiedBytes: number;
		totalBytes: number;
	}) => void;
	signal?: AbortSignal;
}

export interface VerifiedLocalAttachmentStorageResult {
	readonly manifestSha256: string;
	readonly format: LocalAttachmentManifestFormat;
	readonly manifestBytes: Uint8Array;
	readonly manifest: Record<string, unknown>;
	readonly objects: ReadonlyArray<LocalAttachmentDeclaredObject>;
	readonly totalBytes: number;
	readonly storage: ChunkStorage;
	readObject(digest: string, signal?: AbortSignal): Promise<Uint8Array>;
	readObjectRange(digest: string, offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array>;
	isClosed(): boolean;
	close(): void;
}

const DEFAULT_LOCAL_ATTACHMENT_MAX_OBJECT_BYTES = 2 * 1024 * 1024 * 1024;
const MAX_LOCAL_ATTACHMENT_OBJECTS = 512;

function extractAttachmentObjects(
	raw: unknown,
	maxObjectBytes: number,
): { format: LocalAttachmentManifestFormat; objects: LocalAttachmentDeclaredObject[] } {
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
		throw new Error("Pinned manifest must be a JSON object.");
	}
	const m = raw as Record<string, unknown>;
	const byDigest = new Map<string, number>();
	const ordered: LocalAttachmentDeclaredObject[] = [];
	const pushObj = (shaRaw: unknown, bytesRaw: unknown, allowZero: boolean, label: string) => {
		const sha = typeof shaRaw === "string" ? normalizeDigest(shaRaw) : null;
		if (!sha) throw new Error(`Invalid sha256 in pinned manifest (${label}).`);
		if (
			typeof bytesRaw !== "number" ||
			!Number.isSafeInteger(bytesRaw) ||
			bytesRaw < (allowZero ? 0 : 1) ||
			bytesRaw > maxObjectBytes
		) {
			throw new Error(`Invalid bytes in pinned manifest (${label}).`);
		}
		const prev = byDigest.get(sha);
		if (prev !== undefined) {
			if (prev !== bytesRaw) {
				throw new Error(`Conflicting byte length for ${sha.slice(0, 12)} in pinned manifest.`);
			}
			return;
		}
		if (ordered.length >= MAX_LOCAL_ATTACHMENT_OBJECTS) {
			throw new Error(`Pinned manifest exceeds ${MAX_LOCAL_ATTACHMENT_OBJECTS} declared objects.`);
		}
		byDigest.set(sha, bytesRaw);
		ordered.push({ sha256: sha, bytes: bytesRaw });
	};

	if (m.schema_version === 1 && typeof m.pack_kind === "string" && Array.isArray(m.files)) {
		for (let i = 0; i < m.files.length; i++) {
			const f = m.files[i] as Record<string, unknown>;
			if (!f || typeof f !== "object") throw new Error(`Invalid files[${i}] entry.`);
			pushObj(f.sha256, f.bytes, false, `files[${i}]`);
		}
		if (ordered.length === 0) throw new Error("Pinned manifest declared zero files.");
		return { format: "checkpoint_pack_v1", objects: ordered };
	}

	if (
		m.schemaVersion === 1 &&
		m.files &&
		typeof m.files === "object" &&
		!Array.isArray(m.files) &&
		Array.isArray(m.shards)
	) {
		for (const [k, v] of Object.entries(m.files as Record<string, unknown>)) {
			const f = v as Record<string, unknown>;
			if (!f || typeof f !== "object") throw new Error(`Invalid files.${k} entry.`);
			pushObj(f.sha256, f.bytes, true, `files.${k}`);
		}
		for (let i = 0; i < m.shards.length; i++) {
			const s = m.shards[i] as Record<string, unknown>;
			if (!s || typeof s !== "object") throw new Error(`Invalid shards[${i}] entry.`);
			pushObj(s.sha256, s.bytes, false, `shards[${i}]`);
		}
		if (ordered.length === 0) throw new Error("Pinned manifest declared zero objects.");
		return { format: "pack_manifest_v1", objects: ordered };
	}

	const visit = (node: unknown, label: string, depth: number) => {
		if (!node || typeof node !== "object") return;
		if (Array.isArray(node)) {
			if (depth > 2) return;
			for (let i = 0; i < node.length; i++) visit(node[i], `${label}[${i}]`, depth + 1);
			return;
		}
		const rec = node as Record<string, unknown>;
		if (("sha256" in rec && rec.sha256 !== undefined) || ("bytes" in rec && rec.bytes !== undefined)) {
			pushObj(rec.sha256, rec.bytes, false, label);
			return;
		}
		if (depth >= 2) return;
		for (const [k, v] of Object.entries(rec)) {
			if (v && typeof v === "object") visit(v, label ? `${label}.${k}` : k, depth + 1);
		}
	};
	for (const [k, v] of Object.entries(m)) {
		if (v && typeof v === "object") visit(v, k, 1);
	}
	if (ordered.length === 0) {
		throw new Error("Pinned manifest declared no verifiable { bytes, sha256 } objects.");
	}
	return { format: "pinned_object_manifest", objects: ordered };
}

/**
 * Verify a flat list of user-chosen local files (NO directory access, NO paths/filenames, NO persistence)
 * against a pinned `expectedManifestSha256` with full byte-length + SHA-256 verification of EVERY
 * declared object, returning an ephemeral read-only digest-addressed source with `close()` release (#28188).
 */
export async function createReadOnlyLocalAttachmentStorage(
	files: Iterable<ReadOnlyBlobLike> | ArrayLike<ReadOnlyBlobLike>,
	opts: ReadOnlyLocalAttachmentStorageOptions,
): Promise<VerifiedLocalAttachmentStorageResult> {
	opts.signal?.throwIfAborted();
	const expectedSha = normalizeDigest(opts.expectedManifestSha256);
	if (!expectedSha) {
		throw new Error(`Invalid expectedManifestSha256: ${String(opts.expectedManifestSha256)}`);
	}
	const maxObjectBytes =
		typeof opts.maxObjectBytes === "number" && Number.isSafeInteger(opts.maxObjectBytes) && opts.maxObjectBytes >= 1
			? Math.min(opts.maxObjectBytes, DEFAULT_LOCAL_ATTACHMENT_MAX_OBJECT_BYTES)
			: DEFAULT_LOCAL_ATTACHMENT_MAX_OBJECT_BYTES;

	const candidates: ReadOnlyBlobLike[] = [];
	if (Symbol.iterator in Object(files)) {
		for (const f of files as Iterable<ReadOnlyBlobLike>) {
			if (f && typeof f === "object" && typeof f.arrayBuffer === "function" && typeof f.size === "number") {
				candidates.push(f);
			}
		}
	} else {
		const list = files as ArrayLike<ReadOnlyBlobLike>;
		for (let i = 0; i < list.length; i++) {
			const f = list[i];
			if (f && typeof f === "object" && typeof f.arrayBuffer === "function" && typeof f.size === "number") {
				candidates.push(f);
			}
		}
	}

	const tryMatchManifest = async (
		bytes: Uint8Array,
	): Promise<{ bytes: Uint8Array; parsed: Record<string, unknown> } | null> => {
		if (bytes.byteLength === 0 || bytes.byteLength > MAX_MANIFEST_BYTES) return null;
		const sha = await sha256HexBytes(bytes);
		opts.signal?.throwIfAborted();
		if (sha === expectedSha) {
			const parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)) as Record<string, unknown>;
			return { bytes: bytes.slice(), parsed };
		}
		let parsed: unknown;
		try {
			parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
		} catch {
			return null;
		}
		if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
		const rec = parsed as Record<string, unknown>;
		if (!(rec.schema_version === 1 && typeof rec.pack_kind === "string" && Array.isArray(rec.files))) return null;
		const enc = new TextEncoder();
		const compact = enc.encode(JSON.stringify(rec));
		if ((await sha256HexBytes(compact)) === expectedSha) return { bytes: compact, parsed: rec };
		const canonical = enc.encode(canonicalJsonStringify(rec));
		if ((await sha256HexBytes(canonical)) === expectedSha) return { bytes: canonical, parsed: rec };
		return null;
	};

	let matchedManifest: { bytes: Uint8Array; parsed: Record<string, unknown> } | null = null;
	if (opts.manifestBytes instanceof Uint8Array) {
		matchedManifest = await tryMatchManifest(opts.manifestBytes);
		if (!matchedManifest) {
			throw new Error(`Provided manifest bytes did not match pinned SHA-256 ${expectedSha.slice(0, 12)}.`);
		}
	} else {
		for (const cand of candidates) {
			opts.signal?.throwIfAborted();
			if (cand.size <= 0 || cand.size > MAX_MANIFEST_BYTES) continue;
			const buf = await cand.arrayBuffer();
			opts.signal?.throwIfAborted();
			const hit = await tryMatchManifest(new Uint8Array(buf));
			if (hit) {
				matchedManifest = hit;
				break;
			}
		}
		if (!matchedManifest) {
			throw new Error(`None of the selected files matched pinned manifest SHA-256 ${expectedSha.slice(0, 12)}.`);
		}
	}

	const extracted = extractAttachmentObjects(matchedManifest.parsed, maxObjectBytes);
	const totalBytes = extracted.objects.reduce((acc, o) => acc + o.bytes, 0);

	const bySize = new Map<number, number[]>();
	for (let i = 0; i < candidates.length; i++) {
		const sz = candidates[i]!.size;
		const arr = bySize.get(sz);
		if (arr) arr.push(i);
		else bySize.set(sz, [i]);
	}

	const shaCache = new Map<number, string>();
	const allowlist = new Map<string, { readonly bytes: number; readonly blob: ReadOnlyBlobLike }>();
	let verifiedObjects = 0;
	let verifiedBytes = 0;

	for (const obj of extracted.objects) {
		opts.signal?.throwIfAborted();
		const idxs = bySize.get(obj.bytes);
		if (!idxs || idxs.length === 0) {
			allowlist.clear();
			throw new Error(
				`Missing local file matching declared object ${obj.sha256.slice(0, 12)} (${obj.bytes} bytes).`,
			);
		}
		let found: ReadOnlyBlobLike | null = null;
		for (const idx of idxs) {
			opts.signal?.throwIfAborted();
			let sha = shaCache.get(idx);
			if (!sha) {
				sha = await sha256HexBlob(candidates[idx]!, opts.signal);
				shaCache.set(idx, sha);
			}
			if (sha === obj.sha256) {
				found = stripBlobMetadata(candidates[idx]!);
				break;
			}
		}
		if (!found) {
			allowlist.clear();
			throw new Error(
				`SHA-256 verification failed for declared object ${obj.sha256.slice(0, 12)} (${obj.bytes} bytes).`,
			);
		}
		allowlist.set(obj.sha256, { bytes: obj.bytes, blob: found });
		verifiedObjects++;
		verifiedBytes += obj.bytes;
		opts.onVerifyProgress?.({
			verifiedObjects,
			totalObjects: extracted.objects.length,
			verifiedBytes,
			totalBytes,
		});
	}

	let closed = false;
	let manifestCopy: Uint8Array | null = matchedManifest.bytes.slice();
	const assertOpen = () => {
		if (closed) throw new DOMException("Local checkpoint attachment has been released.", "InvalidStateError");
	};

	const getEntry = (digest: string) => {
		assertOpen();
		const clean = normalizeDigest(digest);
		if (!clean) throw new Error(`Invalid object digest: ${digest}`);
		const entry = allowlist.get(clean);
		if (!entry) {
			throw new DOMException(
				`Object ${clean.slice(0, 12)} is not declared in pinned manifest ${expectedSha.slice(0, 12)}.`,
				"NotFoundError",
			);
		}
		if (entry.blob.size !== entry.bytes) {
			throw new Error(`Local object ${clean.slice(0, 12)} byte length changed (${entry.blob.size} != ${entry.bytes}).`);
		}
		return entry;
	};

	const readBoundedSlice = async (
		digest: string,
		offset: number,
		length: number,
		expectedBytes?: number,
		signal?: AbortSignal,
	): Promise<Uint8Array> => {
		signal?.throwIfAborted();
		const entry = getEntry(digest);
		if (expectedBytes !== undefined && expectedBytes !== entry.bytes) {
			throw new RangeError(`Object ${digest.slice(0, 12)} expected ${expectedBytes} bytes, manifest has ${entry.bytes}.`);
		}
		if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(length) || length < 0) {
			throw new RangeError(`Invalid byte range offset=${offset}, length=${length}.`);
		}
		if (offset > entry.bytes || offset + length > entry.bytes) {
			throw new RangeError(`Byte range [${offset}, ${offset + length}) exceeds object size ${entry.bytes}.`);
		}
		if (length === 0) return new Uint8Array(0);
		if (length > MAX_SINGLE_RANGE_BYTES) {
			throw new RangeError(`Single read (${length} bytes) exceeds ${MAX_SINGLE_RANGE_BYTES} byte cap.`);
		}
		const buf = await entry.blob.slice(offset, offset + length, "application/octet-stream").arrayBuffer();
		signal?.throwIfAborted();
		assertOpen();
		const out = new Uint8Array(buf);
		if (out.byteLength !== length) {
			throw new Error(`Short local read for ${digest.slice(0, 12)}: got ${out.byteLength}, expected ${length}.`);
		}
		return out;
	};

	const readRanges = async (
		requests: readonly ChunkByteRangeRequest[],
		reqOpts?: { signal?: AbortSignal },
	): Promise<Uint8Array[]> => {
		reqOpts?.signal?.throwIfAborted();
		assertOpen();
		if (requests.length === 0) return [];
		if (requests.length > MAX_BATCH_RANGE_COUNT) {
			throw new RangeError(`Batch range count ${requests.length} exceeds ${MAX_BATCH_RANGE_COUNT}.`);
		}
		let total = 0;
		for (const r of requests) {
			total += r.length;
			if (total > MAX_BATCH_TOTAL_BYTES) {
				throw new RangeError(`Batch range total ${total} exceeds ${MAX_BATCH_TOTAL_BYTES}.`);
			}
		}
		const out: Uint8Array[] = [];
		for (const r of requests) {
			out.push(await readBoundedSlice(r.digest, r.offset, r.length, r.expectedBytes, reqOpts?.signal));
		}
		return out;
	};

	const storage: ChunkStorage = {
		manifestIdentity: { modelId: "local-attachment", profile: expectedSha },
		preferStoredManifest: true,
		async readManifest(readOpts?: { signal?: AbortSignal }): Promise<Uint8Array | undefined> {
			readOpts?.signal?.throwIfAborted();
			assertOpen();
			return manifestCopy ? manifestCopy.slice() : undefined;
		},
		async size(digest: string, signal?: AbortSignal): Promise<number | undefined> {
			signal?.throwIfAborted();
			assertOpen();
			const clean = normalizeDigest(digest);
			return clean ? allowlist.get(clean)?.bytes : undefined;
		},
		async read(digest: string, signal?: AbortSignal): Promise<Uint8Array> {
			signal?.throwIfAborted();
			const entry = getEntry(digest);
			const buf = await entry.blob.arrayBuffer();
			signal?.throwIfAborted();
			assertOpen();
			const out = new Uint8Array(buf);
			if (out.byteLength !== entry.bytes) {
				throw new Error(`Short local read for ${digest.slice(0, 12)}: got ${out.byteLength}, expected ${entry.bytes}.`);
			}
			return out;
		},
		async readSlice(digest: string, offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array> {
			return await readBoundedSlice(digest, offset, length, undefined, signal);
		},
		async readRange(
			digest: string,
			expectedBytes: number,
			offset: number,
			length: number,
			reqOpts?: { signal?: AbortSignal },
		): Promise<Uint8Array> {
			return await readBoundedSlice(digest, offset, length, expectedBytes, reqOpts?.signal);
		},
		readRanges,
		openBulkReader(): ChunkBulkReader {
			let readerClosed = false;
			return {
				async readRange(digest, expectedBytes, offset, length, reqOpts) {
					if (readerClosed) throw new DOMException("Bulk reader closed.", "AbortError");
					return await readBoundedSlice(digest, offset, length, expectedBytes, reqOpts?.signal);
				},
				async readRanges(reqs, reqOpts) {
					if (readerClosed) throw new DOMException("Bulk reader closed.", "AbortError");
					return await readRanges(reqs, reqOpts);
				},
				close() {
					readerClosed = true;
				},
			};
		},
		async write(): Promise<void> {
			throw makeReadOnlyError("write()");
		},
		async freeBytes(): Promise<number | undefined> {
			return 0;
		},
	};

	const close = () => {
		if (closed) return;
		closed = true;
		manifestCopy = null;
		allowlist.clear();
	};

	return {
		manifestSha256: expectedSha,
		format: extracted.format,
		manifestBytes: matchedManifest.bytes.slice(),
		manifest: matchedManifest.parsed,
		objects: Object.freeze(extracted.objects.map((o) => Object.freeze({ ...o }))),
		totalBytes,
		storage,
		async readObject(digest: string, signal?: AbortSignal): Promise<Uint8Array> {
			return await storage.read(digest, signal);
		},
		async readObjectRange(digest: string, offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array> {
			return await readBoundedSlice(digest, offset, length, undefined, signal);
		},
		isClosed: () => closed,
		close,
	};
}
