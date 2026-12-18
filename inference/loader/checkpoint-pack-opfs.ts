// SPDX-License-Identifier: MIT
// Zero-Node browser OPFS loader & SHA-256 verifier for Loop #4 (#17415) Checkpoint Packs.
// Stores verified packs strictly under OPFS `models/packs/<pack_id>/{manifest.json,chunks/<sha256>}`
// so quantized small models (Qwen3.5-2B, Qwen3.5-0.8B, Olmicro-810M) and LoRA adapters go from
// external training receipts directly into browser WebGPU eval runners with resumable integrity checks.

import {
	computeCheckpointPackDigest,
	resolveCheckpointPackUrls,
	validateCheckpointPackManifestV1,
	type CheckpointPackFileEntry,
	type CheckpointPackManifestV1,
} from "../checkpoint-pack.ts";

export interface CheckpointPackSyncProgress {
	packId: string;
	completedObjects: number;
	totalObjects: number;
	downloadedBytes: number;
	skippedBytes: number;
	totalBytes: number;
}

export interface CheckpointPackSyncResult {
	packId: string;
	manifest: CheckpointPackManifestV1;
	manifestSha256: string;
	totalBytes: number;
	downloadedObjects: number;
	skippedObjects: number;
	downloadedBytes: number;
	skippedBytes: number;
}

export interface OpfsCheckpointPackReader {
	readonly packId: string;
	readonly manifest: CheckpointPackManifestV1;
	readonly manifestSha256: string;
	listFiles(): CheckpointPackFileEntry[];
	getFileMeta(pathOrRole: string): CheckpointPackFileEntry | null;
	readFileBytes(pathOrRole: string): Promise<Uint8Array>;
	readObjectRange(sha256: string, offset: number, length: number): Promise<Uint8Array>;
}

export interface OpfsCheckpointPackSummary {
	packId: string;
	pack_kind: CheckpointPackManifestV1["pack_kind"];
	model_id: string;
	profile_id: string;
	runtime: string;
	manifestSha256: string;
	totalFiles: number;
	totalBytes: number;
	complete: boolean;
}

const PACK_ID_RE = /^pack_[0-9a-f]{12}$/;
const HEX64_RE = /^[0-9a-f]{64}$/;

async function sha256Hex(bytes: Uint8Array): Promise<string> {
	const copy = new Uint8Array(bytes.byteLength);
	copy.set(bytes);
	const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", copy));
	let hex = "";
	for (let i = 0; i < digest.length; i++) hex += digest[i]!.toString(16).padStart(2, "0");
	return hex;
}

async function resolveRootDir(root?: FileSystemDirectoryHandle): Promise<FileSystemDirectoryHandle> {
	if (root) return root;
	if (typeof navigator === "undefined" || !navigator.storage || typeof navigator.storage.getDirectory !== "function") {
		throw new Error("OPFS (navigator.storage.getDirectory) is unavailable in this environment.");
	}
	return await navigator.storage.getDirectory();
}

async function getNestedDir(
	root: FileSystemDirectoryHandle,
	segments: readonly string[],
	create: boolean,
): Promise<FileSystemDirectoryHandle | null> {
	let cur = root;
	for (const seg of segments) {
		try {
			cur = await cur.getDirectoryHandle(seg, { create });
		} catch {
			return null;
		}
	}
	return cur;
}

async function fetchWithFallback(
	primaryUrl: string,
	fallbackUrl: string | null,
	fetchImpl: typeof fetch,
	signal?: AbortSignal,
): Promise<Response> {
	let lastErr: unknown = null;
	try {
		const res = await fetchImpl(primaryUrl, { method: "GET", signal });
		if (res.ok) return res;
		lastErr = new Error(`HTTP ${res.status} fetching ${primaryUrl}`);
	} catch (err) {
		lastErr = err;
	}
	if (fallbackUrl) {
		const res = await fetchImpl(fallbackUrl, { method: "GET", signal });
		if (res.ok) return res;
		throw new Error(`HTTP ${res.status} fetching fallback ${fallbackUrl}`);
	}
	throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

async function writeOpfsFileAtomic(dir: FileSystemDirectoryHandle, name: string, bytes: Uint8Array): Promise<void> {
	const fh = await dir.getFileHandle(name, { create: true });
	const w = await fh.createWritable();
	try {
		const buf = new Uint8Array(bytes.byteLength);
		buf.set(bytes);
		await w.write(buf);
		await w.close();
	} catch (err) {
		await w.abort().catch(() => {});
		throw err;
	}
}

/**
 * Download and SHA-256-verify a published Checkpoint Pack into browser OPFS (`models/packs/<pack_id>/`).
 * Resumable: already-cached objects matching exact byte length (and SHA-256 when `verifyCachedDigests` is set)
 * are skipped without re-downloading. Writes `manifest.json` only after every object passes verification.
 */
export async function syncCheckpointPackToOpfs(
	packId: string,
	opts?: {
		root?: FileSystemDirectoryHandle;
		cdnBaseUrl?: string;
		fallbackMirrorOrigin?: string;
		expectedManifestSha256?: string;
		verifyCachedDigests?: boolean;
		fetchImpl?: typeof fetch;
		signal?: AbortSignal;
		onProgress?: (progress: CheckpointPackSyncProgress) => void;
	},
): Promise<CheckpointPackSyncResult> {
	if (!PACK_ID_RE.test(packId)) {
		throw new Error(`Invalid checkpoint pack id: "${packId}"`);
	}
	const fetchImpl = opts?.fetchImpl ?? fetch;
	const urls = resolveCheckpointPackUrls(packId, {
		cdnBaseUrl: opts?.cdnBaseUrl,
		fallbackMirrorOrigin: opts?.fallbackMirrorOrigin,
	});

	const manifestRes = await fetchWithFallback(urls.manifestUrl, urls.fallbackManifestUrl, fetchImpl, opts?.signal);
	const rawManifest = (await manifestRes.json()) as unknown;
	const manifest = validateCheckpointPackManifestV1(rawManifest);
	const manifestSha256 = await computeCheckpointPackDigest(manifest);
	if (opts?.expectedManifestSha256 && opts.expectedManifestSha256.trim().toLowerCase() !== manifestSha256) {
		throw new Error(
			`Manifest SHA-256 mismatch for ${packId}: got ${manifestSha256.slice(0, 12)}, expected ${opts.expectedManifestSha256.slice(0, 12)}`,
		);
	}

	const root = await resolveRootDir(opts?.root);
	const packDir = await getNestedDir(root, ["models", "packs", packId], true);
	const chunksDir = await getNestedDir(root, ["models", "packs", packId, "chunks"], true);
	if (!packDir || !chunksDir) {
		throw new Error(`Failed to open OPFS directory models/packs/${packId}`);
	}

	// Deduplicate objects by sha256 while preserving deterministic order
	const uniqueObjects: Array<{ sha256: string; bytes: number }> = [];
	const seenSha = new Set<string>();
	for (const f of manifest.files) {
		if (seenSha.has(f.sha256)) continue;
		seenSha.add(f.sha256);
		uniqueObjects.push({ sha256: f.sha256, bytes: f.bytes });
	}
	const totalBytes = uniqueObjects.reduce((s, o) => s + o.bytes, 0);
	let downloadedObjects = 0;
	let skippedObjects = 0;
	let downloadedBytes = 0;
	let skippedBytes = 0;

	for (const obj of uniqueObjects) {
		opts?.signal?.throwIfAborted();
		let cachedOk = false;
		try {
			const existingHandle = await chunksDir.getFileHandle(obj.sha256, { create: false });
			const existingFile = await existingHandle.getFile();
			if (existingFile.size === obj.bytes) {
				if (opts?.verifyCachedDigests) {
					const existingBytes = new Uint8Array(await existingFile.arrayBuffer());
					cachedOk = (await sha256Hex(existingBytes)) === obj.sha256;
				} else {
					cachedOk = true;
				}
			}
		} catch {
			cachedOk = false;
		}

		if (cachedOk) {
			skippedObjects += 1;
			skippedBytes += obj.bytes;
		} else {
			const res = await fetchWithFallback(urls.objectUrl(obj.sha256), urls.fallbackObjectUrl(obj.sha256), fetchImpl, opts?.signal);
			const bytes = new Uint8Array(await res.arrayBuffer());
			if (bytes.byteLength !== obj.bytes) {
				throw new Error(`Object ${obj.sha256.slice(0, 12)} size mismatch: got ${bytes.byteLength}, expected ${obj.bytes}`);
			}
			const actualSha = await sha256Hex(bytes);
			if (actualSha !== obj.sha256) {
				throw new Error(`Object SHA-256 mismatch: got ${actualSha.slice(0, 12)}, expected ${obj.sha256.slice(0, 12)}`);
			}
			await writeOpfsFileAtomic(chunksDir, obj.sha256, bytes);
			downloadedObjects += 1;
			downloadedBytes += obj.bytes;
		}

		opts?.onProgress?.({
			packId,
			completedObjects: downloadedObjects + skippedObjects,
			totalObjects: uniqueObjects.length,
			downloadedBytes,
			skippedBytes,
			totalBytes,
		});
	}

	const manifestBytes = new TextEncoder().encode(JSON.stringify({ pack_id: packId, manifest_sha256: manifestSha256, ...manifest }));
	await writeOpfsFileAtomic(packDir, "manifest.json", manifestBytes);

	return {
		packId,
		manifest,
		manifestSha256,
		totalBytes,
		downloadedObjects,
		skippedObjects,
		downloadedBytes,
		skippedBytes,
	};
}

/** Open an already-synced OPFS checkpoint pack with validated byte-range & file readers. */
export async function openCheckpointPackOpfs(
	packId: string,
	opts?: { root?: FileSystemDirectoryHandle },
): Promise<OpfsCheckpointPackReader> {
	if (!PACK_ID_RE.test(packId)) throw new Error(`Invalid checkpoint pack id: "${packId}"`);
	const root = await resolveRootDir(opts?.root);
	const packDir = await getNestedDir(root, ["models", "packs", packId], false);
	const chunksDir = await getNestedDir(root, ["models", "packs", packId, "chunks"], false);
	if (!packDir || !chunksDir) {
		throw new Error(`Checkpoint pack "${packId}" is not synced in OPFS.`);
	}
	const manifestFh = await packDir.getFileHandle("manifest.json", { create: false });
	const manifestFile = await manifestFh.getFile();
	const raw = JSON.parse(await manifestFile.text()) as unknown;
	const manifest = validateCheckpointPackManifestV1(raw);
	const manifestSha256 = await computeCheckpointPackDigest(manifest);

	// Verify all chunks exist at expected sizes before returning reader
	const verifiedSizes = new Map<string, number>();
	for (const f of manifest.files) {
		if (verifiedSizes.has(f.sha256)) continue;
		const fh = await chunksDir.getFileHandle(f.sha256, { create: false });
		const file = await fh.getFile();
		if (file.size !== f.bytes) {
			throw new Error(`Cached OPFS object ${f.sha256.slice(0, 12)} corrupted (size=${file.size}, expected=${f.bytes}).`);
		}
		verifiedSizes.set(f.sha256, file.size);
	}

	const getFileMeta = (pathOrRole: string): CheckpointPackFileEntry | null => {
		const byPath = manifest.files.find((f) => f.path === pathOrRole);
		if (byPath) return byPath;
		return manifest.files.find((f) => f.role === pathOrRole) ?? null;
	};

	const readObjectRange = async (sha256: string, offset: number, length: number): Promise<Uint8Array> => {
		const cleanSha = String(sha256 || "").trim().toLowerCase();
		if (!HEX64_RE.test(cleanSha) || !verifiedSizes.has(cleanSha)) {
			throw new Error(`Object ${sha256} is not part of pack ${packId}`);
		}
		const totalSize = verifiedSizes.get(cleanSha)!;
		if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(length) || length < 0 || offset + length > totalSize) {
			throw new RangeError(`Range [${offset}, ${offset + length}) out of bounds for ${cleanSha.slice(0, 12)} (${totalSize} bytes)`);
		}
		const fh = await chunksDir.getFileHandle(cleanSha, { create: false });
		const file = await fh.getFile();
		const slice = file.slice(offset, offset + length);
		return new Uint8Array(await slice.arrayBuffer());
	};

	const readFileBytes = async (pathOrRole: string): Promise<Uint8Array> => {
		const meta = getFileMeta(pathOrRole);
		if (!meta) throw new Error(`File "${pathOrRole}" not found in pack ${packId}`);
		return await readObjectRange(meta.sha256, 0, meta.bytes);
	};

	return {
		packId,
		manifest,
		manifestSha256,
		listFiles: () => [...manifest.files],
		getFileMeta,
		readFileBytes,
		readObjectRange,
	};
}

/** Enumerate locally synced checkpoint packs in OPFS `models/packs/`. */
export async function listOpfsCheckpointPacks(opts?: {
	root?: FileSystemDirectoryHandle;
}): Promise<OpfsCheckpointPackSummary[]> {
	const root = await resolveRootDir(opts?.root);
	const packsDir = await getNestedDir(root, ["models", "packs"], false);
	if (!packsDir) return [];
	const iter = (packsDir as unknown as { entries?: () => AsyncIterable<[string, FileSystemHandle]> }).entries?.();
	if (!iter) return [];

	const out: OpfsCheckpointPackSummary[] = [];
	for await (const [name, handle] of iter) {
		if (handle.kind !== "directory" || !PACK_ID_RE.test(name)) continue;
		try {
			const dir = handle as FileSystemDirectoryHandle;
			const mFh = await dir.getFileHandle("manifest.json", { create: false });
			const mFile = await mFh.getFile();
			const manifest = validateCheckpointPackManifestV1(JSON.parse(await mFile.text()));
			const manifestSha256 = await computeCheckpointPackDigest(manifest);
			const chunksDir = await getNestedDir(dir, ["chunks"], false);
			let complete = Boolean(chunksDir);
			let totalBytes = 0;
			const seen = new Set<string>();
			for (const f of manifest.files) {
				totalBytes += f.bytes;
				if (!complete || seen.has(f.sha256)) continue;
				seen.add(f.sha256);
				try {
					const cFh = await chunksDir!.getFileHandle(f.sha256, { create: false });
					const cFile = await cFh.getFile();
					if (cFile.size !== f.bytes) complete = false;
				} catch {
					complete = false;
				}
			}
			out.push({
				packId: name,
				pack_kind: manifest.pack_kind,
				model_id: manifest.model_id,
				profile_id: manifest.profile_id,
				runtime: manifest.runtime,
				manifestSha256,
				totalFiles: manifest.files.length,
				totalBytes,
				complete,
			});
		} catch {
			// Skip malformed or partially written directories
		}
	}
	return out.sort((a, b) => a.packId.localeCompare(b.packId));
}
