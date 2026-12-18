export interface WeightShard {
	url: string;
	byteLength: number;
	chunkBytes: number;
	/** SHA-256 digests in file order. The final chunk can be shorter. */
	sha256: readonly string[];
}

export interface WeightLoadOptions {
	directory?: FileSystemDirectoryHandle;
	signal?: AbortSignal;
	onProgress?: (progress: { loadedBytes: number; totalBytes: number; cachedBytes: number }) => void;
}

const MAX_CHUNK_BYTES = 32 * 1024 * 1024;

export function validateWeightShard(shard: WeightShard): void {
	if (!Number.isSafeInteger(shard.byteLength) || shard.byteLength <= 0) {
		throw new RangeError("Weight shard byteLength must be a positive safe integer");
	}
	if (!Number.isSafeInteger(shard.chunkBytes) || shard.chunkBytes < 1 || shard.chunkBytes > MAX_CHUNK_BYTES) {
		throw new RangeError("Weight shard chunkBytes must be between 1 byte and 32 MiB");
	}
	if (!Array.isArray(shard.sha256) || shard.sha256.length !== Math.ceil(shard.byteLength / shard.chunkBytes)) {
		throw new Error("The weight manifest needs one SHA-256 digest per chunk");
	}
	for (const digest of shard.sha256) {
		if (typeof digest !== "string" || !/^[a-f0-9]{64}$/i.test(digest)) throw new Error("Invalid weight chunk digest");
	}
}

async function checksum(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
	const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
	return Array.from(hash, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

async function readCached(
	directory: FileSystemDirectoryHandle,
	digest: string,
	length: number,
): Promise<Uint8Array<ArrayBuffer> | undefined> {
	let file: File;
	try {
		file = await (await directory.getFileHandle(digest)).getFile();
	} catch (error) {
		if (error instanceof DOMException && error.name === "NotFoundError") return;
		throw error;
	}
	if (file.size !== length) return;
	const bytes = new Uint8Array(await file.arrayBuffer());
	if (await checksum(bytes) === digest) return bytes;
}

async function downloadChunk(shard: WeightShard, offset: number, length: number, signal?: AbortSignal) {
	const end = offset + length - 1;
	const response = await fetch(shard.url, { headers: { Range: `bytes=${offset}-${end}` }, signal });
	const contentRange = response.headers.get("Content-Range");
	if (response.status !== 206 || contentRange !== `bytes ${offset}-${end}/${shard.byteLength}` || !response.body) {
		// Cancellation cleanup can stall after the response has already failed.
		void response.body?.cancel().catch(() => {});
		throw new Error(`Unexpected weight shard response for bytes ${offset}-${end} (HTTP ${response.status})`);
	}

	const bytes = new Uint8Array(length);
	const reader = response.body.getReader();
	let received = 0;
	try {
		while (true) {
			const chunk = await reader.read();
			if (chunk.done) break;
			if (chunk.value.byteLength > length - received) throw new Error("Weight response exceeded the requested range");
			bytes.set(chunk.value, received);
			received += chunk.value.byteLength;
		}
	} finally {
		void reader.cancel().catch(() => {});
		reader.releaseLock();
	}
	if (received !== length) throw new Error("Weight response ended before the requested range was complete");
	return bytes;
}

async function saveChunk(directory: FileSystemDirectoryHandle, digest: string, bytes: Uint8Array<ArrayBuffer>) {
	const file = await directory.getFileHandle(digest, { create: true });
	const writer = await file.createWritable();
	try {
		await writer.write(bytes);
		await writer.close();
	} catch (error) {
		await writer.abort().catch(() => {});
		throw error;
	}
}

/** Yield verified chunks in file order. A retry reuses chunks already committed to OPFS. */
export async function* readWeightShard(shard: WeightShard, options: WeightLoadOptions = {}) {
	validateWeightShard(shard);
	const { signal, onProgress } = options;
	signal?.throwIfAborted();
	const root = options.directory ?? await navigator.storage.getDirectory();
	const cache = await root.getDirectoryHandle("weight-chunks", { create: true });
	let loadedBytes = 0;
	let cachedBytes = 0;

	for (const expected of shard.sha256) {
		signal?.throwIfAborted();
		const digest = expected.toLowerCase();
		const length = Math.min(shard.chunkBytes, shard.byteLength - loadedBytes);
		let bytes = await readCached(cache, digest, length);
		if (bytes) {
			cachedBytes += length;
		} else {
			bytes = await downloadChunk(shard, loadedBytes, length, signal);
			if (await checksum(bytes) !== digest) throw new Error(`Weight chunk checksum mismatch at byte ${loadedBytes}`);
			signal?.throwIfAborted();
			await saveChunk(cache, digest, bytes);
		}
		signal?.throwIfAborted();
		loadedBytes += length;
		onProgress?.({ loadedBytes, totalBytes: shard.byteLength, cachedBytes });
		yield bytes;
	}
}
