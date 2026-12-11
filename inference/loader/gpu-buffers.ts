import { readWeightShard, validateWeightShard, type WeightLoadOptions, type WeightShard } from "./weights.ts";

export interface WeightBuffer {
	buffer: GPUBuffer;
	offset: number;
	byteLength: number;
}

export async function uploadWeightShard(
	device: GPUDevice,
	shard: WeightShard,
	options: WeightLoadOptions & { maxBufferBytes?: number } = {},
): Promise<WeightBuffer[]> {
	validateWeightShard(shard);
	if (shard.chunkBytes % 4 !== 0) throw new RangeError("GPU weight uploads require a four-byte-aligned chunk size");
	const requested = options.maxBufferBytes ?? device.limits.maxBufferSize;
	const limit = Math.floor(Math.min(requested, device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize) / 4) * 4;
	if (!Number.isSafeInteger(limit) || limit < 4) throw new RangeError("GPU storage buffer limit is below four bytes");
	options.signal?.throwIfAborted();
	const buffers: WeightBuffer[] = [];
	const checkScopes = async (operation: "allocate" | "upload") => {
		const errors = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
		const error = errors.find((entry) => entry !== null);
		if (error) throw new Error(`Could not ${operation} weight buffers: ${error.message}`);
	};
	try {
		device.pushErrorScope("out-of-memory");
		device.pushErrorScope("validation");
		try {
			for (let offset = 0; offset < shard.byteLength; offset += limit) {
				const byteLength = Math.min(limit, shard.byteLength - offset);
				const buffer = device.createBuffer({
					size: Math.ceil(byteLength / 4) * 4,
					usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
				});
				buffers.push({ buffer, offset, byteLength });
			}
		} finally {
			await checkScopes("allocate");
		}

		let offset = 0;
		for await (const bytes of readWeightShard(shard, options)) {
			device.pushErrorScope("out-of-memory");
			device.pushErrorScope("validation");
			try {
				let cursor = 0;
				while (cursor < bytes.byteLength) {
					const { buffer, offset: start, byteLength } = buffers[Math.floor(offset / limit)]!;
					const target = offset - start;
					const count = Math.min(byteLength - target, bytes.byteLength - cursor);
					const aligned = count - count % 4;
					if (aligned) device.queue.writeBuffer(buffer, target, bytes, cursor, aligned);
					if (aligned !== count) {
						const tail = new Uint8Array(4);
						tail.set(bytes.subarray(cursor + aligned, cursor + count));
						device.queue.writeBuffer(buffer, target + aligned, tail);
					}
					cursor += count;
					offset += count;
				}
			} finally {
				// Pop the device scopes before yielding so another upload cannot write into them.
				const [validation, completion] = await Promise.allSettled([
					checkScopes("upload"),
					device.queue.onSubmittedWorkDone(),
				]);
				if (validation.status === "rejected") throw validation.reason;
				if (completion.status === "rejected") throw completion.reason;
			}
			// This chunk is owned by the uploader; release it before reading the next.
			bytes.buffer.transfer?.(0);
		}
		options.signal?.throwIfAborted();
		return buffers;
	} catch (error) {
		for (const { buffer } of buffers) buffer.destroy();
		throw error;
	}
}
