// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-mapped-uploads.ts
//
// Staging buffers for experts that are loaded in the middle of a reply. queue.writeBuffer pushes the bytes through
// Chrome's command stream: the page waits, and so does the GPU work queued behind it (1 to 3 ms per expert on an M5 Max).
// Copying them into a buffer that is already mapped costs about 0.1 ms.

/** One piece of an upload. Offsets and sizes must be multiples of 4. */
export interface MappedUploadPiece {
	data: Uint8Array;
	dst: GPUBuffer;
	dstOffset: number;
}

export class MappedUploads {
	private readonly all: GPUBuffer[] = [];
	private readonly ready: GPUBuffer[] = [];
	private closed = false;

	/**
	 * Creates `count` buffers of `bytes` each. They stay unused until the GPU confirms that it could allocate them: an
	 * upload through a failed buffer would leave a wrong expert in its slot. If they do not fit, upload() returns false.
	 */
	constructor(
		private readonly device: GPUDevice,
		private readonly bytes: number,
		count: number,
	) {
		device.pushErrorScope("out-of-memory");
		let mapped = true;
		try {
			for (let i = 0; i < count; i++) {
				this.all.push(device.createBuffer({
					label: "inkling_mapped_upload",
					size: bytes,
					usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC,
					mappedAtCreation: true,
				}));
			}
		} catch {
			mapped = false; // the page could not map that much memory
		}
		device.popErrorScope().then((error) => {
			if (error || !mapped) this.close();
			else if (!this.closed) this.ready.push(...this.all);
		}, () => this.close());
	}

	/**
	 * Copy all pieces to the GPU, ordered like queue.writeBuffer: work submitted later sees them, earlier work does not.
	 * Optional `afterCopy` encodes follow-up GPU work (e.g. compact19 repacking) into the same command encoder and submit.
	 * Returns false without copying anything when no mapped buffer is free; use queue.writeBuffer then.
	 */
	upload(pieces: readonly MappedUploadPiece[], afterCopy?: (enc: GPUCommandEncoder) => void): boolean {
		let total = 0;
		for (const { data, dstOffset } of pieces) {
			if (data.byteLength % 4 !== 0 || dstOffset % 4 !== 0) return false;
			total += data.byteLength;
		}
		if (total > this.bytes) return false;
		const buffer = this.ready.pop();
		if (!buffer) return false;
		let mapped: Uint8Array;
		try {
			mapped = new Uint8Array(buffer.getMappedRange());
		} catch {
			this.close(); // device.destroy() unmaps every buffer
			return false;
		}
		const enc = this.device.createCommandEncoder({ label: "expert_upload" });
		let at = 0;
		for (const { data, dst, dstOffset } of pieces) {
			mapped.set(data, at);
			enc.copyBufferToBuffer(buffer, at, dst, dstOffset, data.byteLength);
			at += data.byteLength;
		}
		if (afterCopy) {
			try {
				afterCopy(enc);
			} catch (err) {
				if (!this.closed) this.ready.push(buffer);
				throw err;
			}
		}
		buffer.unmap();
		this.device.queue.submit([enc.finish()]);
		// Map it again once the GPU has read it. A lost device or close() rejects, and the buffer stays out of use.
		buffer.mapAsync(GPUMapMode.WRITE).then(() => { if (!this.closed) this.ready.push(buffer); }, () => {});
		return true;
	}

	close(): void {
		this.closed = true;
		this.ready.length = 0;
		for (const buffer of this.all.splice(0)) buffer.destroy();
	}
}
