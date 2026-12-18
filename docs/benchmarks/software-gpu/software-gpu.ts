// Opens Chrome's WebGPU (Dawn) on Mesa's CPU renderer. Run setup.sh once and source its env.sh first.
import { createRequire } from "node:module";

/**
 * Work around a Bun 1.2.15 + Dawn (`webgpu@0.6.2`) binding bug (#31694) where
 * `queue.writeBuffer(dst, dstOffset, view)` ignores `view.byteOffset` (or subview bounds)
 * on `ArrayBufferView` slices and silently reads from byte 0 of the backing `ArrayBuffer`.
 */
export function patchSoftwareGpuWriteBuffer(queue: GPUQueue): void {
	const tagged = queue as GPUQueue & { __ucWriteBufferPatched?: boolean };
	if (tagged.__ucWriteBufferPatched) return;
	const raw = queue.writeBuffer.bind(queue);
	queue.writeBuffer = ((
		buffer: GPUBuffer,
		bufferOffset: number,
		data: BufferSource,
		dataOffset?: number,
		size?: number,
	) => {
		if (ArrayBuffer.isView(data) && (data.byteOffset !== 0 || data.byteLength !== data.buffer.byteLength)) {
			const bpe =
				"BYTES_PER_ELEMENT" in data && typeof (data as { BYTES_PER_ELEMENT?: unknown }).BYTES_PER_ELEMENT === "number"
					? (data as Uint8Array).BYTES_PER_ELEMENT
					: 1;
			const elemOff = dataOffset ?? 0;
			if (elemOff < 0 || !Number.isFinite(elemOff)) {
				throw new RangeError(`Invalid writeBuffer dataOffset: ${elemOff}`);
			}
			const relByteOff = elemOff * bpe;
			if (relByteOff > data.byteLength) {
				throw new RangeError(`writeBuffer dataOffset (${relByteOff} B) exceeds view byteLength (${data.byteLength} B)`);
			}
			const byteLen = size !== undefined ? size * bpe : data.byteLength - relByteOff;
			if (byteLen < 0 || !Number.isFinite(byteLen) || relByteOff + byteLen > data.byteLength) {
				throw new RangeError(`writeBuffer byte range [${relByteOff}, ${relByteOff + byteLen}) exceeds view byteLength (${data.byteLength} B)`);
			}
			const whole = new Uint8Array(data.buffer);
			return raw(buffer, bufferOffset, whole, data.byteOffset + relByteOff, byteLen);
		}
		if (size !== undefined) return raw(buffer, bufferOffset, data, dataOffset ?? 0, size);
		if (dataOffset !== undefined) return raw(buffer, bufferOffset, data, dataOffset);
		return raw(buffer, bufferOffset, data);
	}) as GPUQueue["writeBuffer"];
	tagged.__ucWriteBufferPatched = true;
}

/** A device with every limit and the shader features the engines use. Throws unless the adapter is the CPU renderer. */
export async function openSoftwareGpu(): Promise<{ device: GPUDevice; errors: string[] }> {
	const dir = process.env.SOFTWARE_GPU_DIR;
	if (!dir || process.env.VK_DRIVER_FILES !== `${dir}/lvp_icd.json`) throw new Error("Source env.sh from setup.sh first");
	const dawn = createRequire(import.meta.url)(`${dir}/dawn/package/dist/linux-arm64/dawn.node`);
	Object.assign(globalThis, dawn.globals);
	const gpu: GPU = dawn.create(["backend=vulkan"]);
	// Dawn keeps using this object. If it is garbage-collected, the process crashes later at a random place.
	(globalThis as { softwareGpu?: GPU }).softwareGpu = gpu;
	const adapter = await gpu.requestAdapter();
	if (!adapter || !/llvmpipe/i.test(`${adapter.info.description} ${adapter.info.device}`)) {
		throw new Error(`Not the software GPU: ${adapter?.info.description ?? "no adapter"}`);
	}
	const limits = adapter.limits as unknown as Record<string, number>;
	const requiredLimits: Record<string, number> = {};
	for (const name in limits) if (typeof limits[name] === "number" && !/^m(in|ax)Subgroup/i.test(name)) requiredLimits[name] = limits[name]!;
	const wanted: GPUFeatureName[] = ["subgroups", "shader-f16"];
	const device = await adapter.requestDevice({ requiredFeatures: wanted.filter((f) => adapter.features.has(f)), requiredLimits });
	patchSoftwareGpuWriteBuffer(device.queue);
	const errors: string[] = [];
	device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
	return { device, errors };
}
