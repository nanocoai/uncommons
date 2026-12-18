// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/webgpu/inkling-early-experts.ts
//
// When experts are capped, the GPU used to stop after each capped layer's router and wait for the CPU to read the picks.
// Here the GPU starts on the experts at once: it turns picks into slots with its own copy of the CPU's slot table.
// The expert kernels keep each pick's output apart and add them last, in a fixed order. So a pick whose expert was not
// loaded yet can be run again alone once its weights arrive, and the sum is bit-identical to waiting first.

/** Table entry for an expert that is not in GPU memory. */
const NOT_LOADED = 0xffffffff;
/** Bytes between two picks in the redo buffers (storage bindings start at multiples of 256). */
export const REDO_STRIDE = 256;

/** The part of `BoundedExpertController` used here. */
export interface ExpertSlotTables {
	readonly numLayers: number;
	readonly expertsPerLayer: number;
	layerTableVersion(layerIdx: number): number;
	copyLayerSlotTable(layerIdx: number, out: Uint32Array, missSentinel?: number): void;
}

/** Replace each pick (expert id) by its slot. A pick that is not loaded runs on slot 0; its output is redone later. */
export const picksToSlotsWGSL = (topK: number): string => /* wgsl */ `
@group(0) @binding(0) var<storage, read> slotOf: array<u32>;
@group(0) @binding(1) var<storage, read_write> picks: array<u32>;

@compute @workgroup_size(${topK})
fn main(@builtin(local_invocation_index) i: u32) {
	let slot = slotOf[picks[i]];
	picks[i] = select(slot, 0u, slot == ${NOT_LOADED}u);
}`;

export class EarlyExperts {
	readonly pipe: GPUComputePipeline;
	/** Slot and router weight of each pick to run again, `REDO_STRIDE` bytes apart. */
	readonly redoSlots: GPUBuffer;
	readonly redoWeights: GPUBuffer;
	private readonly table: GPUBuffer;
	private readonly rowBytes: number;
	private readonly sent: Uint32Array<ArrayBuffer>[];
	private readonly sentVersion: number[];

	constructor(
		private readonly device: GPUDevice,
		private readonly tables: ExpertSlotTables,
		topK: number,
		makeStorage: (bytes: number) => GPUBuffer,
	) {
		const { numLayers, expertsPerLayer } = tables;
		this.rowBytes = Math.ceil((expertsPerLayer * 4) / 256) * 256;
		this.sent = Array.from({ length: numLayers }, () => new Uint32Array(expertsPerLayer));
		this.sentVersion = new Array<number>(numLayers).fill(-1);
		this.table = makeStorage(numLayers * this.rowBytes);
		this.redoSlots = makeStorage(topK * REDO_STRIDE);
		this.redoWeights = makeStorage(topK * REDO_STRIDE);
		const label = "inkling_picks_to_slots";
		this.pipe = device.createComputePipeline({
			label,
			layout: "auto",
			compute: { module: device.createShaderModule({ label, code: picksToSlotsWGSL(topK) }), entryPoint: "main" },
		});
	}

	/** This layer's row of the table, after uploading it if the CPU changed it. Submit the early run before any await. */
	currentRow(layerIdx: number): { buffer: GPUBuffer; offset: number; size: number } {
		const row = this.sent[layerIdx]!;
		const offset = layerIdx * this.rowBytes;
		const version = this.tables.layerTableVersion(layerIdx);
		if (this.sentVersion[layerIdx] !== version) {
			this.tables.copyLayerSlotTable(layerIdx, row, NOT_LOADED);
			this.device.queue.writeBuffer(this.table, offset, row);
			this.sentVersion[layerIdx] = version;
		}
		return { buffer: this.table, offset, size: row.byteLength };
	}

	/** Which picks the early run could not do. Uses the row the GPU had, which a late load may have changed since. */
	notRun(layerIdx: number, picks: Uint32Array): number[] {
		const row = this.sent[layerIdx]!;
		const out: number[] = [];
		for (let i = 0; i < picks.length; i++) if (row[picks[i]!] === NOT_LOADED) out.push(i);
		return out;
	}
}
