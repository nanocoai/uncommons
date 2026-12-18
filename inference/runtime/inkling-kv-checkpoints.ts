// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// KV-state snapshots and a small checkpoint policy for prompt-prefix reuse.
//
// An Inkling decode engine's state at position P is its KV caches, its short-convolution states and P itself.
// Global-attention KV is indexed by absolute position and is only ever written at positions >= the current one, so a
// snapshot does not copy it: it holds the sliding-window KV rings, the conv states and P. Restoring a snapshot is
// valid as long as no KV write has landed below P since it was captured. The owning engine enforces that: reset()
// invalidates every snapshot, and restoring a snapshot invalidates every snapshot taken at a later position.
//
// Agent harnesses resend the same tools and system prompt at the start of every session, so after one long prompt
// a new session can restore the latest checkpoint inside the shared prefix and prefill only what follows it.

/** A GPU copy of everything an engine needs to resume decoding at `position`. */
export interface InklingStateSnapshot {
	/** KV position this snapshot resumes at. */
	readonly position: number;
	/** GPU bytes the snapshot holds. */
	readonly bytes: number;
	/** False once the engine reset, restored an earlier snapshot, the capture failed, or the snapshot was destroyed. */
	readonly valid: boolean;
	/** Settles once the GPU capture is known to have succeeded or failed (then `valid` is false). Await before restoring. */
	readonly ready: Promise<void>;
	destroy(): void;
}

/** Anything whose decode state can be captured and restored (an engine, or a target + drafter pair). */
export interface InklingCheckpointable {
	readonly currentPosition: number;
	captureState(): InklingStateSnapshot;
	/** Restore a settled, valid snapshot taken from this object; afterwards `currentPosition === snapshot.position`. */
	restoreState(snapshot: InklingStateSnapshot): void;
}

class GpuStateSnapshot implements InklingStateSnapshot {
	valid = true;
	settled = false;
	private destroyed = false;
	ready: Promise<void> = Promise.resolve();

	constructor(
		readonly owner: InklingStateSnapshots,
		readonly position: number,
		readonly sources: readonly GPUBuffer[],
		readonly buffer: GPUBuffer,
		readonly bytes: number,
	) {}

	invalidate(): void {
		this.valid = false;
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.valid = false;
		this.owner.forget(this);
		this.buffer.destroy();
	}
}

/** A long chat is hundreds of MB; copying it to or from the GPU in one piece could hold it in RAM twice. */
const COPY_BATCH_BYTES = 32 << 20;
const MAX_TRACKED_REWINDS = 64;

function destroyBufferSafely(buffer: GPUBuffer | null | undefined): void {
	if (!buffer) return;
	try {
		buffer.destroy();
	} catch {
		// Best-effort GPU buffer teardown.
	}
}

function writeBufferBytes(
	device: GPUDevice,
	buffer: GPUBuffer,
	dstOffset: number,
	bytes: Uint8Array,
	srcOffset: number,
	length: number,
): void {
	if (bytes.buffer instanceof ArrayBuffer) {
		device.queue.writeBuffer(buffer, dstOffset, bytes.buffer, bytes.byteOffset + srcOffset, length);
	} else {
		const copy = bytes.slice(srcOffset, srcOffset + length);
		device.queue.writeBuffer(buffer, dstOffset, copy.buffer, copy.byteOffset, length);
	}
}

function pushDualErrorScopes(device: GPUDevice): void {
	device.pushErrorScope("out-of-memory");
	try {
		device.pushErrorScope("validation");
	} catch (err) {
		try {
			void device.popErrorScope().catch(() => {});
		} catch {
			// Best-effort cleanup of the outer out-of-memory scope.
		}
		throw err;
	}
}

function popDualErrorScopes(device: GPUDevice): {
	validation: Promise<GPUError | null>;
	oom: Promise<GPUError | null>;
} {
	let validation!: Promise<GPUError | null>;
	let validationErr: unknown;
	let hasValidationErr = false;
	try {
		validation = device.popErrorScope();
	} catch (err) {
		hasValidationErr = true;
		validationErr = err;
	}
	let oom!: Promise<GPUError | null>;
	let oomErr: unknown;
	let hasOomErr = false;
	try {
		oom = device.popErrorScope();
	} catch (err) {
		hasOomErr = true;
		oomErr = err;
	}
	if (!hasValidationErr) void validation.catch(() => {});
	if (!hasOomErr) void oom.catch(() => {});
	if (hasValidationErr) throw validationErr;
	if (hasOomErr) throw oomErr;
	return { validation, oom };
}

/** Monotonic validity cursor proving whether global KV `[0..position)` stayed untouched since capture/import. */
export interface InklingStatePrefixMark {
	readonly generation: number;
	readonly rewindSeq: number;
	/** Starting generation of the failed stream that successfully cleared this generation. */
	readonly rolledBackFrom?: number;
}

/** Shape header validated before streaming blocks into GPU KV buffers. */
export interface InklingStateImportHeader {
	readonly engine: string;
	readonly layout: string;
	readonly position: number;
	readonly partLengths: readonly number[];
	readonly children?: readonly InklingStateImportHeader[];
}

/** Streaming sink for bounded-RAM block-by-block GPU state import. */
export interface InklingStateStreamWriter {
	writeGlobalSlice(partIndex: number, byteOffset: number, bytes: Uint8Array, signal?: AbortSignal): Promise<void>;
	writeSnapshot(bytes: Uint8Array): Promise<void>;
}

// Only the prefix is immutable. The rounded end of a readback can contain later
// tokens, even after a restore. Clear the CPU copy, never the live global buffers.
function clearGlobalPadding(
	parts: Uint8Array[],
	globals: readonly { strideBytes?: number; blockHeads?: number }[],
	positions: number,
): void {
	const used = positions % 8;
	if (!used) return;
	for (let i = 0; i < globals.length; i++) {
		const { strideBytes, blockHeads = 1 } = globals[i]!;
		if (strideBytes === undefined) continue;
		// KV35 groups eight positions per head. Position-major formats form one group.
		const width = strideBytes / blockHeads;
		if (!Number.isSafeInteger(blockHeads) || blockHeads < 1 || !Number.isSafeInteger(width) || width < 1) {
			throw new RangeError("Invalid global KV block geometry");
		}
		const base = (positions - used) * strideBytes;
		for (let h = 0; h < blockHeads; h++) {
			const start = base + h * 8 * width;
			parts[i]!.fill(0, start + used * width, start + 8 * width);
		}
	}
}

/**
 * Per-engine registry that captures and restores fixed sets of state buffers and enforces snapshot validity.
 * Every source buffer needs COPY_SRC | COPY_DST usage and a size that is a multiple of 4.
 */
export class InklingStateSnapshots {
	private readonly live = new Set<GpuStateSnapshot>();
	private generation = 0;
	private activeStreams = 0;
	private lastRollback?: { from: number; to: number };
	private readonly rewinds: Array<{ seq: number; pos: number }> = [];
	private rewindSeq = 0;

	constructor(
		private readonly device: GPUDevice,
		private readonly label: string,
	) {}

	/** Total GPU bytes held by this engine's live snapshots. */
	get bytes(): number {
		let total = 0;
		for (const s of this.live) total += s.bytes;
		return total;
	}

	get count(): number {
		return this.live.size;
	}

	/** Copy `sources` into one new GPU buffer, tagged with `position`. */
	capture(position: number, sources: readonly GPUBuffer[]): InklingStateSnapshot {
		if (!Number.isSafeInteger(position) || position < 0) throw new RangeError(`${this.label}: invalid snapshot position ${position}`);
		let bytes = 0;
		for (const src of sources) {
			if (!Number.isSafeInteger(src.size) || src.size < 0 || src.size % 4 !== 0) {
				throw new RangeError(`${this.label}: state buffer size ${src.size} is not a multiple of 4`);
			}
			bytes += src.size;
		}
		const device = this.device;
		pushDualErrorScopes(device);
		let buffer: GPUBuffer | null = null;
		let thrown: unknown = null;
		try {
			buffer = device.createBuffer({
				label: `${this.label} state snapshot @${position}`,
				size: Math.max(4, bytes),
				usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
			});
			const enc = device.createCommandEncoder({ label: "kv_snapshot_save" });
			let off = 0;
			for (const src of sources) {
				enc.copyBufferToBuffer(src, 0, buffer, off, src.size);
				off += src.size;
			}
			device.queue.submit([enc.finish()]);
		} catch (err) {
			thrown = err;
		}
		let validation: Promise<GPUError | null>;
		let oom: Promise<GPUError | null>;
		try {
			({ validation, oom } = popDualErrorScopes(device));
		} catch (err) {
			destroyBufferSafely(buffer);
			throw thrown ?? err;
		}
		if (thrown !== null || buffer === null) {
			destroyBufferSafely(buffer);
			throw thrown instanceof Error ? thrown : new Error(`${this.label}: state snapshot failed`);
		}
		const snap = new GpuStateSnapshot(this, position, sources, buffer, bytes);
		snap.ready = Promise.all([validation, oom]).then(
			([v, o]) => {
				if (v || o) snap.invalidate();
				snap.settled = true;
			},
			() => {
				snap.invalidate();
				snap.settled = true;
			},
		);
		this.live.add(snap);
		return snap;
	}

	/** Check ownership, readiness and validity without submitting copies. */
	validateRestore(snapshot: InklingStateSnapshot): asserts snapshot is GpuStateSnapshot {
		if (!(snapshot instanceof GpuStateSnapshot) || snapshot.owner !== this) {
			throw new Error(`${this.label}: snapshot was not captured by this engine`);
		}
		if (!snapshot.settled) throw new Error(`${this.label}: await snapshot.ready before restoring it`);
		if (!snapshot.valid) throw new Error(`${this.label}: snapshot at position ${snapshot.position} is no longer valid`);
	}

	/** Copy a settled, valid snapshot back into its source buffers and return its position. */
	restore(snapshot: InklingStateSnapshot): number {
		this.validateRestore(snapshot);
		const enc = this.device.createCommandEncoder({ label: "kv_snapshot_restore" });
		let off = 0;
		for (const src of snapshot.sources) {
			enc.copyBufferToBuffer(snapshot.buffer, off, src, 0, src.size);
			off += src.size;
		}
		this.device.queue.submit([enc.finish()]);
		// Writes from here on start at snapshot.position, so later snapshots no longer describe the global KV.
		for (const s of this.live) if (s.position > snapshot.position) s.invalidate();
		if (this.rewinds.length >= MAX_TRACKED_REWINDS) {
			this.generation++;
			this.rewinds.length = 0;
			this.rewindSeq = 0;
		} else {
			this.rewinds.push({ seq: ++this.rewindSeq, pos: snapshot.position });
		}
		return snapshot.position;
	}

	/** Every snapshot becomes unusable (call when the KV caches are cleared). */
	invalidateAll(): void {
		this.invalidateAbove(0);
	}

	/**
	 * Every snapshot strictly above `keepPosition` becomes unusable. Always bumps `generation` and resets
	 * rewind history so prior prefix-intactness marks never match across an import.
	 */
	private invalidateAbove(keepPosition: number): void {
		this.generation++;
		this.rewinds.length = 0;
		this.rewindSeq = 0;
		for (const s of this.live) {
			if (keepPosition <= 0 || s.position > keepPosition) s.invalidate();
		}
	}

	/**
	 * No rounding to whole blocks of 8 for KV35: each position has its own data and scale slot, so the import writes
	 * the same tokens' values below the shared length either way. Agent preambles rarely end on a multiple of 8, and
	 * rounding down dropped the branch checkpoint at the exact shared length.
	 */
	private keepPositionForImport(position: number, preserveSnapshotsThrough?: number): number {
		if (
			preserveSnapshotsThrough === undefined ||
			!Number.isSafeInteger(preserveSnapshotsThrough) ||
			preserveSnapshotsThrough <= 0
		) {
			return 0;
		}
		return Math.min(preserveSnapshotsThrough, position);
	}

	destroyAll(): void {
		this.generation++;
		this.rewinds.length = 0;
		this.rewindSeq = 0;
		for (const s of [...this.live]) {
			try {
				s.destroy();
			} catch {
				// Best-effort teardown so remaining snapshots are always released.
			}
		}
	}

	/** A history switch preserves its own snapshots but breaks the chain of incremental exports.
	 * Start above both generations so a cursor from either history fails closed.
	 */
	resumeAfterSwitch(previous: InklingStateSnapshots): void {
		this.generation = Math.max(this.generation, previous.generation) + 1;
		this.rewindSeq = 0;
		this.rewinds.length = 0;
	}

	/** Capture a monotonic cursor for checking whether global KV `[0..position)` remains untouched. */
	getPrefixMark(): InklingStatePrefixMark {
		const mark = { generation: this.generation, rewindSeq: this.rewindSeq };
		return this.lastRollback?.to === this.generation && this.rewindSeq === 0
			? { ...mark, rolledBackFrom: this.lastRollback.from }
			: mark;
	}

	/** True iff no reset, import, or rewind below `position` has occurred since `mark`. */
	isPrefixIntact(mark: InklingStatePrefixMark, position: number): boolean {
		if (mark.generation !== this.generation || !Number.isSafeInteger(position) || position < 0) return false;
		for (const r of this.rewinds) {
			if (r.seq > mark.rewindSeq && r.pos < position) return false;
		}
		return true;
	}

	/** @internal */
	forget(snapshot: GpuStateSnapshot): void {
		this.live.delete(snapshot);
	}

	/**
	 * Copy a settled, valid snapshot to the CPU together with `globals`: the first `bytes` bytes of each
	 * position-indexed (global) KV buffer, which hold positions below the snapshot unchanged while it is valid.
	 * Parts are the global prefixes in order, then the snapshot's own bytes.
	 */
	async exportSnapshot(
		snapshot: InklingStateSnapshot,
		layout: string,
		globals: readonly { buffer: GPUBuffer; bytes: number; strideBytes?: number; blockHeads?: number }[],
		onBatchCheck?: () => void,
	): Promise<InklingExportedState> {
		if (!(snapshot instanceof GpuStateSnapshot) || snapshot.owner !== this) {
			throw new Error(`${this.label}: snapshot was not captured by this engine`);
		}
		if (!snapshot.settled || !snapshot.valid) throw new Error(`${this.label}: snapshot at position ${snapshot.position} is not exportable`);
		// A restore to an earlier position while the copy is in flight may overwrite the global prefix.
		const check = () => {
			if (!snapshot.valid) throw new Error(`${this.label}: snapshot at position ${snapshot.position} changed during export`);
		};
		const batchCheck = onBatchCheck ? () => { check(); onBatchCheck(); } : check;
		const parts = await readGpuRanges(this.device, [...globals, { buffer: snapshot.buffer, bytes: snapshot.bytes }], batchCheck);
		check();
		clearGlobalPadding(parts, globals, snapshot.position);
		const hasStrides =
			globals.length > 0 && globals.every((g) => Number.isSafeInteger(g.strideBytes) && (g.strideBytes as number) >= 1);
		return {
			engine: this.label,
			layout,
			position: snapshot.position,
			parts,
			...(hasStrides ? { globalPartStrides: globals.map((g) => g.strideBytes as number) } : {}),
		};
	}

	/**
	 * Copy only newly grown global-KV ranges `[startPosition .. snapshot.position)` plus the sliding/conv snapshot
	 * to the CPU for incremental v3 persistence, avoiding full-history GPU readbacks and RAM spikes.
	 */
	async exportSnapshotRange(
		snapshot: InklingStateSnapshot,
		layout: string,
		globals: readonly { buffer: GPUBuffer; offset: number; bytes: number; fullBytes: number; strideBytes: number; blockHeads?: number }[],
		startPosition: number,
		onBatchCheck?: () => void,
	): Promise<InklingDeltaExportedState> {
		if (!(snapshot instanceof GpuStateSnapshot) || snapshot.owner !== this) {
			throw new Error(`${this.label}: snapshot was not captured by this engine`);
		}
		if (!snapshot.settled || !snapshot.valid) {
			throw new Error(`${this.label}: snapshot at position ${snapshot.position} is not exportable`);
		}
		if (!Number.isSafeInteger(startPosition) || startPosition < 0 || startPosition > snapshot.position || startPosition % 8 !== 0) {
			throw new RangeError(`${this.label}: invalid delta export startPosition ${startPosition}`);
		}
		for (const g of globals) {
			if (
				!Number.isSafeInteger(g.strideBytes) || g.strideBytes < 1 ||
				!Number.isSafeInteger(g.offset) || g.offset !== startPosition * g.strideBytes ||
				!Number.isSafeInteger(g.fullBytes) || g.fullBytes !== g.offset + g.bytes
			) {
				throw new RangeError(`${this.label}: invalid global delta range for startPosition ${startPosition}`);
			}
		}
		const check = () => {
			if (!snapshot.valid) throw new Error(`${this.label}: snapshot at position ${snapshot.position} changed during export`);
		};
		const batchCheck = onBatchCheck ? () => { check(); onBatchCheck(); } : check;
		const parts = await readGpuRanges(
			this.device,
			[...globals.map((g) => ({ buffer: g.buffer, offset: g.offset, bytes: g.bytes })), { buffer: snapshot.buffer, bytes: snapshot.bytes }],
			batchCheck,
		);
		check();
		clearGlobalPadding(parts, globals, snapshot.position - startPosition);
		return {
			engine: this.label,
			layout,
			startPosition,
			position: snapshot.position,
			fullPartLengths: [...globals.map((g) => g.fullBytes), snapshot.bytes],
			globalPartStrides: globals.map((g) => g.strideBytes),
			parts,
		};
	}

	private validateImportHeader(
		header: InklingStateImportHeader,
		layout: string,
		globals: readonly GPUBuffer[],
		sources: readonly GPUBuffer[],
		geometry: { slots: number; blockedBy8: boolean },
	): number {
		if (!Number.isSafeInteger(geometry.slots) || geometry.slots < 1) {
			throw new RangeError(`KV slots (${geometry.slots}) must be a positive integer`);
		}
		if (header.engine !== this.label || header.layout !== layout) {
			throw new Error(`${this.label}: exported state is for a different engine or layout`);
		}
		if (header.partLengths.length !== globals.length + 1) {
			throw new Error(`${this.label}: exported state has ${header.partLengths.length} parts`);
		}
		let expectedSnap = 0;
		for (const b of sources) {
			if (!Number.isSafeInteger(b.size) || b.size < 0 || b.size % 4 !== 0) {
				throw new RangeError(`${this.label}: state buffer size ${b.size} is not a multiple of 4`);
			}
			expectedSnap += b.size;
		}
		if (header.partLengths[globals.length] !== expectedSnap) {
			throw new Error(`${this.label}: exported state bytes do not match the engine`);
		}
		if (!Number.isSafeInteger(header.position) || header.position < 0 || header.position > geometry.slots) {
			throw new Error(`${this.label}: exported state position ${header.position} exceeds the destination capacity ${geometry.slots}`);
		}
		globals.forEach((buffer, i) => {
			const partLen = header.partLengths[i]!;
			if (!geometry.blockedBy8 && buffer.size % geometry.slots !== 0) {
				throw new RangeError(`KV buffer of ${buffer.size} bytes is not ${geometry.slots} equal slots`);
			}
			const slotBytes = buffer.size / geometry.slots;
			// A larger source may have exported padding past the destination capacity.
			const maximum = geometry.blockedBy8
				? kvPrefixBytes(buffer, geometry.slots, header.position, true)
				: Math.ceil(header.position / 8) * 8 * slotBytes;
			// Unblocked caches can export fewer padding slots when the source ends inside the last group of eight.
			const minimum = geometry.blockedBy8 ? maximum : header.position * slotBytes;
			if (
				!Number.isSafeInteger(partLen) ||
				partLen % 4 !== 0 ||
				partLen < minimum ||
				partLen > maximum ||
				(!geometry.blockedBy8 && partLen % slotBytes !== 0)
			) {
				throw new Error(`${this.label}: exported KV prefix length does not match the saved position`);
			}
		});
		return expectedSnap;
	}

	/**
	 * Load an exported state: write each global prefix to the start of its buffer and split the snapshot bytes across
	 * `sources` (same order as `capture`). Snapshots above `preserveSnapshotsThrough` (default 0, i.e. all snapshots)
	 * become invalid. Returns the state's position.
	 */
	importState(
		state: InklingExportedState,
		layout: string,
		globals: readonly GPUBuffer[],
		sources: readonly GPUBuffer[],
		geometry: { slots: number; blockedBy8: boolean },
		preserveSnapshotsThrough?: number,
	): number {
		const steps = this.importSteps(state, layout, globals, sources, geometry, preserveSnapshotsThrough);
		let step = steps.next();
		while (!step.done) step = steps.next();
		return step.value;
	}

	/** `importState`, pausing between batches of writes. */
	private *importSteps(
		state: InklingExportedState,
		layout: string,
		globals: readonly GPUBuffer[],
		sources: readonly GPUBuffer[],
		geometry: { slots: number; blockedBy8: boolean },
		preserveSnapshotsThrough?: number,
	): Generator<void, number, void> {
		this.validateImportHeader(
			{ engine: state.engine, layout: state.layout, position: state.position, partLengths: state.parts.map((p) => p.byteLength) },
			layout,
			globals,
			sources,
			geometry,
		);
		const snapBytes = state.parts[globals.length]!;
		this.invalidateAbove(this.keepPositionForImport(state.position, preserveSnapshotsThrough));
		const writes = globals.map((buffer, i) => ({ buffer, bytes: state.parts[i]!.subarray(0, buffer.size) }));
		let start = 0;
		for (const buffer of sources) writes.push({ buffer, bytes: snapBytes.subarray(start, (start += buffer.size)) });
		let queued = 0;
		for (const { buffer, bytes } of writes) {
			for (let off = 0; off < bytes.byteLength; ) {
				if (queued === COPY_BATCH_BYTES) {
					yield;
					queued = 0;
				}
				const n = Math.min(bytes.byteLength - off, COPY_BATCH_BYTES - queued);
				writeBufferBytes(this.device, buffer, off, bytes, off, n);
				off += n;
				queued += n;
			}
		}
		return state.position;
	}

	async importStateChecked(
		state: InklingExportedState,
		layout: string,
		globals: readonly GPUBuffer[],
		sources: readonly GPUBuffer[],
		geometry: { slots: number; blockedBy8: boolean },
		rollback: () => void,
		publish: (position: number) => void,
		preserveSnapshotsThrough?: number,
	): Promise<void> {
		const device = this.device;
		const initialGeneration = this.generation;
		const steps = this.importSteps(state, layout, globals, sources, geometry, preserveSnapshotsThrough);
		let batchGeneration = initialGeneration;
		let rolledBack = false;
		const rollbackOnce = (generation: number) => {
			if (rolledBack) return;
			if (generation !== initialGeneration && generation === this.generation) {
				rolledBack = true;
				try {
					rollback();
				} catch {
					// Best-effort rollback; never mask the primary import error.
				}
			}
		};
		try {
			for (;;) {
				pushDualErrorScopes(device);
				let step: IteratorResult<void, number> | undefined;
				let thrown: unknown;
				let failed = false;
				try {
					step = steps.next();
				} catch (err) {
					failed = true;
					thrown = err;
				}
				const generation = this.generation;
				batchGeneration = generation;
				let validation: Promise<GPUError | null>;
				let oom: Promise<GPUError | null>;
				try {
					({ validation, oom } = popDualErrorScopes(device));
				} catch (err) {
					if (!failed) {
						failed = true;
						thrown = err;
					}
					rollbackOnce(generation);
					throw thrown;
				}
				let v: GPUError | null = null;
				let o: GPUError | null = null;
				let scopeThrown: unknown;
				let scopeFailed = false;
				try {
					[v, o] = await Promise.all([validation, oom]);
					if (!v && !o && step && !step.done) await device.queue.onSubmittedWorkDone();
				} catch (err) {
					scopeFailed = true;
					scopeThrown = err;
				}
				const invalidated = generation !== this.generation;
				if ((failed || scopeFailed || v || o) && !invalidated) rollbackOnce(generation);
				if (failed) throw thrown;
				if (scopeFailed) throw scopeThrown;
				if (o) throw new Error(`${this.label}: WebGPU out of memory importing KV state: ${o.message}`, { cause: o });
				if (v) throw v;
				if (invalidated) throw new Error(`${this.label}: state import was invalidated`);
				if (step?.done) {
					// Publish before yielding so a later reset cannot be overwritten by the caller's continuation.
					publish(step.value);
					return;
				}
			}
		} catch (err) {
			rollbackOnce(batchGeneration);
			throw err;
		} finally {
			try {
				steps.return(0);
			} catch {
				// Best-effort generator cleanup.
			}
		}
	}

	/**
	 * Stream verified global-KV slices and snapshot bytes directly into GPU buffers in bounded <= 32 MiB batches,
	 * avoiding a full-history JS buffer allocation on restore. Rolls back atomically on any validation, OOM,
	 * invalidation, incomplete-write, or caller stream failure.
	 */
	async importStateStream(
		header: InklingStateImportHeader,
		layout: string,
		globals: readonly GPUBuffer[],
		sources: readonly GPUBuffer[],
		geometry: { slots: number; blockedBy8: boolean },
		stream: (writer: InklingStateStreamWriter) => Promise<void>,
		rollback: () => void,
		publish: (position: number) => void,
		preserveSnapshotsThrough?: number,
	): Promise<void> {
		const expectedSnap = this.validateImportHeader(header, layout, globals, sources, geometry);
		const device = this.device;
		const label = this.label;
		const initialGeneration = this.generation;
		const keep = this.keepPositionForImport(header.position, preserveSnapshotsThrough);
		let generation = initialGeneration;
		// Reading or verifying the first block may fail without touching the live KV.
		// Invalidate before the first write, including a write that queues data and then throws.
		const beginReplacement = () => {
			if (generation !== initialGeneration) return;
			this.invalidateAbove(keep);
			generation = this.generation;
		};
		const nextGlobalOffset = new Array<number>(globals.length).fill(0);
		let snapshotWritten = false;
		let queued = 0;
		let writerClosed = false;
		let writerInFlight = false;
		let hasWriterError = false;
		let writerError: unknown = null;
		const pendingScopes: Promise<PromiseSettledResult<GPUError | null>[]>[] = [];

		// Push and pop error scopes synchronously around each write so no scope stays open across external awaits.
		const writeScoped = (write: () => void) => {
			pushDualErrorScopes(device);
			let writeThrown: unknown;
			let hasWriteThrown = false;
			try {
				write();
			} catch (err) {
				hasWriteThrown = true;
				writeThrown = err;
			}
			try {
				const { validation, oom } = popDualErrorScopes(device);
				pendingScopes.push(Promise.allSettled([validation, oom]));
			} catch (popErr) {
				if (!hasWriteThrown) throw popErr;
			}
			if (hasWriteThrown) throw writeThrown;
		};

		const flushBatch = async (waitFence: boolean) => {
			for (const scopes of await Promise.all(pendingScopes.splice(0))) {
				const [validationScope, oomScope] = scopes;
				if (oomScope?.status === "fulfilled" && oomScope.value) {
					throw new Error(`${this.label}: WebGPU out of memory importing KV state: ${oomScope.value.message}`, { cause: oomScope.value });
				}
				if (oomScope?.status === "rejected") throw oomScope.reason;
				if (validationScope?.status === "rejected") throw validationScope.reason;
				if (validationScope?.status === "fulfilled" && validationScope.value) throw validationScope.value;
			}
			if (writerClosed || this.generation !== generation) throw new Error(`${this.label}: state import was invalidated`);
			if (waitFence) await device.queue.onSubmittedWorkDone();
			if (writerClosed || this.generation !== generation) throw new Error(`${this.label}: state import was invalidated`);
			if (waitFence) queued = 0;
		};

		const writeBounded = async (buffer: GPUBuffer, dstStart: number, bytes: Uint8Array, signal?: AbortSignal) => {
			if (writerClosed || this.generation !== generation) throw new Error(`${this.label}: state import was invalidated`);
			for (let off = 0; off < bytes.byteLength; ) {
				if (queued >= COPY_BATCH_BYTES) await flushBatch(true);
				if (writerClosed || this.generation !== generation) throw new Error(`${this.label}: state import was invalidated`);
				signal?.throwIfAborted();
				const n = Math.min(bytes.byteLength - off, COPY_BATCH_BYTES - queued);
				beginReplacement();
				writeScoped(() => writeBufferBytes(device, buffer, dstStart + off, bytes, off, n));
				off += n;
				queued += n;
			}
		};

		const assertWriterActive = () => {
			if (writerClosed || this.generation !== generation) {
				throw new Error(`${label}: state import stream is no longer active`);
			}
			if (hasWriterError) {
				throw writerError instanceof Error ? writerError : new Error(`${label}: state import stream already failed`);
			}
			if (writerInFlight) {
				throw new Error(`${label}: concurrent writes on state import stream are not supported`);
			}
		};

		const writer: InklingStateStreamWriter = {
			writeGlobalSlice: async (partIndex: number, byteOffset: number, bytes: Uint8Array, signal?: AbortSignal) => {
				assertWriterActive();
				if (!Number.isInteger(partIndex) || partIndex < 0 || partIndex >= globals.length) {
					throw new RangeError(`${label}: invalid global partIndex ${partIndex}`);
				}
				if (!Number.isSafeInteger(byteOffset) || byteOffset % 4 !== 0 || bytes.byteLength % 4 !== 0) {
					throw new RangeError(`${label}: global slice offset and length must be multiples of 4`);
				}
				const expectedLen = header.partLengths[partIndex]!;
				if (byteOffset !== nextGlobalOffset[partIndex] || byteOffset + bytes.byteLength > expectedLen) {
					throw new RangeError(`${label}: out-of-order or oversized global slice for part ${partIndex}`);
				}
				writerInFlight = true;
				try {
					const buffer = globals[partIndex]!;
					const writable = Math.min(bytes.byteLength, Math.max(0, buffer.size - byteOffset));
					if (writable > 0) await writeBounded(buffer, byteOffset, bytes.subarray(0, writable), signal);
					nextGlobalOffset[partIndex] = byteOffset + bytes.byteLength;
				} catch (err) {
					if (!hasWriterError) {
						hasWriterError = true;
						writerError = err;
					}
					throw err;
				} finally {
					writerInFlight = false;
				}
			},
			writeSnapshot: async (bytes: Uint8Array) => {
				assertWriterActive();
				if (snapshotWritten || bytes.byteLength !== expectedSnap) {
					throw new RangeError(`${label}: snapshot bytes do not match declared engine snapshot size`);
				}
				writerInFlight = true;
				try {
					let off = 0;
					for (const buffer of sources) {
						await writeBounded(buffer, 0, bytes.subarray(off, off + buffer.size));
						off += buffer.size;
					}
					snapshotWritten = true;
				} catch (err) {
					if (!hasWriterError) {
						hasWriterError = true;
						writerError = err;
					}
					throw err;
				} finally {
					writerInFlight = false;
				}
			},
		};

		this.activeStreams++;
		try {
			// A newer stream must still supersede an older reader or partially written import.
			if (this.activeStreams > 1) beginReplacement();
			await stream(writer);
			if (hasWriterError) throw writerError;
			for (let i = 0; i < globals.length; i++) {
				if (nextGlobalOffset[i] !== header.partLengths[i]) {
					throw new Error(`${this.label}: incomplete streamed global KV part ${i}`);
				}
			}
			if (!snapshotWritten) throw new Error(`${this.label}: missing streamed snapshot bytes`);
			await flushBatch(false);
			if (this.generation !== generation) throw new Error(`${this.label}: state import was invalidated`);
			beginReplacement(); // Even a zero-byte import supersedes the old state on success.
			writerClosed = true;
			publish(header.position);
		} catch (err) {
			writerClosed = true;
			if (generation !== initialGeneration && this.generation === generation) {
				try {
					rollback();
					// A failed reset can move the cursor to zero before queue.submit throws.
					if (this.generation !== generation) this.lastRollback = { from: initialGeneration, to: this.generation };
				} catch {
					// Best-effort rollback; never mask the primary import error.
				}
			}
			throw err;
		} finally {
			this.activeStreams--;
			writerClosed = true;
		}
	}
}

/**
 * A decode state copied to the CPU (`exportState`), for persistence: `parts` are the global-KV prefixes and the
 * sliding/conv snapshot bytes of one engine; `children` hold the states of composed engines (target + drafter).
 */
export interface InklingExportedState {
	readonly engine: string;
	/** Compatibility signature: importing requires an engine reporting the same layout. */
	readonly layout: string;
	readonly position: number;
	readonly parts: readonly Uint8Array[];
	/** Optional exact bytes-per-token stride for each global-KV prefix part (`parts[0..parts.length-2]`). */
	readonly globalPartStrides?: readonly number[];
	readonly children?: readonly InklingExportedState[];
}

/**
 * A delta decode state copied to the CPU (`exportStateDelta`): `parts` hold global-KV slices from
 * `startPosition` to `position` followed by the sliding/conv snapshot (or empty for composed roots).
 */
export interface InklingDeltaExportedState {
	readonly engine: string;
	readonly layout: string;
	readonly startPosition: number;
	readonly position: number;
	/** Full part lengths as if exported from position 0 (same shape as full `InklingExportedState`). */
	readonly fullPartLengths: readonly number[];
	/** Exact bytes-per-token stride for each global-KV prefix part. */
	readonly globalPartStrides: readonly number[];
	readonly parts: readonly Uint8Array[];
	readonly children?: readonly (InklingDeltaExportedState | InklingExportedState)[];
}

/**
 * Read `bytes` bytes starting at `offset` (default `0`) of each buffer, as consecutive views of one array
 * (which the KV store hashes in place). `check` runs before encoding each batch and can throw to stop.
 */
export async function readGpuRanges(
	device: GPUDevice,
	ranges: readonly { buffer: GPUBuffer; offset?: number; bytes: number }[],
	check?: () => void,
): Promise<Uint8Array[]> {
	let total = 0;
	for (const r of ranges) {
		const offset = r.offset ?? 0;
		if (
			!Number.isSafeInteger(offset) || offset < 0 || offset % 4 !== 0 ||
			!Number.isSafeInteger(r.bytes) || r.bytes % 4 !== 0 || r.bytes < 0 ||
			!Number.isSafeInteger(offset + r.bytes) ||
			offset + r.bytes > r.buffer.size
		) {
			throw new RangeError(`readGpuRanges: invalid range offset=${offset} bytes=${r.bytes}`);
		}
		total += r.bytes;
		if (!Number.isSafeInteger(total)) {
			throw new RangeError(`readGpuRanges: total read size exceeds safe integer limit`);
		}
	}
	if (total === 0) {
		check?.();
		return ranges.map(() => new Uint8Array(0));
	}
	const all = new Uint8Array(total);
	const out: Uint8Array[] = [];
	// Two staging buffers when there is more than one batch: batch k+1 copies on the GPU while batch k maps.
	const stagingSize = Math.max(4, Math.min(total, COPY_BATCH_BYTES));
	const staging: GPUBuffer[] = [];
	const destroyStaging = () => {
		for (const b of staging) destroyBufferSafely(b);
		staging.length = 0;
	};
	const allocateStaging = async (required: boolean) => {
		pushDualErrorScopes(device);
		let buffer: GPUBuffer | null = null;
		let createThrown: unknown;
		let hasCreateThrown = false;
		try {
			buffer = device.createBuffer({ size: stagingSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
		} catch (error) {
			hasCreateThrown = true;
			createThrown = error;
		}
		try {
			let validation: Promise<GPUError | null>;
			let oom: Promise<GPUError | null>;
			try {
				({ validation, oom } = popDualErrorScopes(device));
			} catch (popErr) {
				if (!required) return;
				throw hasCreateThrown ? createThrown : popErr;
			}
			const [validationError, oomError] = await Promise.all([validation, oom]);
			if (validationError) throw validationError;
			if (oomError) {
				if (!required) return;
				throw new Error(`readGpuRanges: WebGPU out of memory allocating staging buffer: ${oomError.message}`, { cause: oomError });
			}
			if (!buffer) {
				if (!required) return;
				throw hasCreateThrown ? createThrown : new Error("readGpuRanges: failed to allocate staging buffer");
			}
			staging.push(buffer);
			buffer = null; // ownership transferred to staging
		} finally {
			destroyBufferSafely(buffer);
		}
	};
	try {
		await allocateStaging(true);
		// The optimization must not make exports fail when there is room for only one buffer.
		if (total > COPY_BATCH_BYTES) await allocateStaging(false);
	} catch (error) {
		destroyStaging();
		throw error;
	}
	type Batch = { buf: GPUBuffer; at: number; filled: number; done: Promise<[void, GPUError | null, GPUError | null]> };
	let pending: Batch | null = null;
	try {
		// Staging allocation awaits error scopes, so a cache grow may already have retired the source buffers.
		check?.();
		let slot = 0;
		let enc = device.createCommandEncoder({ label: "kv_read_ranges" });
		let queuedAt = 0;
		let filled = 0;
		const submit = (): Batch => {
			// Push and pop in the same task: scopes are one stack per device, and generation may use it between awaits.
			// Copy errors surface at finish()/submit, so this scope sees them.
			pushDualErrorScopes(device);
			let valP!: Promise<GPUError | null>;
			let oomP!: Promise<GPUError | null>;
			let submitThrown: unknown;
			let hasSubmitThrown = false;
			try {
				// Other work may be submitted while this batch is open, so it carries its own label.
				device.queue.submit([enc.finish({ label: enc.label })]);
			} catch (err) {
				hasSubmitThrown = true;
				submitThrown = err;
			}
			try {
				({ validation: valP, oom: oomP } = popDualErrorScopes(device));
			} catch (err) {
				throw hasSubmitThrown ? submitThrown : err;
			}
			if (hasSubmitThrown) throw submitThrown;
			const buf = staging[slot];
			const done = Promise.all([buf.mapAsync(GPUMapMode.READ, 0, filled), valP, oomP]);
			done.catch(() => {});
			const batch = { buf, at: queuedAt, filled, done };
			queuedAt += filled;
			filled = 0;
			slot = (slot + 1) % staging.length;
			enc = device.createCommandEncoder({ label: "kv_read_ranges" });
			return batch;
		};
		const drain = async (b: Batch) => {
			// A range's buffer may have been replaced since the last batch (a cache that grew): the copy did nothing.
			const [, valErr, oomErr] = await b.done;
			if (oomErr) throw new Error(`readGpuRanges: WebGPU out of memory copying GPU ranges: ${oomErr.message}`, { cause: oomErr });
			if (valErr) throw valErr;
			all.set(new Uint8Array(b.buf.getMappedRange(0, b.filled)), b.at);
			b.buf.unmap();
		};
		// Submit the current batch, then finish the one before it, which frees its staging buffer for the next batch.
		const flush = async () => {
			const next = submit();
			if (staging.length === 1) return drain(next);
			const prev = pending;
			pending = next;
			if (prev) await drain(prev);
		};
		let start = 0;
		for (const r of ranges) {
			const baseOffset = r.offset ?? 0;
			out.push(all.subarray(start, (start += r.bytes)));
			for (let off = 0; off < r.bytes; ) {
				if (filled === COPY_BATCH_BYTES) {
					await flush();
					// Runs before every copy after the first batch, so each batch reads state the check accepted.
					check?.();
				}
				const n = Math.min(r.bytes - off, COPY_BATCH_BYTES - filled);
				enc.copyBufferToBuffer(r.buffer, baseOffset + off, staging[slot], filled, n);
				off += n;
				filled += n;
			}
		}
		if (filled) await flush();
		const last = pending as Batch | null;
		pending = null;
		if (last) await drain(last);
	} finally {
		destroyStaging();
	}
	return out;
}

/** Bytes of a position-major KV buffer that hold positions `[0, position)` (rounded up to 8-position blocks). */
export function kvPrefixBytes(buffer: GPUBuffer, slots: number, position: number, blockedBy8: boolean): number {
	if (!Number.isSafeInteger(slots) || slots < 1) throw new RangeError(`KV slots (${slots}) must be a positive integer`);
	if (!Number.isSafeInteger(position) || position < 0) throw new RangeError(`KV position (${position}) must be a non-negative integer`);
	const padded = blockedBy8 ? Math.ceil(slots / 8) * 8 : slots;
	if (buffer.size % padded !== 0) throw new RangeError(`KV buffer of ${buffer.size} bytes is not ${padded} equal slots`);
	const perSlot = buffer.size / padded;
	return Math.min(buffer.size, Math.ceil(position / 8) * 8 * perSlot);
}

/** Snapshot of several checkpointable parts (for example a speculative target and its drafter) at one position. */
export function combineStateSnapshots(position: number, parts: readonly InklingStateSnapshot[]): InklingStateSnapshot {
	if (!Number.isSafeInteger(position) || position < 0) {
		throw new RangeError(`Invalid combined snapshot position ${position}`);
	}
	let destroyed = false;
	const ready = Promise.all(parts.map((p) => p.ready)).then(() => undefined);
	// Avoid unhandled rejection if the combined snapshot is discarded before callers await `ready`.
	ready.catch(() => {});
	return {
		position,
		get bytes() {
			return parts.reduce((s, p) => s + p.bytes, 0);
		},
		get valid() {
			return !destroyed && parts.every((p) => p.valid);
		},
		ready,
		destroy() {
			if (destroyed) return;
			destroyed = true;
			for (const p of parts) {
				try {
					p.destroy();
				} catch {
					// Best-effort teardown so remaining parts are always released.
				}
			}
		},
		parts,
	} as InklingStateSnapshot & { parts: readonly InklingStateSnapshot[] };
}

/** The parts of a snapshot built by `combineStateSnapshots`. */
export function stateSnapshotParts(snapshot: InklingStateSnapshot): readonly InklingStateSnapshot[] {
	const parts = (snapshot as { parts?: readonly InklingStateSnapshot[] }).parts;
	if (!parts) throw new Error("Not a combined state snapshot");
	return parts;
}

export interface InklingKvCheckpointOptions {
	/** Save a checkpoint each time a prefill crosses a multiple of this many positions; 0 = only turn ends and branch points. Default 2048. */
	interval?: number;
	/** Most checkpoints kept at once. Default 8. */
	maxCheckpoints?: number;
	/** Most GPU bytes all checkpoints may hold together. Default 1.5 GiB. */
	maxBytes?: number;
}

export type InklingCheckpointKind = "periodic" | "turn" | "branch";

interface CheckpointEntry {
	snap: InklingStateSnapshot;
	kind: InklingCheckpointKind;
	lastUsed: number;
}

const DEFAULT_INTERVAL = 2048;
const DEFAULT_MAX_CHECKPOINTS = 8;
const DEFAULT_MAX_BYTES = 1.5 * 1024 ** 3;

/**
 * Checkpoint policy over one checkpointable engine state:
 * - `periodic` checkpoints every `interval` positions inside long prefills, so a new session that shares a long
 *   prefix (tools and system prompt) with the cached one re-reads at most about `interval` tokens of it;
 * - one `turn` checkpoint at the end of the latest prefill, so re-rendering the previous assistant turn differently
 *   costs only that turn;
 * - `branch` checkpoints where a later conversation diverged from the cached one (the likely end of a shared prefix).
 * When full, it drops the checkpoint whose removal leaves the smallest gap, keeping coverage even.
 */
export class InklingKvCheckpoints {
	readonly interval: number;
	readonly maxCheckpoints: number;
	readonly maxBytes: number;
	private entries: CheckpointEntry[] = [];
	private clock = 0;
	/** Cleared when a capture fails beside the old turn: memory may be short, so later saves free the old turn first. */
	private holdOldTurn = true;

	constructor(
		private readonly target: InklingCheckpointable,
		opts: InklingKvCheckpointOptions = {},
	) {
		this.interval = opts.interval ?? DEFAULT_INTERVAL;
		this.maxCheckpoints = opts.maxCheckpoints ?? DEFAULT_MAX_CHECKPOINTS;
		this.maxBytes = opts.maxBytes ?? DEFAULT_MAX_BYTES;
		if (!Number.isSafeInteger(this.interval) || this.interval < 0) throw new RangeError("checkpoint interval must be a non-negative integer");
		if (!Number.isSafeInteger(this.maxCheckpoints) || this.maxCheckpoints < 1) throw new RangeError("maxCheckpoints must be a positive integer");
		if (!(this.maxBytes > 0)) throw new RangeError("checkpoint maxBytes must be positive");
	}

	/** Positions of the usable checkpoints, ascending. */
	get positions(): number[] {
		this.prune();
		return this.entries.map((e) => e.snap.position).sort((a, b) => a - b);
	}

	get bytes(): number {
		this.prune();
		return this.entries.reduce((s, e) => s + e.snap.bytes, 0);
	}

	/** Usable checkpoints, ascending by position (for persistence; do not destroy the snapshots). */
	list(): { position: number; kind: InklingCheckpointKind; snapshot: InklingStateSnapshot }[] {
		this.prune();
		return this.entries
			.map((e) => ({ position: e.snap.position, kind: e.kind, snapshot: e.snap }))
			.sort((a, b) => a.position - b.position);
	}

	/**
	 * Positions strictly between `start` and `end` where a prefill of positions [start, end) should pause for
	 * `save("periodic")`, plus any `extra` positions in that range (for `save("branch")`), ascending and unique.
	 */
	splitPoints(start: number, end: number, extra: readonly number[] = []): number[] {
		if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end <= start) return [];
		const points = new Set<number>();
		if (this.interval > 0) {
			for (let p = (Math.floor(start / this.interval) + 1) * this.interval; p < end; p += this.interval) points.add(p);
		}
		for (const p of extra) if (Number.isSafeInteger(p) && p > start && p < end) points.add(p);
		return [...points].sort((a, b) => a - b);
	}

	/** Capture the target's state at its current position; returns false when skipped (position 0 or no room). */
	save(kind: InklingCheckpointKind): boolean {
		const position = this.target.currentPosition;
		if (!Number.isSafeInteger(position) || position <= 0) return false;
		this.prune();
		const same = this.entries.find((e) => e.snap.position === position);
		const oldTurns = kind === "turn" ? this.entries.filter((entry) => entry.kind === "turn" && entry !== same) : [];
		const plannedBytes = this.entries.at(-1)?.snap.bytes ?? 0;
		const retainOldTurn = this.holdOldTurn && oldTurns.length > 0 && (same !== undefined ||
			(!same && this.entries.length < this.maxCheckpoints && this.bytes + plannedBytes <= this.maxBytes));
		const watchSettlement = (replacement: CheckpointEntry): void => {
			// Drop asynchronously invalidated snapshots immediately to free VRAM, and keep old turns until replacement settles.
			void replacement.snap.ready.then(() => {
				if (!this.entries.includes(replacement)) return;
				if (!replacement.snap.valid) {
					if (retainOldTurn) this.holdOldTurn = false;
					this.drop(replacement);
					return;
				}
				if (!retainOldTurn || replacement.kind !== "turn") return;
				for (const entry of oldTurns) {
					if (entry.kind === "turn" && this.entries.includes(entry)) this.drop(entry);
				}
			}, () => {
				if (!this.entries.includes(replacement)) return;
				if (retainOldTurn) this.holdOldTurn = false;
				this.drop(replacement);
			});
		};
		if (!retainOldTurn) for (const entry of oldTurns) this.drop(entry);
		if (same) {
			if (kind !== "periodic") same.kind = kind;
			same.lastUsed = ++this.clock;
			watchSettlement(same);
			return true;
		}
		const estimate = this.entries.length ? this.entries[this.entries.length - 1]!.snap.bytes : 0;
		while (this.entries.length >= this.maxCheckpoints || (this.entries.length && this.bytes + estimate > this.maxBytes)) {
			if (!this.evictOne()) return false;
		}
		let snap: InklingStateSnapshot;
		try {
			snap = this.target.captureState();
		} catch {
			if (retainOldTurn) this.holdOldTurn = false;
			return false;
		}
		const destroySafely = (s: InklingStateSnapshot) => {
			try {
				s.destroy();
			} catch {
				// Best-effort teardown of rejected snapshots.
			}
		};
		if (
			!snap.valid ||
			!Number.isSafeInteger(snap.position) ||
			snap.position <= 0 ||
			!Number.isFinite(snap.bytes) ||
			snap.bytes < 0 ||
			snap.bytes > this.maxBytes
		) {
			if (retainOldTurn && !snap.valid) this.holdOldTurn = false;
			destroySafely(snap);
			return false;
		}
		if (retainOldTurn && this.bytes + snap.bytes > this.maxBytes) {
			for (const entry of oldTurns) this.drop(entry);
		}
		while (this.bytes + snap.bytes > this.maxBytes) {
			if (!this.evictOne()) {
				destroySafely(snap);
				return false;
			}
		}
		const replacement = { snap, kind, lastUsed: ++this.clock };
		this.entries.push(replacement);
		watchSettlement(replacement);
		return true;
	}

	/**
	 * Restore the latest usable checkpoint at or below `position` and return its position, dropping every checkpoint
	 * above it. Returns 0 (state untouched) when none is usable; the caller then resets.
	 */
	async rewindTo(position: number): Promise<number> {
		if (!Number.isSafeInteger(position) || position <= 0) return 0;
		this.prune();
		const candidates = this.entries.filter((e) => e.snap.position <= position).sort((a, b) => b.snap.position - a.snap.position);
		for (const c of candidates) {
			try {
				await c.snap.ready;
			} catch {
				if (this.entries.includes(c)) this.drop(c);
				continue;
			}
			if (!c.snap.valid || !this.entries.includes(c)) {
				if (this.entries.includes(c)) this.drop(c);
				continue;
			}
			this.target.restoreState(c.snap);
			c.lastUsed = ++this.clock;
			for (const e of [...this.entries]) if (e.snap.position > c.snap.position) this.drop(e);
			return c.snap.position;
		}
		return 0;
	}

	/** Destroy every checkpoint (for example after the KV caches were reset). */
	clear(): void {
		const prev = this.entries;
		this.entries = [];
		this.holdOldTurn = true;
		for (const e of prev) {
			try {
				e.snap.destroy();
			} catch {
				// Best-effort teardown so remaining checkpoints are always released.
			}
		}
	}

	/**
	 * Destroy every invalid checkpoint or checkpoint above `position`, keeping valid shared-prefix checkpoints
	 * across an import. Any preserved `"turn"` checkpoint strictly below `importedPosition` becomes a `"branch"`
	 * checkpoint so saving the imported state's turn checkpoint does not evict it.
	 */
	clearAbove(position: number, importedPosition?: number): void {
		const limit = Number.isSafeInteger(position) && position > 0 ? position : 0;
		for (const e of [...this.entries]) {
			if (limit <= 0 || !e.snap.valid || e.snap.position > limit) {
				this.drop(e);
			} else if (importedPosition !== undefined && e.kind === "turn" && e.snap.position < importedPosition) {
				e.kind = "branch";
			}
		}
		this.holdOldTurn = true;
	}

	private prune(): void {
		for (const e of [...this.entries]) if (!e.snap.valid) this.drop(e);
	}

	private drop(e: CheckpointEntry): void {
		this.entries = this.entries.filter((x) => x !== e);
		try {
			e.snap.destroy();
		} catch {
			// Best-effort teardown so callers always finish cleanup.
		}
	}

	/**
	 * Drop one checkpoint; the newest turn and the most recently used entry always stay. Periodic checkpoints go
	 * first, choosing the one whose removal widens coverage gaps least; branch checkpoints (known divergence points,
	 * the likeliest end of a shared prefix) go only when no periodic one is left, least recently used first.
	 */
	private evictOne(): boolean {
		const sorted = [...this.entries].sort((a, b) => a.snap.position - b.snap.position);
		let newestTurn: CheckpointEntry | null = null;
		let mostRecent: CheckpointEntry | null = null;
		for (const e of sorted) {
			if (e.kind === "turn" && (!newestTurn || e.snap.position > newestTurn.snap.position)) newestTurn = e;
			if (!mostRecent || e.lastUsed > mostRecent.lastUsed) mostRecent = e;
		}
		let victim: CheckpointEntry | null = null;
		let bestGap = Infinity;
		for (let i = 0; i < sorted.length; i++) {
			const e = sorted[i]!;
			if (e === newestTurn || e === mostRecent || e.kind === "branch") continue;
			const lower = i > 0 ? sorted[i - 1]!.snap.position : 0;
			const upper = i + 1 < sorted.length ? sorted[i + 1]!.snap.position : e.snap.position;
			// Removing e merges the gaps on both sides; prefer removing where that merged gap is smallest.
			const gap = upper - lower;
			if (gap < bestGap || (gap === bestGap && victim && e.lastUsed < victim.lastUsed)) {
				bestGap = gap;
				victim = e;
			}
		}
		if (!victim) {
			for (const e of sorted) {
				if (e === newestTurn || e === mostRecent || e.kind !== "branch") continue;
				if (!victim || e.lastUsed < victim.lastUsed) victim = e;
			}
		}
		if (!victim) return false;
		this.drop(victim);
		return true;
	}
}

/**
 * Prefill `tokens` (KV positions `start .. start + tokens.length - 1`) through `prefill` in segments, saving a
 * `periodic` checkpoint at each interval boundary, a `branch` checkpoint at each `branchAt` position and a `turn`
 * checkpoint after the last token. Without `checkpoints` it is a single `prefill(tokens)` call. Returns the result
 * of every segment, in order. `checkpoint` replaces all of those with one before the tokens, or with none.
 */
export async function prefillWithCheckpoints<R>(
	checkpoints: InklingKvCheckpoints | null,
	start: number,
	tokens: readonly number[],
	branchAt: readonly number[] | undefined,
	prefill: (segment: readonly number[]) => Promise<R>,
	checkpoint?: "before" | "none",
	onProgress?: (doneTokens: number, totalTokens: number) => void,
): Promise<R[]> {
	if (checkpoint === "before") checkpoints?.save("periodic");
	if (!checkpoints || checkpoint) {
		const res = await prefill(tokens);
		onProgress?.(tokens.length, tokens.length);
		return [res];
	}
	const end = start + tokens.length;
	const results: R[] = [];
	let at = start;
	for (const p of [...checkpoints.splitPoints(start, end, branchAt), end]) {
		results.push(await prefill(tokens.slice(at - start, p - start)));
		checkpoints.save(p === end ? "turn" : branchAt?.includes(p) ? "branch" : "periodic");
		at = p;
		onProgress?.(at - start, tokens.length);
	}
	return results;
}
