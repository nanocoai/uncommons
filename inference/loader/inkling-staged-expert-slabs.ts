// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors

import type { ColdExpertStore, ExpertReadRequest } from "./inkling-expert-cache.ts";
import type { Q25ExpertSlabLayout, Q3ExpertSlabLayout } from "./inkling-stage2-envelope.ts";

type ExpertSlabLayout = Q3ExpertSlabLayout | Q25ExpertSlabLayout;
type ExpertSlabReadStage = {
	readonly kind: "whole" | "gateUp" | "down";
	readonly slabs: ReadonlyMap<string, Uint8Array>;
};

async function readExactBatch(
	store: Pick<ColdExpertStore, "readExpertsBatch">,
	requests: ExpertReadRequest[],
): Promise<ReadonlyMap<string, Uint8Array>> {
	const slabs = await store.readExpertsBatch(requests);
	for (const { key, byteLength } of requests) {
		if (slabs.get(key)?.byteLength !== byteLength) {
			throw new RangeError(`Expert slab read for ${key} did not return the expected length of ${byteLength} bytes`);
		}
	}
	if (slabs.size !== requests.length) throw new RangeError("Expert slab read returned unexpected keys");
	return slabs;
}

/**
 * Read a batch in two phases using its canonical slab layout. Consume the gate-up bytes
 * before requesting the next stage. A caller can queue gate-up work, then request the
 * down bytes while that work runs. Stopping iteration after gate-up skips the down read.
 * Keep the backing slabs unchanged until both reads finish.
 *
 * Missing layout metadata or an incompatible batch uses one whole-slab read. Each
 * phase preserves the original keys, and split bytes include any slab padding.
 */
export async function* readStagedExpertSlabs(
	store: Pick<ColdExpertStore, "totalBytes" | "readExpertsBatch">,
	requests: readonly ExpertReadRequest[],
	layout?: ExpertSlabLayout | null,
): AsyncGenerator<ExpertSlabReadStage, void, void> {
	const slabRequests = requests.map(({ key, offset, byteLength }) => ({ key, offset, byteLength }));
	if (!slabRequests.length) return;

	const keys = new Set<string>();
	for (const { key, offset, byteLength } of slabRequests) {
		if (keys.has(key)) throw new RangeError(`Duplicate expert slab key ${key}`);
		if (
			!Number.isSafeInteger(offset) || offset < 0 ||
			!Number.isSafeInteger(byteLength) || byteLength < 1 ||
			byteLength > store.totalBytes - offset
		) {
			throw new RangeError(`Expert slab range for ${key} is out of bounds`);
		}
		keys.add(key);
	}

	const split = layout?.format === "q3" ? layout.downLo2Offset : layout?.downPackedOffset;
	const alignment = Math.max(256, layout?.alignment ?? 256);
	const gateUpEnd = layout ? layout.gateUpScOffset + layout.gateUpScBytes : 0;
	if (
		!layout || (layout.format !== "q3" && layout.format !== "q25") ||
		layout.alignment < 4 || !Number.isInteger(Math.log2(layout.alignment)) ||
		split === undefined || !Number.isSafeInteger(split) || split <= 0 ||
		!Number.isSafeInteger(gateUpEnd) || gateUpEnd <= 0 || gateUpEnd > split ||
		split >= layout.totalBytes || split % alignment !== 0 ||
		!slabRequests.every(({ offset, byteLength }) =>
			offset % alignment === 0 && byteLength % alignment === 0 && byteLength === layout.totalBytes)
	) {
		yield { kind: "whole", slabs: await readExactBatch(store, slabRequests) };
		return;
	}

	const gateUp = slabRequests.map(({ key, offset }) => ({ key, offset, byteLength: split }));
	const down = slabRequests.map(({ key, offset, byteLength }) => ({
		key,
		offset: offset + split,
		byteLength: byteLength - split,
	}));
	yield { kind: "gateUp", slabs: await readExactBatch(store, gateUp) };
	yield { kind: "down", slabs: await readExactBatch(store, down) };
}
