// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Temporarily lend the unused end of each global KV35 buffer to the second
// row of inklingKv35PairEncoder. Never copy or rebind a full prefix page.
import { buildVisitSchedule, INKLING_2_MINI_PUBLISHED_CONFIG as model } from "../runtime/inkling-real-types.ts";
import { KV35_DATA_WORDS_PER_SLOT, KV35_META_WORDS_PER_SLOT, KV35_POS_BLOCK } from "./inkling-hadamard-kv35.ts";
import type { InklingKv35PairStep } from "./inkling-kv35-pair.ts";

const heads = model.numKeyValueHeads;
const page = KV35_POS_BLOCK;
const padded = (n: number) => Math.ceil(n / page) * page;
const planes = {
	slotA: 4 * KV35_DATA_WORDS_PER_SLOT,
	slotB: 4 * KV35_META_WORDS_PER_SLOT,
};
const histories = {
	kConvState: 3 * heads * model.headDim * 4,
	vConvState: 3 * heads * model.headDim * 4,
	attnConvState: 3 * model.hiddenSize * 4,
	mlpConvState: 3 * model.hiddenSize * 4,
};
type Plane = keyof typeof planes;
type Field = Plane | keyof typeof histories;
export type InklingKv35ForkSource = Readonly<Record<Field, GPUBuffer> & { slots: number }>;

/**
 * Allocate once, outside decode. Sources use engine cacheIdx order. The caller
 * owns the idle engine exclusively from begin to finish, including its cursor.
 * Submit all pair work on this device before finish. On success advance the
 * engine by the number of submitted rows in lane zero. For cancellation leave
 * the cursor where it was. As in restoreState, global data past the cursor is
 * invalid and overwritten before use. Bindings are valid only during the fork.
 */
export function createInklingKv35Fork(device: GPUDevice) {
	const use = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
	const owned: GPUBuffer[] = [];
	const make = (size: number) => {
		const b = device.createBuffer({ size, usage: use });
		owned.push(b);
		return b;
	};
	const schedule = buildVisitSchedule(model);
	const local: { i: number; key: Field; buffer: GPUBuffer; size: number }[] = [];
	const globals: { i: number; key: Plane; stride: number }[] = [];
	let stage: GPUBuffer;
	try {
		// WebGPU forbids copying a buffer to itself, even at disjoint offsets.
		stage = make(page * planes.slotA);
		for (const { cacheIdx: i, isSliding } of schedule) {
			for (const key of Object.keys(histories) as (keyof typeof histories)[]) {
				const size = histories[key];
				local.push({ i, key, size, buffer: make(2 * size) });
			}
			for (const key of Object.keys(planes) as Plane[]) {
				const stride = planes[key];
				if (isSliding) {
					const size = model.slidingWindowSize * heads * stride;
					local.push({ i, key, size, buffer: make(2 * size) });
				} else globals.push({ i, key, stride });
			}
		}
	} catch (error) {
		for (const b of owned) b.destroy();
		throw error;
	}

	let busy = false;
	return {
		begin(source: readonly InklingKv35ForkSource[], position: number, rows: number) {
			if (!owned.length || busy) throw new Error("KV35 fork unavailable");
			if (source.length !== schedule.length || !Number.isSafeInteger(position) || position < 0 ||
				!Number.isSafeInteger(rows) || rows < 1) throw new RangeError("Invalid KV35 fork extent");
			const partial = position % page;
			const sharedPrefix = position - partial;
			const publicSlots = padded(position + rows);
			const privateSlots = padded(partial + rows);
			const required = publicSlots + privateSlots;
			const seen = new Set(owned);
			const check = (b: GPUBuffer | undefined, bytes: number) => {
				if (!b || seen.has(b) || b.size !== bytes || (b.usage & use) !== use) {
					throw new RangeError("Invalid or aliased KV35 fork source");
				}
				seen.add(b);
				return b;
			};
			const visits = Array.from({ length: schedule.length }, () => ({} as Record<Field, GPUBuffer>));
			const copies = local.map(({ i, key, buffer, size }) => {
				const src = check(source[i]?.[key], size);
				visits[i]![key] = buffer;
				return { src, buffer, size };
			});
			for (const { cacheIdx, isSliding } of schedule) {
				const n = source[cacheIdx]!.slots;
				if (!Number.isSafeInteger(n) || (isSliding ? n !== model.slidingWindowSize : n < required)) {
					throw new RangeError("Insufficient KV35 fork slots");
				}
			}
			const tails = globals.map(({ i, key, stride }) => {
				const b = check(source[i]![key], padded(source[i]!.slots) * heads * stride);
				visits[i]![key] = b;
				return { b, stride, start: publicSlots * heads * stride, size: privateSlots * heads * stride };
			});

			const enc = device.createCommandEncoder();
			for (const { src, buffer, size } of copies) {
				enc.copyBufferToBuffer(src, 0, buffer, 0, size);
				enc.copyBufferToBuffer(src, 0, buffer, size, size);
			}
			for (const { b, stride, start, size } of tails) {
				enc.clearBuffer(b, start, size);
				// PosBlock8 is [page, head, position, word]. Copy only live positions.
				if (partial) for (let h = 0; h < heads; h++) {
					const src = (sharedPrefix * heads + h * page) * stride;
					enc.copyBufferToBuffer(b, src, stage, 0, partial * stride);
					enc.copyBufferToBuffer(stage, 0, b, start + h * page * stride, partial * stride);
				}
			}
			device.queue.submit([enc.finish()]);
			busy = true;
			let active = true;
			return {
				visits,
				step(index: number): InklingKv35PairStep {
					if (!active) throw new Error("Closed KV35 fork");
					if (!Number.isSafeInteger(index) || index < 0 || index >= rows) throw new RangeError("Invalid KV35 fork row");
					return { publicSlots, privateSlots, sharedPrefix, publicPosition: position + index, privatePosition: position + index };
				},
				finish(keepPublic = false) {
					if (!active) throw new Error("Closed KV35 fork");
					const end = device.createCommandEncoder();
					for (const { src, buffer, size } of copies) {
						if (keepPublic) end.copyBufferToBuffer(buffer, 0, src, 0, size);
						end.clearBuffer(buffer, size, size);
					}
					for (const { b, start, size } of tails) end.clearBuffer(b, start, size);
					device.queue.submit([end.finish()]);
					busy = active = false;
				},
			};
		},
		destroy() {
			if (busy) throw new Error("Finish the current KV35 fork first");
			for (const b of owned.splice(0)) b.destroy();
		},
	};
}
