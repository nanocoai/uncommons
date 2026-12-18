// SPDX-License-Identifier: Apache-2.0
// Worker-only experiment on the pinned Q25 order fixture. Repack the current turn
// in the disposable CPU export, leaving earlier positions and short convolutions intact.
import { kvHeadSlotKv35 } from "../../../inference/kv/inkling-hadamard-kv35.ts";
import type { InklingExportedState } from "../../../inference/runtime/inkling-kv-checkpoints.ts";
import type { InklingRealEngine } from "../../../inference/runtime/inkling-real-engine.ts";

const heads = 8, windowSize = 1024, visits = 48, reply = 9;
const bytes = [96, 16] as const; // Packed keys and values, then group scales and minima.
const conv = 3 * 4 * (1024 + 1024 + 2304 + 2304);
const ring = windowSize * heads * (bytes[0] + bytes[1]);
const sliding = (visit: number) => visit % 6 !== 5;
const layout = "real:kv35_hadamard:" +
	Array.from({ length: visits }, (_, v) => sliding(v) ? "s786432/131072" : "g768/128").join(",");
const padded = (n: number) => Math.ceil(n / 8) * 8;

function repack(state: InklingExportedState, start: number, sources: number[]) {
	const { position, parts, globalPartStrides: strides } = state;
	// exportState gives 8 global visits, then a single sliding/conv snapshot, all disjoint.
	if (state.engine !== "InklingRealEngine" || state.layout !== layout || state.children ||
		parts.length !== 17 || strides?.length !== 16) throw new Error("Unsupported order cache");
	let offset = 0;
	for (let i = 0; i < parts.length; i++) {
		const part = parts[i]!;
		const stride = heads * bytes[i % 2]!;
		const length = i === 16 ? 40 * ring + visits * conv : padded(position) * stride;
		if (!(part instanceof Uint8Array) || part.buffer !== parts[0]!.buffer || part.byteOffset !== offset ||
			part.length !== length || (i < 16 && strides[i] !== stride)) throw new Error("Unexpected cache bytes");
		offset += length;
	}
	const end = start + sources.length;
	// Each move goes left or stays put. Slot order is block, head, lane.
	function gather(part: Uint8Array, width: number) {
		for (let dst = start; dst < position; dst++) {
			const src = sources[dst - start];
			if (src === dst) continue;
			for (let h = 0; h < heads; h++) {
				const to = kvHeadSlotKv35(dst, h, heads) * width;
				if (src === undefined) part.fill(0, to, to + width);
				else {
					const from = kvHeadSlotKv35(src, h, heads) * width;
					part.copyWithin(to, from, from + width);
				}
			}
		}
	}
	const output = parts.slice();
	let global = 0, at = 0;
	for (let v = 0; v < visits; v++) {
		for (const width of bytes) {
			if (sliding(v)) {
				const size = windowSize * heads * width;
				gather(parts[16]!.subarray(at, at + size), width);
				at += size;
			} else {
				gather(parts[global]!, width);
				output[global] = parts[global]!.subarray(0, padded(end) * heads * width);
				global++;
			}
		}
		at += conv;
	}
	return { ...state, position: end, parts: output };
}

/** After hearing a whole recording and the fixed reply, keep exactly the active frame indices. */
export async function retainOrderRows(
	engine: InklingRealEngine, start: number, frames: number, keep: number[], signal?: AbortSignal,
) {
	signal?.throwIfAborted();
	const position = start + frames + reply;
	const cfg = engine.config;
	// No ring wrap. A previously overwritten key cannot be recovered by shortening history.
	if (engine.kvFormat !== "kv35_hadamard" || cfg.numKeyValueHeads !== heads || cfg.headDim !== 128 ||
		cfg.hiddenSize !== 2304 || cfg.sconvKernelSize !== 4 || cfg.slidingWindowSize !== windowSize ||
		!Number.isSafeInteger(start) || start < 0 || !Number.isSafeInteger(frames) || frames < 1 || frames > 140 ||
		position > windowSize || engine.currentPosition !== position || keep.at(-1) !== frames - 1) {
		throw new Error("Unsupported order history");
	}
	const sources: number[] = [];
	let last = -1;
	for (const i of keep) {
		if (!Number.isSafeInteger(i) || i <= last || i - last > 4) throw new Error("Invalid frame mask");
		sources.push(start + i);
		last = i;
	}
	for (let i = start + frames; i < position; i++) sources.push(i);

	const snapshot = engine.captureState();
	let state: InklingExportedState;
	try {
		await snapshot.ready;
		signal?.throwIfAborted();
		if (!snapshot.valid || snapshot.position !== position || engine.currentPosition !== position) {
			throw new Error("Invalid order snapshot");
		}
		state = await engine.exportState(snapshot, 48 * 1024 ** 2);
		if (!snapshot.valid || state.position !== position || engine.currentPosition !== position) {
			throw new Error("Order history changed");
		}
	} finally {
		snapshot.destroy();
	}
	signal?.throwIfAborted();
	const shorter = repack(state, start, sources);
	await engine.importState(shorter);
	signal?.throwIfAborted();
	if (engine.currentPosition !== shorter.position) throw new Error("Incomplete order import");
	return shorter.position;
}
