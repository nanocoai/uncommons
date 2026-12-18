// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Experimental four-frame NativeDuplex head. One engine position per 320 ms.
// The acoustic decoder conditions on the previous generated code immediately.
// The backbone hears a delayed code only after the entire packet played.
import type { createNativeRows } from "./native-rows.ts";
import type { createNativeDepth } from "./native-depth.ts";

const H = 2304, T = 1920, GROUP = 4, LAG = 11, ENERGY = 10 ** -4.5;
type Row = Float32Array;
type Capture = {
	row: number;
	pcm: Row;
	/** Exclusive end on the duplex graph's 24 kHz sample clock. */
	endSample: number;
	/** Full packet from row - 11, on the same clock. Omit dropped or partial packets. */
	played?: { row: number; endSample: number };
};

function check(x: Row, width: number) {
	if (!(x instanceof Float32Array) || x.length !== width || !x.every(Number.isFinite))
		throw new RangeError(`Expected ${width} finite floats`);
}

function audible(x: Row, start = 0, count = x.length) {
	let energy = 0;
	for (let i = start; i < start + count; i++) energy += x[i]! * x[i]!;
	return energy / count > ENERGY;
}

/**
 * Owns the engine, shared-feedback rows and codec until the session ends.
 * Use a matching 4692-input depth head with 64-wide embeddings. No auto-yield.
 * Feed one continuous capture at a time. A new call requires reset(), including
 * after a failed encode, forward, decode or output sink. Discard a partial group
 * on reset. A question boundary inside a call needs no reset.
 */
export function createGroupedStream(
	rows: ReturnType<typeof createNativeRows>,
	codec: { encode(pcm: Row): Promise<Row>; decode(codes: Uint32Array): Promise<Row>; reset(): void },
	engine: {
		reset(): void;
		readonly currentPosition: number;
		forwardToken(input: Row, opts: { captureTaps: true; readLogits: true; onFinalTap: (x: Row) => void }): Promise<{
			tokenId: number; nextToken: number; logits: Row | null; taps: Map<number, Row>;
		}>;
	},
	depth: ReturnType<typeof createNativeDepth>,
	embed: (id: number) => Promise<Row>,
) {
	if (depth.hidden !== 2 * H + 84) throw new RangeError("Expected four-frame depth weights");
	let busy = false, row = -1, end = 0, lastPlayed = 0;
	let text: Row | null = null;
	const input = new Float32Array(H), activity = new Float32Array(16), acoustic = new Float32Array(64);
	const history: Row[] = [];
	const pending: { frame: Row; activity: Row }[] = [];
	const prior = Array.from({ length: LAG }, () => ({ codes: new Uint32Array(8), active: false }));

	function reset() {
		if (busy) throw new Error("Cannot reset during a frame");
		row = -1;
		engine.reset(); codec.reset(); rows.reset();
		for (const item of prior) { item.active = false; item.codes.fill(0); }
		input.fill(0); activity.fill(0); acoustic.fill(0);
		history.length = pending.length = end = lastPlayed = 0;
		text = null; row = 0;
	}
	reset();

	function generate(state: Row) {
		check(state, H);
		// The order of the additions and FP32 writes is part of the trained layout.
		const phased = new Float32Array(depth.hidden);
		phased.set(state);
		for (let i = 0; i < H; ++i) {
			let sum = 0;
			for (const h of history) sum += h[i]!;
			phased[H + GROUP + i] = (sum + state[i]!) / (history.length + 1);
		}
		return pending.map(({ activity }, phase) => {
			phased[H + phase] = 64;
			phased.set(activity, 2 * H + GROUP);
			phased.set(acoustic, 2 * H + GROUP + 16);
			const codes = depth.decodeRow(phased);
			phased[H + phase] = 0;
			if (!(codes instanceof Uint32Array) || codes.length !== 8 || codes.some(x => x >= 2048))
				throw new Error("Invalid speech packet");
			depth.copyBookEmbedding(codes[0]!, acoustic);
			for (let i = 0; i < acoustic.length; i++) acoustic[i] = acoustic[i]! * 8;
			return codes;
		});
	}

	async function advance(emit: (row: number, pcm: Row) => void | Promise<void>) {
		let preview: { state: Row; packets: Uint32Array[] } | undefined;
		const v = await engine.forwardToken(input, {
			captureTaps: true, readLogits: true,
			onFinalTap(state) {
				if (preview) throw new Error("Duplicate final tap");
				preview = { state: state.slice(), packets: generate(state) };
			},
		});
		const hidden = v.taps.get(48), logits = v.logits;
		if (!hidden || !preview || v.tokenId !== -1 || engine.currentPosition !== row / GROUP ||
			!(logits instanceof Float32Array) || logits.length !== 200058)
			throw new Error("Incomplete Inkling group");
		check(hidden, H);
		if (!preview.state.every((x, i) => Object.is(x, hidden[i]))) throw new Error("Inconsistent final tap");
		const top = v.nextToken, max = logits[top]!;
		if (!Number.isInteger(top) || !Number.isFinite(max)) throw new Error("Invalid next token");
		let mass = 0;
		for (let i = 0; i < logits.length; i++) {
			const score = logits[i]!;
			if (!(score <= max)) throw new Error("Invalid vocabulary scores");
			mass += Math.exp(score - max);
		}
		const lse = max + Math.log(mass);
		const turns = pending.map(({ frame }) => rows.turn(frame, hidden));
		const token = turns[0]!.blank > max ? -1 : top;
		if (turns.some(t => (t.blank > max ? -1 : top) !== token)) throw new Error("Mixed blank decisions");
		for (const [i, codes] of preview.packets.entries()) {
			const index = row - GROUP + i, slot = prior[index % LAG]!;
			const audio = await codec.decode(codes);
			check(audio, T);
			slot.codes.set(codes); slot.active = audible(audio);
			// The consumer may transfer this buffer. Do not read it after emit.
			await emit(index, audio);
		}
		text = token < 0 ? null : await embed(token);
		if (text !== null) check(text, H);
		history.push(preview.state);
		if (history.length === GROUP) history.shift();
		input.fill(0); pending.length = 0;
		return { token, top, max, lse, hidden, turns, codes: preview.packets };
	}

	return {
		reset,
		/** Only a fourth capture can emit audio or return a group. */
		async step(capture: Capture, emit: (row: number, pcm: Row) => void | Promise<void>) {
			if (busy || row < 0) throw new Error("Grouped stream is busy or needs a reset");
			const { pcm, endSample, played } = capture;
			if (capture.row !== row || !Number.isSafeInteger(endSample) || endSample < T ||
				(row > 0 && endSample !== end + T)) throw new RangeError("Discontinuous capture");
			check(pcm, T);
			const source = row - LAG, slot = prior[row % LAG]!;
			// A packet cannot start before the fourth capture of its own group.
			const groupEnd = endSample - (LAG - (GROUP - 1 - source % GROUP)) * T;
			if (played !== undefined && (!played || source < 0 || played.row !== source || !Number.isSafeInteger(played.endSample) ||
				played.endSample < Math.max(lastPlayed, groupEnd) + T))
				throw new RangeError("Invalid playback receipt");
			// At the same sample the graph dispatches capture before playback.
			const received = played !== undefined && played.endSample < endSample;
			const feedback = received && slot.active ? source : -1;
			busy = true;
			try {
				if (received) lastPlayed = played.endSample;
				activity.copyWithin(0, 1);
				activity[15] = 0;
				for (let i = 0; i < T; i += 480) if (audible(pcm, i, 480)) activity[15] = 64;
				const frame = await codec.encode(pcm);
				const projected = rows.project(frame, text, slot.codes, feedback >= 0);
				for (let i = 0; i < H; i++) input[i] = input[i]! + projected[i]! / GROUP;
				pending.push({ frame, activity: activity.slice() });
				row++; end = endSample;
				const group = pending.length === GROUP ? await advance(emit) : null;
				return { feedback, group };
			} catch (error) {
				row = -1;
				throw error;
			} finally { busy = false; }
		},
	};
}
