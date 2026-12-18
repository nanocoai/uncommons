// SPDX-License-Identifier: Apache-2.0
// Paired, known-end replay only. A packet is available at its end, never before.
// Use the scheduled end of the last packet even if the worker is late reading it.
import { sha256Hex } from "../../../inference/loader/inkling-opfs-store.ts";
import type { V7QuestionReader } from "../codec/v7-iq-stream.ts";

function wait(ms: number, signal: AbortSignal) {
	return new Promise<void>((resolve, reject) => {
		signal.throwIfAborted();
		const abort = () => {
			clearTimeout(timer);
			reject(signal.reason);
		};
		const timer = setTimeout(() => {
			signal.removeEventListener("abort", abort);
			resolve();
		}, Math.ceil(ms));
		signal.addEventListener("abort", abort, { once: true });
	});
}

type Counts = Record<string, number | boolean>;
type Reference = { text: string; pcm: string; tokens: number; samples: number };
type Evidence = { text: string; digest: string; start: number; end: number; length: number; timing: Counts };

// Relative to the scheduled input end. Use the next 128-sample boundary.
// A fixed player lead shifts every start equally and cancels in the gaps.
// Keep both ends of the first hot pair so a stall between them is visible.
function packetTiming(arm: string, arrivals: number[], duration: number, row: Counts, onset: number): Counts {
	const samples = arrivals.length * 1920;
	if (samples !== row.output_samples || !Number.isInteger(onset) || onset < 0 || onset % 480 || onset + 960 > samples) {
		throw new Error("Invalid voice packet span");
	}
	const first = Math.floor(onset / 1920), last = Math.floor((onset + 959) / 1920);
	let previous = Number(row.first_token_ms), end = 0, gaps = 0, count = 0;
	const stats: Counts = { [arm + "_onset_samples"]: onset };
	for (const [i, elapsed] of arrivals.entries()) {
		// Compare in milliseconds. Subtracting duration can turn a tie into a late packet.
		const tick = Math.floor((elapsed - duration) * 24 / 128) * 128;
		const at = elapsed > duration + tick / 24 ? tick + 128 : tick;
		if (!(elapsed >= previous && elapsed <= Number(row.total_ms) && at >= 0 && at <= 86400000)
			|| (i === last && elapsed > Number(row.first_signal_ms))) throw new Error("Invalid voice packet time");
		previous = elapsed;
		if (!i) stats[arm + "_first_packet_samples"] = at;
		if (i === 1 || arrivals.length === 1) stats[arm + "_second_packet_samples"] = at;
		if (i && at > end) {
			gaps += at - end;
			++count;
		}
		end = Math.max(end, at) + 1920;
		if (i === first) stats[arm + "_gap_to_onset_samples"] = gaps;
		if (i === last) stats[arm + "_gap_to_signal_samples"] = gaps;
	}
	return { ...stats, [arm + "_gap_samples"]: gaps, [arm + "_gap_count"]: count };
}

export class PrefixPair {
	private readonly earlier = new Map<number, Evidence>();

	constructor(readonly prefixFirst: boolean) {
		if (typeof prefixFirst !== "boolean") throw new TypeError("Expected a boolean replay order");
	}

	begin(pcm: Float32Array, start: number, second: boolean, measurePackets = false) {
		const prefix = second !== this.prefixFirst;
		const packets = pcm.length / 1920;
		const duration = packets * 80;
		const arm = prefix ? "prefix" : "whole";
		let consumed = 0, reads = 0, lag = 0;
		const blocks: Uint8Array[] = [];
		const arrivals: number[] | undefined = measurePackets ? [] : undefined;
		const read: V7QuestionReader = async signal => {
			if (consumed === packets) throw new Error("Read after submission");
			const goal = prefix ? consumed + 1 : packets;
			const due = start + goal * 80;
			while (performance.now() < due) await wait(Math.max(1, due - performance.now()), signal);
			signal.throwIfAborted();
			const elapsed = performance.now() - start;
			consumed = Math.min(packets, Math.floor(elapsed / 80));
			++reads;
			const final = consumed === packets;
			if (final) lag = elapsed - duration;
			// A partial view must not expose the unplayed end through its buffer.
			return { pcm24k: pcm.slice(0, consumed * 1920), final };
		};
		const submitted = () => {
			if (consumed !== packets) throw new Error("Answer before submission");
		};
		return {
			read, submitted,
			observe(audio: Float32Array) {
				submitted();
				if (blocks.length >= 512) throw new Error("Voice comparison output too long");
				arrivals?.push(performance.now() - start);
				blocks.push(new Uint8Array(audio.buffer, audio.byteOffset, audio.byteLength).slice());
			},
			finish: async (
				turn: number, row: Counts, text: string, reference?: Reference, onset = -1,
				keep?: (arm: "prefix" | "whole", samples: Float32Array, textHash: string, pcmHash: string) => void,
			): Promise<Counts> => {
				submitted();
				const pcmBytes = new Uint8Array(blocks.length * 1920 * 4);
				for (const [i, block] of blocks.entries()) pcmBytes.set(block, i * block.byteLength);
				const timing: Counts = {
					[arm + "_reads"]: reads,
					[arm + "_release_lag_ms"]: lag,
					[arm + "_first_token_ms"]: Number(row.first_token_ms) - duration,
					[arm + "_first_signal_ms"]: Number(row.first_signal_ms) - duration,
					[arm + "_encode_ms"]: row.encode_ms!,
					[arm + "_prefill_ms"]: row.prefill_ms!,
					[arm + "_total_ms"]: Number(row.total_ms) - duration,
				};
				if (!(Number(row.first_token_ms) - duration >= lag && Number(row.first_signal_ms) >= Number(row.first_token_ms)
					&& Number(row.total_ms) >= Number(row.first_signal_ms))) throw new Error("Invalid voice comparison clock");
				if (arrivals) Object.assign(timing, packetTiming(arm, arrivals, duration, row, onset));
				const digest = await sha256Hex(pcmBytes);
				const start = Number(row.start_position), end = Number(row.end_position), length = Number(row.generated_tokens);
				if (reference) {
					const label = await sha256Hex(new TextEncoder().encode(text));
					keep?.(arm, new Float32Array(pcmBytes.buffer), label, digest);
					timing[arm + "_reference_text"] = label === reference.text;
					timing[arm + "_reference_pcm"] = digest === reference.pcm;
					timing[arm + "_reference_counts"] = length === reference.tokens && row.output_samples === reference.samples;
				}
				if (!second) {
					this.earlier.set(turn, { text, digest, start, end, length, timing });
					return timing;
				}
				const other = this.earlier.get(turn)!;
				this.earlier.delete(turn);
				return {
					...other.timing, ...timing, same_text: text === other.text, same_pcm: digest === other.digest,
					same_positions: start === other.start && end === other.end && length === other.length,
				};
			},
		};
	}
}
