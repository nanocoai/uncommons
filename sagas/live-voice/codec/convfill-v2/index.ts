// SPDX-License-Identifier: MIT
// Optional lead-in model. The answer path never waits for a bridge.
import { createDecoderGPU, tokenLimit } from "./device.ts";
import { type ConvFillRead, createDecoder, createGate } from "./weights.ts";

export { createGate } from "./weights.ts";
export { parts } from "./pack.ts";
export type { ConvFillRead } from "./weights.ts";

export type BridgeToken = { id: number; piece: string; margin: number };
type Options = {
	signal?: AbortSignal;
	onToken?: (token: BridgeToken) => void | Promise<void>;
};

// Bind onAnswerStart to v7-iq before the first request. stopAudio must drop
// buffered audio and synchronously stop any scheduled sources, even after EOS.
export function createBridgeTurn(stopAudio: () => void) {
	const control = new AbortController();
	const { signal } = control;
	let requested = false;
	function cancel() {
		if (signal.aborted) return;
		try {
			control.abort();
		} finally {
			stopAudio();
		}
	}
	return {
		signal, cancel, onAnswerStart: cancel,
		async start<T>(run: (signal: AbortSignal) => Promise<T>): Promise<T | undefined> {
			if (requested || signal.aborted) return;
			requested = true;
			try {
				const result = await run(signal);
				signal.throwIfAborted();
				return result;
			} catch (error) {
				cancel();
				throw error;
			}
		},
	};
}

export async function createConvFillBridgeV2(device: GPUDevice, read: ConvFillRead) {
	const gate = await createGate(read);
	const decoder = await createDecoder(read);
	const gpu = await createDecoderGPU(device, read);
	let busy = false, disposed = false;

	// Pass the last 1..24 chronological, post-norm layer-48 states through
	// <|message_model|> (200001). Do not append bridge tokens to Inkling.
	async function generate(states: Float32Array, options: Options = {}) {
		const { signal, onToken } = options;
		function check() {
			signal?.throwIfAborted();
			if (disposed) throw new Error("ConvFill is disposed");
		}
		check();
		if (busy) throw new Error("ConvFill is already decoding");
		busy = true;
		try {
			if (states.length > 24*2304) throw new Error("Too many ConvFill states");
			const h = new Float32Array(states);
			const prediction = gate(h);
			const decode = decoder();
			const ids: number[] = [];
			const margins: number[] = [];
			let text = "", ended = false;
			while (ids.length < tokenLimit) {
				check();
				const { id, margin } = await gpu.predict(h, ids);
				check();
				margins.push(margin);
				if (id === 2) {
					text += decode();
					ended = true;
					break;
				}
				ids.push(id);
				const piece = decode(id);
				text += piece;
				if (onToken) await onToken({ id, piece, margin });
			}
			check();
			return { ...prediction, ids, text: text.trim(), ended, margins };
		} finally {
			busy = false;
		}
	}

	return {
		gate, generate, allocatedBytes: gpu.allocatedBytes,
		dispose() {
			if (!disposed) {
				disposed = true;
				gpu.close();
			}
		},
	};
}
