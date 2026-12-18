// SPDX-License-Identifier: MIT
import type { V7ReplySpeakerLike } from "../v7-iq-stream.ts";
import type { BridgeToken, createConvFillBridgeV2 } from "./index.ts";

type Options = {
	signal: AbortSignal;
	drainBudget: number;
	spell: (digits: string) => string;
	onToken?: (token: BridgeToken) => void;
	onBlock: (pcm: Float32Array) => void;
};

// Use a dedicated speaker. The lead-in has one real Inkling state at its
// boundary and no Inkling states for SmolLM tokens. Keep that state throughout.
// Feed the streaming pieces as they arrive. Release only after natural EOS.
export async function speakBridge(
	model: Pick<Awaited<ReturnType<typeof createConvFillBridgeV2>>, "generate">,
	voice: V7ReplySpeakerLike,
	states: Float32Array, opts: Options,
) {
	const check = () => opts.signal.throwIfAborted();
	check();
	if (!Number.isSafeInteger(opts.drainBudget) || opts.drainBudget < 0 || states.length > 24*2304) {
		throw new Error("Invalid ConvFill speech input");
	}
	const h = new Float32Array(states);
	let part = "";
	const queue: Float32Array[] = [];
	const speech = voice.open(
		{ push: () => part, flush: () => "" }, opts.spell, check,
		async (pcm, _text, _ms, draining) => {
			check();
			queue.push(pcm);
			if (draining) {
				for (const block of queue) {
					check();
					opts.onBlock(block);
				}
				queue.length = 0;
			}
		},
	);
	let started = false;
	const result = await model.generate(h, {
		signal: opts.signal,
		async onToken(token) {
			opts.onToken?.(token);
			check();
			if (!started) {
				voice.reset();
				started = true;
				speech.onFinalTap?.(h.slice(-2304));
				await speech.start();
			}
			part = token.piece;
			await speech.push(token.id, 0);
		},
	});
	check();
	if (started && result.ended && result.text) await speech.finish(0, opts.drainBudget);
	check();
	return result;
}
