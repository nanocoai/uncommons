// SPDX-License-Identifier: MIT
import type { InklingRealEngine } from "../../../inference/runtime/inkling-real-engine.ts";

type Engine = Pick<InklingRealEngine,
	"config" | "currentPosition" | "captureState" | "restoreState" | "forwardToken" | "predictSpeechSuffix">;

/**
 * Finish 1–4 listener rows and three known markers. Own the idle engine for this
 * entire call. The caller decides whether to try batching. Publish only the
 * returned prediction. Group capability errors are recoverable after restore.
 */
export async function predictShortSpeech(
	engine: Engine, input: Float32Array, markers: readonly number[],
	opts: { batchShortTail?: boolean; signal?: AbortSignal; readLogits?: boolean } = {},
) {
	const { signal, batchShortTail, readLogits } = opts;
	signal?.throwIfAborted();
	const { hiddenSize: h, unpaddedVocabSize: vocab } = engine.config;
	const n = input.length / h;
	if (!(input instanceof Float32Array) || !Number.isInteger(n) || n < 1 || n > 4 ||
		!Array.isArray(markers) || markers.length !== 3) {
		throw new RangeError("Expected one to four listener rows and three role IDs");
	}
	const rows = new Float32Array(input);
	const ids = [...markers];
	if (!rows.every(Number.isFinite) || ids.some(id => !Number.isInteger(id) || id < 0 || id >= vocab)) {
		throw new RangeError("Invalid listener value or marker ID");
	}
	const root = engine.captureState();
	try {
		await root.ready;
		signal?.throwIfAborted();
		try {
			if (batchShortTail === true) {
				try {
					const result = await engine.predictSpeechSuffix(rows, ids, { signal, readLogits, batchShortTail });
					signal?.throwIfAborted();
					if (engine.currentPosition !== root.position + n + 3) throw Error("Incomplete speech group");
					return { ...result, execution: "grouped" as const };
				} catch (error) {
					signal?.throwIfAborted();
					if (!(error instanceof RangeError)) throw error;
					engine.restoreState(root);
				}
			}
			// Keep serial control and fallback identical, including marker diagnostics.
			const inspected = readLogits ? [] as { nextToken: number; hidden: Float32Array; logits: Float32Array }[] : undefined;
			let nextToken = -1;
			for (let i = 0; i < n + 3; i++) {
				signal?.throwIfAborted();
				const x = i < n ? rows.subarray(i * h, (i + 1) * h) : ids[i - n]!;
				const inspect = !!inspected && i >= n;
				let hidden: Float32Array | undefined;
				const result = await engine.forwardToken(x, {
					signal, captureTaps: false, readLogits: inspect,
					onFinalTap: inspect ? value => { hidden = value.slice(); } : undefined,
				});
				nextToken = result.nextToken;
				if (inspect) {
					if (!hidden || !result.logits) throw Error("Missing serial speech diagnostics");
					inspected!.push({ nextToken, hidden, logits: result.logits.slice() });
				}
			}
			signal?.throwIfAborted();
			if (engine.currentPosition !== root.position + n + 3) throw Error("Incomplete serial speech tail");
			return { nextToken, inspected, execution: batchShortTail === true ? "fallback" as const : "serial" as const };
		} catch (error) {
			engine.restoreState(root);
			throw error;
		}
	} finally {
		root.destroy();
	}
}
