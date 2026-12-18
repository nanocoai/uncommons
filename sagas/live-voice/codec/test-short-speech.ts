// SPDX-License-Identifier: MIT
import type { InklingRealEngine } from "../../../inference/runtime/inkling-real-engine.ts";
import { predictShortSpeech } from "./short-speech.ts";

function equal(label: string, x: Float32Array, y: Float32Array) {
	const bits = (v: Float32Array) => new Uint32Array(v.buffer, v.byteOffset, v.length);
	const a = bits(x), b = bits(y);
	if (a.length !== b.length) throw Error(label + " shape");
	for (let i = 0; i < a.length; i++) {
		if (a[i] !== b[i] || !Number.isFinite(x[i])) throw Error(label + " at " + i);
	}
}

/** Browser regression. Start at a warm, idle prefix with four listener rows. */
export async function testShortSpeech(engine: InklingRealEngine, input: Float32Array, signal?: AbortSignal) {
	const h = engine.config.hiddenSize;
	if (input.length !== 4 * h) throw RangeError("Expected four listener rows");
	const markers = [200010, 200001, 200004];
	const start = engine.captureState();
	try {
		await start.ready;
		for (let n = 1; n <= 4; n++) {
			const x = input.slice(0, n * h);
			engine.restoreState(start);
			let blocked = false;
			try { await engine.predictSpeechSuffix(x, markers, { signal }); }
			catch (error) { if (!(error instanceof RangeError)) throw error; blocked = true; }
			if (!blocked || engine.currentPosition !== start.position) throw Error("Short groups must be opt-in");
			const run = async (batchShortTail: boolean) => {
				engine.restoreState(start);
				const rows = x.slice(), ids = markers.slice();
				const pending = predictShortSpeech(engine, rows, ids, { signal, readLogits: true, batchShortTail });
				rows.fill(NaN);
				ids.fill(-1);
				const result = await pending;
				if (result.execution !== (batchShortTail ? "grouped" : "serial") ||
					engine.currentPosition !== start.position + n + 3 || result.inspected?.length !== 3) {
					throw Error("Unexpected short speech execution");
				}
				const next = await engine.forwardToken(result.nextToken, { signal, readLogits: true, captureTaps: false });
				if (!next.logits) throw Error("Missing continuation");
				return { markers: result.inspected, nextToken: result.nextToken, logits: next.logits.slice() };
			};
			const a = await run(false), b = await run(true);
			for (let i = 0; i < 3; i++) {
				const p = a.markers[i]!, q = b.markers[i]!;
				if (p.nextToken !== q.nextToken) throw Error("Different marker prediction");
				equal("hidden", p.hidden, q.hidden);
				equal("logits", p.logits, q.logits);
			}
			if (a.nextToken !== b.nextToken) throw Error("Different first token");
			equal("continuation", a.logits, b.logits);
		}
	} finally {
		try { if (start.valid) engine.restoreState(start); }
		finally { start.destroy(); }
	}
}
