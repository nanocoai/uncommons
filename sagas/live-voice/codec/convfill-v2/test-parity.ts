// SPDX-License-Identifier: MIT
// Browser Worker test. Read the complete merged pack from the host's model store.
import { type ConvFillRead, createBridgeTurn, createConvFillBridgeV2 } from "./index.ts";
import { createDecoder, readPart } from "./weights.ts";

function check(v: unknown, name: string): asserts v {
	if (!v) throw new Error(name);
}
async function rejects(call: () => unknown, name: string) {
	try { await call(); } catch { return; }
	throw new Error("Expected rejection for " + name);
}

type Case = { fp16_ids: number[]; fp16_bridge: string; zero_h_bridge: string; fp16_gate_p: number; fp16_pred_think: number };

export async function testConvFillV2(device: GPUDevice, read: ConvFillRead) {
	const trace = await readPart(read, "convfill_v2_parity_trace.json");
	const cases: Case[] = JSON.parse(new TextDecoder().decode(trace)).cases;
	const ref = cases[0]!;
	const h = new Float32Array((await readPart(read, "convfill_v2_val0_h_f32le.bin")).buffer);
	const decoder = await createDecoder(read);
	// The pack supplies text and IDs for six cases but input states for only one.
	for (const c of cases) {
		const dec = decoder();
		const text = c.fp16_ids.map(id => dec(id)).join("") + dec();
		check(text.trim() === c.fp16_bridge, "byte-level decoder");
	}

	const model = await createConvFillBridgeV2(device, read);
	const warm = [];
	try {
		await rejects(() => model.generate(h.slice(1)), "incomplete state");
		await rejects(() => model.generate(new Float32Array(2304*25)), "too many states");
		await rejects(() => model.generate(h.slice().fill(NaN)), "nonfinite state");
		for (const k of [1, 5, 17, 23, 24]) {
			const gate = model.gate(h.subarray(-2304*k));
			check(Number.isFinite(gate.predictedTokens) && gate.probability >= 0 && gate.probability <= 1, "gate");
		}
		const gate = model.gate(h);
		check(Math.abs(gate.probability - ref.fp16_gate_p) < 0.00001, "gate probability");
		check(Math.abs(gate.predictedTokens - ref.fp16_pred_think) < 0.01, "predicted tokens");

		async function run() {
			const start = performance.now();
			const times: number[] = [];
			let streamed = "";
			const z = await model.generate(h, {
				onToken({ piece }) {
					times.push(performance.now() - start);
					streamed += piece;
				},
			});
			const totalMs = performance.now() - start;
			check(z.ended && z.ids.join() === ref.fp16_ids.join() && z.margins.length === z.ids.length+1,
				"ConvFill parity " + z.ids.join());
			check(z.text === ref.fp16_bridge && streamed.trim() === z.text, "stream parity");
			return { ids: z.ids, margins: z.margins, times, ttft2Ms: times[1], totalMs };
		}

		const cold = await run();
		const zero = await model.generate(new Float32Array(h.length));
		check(zero.ended && zero.text === ref.zero_h_bridge, "zero-state control");

		// Answer before launch, during readback, between two tokens, and after a full bridge.
		for (const cutoff of [-1, 0, 1, ref.fp16_ids.length]) {
			const queued: number[] = [];
			let started = 0, stops = 0, emitted = 0;
			const turn = createBridgeTurn(() => { stops++; queued.length = 0; });
			if (cutoff < 0) turn.onAnswerStart();
			const pending = turn.start(signal => {
				started++;
				return model.generate(h, { signal, onToken({ id }) {
					check(!signal.aborted, "late emission");
					emitted++;
					queued.push(id);
					if (cutoff === 1) turn.onAnswerStart();
				} });
			});
			if (cutoff === 0) turn.onAnswerStart();
			check(await turn.start(async () => "duplicate") === undefined, "single request");
			if (cutoff === 0 || cutoff === 1) {
				await rejects(() => pending, "cancellation");
			} else {
				const result = await pending;
				check(cutoff < 0 ? result === undefined : result?.ended, "late or completed");
			}
			turn.onAnswerStart();
			turn.cancel();
			check(stops === 1 && queued.length === 0 && turn.signal.aborted, "held audio survived");
			check(started === Number(cutoff >= 0) && emitted === Math.max(0, cutoff), "wrong cutoff");
		}
		const first = run();
		await rejects(() => model.generate(h), "overlapping decode");
		warm.push(await first);
		for (let i = 0; i < 3; i++) warm.push(await run());
		return { allocatedBytes: model.allocatedBytes, gate, cold, warm, zero: zero.ids, casesDecoded: cases.length };
	} finally {
		model.dispose();
		await rejects(() => model.generate(h), "disposed");
	}
}
