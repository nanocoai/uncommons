// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors

import type { V7ReplySpeakerLike } from "./v7-iq-stream.ts";

/** One turn. The sink owns each committed state. It may schedule audio while
 * another token is being decoded. Await each emission, settle all work before
 * finish returns, and discard queued work on abort. */
export interface LatentReplySink {
	commit(state: Float32Array): void | Promise<void>;
	finish(budget: number): void | Promise<void>;
}

/** Opt-in V7.1 speaker. Only committed answer states cross into the sink.
 * The host owns the audio queue. On engine failure or disposal, call reset()
 * as well as clearing playout, since the driver can exit between callbacks. */
export function createLatentReply(
	begin: (emit: (audio: Float32Array, stepMs: number) => Promise<void>, signal: AbortSignal) => LatentReplySink,
): V7ReplySpeakerLike {
	let active: AbortController | undefined;

	function reset() {
		const prior = active;
		active = undefined;
		prior?.abort();
	}

	return {
		reset,
		open(decode, _spell, check, send) {
			reset();
			const turn = active = new AbortController();
			let sink: LatentReplySink | undefined;
			let pending: Float32Array | undefined;
			let count = -1;
			let busy = false, emitting = false, draining = false;

			function fail(error: unknown): never {
				pending = undefined;
				if (active === turn) reset();
				throw error;
			}

			function guard(ok = true) {
				if (active !== turn) throw new Error("Expired latent reply");
				try { check(); } catch (error) { fail(error); }
				if (!ok || active !== turn) fail(new Error("Invalid latent reply sequence"));
			}

			async function emit(audio: Float32Array, stepMs: number) {
				guard(count > 0 && !emitting && Number.isFinite(stepMs) && stepMs >= 0);
				if (!(audio instanceof Float32Array) || !audio.length || !audio.every(Number.isFinite)) {
					fail(new TypeError("Invalid reply audio"));
				}
				emitting = true;
				try {
					await send(audio, "", stepMs, draining);
					guard();
				} catch (error) { fail(error); }
				finally { emitting = false; }
			}

			return {
				stageLabel: "Speaking from answer states…",
				onFinalTap(state) {
					guard(!pending && !busy && (count === -1 || !!sink));
					if (!(state instanceof Float32Array) || state.length !== 2304 || !state.every(Number.isFinite)) {
						fail(new TypeError("Expected a finite 2304-value final state"));
					}
					// The engine may overwrite its readback view before push.
					pending = new Float32Array(state);
				},
				requireState(token) {
					// The switch predicts the first token. It has consumed no answer.
					guard(token === 0 && count === -1 && !!pending);
					pending = undefined;
					count = 0;
				},
				async start() {
					guard(count === 0 && !sink && !busy);
					busy = true;
					try {
						sink = begin(emit, turn.signal);
						guard();
					} catch (error) { fail(error); }
					finally { busy = false; }
				},
				async push(id, token) {
					guard(!busy && token === count + 1);
					if (!sink || !pending) fail(new Error("Missing committed answer state"));
					const state = pending;
					pending = undefined;
					busy = true;
					try {
						const delta = decode.push(id);
						guard();
						count++;
						await sink.commit(state);
						guard();
						return delta;
					} catch (error) { return fail(error); }
					finally { busy = false; }
				},
				async finish(token, budget) {
					guard(count > 0 && count === token && !busy && !pending && Number.isSafeInteger(budget) && budget >= 0);
					busy = draining = true;
					try {
						const tail = decode.flush();
						guard();
						await sink!.finish(budget);
						guard(!emitting);
						active = undefined;
						return tail;
					} catch (error) { return fail(error); }
				},
			};
		},
	};
}
