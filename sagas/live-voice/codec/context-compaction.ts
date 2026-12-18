// SPDX-License-Identifier: MIT
// The call owns its public journal. Retain only the suffix arriving while a
// disjoint compacted state is being built. No inference or summarization policy.
export interface PublicCursor {
	readonly epochId: number;
	readonly compactionGeneration: number;
	readonly revision: number;
	readonly mainPos: number;
	readonly receivedAudioSample: number;
	readonly processedAudioSample: number;
	readonly heardThrough: number;
}

/** Exclusive sample ends on the call's monotone clock. Hearing part of a
 * packet changes the journal even when it adds no token to the model. */
export type PublicDelta =
	| { readonly kind: "token"; readonly token: number }
	| { readonly kind: "audio"; readonly start: number; readonly end: number; readonly row: Float32Array }
	| { readonly kind: "heard"; readonly start: number; readonly end: number };

export interface AtomicCompactionSwapSpec {
	readonly expectedMainPos: number;
	readonly expectedCompactionGeneration: number;
	readonly expectedReceivedAudioSample: number;
	readonly unaccountedAudioDeltas: number;
	readonly compactedMainPos: number;
	readonly compactedDigest: string;
}

interface State { readonly currentPosition: number }

export interface CompactionPort<S extends State> {
	/** Freeze the public prefix at this cut before yielding. Return a fresh
	 * owned context, never a checkpoint that aliases writable main rows. */
	build(cut: PublicCursor, signal: AbortSignal): Promise<S>;
	replay(target: S, delta: PublicDelta, signal: AbortSignal): Promise<void>;
	digest(target: S, signal: AbortSignal): Promise<string>;
	/** Synchronous, non-throwing. Release only this context, never shared weights. */
	release(context: S): void;
}

function index(value: number) {
	if (!Number.isSafeInteger(value) || value < 0) throw new RangeError("Invalid voice cursor");
	return value;
}

type Job<S> = {
	stop: AbortController;
	queue: PublicDelta[];
	state?: S;
	busy: boolean;
	ticket?: AtomicCompactionSwapSpec;
};

/** Single writer. Pass only committed public tokens, caller rows and actual
 * playback receipts. Never pass speculative tokens, private work or tool JSON.
 * Owns main until close. Get main anew after a successful swap.
 *
 * Bracket every unfinished model write, live fork and outstanding audio output
 * with hold(). Release only after commit, discard or final playback receipt.
 * Use a new controller when restarting sample counters for a new call.
 */
export function createPublicCompactor<S extends State>(initial: S, port: CompactionPort<S>) {
	let main = initial;
	let pos = index(main.currentPosition);
	let epochId = 0, generation = 0, revision = 0, holds = 0;
	let received = 0, processed = 0, heard = 0;
	let closed = false, job: Job<S> | undefined;
	const owned = new WeakSet<S>([main]);

	function check() {
		if (closed) throw new Error("Closed public history");
	}

	function cursor(): PublicCursor {
		check();
		return Object.freeze({ epochId, compactionGeneration: generation, revision, mainPos: pos,
			receivedAudioSample: received, processedAudioSample: processed, heardThrough: heard });
	}

	function hold() {
		check();
		holds++;
		let active = true;
		return () => {
			if (!active) return;
			active = false;
			holds--;
		};
	}

	function receive(end: number) {
		check();
		if (index(end) <= received) throw new RangeError("Nonmonotone input");
		received = end;
	}

	// Reconstruct the tagged value. Do not retain metadata, mutable input
	// views or a backing buffer shared with private model output.
	function commit(delta: PublicDelta) {
		check();
		let entry: PublicDelta;
		const next = index(pos + (delta.kind === "heard" ? 0 : 1));
		if (main.currentPosition !== next) throw new Error("Unaccounted model position");
		switch (delta.kind) {
			case "token":
				entry = { kind: "token", token: index(delta.token) };
				break;
			case "audio": {
				const { start, end, row } = delta;
				if (start !== processed || index(end) <= start || end > received ||
					!(row instanceof Float32Array) || row.length !== 2304 || !row.every(Number.isFinite))
					throw new RangeError("Invalid committed audio");
				entry = { kind: "audio", start, end, row: job ? new Float32Array(row) : row };
				processed = end;
				break;
			}
			case "heard": {
				const { start, end } = delta;
				if (index(start) < heard || index(end) <= start) throw new RangeError("Invalid playback receipt");
				entry = { kind: "heard", start, end };
				heard = end;
				break;
			}
			default:
				throw new TypeError("Expected a public event");
		}
		pos = next;
		revision++;
		if (job) {
			job.ticket = undefined;
			job.queue.push(entry);
		}
	}

	function drop(task: Job<S>) {
		const state = task.state;
		task.state = undefined;
		if (state) port.release(state);
	}

	function cancel() {
		const prior = job;
		if (!prior) return;
		job = undefined;
		prior.queue.length = 0;
		prior.stop.abort();
		// A GPU operation can finish after abort. Its finally block owns disposal.
		if (!prior.busy) drop(prior);
	}

	async function run<T>(task: Job<S>, action: (signal: AbortSignal) => Promise<T>) {
		task.busy = true;
		try {
			return await action(task.stop.signal);
		} catch (error) {
			if (job === task) cancel();
			throw error;
		} finally {
			task.busy = false;
			if (job !== task) drop(task);
		}
	}

	/** A builder gets a stable prefix. Input may still arrive after the cut. */
	async function start() {
		check();
		if (job || holds || main.currentPosition !== pos || processed !== received) return false;
		const cut = cursor();
		const task: Job<S> = { busy: false, queue: [], stop: new AbortController() };
		job = task;
		return run(task, async signal => {
			const candidate = await port.build(cut, signal);
			if (owned.has(candidate)) throw new Error("Reused voice context");
			owned.add(candidate);
			task.state = candidate;
			if (job !== task) return false;
			if (index(candidate.currentPosition) >= cut.mainPos) throw new Error("Prefix did not shrink");
			return true;
		});
	}

	function quiet(task: Job<S>) {
		return job === task && !holds && !task.queue.length && processed === received && main.currentPosition === pos;
	}

	/** Replay one finite batch. New arrivals go to the next round. Undefined
	 * means no ticket, including while a write, capture or digest is pending. */
	async function catchUp(): Promise<AtomicCompactionSwapSpec | undefined> {
		check();
		const task = job, target = task?.state;
		if (!task || task.busy || !target) return;
		task.ticket = undefined;
		const batch = task.queue;
		task.queue = [];
		return run(task, async signal => {
			let at = index(target.currentPosition);
			for (const delta of batch) {
				const next = at + (delta.kind === "heard" ? 0 : 1);
				await port.replay(target, delta, signal);
				if (job !== task) return;
				if (target.currentPosition !== next) throw new Error("Incorrect replay length");
				at = next;
			}
			if (!quiet(task)) return;
			const digest = await port.digest(target, signal);
			if (!quiet(task)) return;
			if (typeof digest !== "string" || !digest.trim() || target.currentPosition !== at)
				throw new Error("Invalid compacted state");
			task.ticket = Object.freeze({
				expectedMainPos: pos, expectedCompactionGeneration: generation,
				expectedReceivedAudioSample: received, unaccountedAudioDeltas: 0,
				compactedMainPos: at, compactedDigest: digest,
			});
			return task.ticket;
		});
	}

	/** Use only a ticket issued by this call. No await between test and swap. */
	function swap(spec: AtomicCompactionSwapSpec) {
		check();
		const task = job;
		if (!spec || !task?.state || task.busy || task.ticket !== spec || !quiet(task) ||
			spec.expectedMainPos !== pos || spec.expectedCompactionGeneration !== generation ||
			spec.expectedReceivedAudioSample !== received || spec.unaccountedAudioDeltas !== 0 ||
			spec.compactedMainPos !== task.state.currentPosition) return false;
		const old = main;
		main = task.state;
		pos = spec.compactedMainPos;
		generation++;
		job = undefined;
		port.release(old);
		return true;
	}

	function interrupt() {
		check();
		epochId++;
		cancel();
	}

	function close() {
		if (closed) return;
		closed = true;
		try { cancel(); } finally { port.release(main); }
	}

	return { get main() { check(); return main; }, get active() { return !!job; }, cursor, hold, receive, commit, start, catchUp,
		swap, cancel, interrupt, close };
}
