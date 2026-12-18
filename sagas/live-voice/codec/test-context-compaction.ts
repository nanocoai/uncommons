// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { createPublicCompactor, type CompactionPort, type PublicDelta } from "./context-compaction.ts";

function gate() {
	let open!: () => void;
	const wait = new Promise<void>(resolve => { open = resolve; });
	return { wait, open };
}

// The prefix is a test stand-in for an independently rebuilt summary.
// Heard samples have a distinct clock and do not advance a token position.
class Context {
	constructor(public rows: number[], public played: number[] = []) {}
	get currentPosition() { return this.rows.length; }
	append(delta: PublicDelta) {
		switch (delta.kind) {
			case "token": this.rows.push(delta.token); break;
			case "audio": this.rows.push(delta.row[0]!); break;
			case "heard": this.played.push(delta.start, delta.end); break;
		}
	}
}
const digest = (s: Context) => JSON.stringify([s.rows, s.played]);
const token = (token: number): PublicDelta => ({ kind: "token", token });
const audio = (start: number, end: number, id: number): PublicDelta =>
	({ kind: "audio", start, end, row: new Float32Array(2304).fill(id) });
const heard = (start: number, end: number): PublicDelta => ({ kind: "heard", start, end });

function fixture(change: Partial<CompactionPort<Context>> = {}) {
	const initial = new Context([1, 2, 3, 4]);
	const releases: Context[] = [];
	const main = createPublicCompactor(initial, {
		async build(cut) { assert(Object.isFrozen(cut)); return new Context([4]); },
		async replay(target, entry) { target.append(entry); },
		async digest(target) { return digest(target); },
		release(state) { assert(!releases.includes(state)); releases.push(state); },
		...change,
	});
	function append(d: PublicDelta) {
		main.main.append(d);
		main.commit(d);
	}
	return { main, append, releases, initial };
}

async function busyCall() {
	const first = gate(), second = gate(), third = gate(), hashing = gate();
	const seen: string[] = [];
	let replays = 0, digests = 0;
	const { main, append, initial, releases } = fixture({
		async build(cut) {
			assert.equal(cut.mainPos, 4);
			await first.wait;
			return new Context([4]);
		},
		async replay(state, entry) {
			assert(!("private" in entry));
			seen.push(entry.kind);
			if (!replays++) await second.wait;
			state.append(entry);
		},
		async digest(state) { if (!digests++) { hashing.open(); await third.wait; } return digest(state); },
	});
	const pending = main.start();
	assert.equal(await main.start(), false);
	assert.equal(await main.catchUp(), undefined);
	main.receive(1920);
	const row = audio(0, 1920, 5);
	append(Object.assign(row, { private: "never replay this metadata" }));
	if (row.kind === "audio") row.row.fill(99);
	first.open();
	assert(await pending);
	const round1 = main.catchUp();
	assert.equal(await main.catchUp(), undefined);
	append(token(6));
	append(heard(100, 292));
	second.open();
	assert.equal(await round1, undefined);
	const round2 = main.catchUp();
	// Run the digest only after both entries have been replayed.
	await hashing.wait;
	append(heard(292, 800));
	third.open();
	assert.equal(await round2, undefined);
	const ticket = await main.catchUp();
	assert(ticket && Object.isFrozen(ticket));
	assert(!main.swap({ ...ticket }));
	assert(!main.swap({ ...ticket, unaccountedAudioDeltas: 1 }));
	const releaseFork = main.hold(), finishAudio = main.hold();
	assert(!main.swap(ticket));
	releaseFork(); releaseFork();
	assert(!main.swap(ticket));
	finishAudio();
	const oldPos = main.cursor().mainPos;
	append(heard(800, 805));
	assert.equal(main.cursor().mainPos, oldPos);
	assert(!main.swap(ticket));
	const ticket2 = await main.catchUp();
	assert(ticket2);
	main.receive(3840);
	assert(!main.swap(ticket2));
	assert.equal(await main.catchUp(), undefined);
	append(audio(1920, 3840, 7));
	assert(!main.swap(ticket2));
	const ticket3 = await main.catchUp();
	assert(ticket3);
	assert.equal(ticket3.compactedDigest, digest(new Context([4, 5, 6, 7], [100, 292, 292, 800, 800, 805])));
	assert.deepEqual(seen, ["audio", "token", "heard", "heard", "heard", "audio"]);
	assert.equal(main.main, initial);
	assert.deepEqual(main.main.rows, [1, 2, 3, 4, 5, 6, 7]);
	assert(main.swap(ticket3));
	assert(!main.swap(ticket3));
	assert.equal(digest(main.main), ticket3.compactedDigest);
	assert.deepEqual(main.cursor(), {
		mainPos: 4, epochId: 0, compactionGeneration: 1, revision: 6, heardThrough: 805,
		receivedAudioSample: 3840, processedAudioSample: 3840,
	});
	assert.deepEqual(releases, [initial]);
	assert(!main.active);
	append(token(8));
	assert.deepEqual(main.main.rows, [4, 5, 6, 7, 8]);
	main.close(); main.close();
	assert.equal(releases.length, 2);
	assert.throws(() => main.main);
}

async function stale() {
	for (const during of ["build", "replay", "digest"]) {
		for (const stop of ["cancel", "interrupt", "close"] as const) {
			const pause = gate(), reached = gate();
			const candidate = new Context([1, 3]);
			let aborted = false;
			const { main, append, releases, initial } = fixture({
				async build(_, signal) {
					signal.addEventListener("abort", () => { aborted = true; });
					if (during === "build") { reached.open(); await pause.wait; }
					return candidate;
				},
				async replay(s, x) {
					if (during === "replay") { reached.open(); await pause.wait; }
					s.append(x);
				},
				async digest(s) { reached.open(); await pause.wait; return digest(s); },
			});
			const outcome = (async () => {
				if (!await main.start()) return;
				append(token(9));
				return main.catchUp();
			})();
			await reached.wait;
			main[stop]();
			assert(aborted);
			assert(!releases.includes(candidate));
			pause.open();
			assert.equal(await outcome, undefined);
			assert(releases.includes(candidate));
			if (stop !== "close") {
				assert.equal(main.main, initial);
				assert.equal(main.cursor().epochId, Number(stop === "interrupt"));
			}
			main.close();
			assert.equal(releases.length, 2);
		}
	}
	// A late completion cannot discard a newer job or free its main.
	const wait = gate(), late = new Context([1]), next = new Context([2]);
	let calls = 0;
	const { main, releases } = fixture({
		async build() { if (calls++) return next; await wait.wait; return late; },
	});
	const old = main.start();
	main.interrupt();
	assert(await main.start());
	const current = await main.catchUp();
	assert(current && main.swap(current));
	wait.open();
	assert(!await old);
	assert.equal(main.main, next);
	assert(releases.includes(late) && !releases.includes(next));
	main.close();
}

async function failures() {
	for (const fault of ["start", "size", "replay", "position", "digest", "blank", "drift"]) {
		const { main, append, releases, initial } = fixture({
			async build() {
				if (fault === "start") throw Error("build");
				return new Context(fault === "size" ? [1, 2, 3, 4] : [4]);
			},
			async replay(s, x) {
				if (fault === "replay") throw Error("replay");
				if (fault !== "position") s.append(x);
			},
			async digest(s) {
				if (fault === "digest") throw Error("digest");
				if (fault === "drift") s.rows.push(5);
				return fault === "blank" ? " " : digest(s);
			},
		});
		await assert.rejects(async () => {
			assert(await main.start());
			append(token(8));
			await main.catchUp();
		});
		assert(!main.active);
		assert.equal(main.main, initial);
		assert.equal(releases.length, fault === "start" ? 0 : 1);
		append(token(9));
		main.close();
	}
	const { main, releases, initial } = fixture({ async build(): Promise<Context> { return initial; } });
	await assert.rejects(main.start(), /Reused/);
	assert.equal(releases.length, 0);
	assert.equal(main.main, initial);
	const done = main.hold();
	assert(!await main.start());
	done();
	main.receive(100);
	assert(!await main.start());
	assert.throws(() => main.receive(99));
	assert.throws(() => main.commit(token(1)));
	initial.rows.push(5);
	assert.throws(() => main.commit({ kind: "raw_think" } as unknown as PublicDelta));
	assert.throws(() => main.commit({ kind: "raw_tool_json" } as unknown as PublicDelta));
	assert.throws(() => main.commit(audio(1, 100, 2)));
	assert.throws(() => main.commit(audio(0, 101, 2)));
	assert.throws(() => main.commit(audio(0, 100, NaN)));
	main.commit(audio(0, 100, 2));
	main.commit(heard(0, 32));
	assert.throws(() => main.commit(heard(31, 64)));
	assert.throws(() => main.commit(heard(32, 32)));
	assert.equal(main.cursor().revision, 2);
	main.close();
}

await busyCall();
await stale();
await failures();
console.log("Public voice compaction checks passed");
