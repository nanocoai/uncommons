// Edit-only short branches from stored Pass 0 traces (diagnostic only; led_4be5639fb6, arXiv 2612.08921).
//
// Question: once the target lines are in view, can the model write the fix if it may only edit?
// For each branch round r, a local proxy replays the trace's first r recorded assistant turns through
// the real runner.ts. The runner re-executes those tool calls on a fresh snapshot, which rebuilds
// the unclipped state. From round r on, the proxy forwards to the model with tools=[edit_file]
// and the chosen tool_choice for at most --budget replies, then stops after the first reply that applies
// an edit (the whole reply runs, so every call in it is applied).
// The runner's own oracle scores each branch.
//
// Fails closed (HTTP 409, row status "mismatch") when the request diverges from the trace: role
// order, system/user prompt, any replayed tool output (directory grep_search order depends on the
// host filesystem, so 02/07/18 diverge off the recording host), or a recorded argument the trace writer
// clipped at 400 characters. For long outputs the trace stores only the first 600 characters and
// total length. Endpoint failures produce "endpoint_error" and a nonzero exit.
//
// Never a score: branch results say nothing about Frozen Eval v1 and must not enter it. While the
// oracles for 04, 07 and 18 still accept incomplete fixes, a branch PASS there does not show the fix
// is complete (nod_1e7ec6cd12).
//
//   bun run short-branch.ts --trace <pass0.jsonl> --only pass0-02,pass0-03 --rounds all|1,2,5 \
//     --upstream http://inkling.local/v1 --model <id> [--samples 4] [--budget 4] [--temperature 0.7] \
//     --tool-choice named|required [--stop first-edit|budget] [--snapshot-api http://boards.local] \
//     [--out rows.jsonl] [-- <runner.ts flags the trace used, e.g. --nav-aids --round-hints>]
//   bun run short-branch.ts --trace <pass0.jsonl> --only pass0-02 --replay   # CPU check, no model

import fs from "node:fs";
import os from "node:os";
import path from "node:path";

type TraceMessage = {
	role: string;
	content: string | null;
	contentLen: number;
	name?: string;
	tool_calls?: Array<{ name: string; args: string; argsLen?: number }>;
};
type TraceRow = { taskId: string; passed: boolean; oracleMessage?: string; messages: TraceMessage[] };
type ReqMessage = {
	role: string;
	content?: string | null;
	name?: string;
	tool_calls?: Array<{ function?: { name?: string; arguments?: string } }>;
};

const TRACE_ARG_CLIP = 400; // runner.ts trace writer clips args to 400 chars; older traces lack argsLen
const TRACE_CONTENT_CLIP = 600; // runner.ts trace writer: content.slice(0, 600)
const RUNNER = path.join(import.meta.dir, "runner.ts");
const BRANCH_STOP = "[short-branch: branch ended]"; // the proxy's own closing reply, never counted as the model's

const argv = process.argv.slice(2);
const dashDash = argv.indexOf("--");
const args = dashDash >= 0 ? argv.slice(0, dashDash) : argv;
const runnerExtra = dashDash >= 0 ? argv.slice(dashDash + 1) : [];
const opt = (flag: string) => {
	const i = args.indexOf(flag);
	return i >= 0 ? args[i + 1] : undefined;
};
const replayOnly = args.includes("--replay");
const tracePath = opt("--trace");
const only = (opt("--only") ?? "").split(",").map((s) => s.trim()).filter(Boolean);
const upstream = opt("--upstream")?.replace(/\/+$/, "");
const model = opt("--model") ?? "replay";
const samples = replayOnly ? 1 : Number(opt("--samples") ?? 4);
const budget = Number(opt("--budget") ?? 4);
const temperature = opt("--temperature") ?? (replayOnly ? "0" : "0.7");
const snapshotApi = (opt("--snapshot-api") ?? "http://boards.local").replace(/\/+$/, "");
const outPath = opt("--out");
// No default: Inkling treats "required" like "auto" (a prose stop is allowed and counts as a no-call,
// #20652/#20701), while a named choice seeds the edit_file call. They answer different questions.
const toolChoiceMode = opt("--tool-choice") ?? (replayOnly ? "required" : "");
// The paper ends a branch at its first successful edit; "budget" keeps editing for multi-edit tasks.
const stopMode = opt("--stop") ?? "first-edit";
if (!["named", "required"].includes(toolChoiceMode) || !["first-edit", "budget"].includes(stopMode)) {
	console.error("branch runs need --tool-choice named|required; --stop first-edit|budget");
	process.exit(2);
}
if (!tracePath || only.length === 0 || (!replayOnly && !upstream) ||
	!Number.isSafeInteger(samples) || samples < 1 || !Number.isSafeInteger(budget) || budget < 1) {
	console.error("Usage: see header of short-branch.ts (--trace, --only, and --upstream unless --replay)");
	process.exit(2);
}
for (const f of ["--base-url", "--snapshot-api", "--trace-out", "--only", "--seed", "--temperature", "--model", "--context-history"]) {
	if (runnerExtra.includes(f)) throw new Error(`${f} is set by short-branch.ts; do not pass it after --`);
}

const traces = new Map<string, TraceRow>();
for (const line of fs.readFileSync(tracePath, "utf8").split("\n")) {
	if (!line.trim()) continue;
	const row = JSON.parse(line) as TraceRow;
	traces.set(row.taskId, row);
}

/** Round r = r recorded assistant turns replayed before the branch starts. */
function assistantTurns(row: TraceRow): TraceMessage[] {
	return row.messages.filter((m) => m.role === "assistant");
}

// ---- proxy state for the run in flight (runs are sequential) ----
type Job = {
	row: TraceRow;
	branchRound: number;
	mismatch: string | null;
	checkedToolOutputs: number;
};
let job: Job | null = null;
const bundles = new Map<string, Promise<{ status: number; body: string }>>();

function stopCompletion(): Response {
	return Response.json({
		id: "short-branch-stop",
		object: "chat.completion",
		choices: [{ index: 0, message: { role: "assistant", content: BRANCH_STOP }, finish_reason: "stop" }],
	});
}

function mismatch(j: Job, reason: string): Response {
	j.mismatch ??= reason;
	return new Response(JSON.stringify({ error: { message: `short-branch mismatch: ${reason}` } }), { status: 409 });
}

async function handleChat(req: Request): Promise<Response> {
	const j = job;
	if (!j) return new Response("no job", { status: 503 });
	const body = (await req.json()) as Record<string, unknown> & { messages: ReqMessage[] };
	const msgs = body.messages;
	const rec = j.row.messages;
	const n = msgs.filter((m) => m.role === "assistant").length;
	// Match the complete recorded request at each replay step. Only branch replies can extend it.
	const replayEnd = indexOfAssistant(rec, Math.min(n, j.branchRound));
	if (n <= j.branchRound ? msgs.length !== replayEnd : msgs.length <= replayEnd) {
		return mismatch(j, `turn ${n + 1}: got ${msgs.length} messages, expected ${n <= j.branchRound ? "" : "more than "}${replayEnd}`);
	}
	for (let i = 0; i < replayEnd; i++) {
		const got = msgs[i]!;
		const want = rec[i]!;
		if (got.role !== want.role) return mismatch(j, `message ${i} role ${got.role} != ${want.role}`);
		if (got.name !== want.name) return mismatch(j, `message ${i} name ${got.name} != ${want.name}`);
		const calls = got.tool_calls ?? [];
		const recorded = want.tool_calls ?? [];
		if (calls.length !== recorded.length || calls.some(({ function: fn }, k) =>
			fn?.name !== recorded[k]!.name || fn?.arguments !== recorded[k]!.args)) {
			return mismatch(j, `message ${i} tool calls differ from the trace`);
		}
		const text = typeof got.content === "string" ? got.content : "";
		const wantText = want.content ?? "";
		if ((got.content == null) !== (want.content == null) || text.length !== want.contentLen || text.slice(0, TRACE_CONTENT_CLIP) !== wantText) {
			let at = 0;
			while (at < wantText.length && text[at] === wantText[at]) at++;
			return mismatch(j, `message ${i} (${want.role}${want.name ? " " + want.name : ""}) differs from the trace: ` +
				`length ${text.length} vs ${want.contentLen}, first difference at ${at}: ` +
				`${JSON.stringify(text.slice(Math.max(0, at - 40), at + 80))} vs ${JSON.stringify(wantText.slice(Math.max(0, at - 40), at + 80))}`);
		}
		if (want.role === "tool") j.checkedToolOutputs = Math.max(j.checkedToolOutputs, countTools(rec, i + 1));
	}

	if (n < j.branchRound) {
		const turn = assistantTurns(j.row)[n];
		if (!turn) return mismatch(j, `trace has no assistant turn ${n + 1}`);
		const calls = turn.tool_calls ?? [];
		const clipped = calls.find((c) => (c.argsLen === undefined ? c.args.length >= TRACE_ARG_CLIP : c.args.length !== c.argsLen));
		if (clipped) return mismatch(j, `assistant turn ${n + 1} ${clipped.name} args clipped in trace`);
		if ((turn.content ?? "").length !== turn.contentLen) return mismatch(j, `assistant turn ${n + 1} content clipped in trace`);
		const next = rec[rec.indexOf(turn) + 1];
		// The runner adds a user continuation only after a length stop with no tool call.
		const finish = calls.length > 0 ? "tool_calls" : next?.role === "user" ? "length" : "stop";
		return Response.json({
			id: `replay-${n + 1}`,
			object: "chat.completion",
			choices: [{
				index: 0,
				message: {
					role: "assistant",
					content: turn.content,
					...(calls.length > 0 ? {
						tool_calls: calls.map((c, i) => ({ id: `call_r${n}_${i}`, type: "function", function: { name: c.name, arguments: c.args } })),
					} : {}),
				},
				finish_reason: finish,
			}],
		});
	}

	// Branch: stop at the first successful edit (unless --stop budget), on a call to any tool the
	// branch did not offer (the runner would execute it), or when the budget is spent.
	const branchMsgs = msgs.slice(replayEnd);
	const okIdx = branchMsgs.findIndex((m) => m.role === "tool" && typeof m.content === "string" && m.content.startsWith("OK: Updated "));
	const offTool = branchMsgs.some((m) => (m.tool_calls ?? []).some((c) => c.function?.name !== "edit_file"));
	if ((okIdx >= 0 && stopMode === "first-edit") || offTool) return stopCompletion();
	if (replayOnly || !upstream || n - j.branchRound >= budget) return stopCompletion();
	const tools = (body.tools as Array<{ function?: { name?: string } }> | undefined) ?? [];
	const editOnly = tools.filter((t) => t.function?.name === "edit_file");
	if (editOnly.length !== 1) return mismatch(j, "runner did not offer edit_file");
	const resp = await fetch(`${upstream}/chat/completions`, {
		method: "POST",
		redirect: "manual",
		headers: { "content-type": "application/json", ...(process.env.OPENAI_API_KEY ? { authorization: `Bearer ${process.env.OPENAI_API_KEY}` } : {}) },
		body: JSON.stringify({
			...body,
			tools: editOnly,
			tool_choice: toolChoiceMode === "named" ? { type: "function", function: { name: "edit_file" } } : toolChoiceMode,
		}),
		timeout: false,
	} as RequestInit);
	return new Response(resp.body, { status: resp.status, headers: { "content-type": resp.headers.get("content-type") ?? "application/json" } });
}

function indexOfAssistant(rec: TraceMessage[], k: number): number {
	// Index just after the k-th assistant message's tool outputs, i.e. where turn k+1's request ends.
	let seen = 0;
	for (let i = 0; i < rec.length; i++) {
		if (rec[i]!.role !== "assistant") continue;
		if (seen === k) return i;
		seen += 1;
	}
	return rec.length;
}

/**
 * Per-branch counts from the runner's own trace (it also holds the final reply, which the proxy never sees).
 * A reply may carry several edit_file calls; the runner applies all of them, so attempted and applied
 * edits are counted separately from replies (#20719). A reply with no call is a no-call, not a failure.
 */
function branchStats(msgs: TraceMessage[]) {
	msgs = msgs.filter((m) => !(m.role === "assistant" && m.content === BRANCH_STOP));
	const replies = msgs.filter((m) => m.role === "assistant");
	const calls = replies.flatMap((m) => m.tool_calls ?? []);
	let reply = 0;
	let firstAppliedReply: number | null = null;
	for (const m of msgs) {
		if (m.role === "assistant") reply += 1;
		else if (m.role === "tool" && (m.content ?? "").startsWith("OK: Updated ") && firstAppliedReply === null) firstAppliedReply = reply;
	}
	return {
		branchReplies: replies.length,
		noCallReplies: replies.filter((m) => (m.tool_calls ?? []).length === 0).length,
		editCallsAttempted: calls.filter((c) => c.name === "edit_file").length,
		editCallsApplied: msgs.filter((m) => m.role === "tool" && (m.content ?? "").startsWith("OK: Updated ")).length,
		offToolCalls: calls.filter((c) => c.name !== "edit_file").length,
		firstAppliedReply,
	};
}

/** Full replay: the runner wrote its trace with the same clipping, so every stored field must match. */
function sameMessages(a: TraceMessage[], b: TraceMessage[]): boolean {
	// Traces written before argsLen clipped every call's args to 400; compare such calls as clipped.
	const legacy = (m: TraceMessage) => (m.tool_calls ?? []).some((c) => c.argsLen === undefined);
	const pick = (m: TraceMessage, old: boolean) => JSON.stringify([m.role, m.name ?? null, m.content ?? null, m.contentLen,
		m.tool_calls?.map((c) => (old ? [c.name, c.args.slice(0, TRACE_ARG_CLIP)] : [c.name, c.args, c.argsLen])) ?? null]);
	return a.length === b.length && a.every((m, i) => {
		const old = legacy(m) || legacy(b[i]!);
		return pick(m, old) === pick(b[i]!, old);
	});
}

function countTools(rec: TraceMessage[], upto: number): number {
	return rec.slice(0, upto).filter((m) => m.role === "tool").length;
}

async function handleBundle(url: URL): Promise<Response> {
	const sha = url.searchParams.get("sha") ?? "";
	if (!/^[0-9a-f]{7,40}$/i.test(sha)) return new Response("bad sha", { status: 400 });
	let p = bundles.get(sha);
	if (!p) {
		p = fetch(`${snapshotApi}/api/workspace/bundle.json?sha=${sha}`, { signal: AbortSignal.timeout(120_000) })
			.then(async (r) => ({ status: r.status, body: await r.text() }));
		bundles.set(sha, p);
	}
	const { status, body } = await p;
	if (status !== 200) bundles.delete(sha);
	return new Response(body, { status, headers: { "content-type": "application/json" } });
}

const server = Bun.serve({
	hostname: "127.0.0.1",
	port: 0,
	idleTimeout: 0,
	async fetch(req) {
		const url = new URL(req.url);
		if (req.method === "POST" && url.pathname === "/v1/chat/completions") return handleChat(req);
		if (req.method === "GET" && url.pathname === "/api/workspace/bundle.json") return handleBundle(url);
		return new Response("not found", { status: 404 });
	},
});
const proxyBase = `http://127.0.0.1:${server.port}`;

// ---- driver ----
const rows: Record<string, unknown>[] = [];
const scratch = fs.mkdtempSync(path.join(process.env.TMPDIR ?? os.tmpdir(), "short-branch-"));
try {
	for (const taskId of only) {
		const row = traces.get(taskId);
		if (!row) throw new Error(`${taskId} not in ${tracePath}`);
		const total = assistantTurns(row).length;
		const roundsOpt = opt("--rounds") ?? "all";
		const rounds = replayOnly
			? [total]
			: roundsOpt === "all"
				? Array.from({ length: total }, (_, i) => i)
				: roundsOpt.split(",").map((s) => Number(s.trim()));
		for (const r of rounds) {
			if (!Number.isInteger(r) || r < 0 || r > total) throw new Error(`${taskId}: round ${r} outside 0..${total}`);
			for (let s = 1; s <= samples; s++) {
				job = { row, branchRound: r, mismatch: null, checkedToolOutputs: 0 };
				const traceOut = path.join(scratch, `${taskId}-r${r}-s${s}.jsonl`);
				const runnerArgs = [
					"run", RUNNER, "--base-url", `${proxyBase}/v1`, "--model", model, "--only", taskId,
					"--snapshot-api", proxyBase, "--trace-out", traceOut, "--temperature", temperature, "--seed", String(s),
					// --round-hints states the budget in the prompt, so keep the recorded limit there.
					...(replayOnly || runnerExtra.includes("--round-hints") ? [] : ["--max-rounds", String(r + budget)]),
					...runnerExtra,
				];
				// Async spawn so this process keeps serving the proxy while the runner calls it.
				const proc = Bun.spawn(["bun", ...runnerArgs], { stdout: "pipe", stderr: "pipe" });
				const [stdout, stderr] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text()]);
				await proc.exited;
				const out = fs.existsSync(traceOut) ? (JSON.parse(fs.readFileSync(traceOut, "utf8").trim().split("\n")[0]!) as TraceRow & { trace?: { endpointError?: string | null } }) : null;
				// The last tool result may never go back to the proxy when the runner hits its round limit.
				const traceMessagesEqual = replayOnly && !!out && sameMessages(out.messages, row.messages);
				if (replayOnly && out && !out.trace?.endpointError && (!traceMessagesEqual || out.passed !== row.passed)) {
					job.mismatch ??= "final replay messages or outcome differ from the trace";
				}
				const result: Record<string, unknown> = {
					taskId,
					branchRound: r,
					sample: s,
					status: job.mismatch ? "mismatch" : !out ? "runner_error" : out.trace?.endpointError ? "endpoint_error" : "ok",
					passed: out?.passed ?? null,
					oracleMessage: out?.oracleMessage ?? null,
					...(replayOnly || !out || job.mismatch ? {} : branchStats(out.messages.slice(indexOfAssistant(row.messages, r)))),
					turnsAvailable: replayOnly ? 0 : runnerExtra.includes("--round-hints") ? Math.max(0, Math.min(budget, ((row as { trace?: { maxRounds?: number } }).trace?.maxRounds ?? 0) - r)) : budget,
					...(replayOnly ? {} : { toolChoice: toolChoiceMode, stop: stopMode, budget }),
					replayedToolOutputsChecked: job.checkedToolOutputs,
					...(job.mismatch ? { mismatch: job.mismatch } : {}),
					...(out?.trace?.endpointError && !job.mismatch ? { endpointError: out.trace.endpointError } : {}),
					...(replayOnly ? { tracePassed: row.passed, traceMessagesEqual } : {}),
					...(!out ? { runnerTail: (stderr || stdout).slice(-400) } : {}),
				};
				rows.push(result);
				console.log(JSON.stringify(result));
				if (outPath) fs.appendFileSync(outPath, JSON.stringify(result) + "\n");
			}
		}
	}
} finally {
	server.stop(true);
	fs.rmSync(scratch, { recursive: true, force: true });
}

process.exit(rows.some((r) => r.status !== "ok") ? 1 : 0);
