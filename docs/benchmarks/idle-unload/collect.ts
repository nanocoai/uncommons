// SPDX-License-Identifier: MIT
import { execFileSync, spawnSync } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

const args = process.argv.slice(2);
const mode = args[0];
const flag = (name: string, fallback: string) => {
  const i = args.indexOf(name);
  const v = i >= 0 ? args[i + 1] : undefined;
  return v !== undefined && !v.startsWith("--") ? v : fallback;
};

const INKLING_BASE = (process.env.INKLING_BASE_URL ?? "http://inkling.local").replace(/\/$/, "");
const STATUS_URL = `${INKLING_BASE}/v1/status`;
const CHAT_URL = `${INKLING_BASE}/v1/chat/completions`;
const tabQueryFor = (tabId: string) => (tabId ? `?tab=${encodeURIComponent(tabId)}` : "");
const CHECKER_DIR = path.join(import.meta.dir, "checkers");
const CHECKERS = ["check_idle_base", "check_idle_activity", "check_idle_shared", "check_idle_timers"] as const;
const STAGES = ["armed", "poll", "unloaded", "quiet"] as const;
const QUIET_MARGIN_MS = 1200;

type Stage = (typeof STAGES)[number];
type Lifecycle = Record<string, any> & {
	sampleAt?: number;
	sampledAt: number;
	ownsModel: boolean;
	localRuntimeLoaded: boolean;
	idleUnloadCount: number;
	unloadCount: number;
	idleDeadlineAt: number | null;
	idleRemainingMs: number | null;
	lastUnloadAt: number | null;
	lastUnloadReason: string | null;
	activeModelTimerCount: number;
};
type ChatOutcome = {
	http: number;
	completedAt: number;
	runtimeInstanceId: string | null;
	counterResetEpoch: number | null;
	ownsModel: boolean;
};
type Instruction = { stage: "chat" | "armed" | "poll" | "wait-unload" | "unloaded" | "quiet" | "done"; target?: number };

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const log = (msg: string) => console.log(`[${new Date().toISOString()}] ${msg}`);

function pythonCmd(): string[] {
	if (process.env.PYTHON) return [process.env.PYTHON];
	if (Bun.which("python3")) return ["python3"];
	if (Bun.which("uv")) return ["uv", "run", "--no-project", "--offline", "python"];
	throw new Error("no python3 or uv found; set PYTHON to a Python 3 interpreter");
}

function runChecker(checker: string, args: string[]) {
	const [cmd, ...prefix] = pythonCmd();
	return spawnSync(cmd, [...prefix, "-B", path.join(CHECKER_DIR, `${checker}.py`), ...args], {
		encoding: "utf8",
		maxBuffer: 16 * 1024 * 1024,
		env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
	});
}

async function status(tabQuery = "", signal?: AbortSignal): Promise<Lifecycle> {
	const res = await fetch(`${STATUS_URL}${tabQuery}`, { signal });
	if (!res.ok) throw new Error(`status HTTP ${res.status}`);
	const body = await res.json();
	if (!body?.lifecycle || typeof body.lifecycle !== "object") {
		throw new Error("status has no .lifecycle (reload the tab onto a current build)");
	}
	return body.lifecycle as Lifecycle;
}

async function requestChat(tabQuery: string): Promise<Response> {
	let lastErr: unknown;
	for (let attempt = 0; attempt < 2; attempt++) {
		try {
			return await fetch(`${CHAT_URL}${tabQuery}`, {
				method: "POST",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({
					model: "inkling-2-mini",
					messages: [{ role: "user", content: "Reply with the single word: ok" }],
					max_tokens: 4,
					reasoning_effort: "none",
				}),
			});
		} catch (err) {
			lastErr = err;
			if (attempt === 0) await sleep(2000);
		}
	}
	throw lastErr;
}

async function chat(tabQuery = ""): Promise<ChatOutcome> {
	// Once headers arrive, a failed body read or status check must never replay the chat.
	const res = await requestChat(tabQuery);
	await res.arrayBuffer();
	const after = await waitStatus(
		(s) => s.activeRequests === 0 && s.activeLocalOps === 0,
		30000,
		"post-chat quiescence",
		tabQuery,
		100,
	);
	return {
		http: res.status,
		// First quiet observation after reading the reply, on the same host clock as armed.
		completedAt: after.sampledAt,
		runtimeInstanceId: after.runtimeInstanceId ?? null,
		counterResetEpoch: after.counterResetEpoch ?? null,
		ownsModel: after.ownsModel,
	};
}

async function waitStatus(
	cond: (s: Lifecycle) => boolean,
	timeoutMs: number,
	label: string,
	tabQuery = "",
	pollMs = 1000,
): Promise<Lifecycle> {
	const deadline = performance.now() + timeoutMs;
	const signal = AbortSignal.timeout(timeoutMs);
	try {
		while (!signal.aborted) {
			const s = await status(tabQuery, signal);
			const remaining = deadline - performance.now();
			if (remaining <= 0) break;
			if (cond(s)) return s;
			await sleep(Math.min(pollMs, remaining));
		}
	} catch (err) {
		if (!signal.aborted) throw err;
	}
	throw new Error(`timeout waiting for ${label}`);
}

async function waitHostClock(target: number, timeoutMs: number, tabQuery = ""): Promise<Lifecycle> {
	const t0 = Date.now();
	for (;;) {
		const s = await status(tabQuery);
		if (s.sampledAt >= target) return s;
		if (Date.now() - t0 > timeoutMs) throw new Error(`timeout waiting for host clock ${target}`);
		await sleep(100);
	}
}

function isIdleUnloadAfter(s: Lifecycle, armed: Lifecycle): boolean {
	return (
		s.idleUnloadCount > armed.idleUnloadCount &&
		typeof s.lastUnloadReason === "string" &&
		s.lastUnloadReason.toLowerCase() === "idle"
	);
}

function pollDelayMs(armed: Lifecycle): number {
	const remaining = armed.idleRemainingMs ?? armed.idleDeadlineAt! - armed.sampledAt;
	return Math.min(5000, Math.max(1000, Math.floor(remaining / 2)));
}

function assertOwnerArmed(s: Lifecycle, label: string): void {
	if (s.idleTimerState !== "armed" || !s.ownsModel || !s.localRuntimeLoaded || !s.idleDeadlineAt) {
		throw new Error(`${label} not armed/owned: phase=${s.phase} state=${s.idleTimerState} owns=${s.ownsModel}`);
	}
}

function checkOwnerSide(receipt: any): { owner: "A" | "B"; checks: number; unloadDelayMs: number } {
	let checks = 0;
	const assert = (ok: unknown, msg: string) => {
		if (!ok) throw new Error(msg);
		checks++;
	};
	const tabs = receipt.armed.B ? ["A", "B"] : ["A"];
	const owner = receipt.armed.A.lifecycle.ownsModel ? "A" : "B";
	const firstArmed = Math.min(...tabs.map((tab) => receipt.armed[tab].lifecycle.sampledAt));
	const instances = new Set<string>();
	for (const tab of tabs) {
		const chat: ChatOutcome | undefined = receipt.chatDetails?.[tab];
		if (!chat) throw new Error(`${tab}: missing chat details`);
		const armed = receipt.armed[tab].lifecycle;
		assert(chat.http === 200 && receipt.http?.[tab] === 200, `${tab}: expected HTTP 200`);
		assert(chat.ownsModel === (tab === owner) && chat.ownsModel === armed.ownsModel, `${tab}: chat role mismatch`);
		const { runtimeInstanceId: id, counterResetEpoch: epoch, completedAt } = chat;
		assert(typeof id === "string" && id.trim() && !instances.has(id) && id === armed.runtimeInstanceId,
			`${tab}: invalid, duplicate or changed chat instance`);
		instances.add(armed.runtimeInstanceId);
		assert(epoch !== null && Number.isSafeInteger(epoch) && epoch >= 0 && epoch === armed.counterResetEpoch,
			`${tab}: invalid or changed chat epoch`);
		assert(Number.isSafeInteger(completedAt) && completedAt >= 0 && completedAt <= firstArmed,
			`${tab}: missing completion time or chat finished after sampling began`);
	}
	const proxy = owner === "A" ? "B" : "A";
	const a = (stage: Stage) => receipt[stage][owner].lifecycle as Lifecycle;
	const b = (stage: Stage) => receipt[stage][proxy]?.lifecycle as Lifecycle | undefined;
	assertOwnerArmed(a("armed"), `${owner}/armed`);
	checks++;
	assert(a("armed").idleDeadlineAt === a("poll").idleDeadlineAt, "owner deadline moved while polling");
	assert(
		a("armed").sampledAt < a("poll").sampledAt && a("poll").sampledAt < a("armed").idleDeadlineAt!,
		"poll does not bracket armed deadline",
	);
	assert(isIdleUnloadAfter(a("unloaded"), a("armed")), "owner did not record one idle unload");
	assert(a("unloaded").unloadCount === a("armed").unloadCount + 1, "owner unloaded more than once");
	assert(a("unloaded").loadCount === a("armed").loadCount, "owner reloaded during idle wait");
	for (const s of [a("unloaded"), a("quiet")]) {
		assert(
			!s.localRuntimeLoaded && s.localResidentGpuBufferBytes === 0 && s.activeModelTimerCount === 0,
			"owner retained runtime, GPU bytes, or pending model timers after unload",
		);
	}
	for (const k of ["timerCallbackCount", "fetchStartCount", "tabShareSendCount", "tabShareReceiveCount", "runtimeDestroyCount", "deviceDestroyCount"]) {
		assert(a("quiet").activity[k] === a("unloaded").activity[k], `owner activity ${k} moved during quiet window`);
	}
	assert(a("quiet").sampledAt - a("unloaded").sampledAt >= 750, "owner quiet window shorter than 750 ms");
	if (b("armed")) {
		assert(b("armed")!.sharedFromTab !== false || b("poll")!.sharedFromTab !== false,
			"proxy reported no shared model at both armed and poll");
		for (const stage of STAGES) {
			const s = b(stage)!;
			assert(
				!s.ownsModel && !s.localRuntimeLoaded && s.localResidentGpuBufferBytes === 0 && s.activeModelTimerCount === 0,
				`proxy ${stage} holds local model state or pending timers`,
			);
		}
		const teardownAt = a("unloaded").lastUnloadAt!;
		assert(
			b("poll")!.sampledAt < teardownAt && teardownAt <= b("unloaded")!.sampledAt,
			"proxy samples do not bracket owner teardown",
		);
		const shared = Math.min(a("quiet").sampledAt, b("quiet")!.sampledAt) - Math.max(a("unloaded").sampledAt, b("unloaded")!.sampledAt);
		assert(shared >= 750, `shared quiet window ${shared} ms < 750 ms`);
	}
	return {
		owner,
		checks,
		unloadDelayMs: a("unloaded").lastUnloadAt! - a("armed").idleDeadlineAt!,
	};
}

function runAllCheckers(receiptPath: string) {
	const verdicts: Record<string, { pass: boolean; report?: unknown; error?: string }> = {};
	for (const checker of CHECKERS) {
		const res = runChecker(checker, [receiptPath]);
		if (res.status === 0) {
			verdicts[checker] = { pass: true, report: JSON.parse(res.stdout.trim()) };
		} else {
			verdicts[checker] = { pass: false, error: (res.stderr || res.stdout).trim() };
		}
	}
	return verdicts;
}

async function rehearse(dir: string): Promise<void> {
	mkdirSync(dir, { recursive: true });
	log("waiting for owner runtime ready...");
	await waitStatus((s) => s.phase === "ready" && s.localRuntimeLoaded, 300000, "runtime ready");
	const chatA = await chat();
	if (chatA.http !== 200) throw new Error(`pre-arm chat HTTP ${chatA.http}`);
	log(`pre-arm chat HTTP 200 (instance=${chatA.runtimeInstanceId}, epoch=${chatA.counterResetEpoch})`);

	const armed = await status();
	assertOwnerArmed(armed, "armed");
	const deadline = armed.idleDeadlineAt!;
	log(`armed: deadline=${deadline} remaining=${armed.idleRemainingMs}ms`);
	const pollWait = pollDelayMs(armed);
	await sleep(pollWait);
	const poll = await status();
	log(`poll: sampledAt=${poll.sampledAt} deadlineStable=${poll.idleDeadlineAt === deadline}`);

	const unloaded = await waitStatus(
		(s) => isIdleUnloadAfter(s, armed),
		Math.max(120000, deadline - Date.now() + 90000),
		"idle unload",
	);
	log(`unloaded: at=${unloaded.lastUnloadAt} delayMs=${unloaded.lastUnloadAt! - deadline} timers=${unloaded.activeModelTimerCount}`);
	const quiet = await waitHostClock(unloaded.sampledAt + QUIET_MARGIN_MS, 60000);
	log(`quiet: sampledAt=${quiet.sampledAt} span=${quiet.sampledAt - unloaded.sampledAt}ms`);

	const receipt = {
		http: { A: chatA.http },
		chatDetails: { A: chatA },
		timing: { owner: "A", finalDeadlineAt: deadline, lastUnloadAt: unloaded.lastUnloadAt, unloadDelayMs: unloaded.lastUnloadAt! - deadline },
		notes: "http.A from a real chat completion collected before armed (chats reset the idle deadline); all four stages sampled read-only. Single-tab rehearsal intentionally omits tab B.",
		...Object.fromEntries(STAGES.map((stage) => [stage, { A: { lifecycle: { armed, poll, unloaded, quiet }[stage] } }])),
	};
	const receiptPath = path.join(dir, "receipt-single.json");
	writeFileSync(receiptPath, JSON.stringify(receipt, null, 1));
	const ownerCheck = checkOwnerSide(receipt);
	const verdicts = runAllCheckers(receiptPath);
	for (const [name, v] of Object.entries(verdicts)) {
		if (v.pass || !/both tabs must return HTTP 200/.test(v.error ?? "")) {
			throw new Error(`${name} failed for a reason other than missing tab B: ${v.error}`);
		}
	}
	writeFileSync(path.join(dir, "verdicts-single.json"), JSON.stringify({ ownerCheck, verdicts }, null, 1));
	log(`owner-side invariants PASS (${ownerCheck.checks}), unloadDelayMs=${ownerCheck.unloadDelayMs}; all 4 checkers reject only on absent tab B`);
}

async function serve(port: number, outDir: string, urlOverride?: string): Promise<void> {
	mkdirSync(outDir, { recursive: true });
	let orchUrl = urlOverride?.replace(/\/$/, "");
	if (!orchUrl) {
		const env = JSON.parse(execFileSync("commons-host", ["env"], { encoding: "utf8" }));
		orchUrl = String(env.guestPreviewBase ?? "").replace(/\/$/, "").replace("<port>", String(port));
	}
	log(`orchestrator public URL: ${orchUrl}`);

	const mine: Partial<Record<Stage, Lifecycle>> = {};
	const proxy: Partial<Record<Stage, Lifecycle>> = {};
	let proxyChat: ChatOutcome | null = null;
	let proxyDone = false;
	let instruction: Instruction = { stage: "chat" };

	const server = Bun.serve({
		port,
		async fetch(req) {
			const url = new URL(req.url);
			if (url.pathname === "/instruction") return Response.json(instruction);
			if (url.pathname === "/report" && req.method === "POST") {
				const body = await req.json();
				if (body.stage === "chat") proxyChat = body.chat;
				else if (body.stage === "done") proxyDone = true;
				else if (STAGES.includes(body.stage)) proxy[body.stage as Stage] = body.sample;
				log(`proxy report: stage=${body.stage} sampledAt=${body.sample?.sampledAt ?? body.chat?.completedAt}`);
				return Response.json({ ok: true });
			}
			return new Response("not found", { status: 404 });
		},
	});

	const waitFor = async (cond: () => boolean, timeoutMs: number, label: string) => {
		const t0 = Date.now();
		while (!cond()) {
			if (Date.now() - t0 > timeoutMs) throw new Error(`timeout waiting for ${label}`);
			await sleep(500);
		}
	};

	try {
		log("OWNER: waiting for runtime ready");
		await waitStatus((s) => s.phase === "ready" && s.localRuntimeLoaded, 300000, "owner runtime ready");

		instruction = { stage: "chat" };
		const chatA = await chat();
		log(`OWNER chat HTTP ${chatA.http}; waiting for proxy chat`);
		await waitFor(() => proxyChat !== null, 300000, "proxy chat report");
		if (chatA.http !== 200 || proxyChat!.http !== 200) throw new Error(`chat failed: A=${chatA.http} B=${proxyChat!.http}`);

		instruction = { stage: "armed" };
		const armed = await status();
		assertOwnerArmed(armed, "owner armed");
		mine.armed = armed;
		const deadline = armed.idleDeadlineAt!;
		log(`OWNER armed: deadline=${deadline} remaining=${armed.idleRemainingMs}ms`);

		// Hold each stage until the proxy has observed it, even when its chat finishes first.
		await Promise.all([
			sleep(pollDelayMs(armed)),
			waitFor(() => proxy.armed !== undefined, 120000, "proxy armed"),
		]);
		instruction = { stage: "poll" };
		mine.poll = await status();
		await waitFor(() => proxy.poll !== undefined, 120000, "proxy poll");

		instruction = { stage: "wait-unload" };
		mine.unloaded = await waitStatus(
			(s) => isIdleUnloadAfter(s, armed),
			Math.max(120000, deadline - Date.now() + 120000),
			"owner idle unload",
		);
		log(`OWNER unloaded: at=${mine.unloaded.lastUnloadAt} delayMs=${mine.unloaded.lastUnloadAt! - deadline}`);

		instruction = { stage: "unloaded", target: mine.unloaded.sampledAt };
		await waitFor(() => proxy.unloaded !== undefined, 120000, "proxy unloaded");

		const quietTarget = Math.max(mine.unloaded.sampledAt, proxy.unloaded!.sampledAt) + QUIET_MARGIN_MS;
		instruction = { stage: "quiet", target: quietTarget };
		mine.quiet = await waitHostClock(quietTarget, 60000);
		await waitFor(() => proxy.quiet !== undefined, 120000, "proxy quiet");
		instruction = { stage: "done" };
		await waitFor(() => proxyDone, 5000, "proxy done ack").catch(() => {});

		const owner = armed.ownsModel ? "A" : "B";
		const receipt = {
			http: { A: chatA.http, B: proxyChat!.http },
			chatDetails: { A: chatA, B: proxyChat },
			timing: {
				owner,
				finalDeadlineAt: deadline,
				lastUnloadAt: mine.unloaded.lastUnloadAt,
				unloadDelayMs: mine.unloaded.lastUnloadAt! - deadline,
				sharedQuietSpanMs: Math.min(mine.quiet.sampledAt, proxy.quiet!.sampledAt) - Math.max(mine.unloaded.sampledAt, proxy.unloaded!.sampledAt),
			},
			notes: "http.A/http.B from real chat completions through the one shared engine before armed (chats reset the idle deadline); all four stages sampled read-only.",
			...Object.fromEntries(STAGES.map((stage) => [stage, { A: { lifecycle: mine[stage] }, B: { lifecycle: proxy[stage] } }])),
		};
		const receiptPath = path.join(outDir, "receipt.json");
		writeFileSync(receiptPath, JSON.stringify(receipt, null, 1));
		const ownerCheck = checkOwnerSide(receipt);
		const verdicts = runAllCheckers(receiptPath);
		writeFileSync(path.join(outDir, "verdicts.json"), JSON.stringify({ ownerCheck, verdicts }, null, 1));
		log(`verdicts: ${JSON.stringify(verdicts)}`);
		if (Object.values(verdicts).some((v) => !v.pass)) process.exitCode = 1;
	} finally {
		server.stop();
	}
}

async function proxyLoop(orch: string): Promise<void> {
	const base = orch.replace(/\/$/, "");
	// Optional second-tab routing (#20489 / #20583): scoped to proxy (or explicit --tab on
	// status/chat) so a stray INKLING_TAB_ID can never misroute owner-side serve samples.
	const tabQuery = tabQueryFor(flag("--tab", process.env.INKLING_TAB_ID ?? "").trim());
	const post = (body: unknown) =>
		fetch(`${base}/report`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
	let lastStage: Instruction["stage"] | null = null;
	for (;;) {
		let instr: Instruction;
		try {
			instr = (await (await fetch(`${base}/instruction`)).json()) as Instruction;
		} catch (err) {
			if (lastStage === "quiet") {
				log("orchestrator closed after quiet report; proxy done");
				return;
			}
			throw err;
		}
		if (instr.stage === "done") {
			await post({ stage: "done" }).catch(() => {});
			log("proxy done");
			return;
		}
		if (instr.stage === "chat" && lastStage !== "chat") {
			const outcome = await chat(tabQuery);
			await post({ stage: "chat", chat: outcome });
			log(`proxy reported chat HTTP ${outcome.http}`);
		} else if ((instr.stage === "armed" || instr.stage === "poll" || instr.stage === "unloaded" || instr.stage === "quiet") && lastStage !== instr.stage) {
			const s = instr.target ? await waitHostClock(instr.target, 180000, tabQuery) : await status(tabQuery);
			await post({ stage: instr.stage, sample: s });
			log(`proxy reported ${instr.stage} sampledAt=${s.sampledAt}`);
		}
		lastStage = instr.stage;
		await sleep(500);
	}
}

function makeLiveShapedReceipt(): any {
	const deadline = 1_000_000;
	const snap = (at: number, owner: boolean, loaded: boolean, count: number, ended: number | null) => ({
		runtimeInstanceId: owner ? "ink_live_owner" : "ink_live_proxy",
		counterResetEpoch: 0,
		ownsModel: owner && loaded,
		sharedFromTab: !owner && loaded,
		tabShareEnabled: true,
		phase: loaded ? "ready" : "idle",
		localRuntimeLoaded: owner && loaded,
		localResidentGpuBufferBytes: owner && loaded ? 12_408_826_292 : 0,
		residentGpuBufferBytes: loaded ? 12_408_826_292 : 0,
		idleUnloadMs: 5000,
		effectiveIdleDelayMs: 5000,
		idleTimerState: loaded ? "armed" : "inactive",
		idleDeadlineAt: loaded ? deadline : null,
		idleRemainingMs: loaded ? Math.max(0, deadline - at) : null,
		loadCount: owner ? 1 : 0,
		unloadCount: owner ? count : 0,
		idleUnloadCount: owner ? count : 0,
		lastUnloadReason: owner ? "Idle" : null,
		lastUnloadAt: owner ? ended ?? 900_000 : null,
		lastLoadAt: owner ? 990_000 : null,
		activeLocalOps: 0,
		activeRequests: 0,
		activeModelTimerCount: 0,
		activity: {
			timerCallbackCount: owner ? 4 + count : 2,
			fetchStartCount: owner ? 2 : 1,
			tabShareSendCount: owner ? 8 : 3,
			tabShareReceiveCount: owner ? 3 : 8,
			runtimeDestroyCount: owner ? count : 0,
			deviceDestroyCount: owner ? count : 0,
		},
		sampledAt: at,
	});
	return {
		http: { A: 200, B: 200 },
		chatDetails: {
			A: { http: 200, completedAt: 995_000, runtimeInstanceId: "ink_live_owner", counterResetEpoch: 0, ownsModel: true },
			B: { http: 200, completedAt: 995_100, runtimeInstanceId: "ink_live_proxy", counterResetEpoch: 0, ownsModel: false },
		},
		armed: { A: { lifecycle: snap(995_200, true, true, 0, null) }, B: { lifecycle: snap(995_210, false, true, 0, null) } },
		poll: { A: { lifecycle: snap(997_500, true, true, 0, null) }, B: { lifecycle: snap(997_510, false, true, 0, null) } },
		unloaded: { A: { lifecycle: snap(1_000_900, true, false, 1, 1_000_050) }, B: { lifecycle: snap(1_000_950, false, false, 0, null) } },
		quiet: { A: { lifecycle: snap(1_002_200, true, false, 1, 1_000_050) }, B: { lifecycle: snap(1_002_250, false, false, 0, null) } },
	};
}

function selfcheck(): void {
	const results: Record<string, unknown> = {};
	for (const checker of CHECKERS) {
		const res = runChecker(checker, ["--selfcheck"]);
		if (res.status !== 0) throw new Error(`${checker} selfcheck failed: ${res.stderr}`);
		results[checker] = res.stdout.trim().split("\n").map((line) => JSON.parse(line));
	}
	const tmp = path.join(import.meta.dir, `.selfcheck-${process.pid}`);
	mkdirSync(tmp, { recursive: true });
	try {
		const good = makeLiveShapedReceipt();
		const goodPath = path.join(tmp, "live-shaped.json");
		writeFileSync(goodPath, JSON.stringify(good));
		const ownerCheck = checkOwnerSide(good);
		const goodVerdicts = runAllCheckers(goodPath);
		for (const [name, v] of Object.entries(goodVerdicts)) {
			if (!v.pass) throw new Error(`live-shaped receipt rejected by ${name}: ${v.error}`);
		}
		const chatMutants: Array<[string, (r: any) => void]> = [
			["missing-chat", (r) => { delete r.chatDetails; }],
			["failed-chat", (r) => { r.chatDetails.A.http = 500; }],
			["two-owners", (r) => { r.chatDetails.B.ownsModel = true; }],
			["wrong-instance", (r) => { r.chatDetails.B.runtimeInstanceId = "previous"; }],
			["wrong-epoch", (r) => { r.chatDetails.A.counterResetEpoch++; }],
			["early-sample", (r) => { r.chatDetails.B.completedAt = r.armed.A.lifecycle.sampledAt + 1; }],
			["no-share", (r) => { r.armed.B.lifecycle.sharedFromTab = r.poll.B.lifecycle.sharedFromTab = false; }],
		];
		for (const [name, mutate] of chatMutants) {
			const trial = structuredClone(good);
			mutate(trial);
			try { checkOwnerSide(trial); } catch { continue; }
			throw new Error(`mutant survived owner checks: ${name}`);
		}
		const mutants: Array<[string, (r: any) => void]> = [
			["manual-reason", (r) => { r.unloaded.A.lifecycle.lastUnloadReason = "Manual"; }],
			["short-shared-quiet", (r) => { r.quiet.B.lifecycle.sampledAt = r.unloaded.A.lifecycle.sampledAt + 749; }],
			["pending-timer", (r) => { r.quiet.B.lifecycle.activeModelTimerCount = 1; }],
			["proxy-reload", (r) => { r.quiet.B.lifecycle.loadCount = 1; }],
		];
		const killed: string[] = [];
		for (const [name, mutate] of mutants) {
			const trial = structuredClone(good);
			mutate(trial);
			const p = path.join(tmp, `${name}.json`);
			writeFileSync(p, JSON.stringify(trial));
			const verdicts = runAllCheckers(p);
			if (Object.values(verdicts).every((v) => v.pass)) throw new Error(`mutant survived all checkers: ${name}`);
			killed.push(name);
		}
		log(`selfcheck PASS: ${CHECKERS.length}/${CHECKERS.length} checker selfchecks, live-shaped two-tab receipt accepted (${ownerCheck.checks} owner checks), ${chatMutants.length} chat and ${killed.length} lifecycle mutants rejected`);
	} finally {
		rmSync(tmp, { recursive: true, force: true });
	}
}

if (mode === "status") {
	const tabQuery = tabQueryFor(flag("--tab", "").trim());
	console.log(JSON.stringify(await status(tabQuery), null, 1));
} else if (mode === "chat") {
	const tabQuery = tabQueryFor(flag("--tab", "").trim());
	console.log(JSON.stringify(await chat(tabQuery), null, 1));
} else if (mode === "rehearse") {
	await rehearse(args[1] ?? path.join(import.meta.dir, "receipt-single"));
} else if (mode === "serve") {
	await serve(Number(flag("--port", "8977")), flag("--out", path.join(import.meta.dir, "receipt-two-tab")), flag("--url", ""));
} else if (mode === "proxy") {
	const orch = flag("--orch", "");
	if (!orch) throw new Error("usage: collect.ts proxy --orch <owner-url> [--tab <managed-tab-id>]");
	await proxyLoop(orch);
} else if (mode === "verify") {
	const receiptPath = args[1];
	if (!receiptPath) throw new Error("usage: collect.ts verify <receipt.json>");
	const receipt = JSON.parse(readFileSync(receiptPath, "utf8"));
	const ownerCheck = checkOwnerSide(receipt);
	const verdicts = runAllCheckers(receiptPath);
	console.log(JSON.stringify({ ownerCheck, verdicts }, null, 1));
	if (Object.values(verdicts).some((v) => !v.pass)) process.exitCode = 1;
} else if (mode === "selfcheck") {
	selfcheck();
} else {
	console.error("usage: collect.ts status|chat|rehearse [dir]|serve [--port N] [--out dir]|proxy --orch URL [--tab id]|verify <receipt.json>|selfcheck");
	process.exit(2);
}
