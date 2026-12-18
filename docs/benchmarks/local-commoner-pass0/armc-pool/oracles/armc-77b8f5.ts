import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "sagas/local-agent-stack/context-history.ts");
	const H = m.ContextHistory; assert(typeof H === "function", "Missing ContextHistory");
	const fold = (content: string) => {
		const h = new H();
		h.append({ role: "system", content: "sys" });
		const handle = h.append({ role: "tool", name: "bash", content });
		const r = h.compactIfNeeded({ highWatermarkChars: 100, lowWatermarkChars: 10, pinHeadCount: 1, keepTailMessages: 0, minEpochCharsSaved: 0 });
		assert(r.compacted && r.foldedHandles.includes(handle), "dense tool output was not folded");
		const stub = h.visible()[1].content as string;
		assert(h.read(handle).content === content, "raw history changed");
		return stub;
	};
	const incidental = (i: number) => `  ${String(i).padStart(3)} | if (status !== 0) throw new Error("request failed with code " + status);`;
	const pad = (i: number) => `  ${String(i).padStart(3)} | const value${i} = compute(input${i}, options);`;
	const lines = ["$ bun run build"];
	for (let i = 1; i <= 12; i++) lines.push(incidental(i), pad(100 + i));
	lines.push("warning: unused variable 'tmpBuf' in src/a.ts", "error: cannot find module './cfg'");
	for (let i = 13; i <= 24; i++) lines.push(incidental(i), pad(200 + i));
	const stub = fold(lines.join("\n"));
	assert(stub.length <= 384, `capped stub too long: ${stub.length}`);
	assert(stub.includes("$ bun run build"), "header missing from stub");
	assert(stub.includes('search_history {\\"handle\\"') || stub.includes('search_history {"handle"'), "recovery hint missing");
	assert(stub.includes("warning: unused variable"), `explicit warning line dropped from capped stub: ${stub}`);
	assert(stub.includes("error: cannot find module"), `explicit error line dropped from capped stub: ${stub}`);
	// Control: incidental-only dense output still keeps some head/tail excerpts within the cap.
	const plain = ["$ bun test"]; for (let i = 1; i <= 24; i++) plain.push(incidental(i), pad(300 + i));
	const stub2 = fold(plain.join("\n"));
	assert(stub2.length <= 384 && /Signals:/.test(stub2) && /omitted/.test(stub2), `incidental-only capped stub changed: ${stub2}`);
	// Control: sparse diagnostics are all kept uncapped.
	const sparse = ["$ make"]; for (let i = 0; i < 40; i++) sparse.push(pad(i)); sparse.splice(20, 0, "warning: deprecated flag --x");
	const stub3 = fold(sparse.join("\n"));
	assert(stub3.includes("warning: deprecated flag --x") && !/omitted/.test(stub3), `sparse stub changed: ${stub3}`);
}
