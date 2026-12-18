import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "sagas/local-agent-stack/nav-aids.ts");
	const C = m.GrepContextCollector; assert(typeof C === "function", "Missing GrepContextCollector");
	const header = (src: string, q: string) => {
		const c = new C(); c.scanLines("f.ts", src.split("\n"), q);
		return String(c.format(q, "f.ts")).split("\n")[0]!;
	};
	// Control: hit in an ordinary function body names that function.
	const ctl = ["function earlier() {", "\treturn 1;", "}", "", "function decode(x) {", "\tconst r = needleA(x);", "\treturn r;", "}"].join("\n");
	const h0 = header(ctl, "needleA");
	assert(/in function decode/.test(h0) && !/earlier/.test(h0), `body hit should name decode: ${h0}`);
	// Hit on the declaration line itself names that declaration.
	const decl = ["function previous() {", "\treturn 1;", "}", "function targetFn(x) {", "\treturn x;", "}"].join("\n");
	const h1 = header(decl, "targetFn");
	assert(/in function targetFn/.test(h1) && !/previous/.test(h1), `declaration-line hit mislabeled: ${h1}`);
	// Multi-line async arrow declaration, hit on the header line.
	const arrow = ["function previous() {", "\treturn 1;", "}", "", "const matchesShard = async (", "\ta: string,", "\tb: string,", ") => {", "\treturn a === b;", "};"].join("\n");
	const h2 = header(arrow, "matchesShard");
	assert(/in const matchesShard/.test(h2) && !/previous/.test(h2), `async arrow header hit mislabeled: ${h2}`);
	// Hit in the body of the multi-line async arrow.
	const body = ["function previous() {", "\treturn 1;", "}", "", "const loader = async (", "\ta: string,", "\tb: string,", ") => {", "\tconst z = needleB(a);", "\treturn z;", "};"].join("\n");
	const h3 = header(body, "needleB");
	assert(/in const loader/.test(h3) && !/previous/.test(h3), `async arrow body hit mislabeled: ${h3}`);
	// No containing declaration: no tag.
	const h4 = header(["let a = 1;", "let b = needleC;"].join("\n"), "needleC");
	assert(!/\(in /.test(h4), `unexpected enclosing tag: ${h4}`);
}
