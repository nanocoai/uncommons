import { assert, importFrom } from "../lib.ts";
export default async function (wt: string) {
	const m = await importFrom(wt, "inference/generate/tokenizer.ts");
	const tok = new m.ByteLevelBpeTokenizer(m.buildFixtureTokenizerJson(300));
	const BOM = [0xef, 0xbb, 0xbf], h = 104, i = 105, EOS = 257;
	const show = (s: string) => JSON.stringify(s);
	assert(tok.decode([...BOM, h, i]) === "﻿hi", `batch decode at start: ${show(tok.decode([...BOM, h, i]))}`);
	assert(tok.decode([...BOM, h, i], { strictUtf8: false }) === "﻿hi", "batch decode strictUtf8:false dropped U+FEFF");
	assert(tok.decode([...BOM, h, i], { strictUtf8: true }) === "﻿hi", "batch decode strictUtf8:true dropped U+FEFF");
	assert(tok.decode([h, EOS, ...BOM, i], { skipSpecialTokens: true }) === "h﻿i", `after special token: ${show(tok.decode([h, EOS, ...BOM, i], { skipSpecialTokens: true }))}`);
	assert(tok.decode([h, ...BOM, i]) === "h﻿i", "mid-text U+FEFF changed");
	const stream = (ids: number[]) => { const d = tok.createStreamDecoder({ skipSpecialTokens: true }); let s = ""; for (const id of ids) s += d.push(id); return s + d.flush(); };
	assert(stream([...BOM, h]) === "﻿h", `stream at start: ${show(stream([...BOM, h]))}`);
	assert(stream([h, EOS, ...BOM, i]) === "h﻿i", `stream after special: ${show(stream([h, EOS, ...BOM, i]))}`);
	assert(tok.decode([0xff, h]) === "�h", "lenient invalid-byte handling changed");
	let threw = false; try { tok.decode([0xff], { strictUtf8: true }); } catch { threw = true; }
	assert(threw, "strictUtf8 must still reject invalid bytes");
}
