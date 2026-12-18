// Runs two versions of InklingRealEngine on the software GPU with the tiny pack and compares every token and logit.
// Usage: bun compare-engines.ts <treeA> <treeB> [slots=32] ['{"engineOption":value}'] (a tree is a folder that holds inference/)
// slots: experts kept on the GPU per layer, 32 = all. '{"moeFormat":"cptc"}' uses the 8gb-cptc-v1 expert format instead of Q2.5.
// Takes 15 to 20 minutes, nearly all of it running kernels on the CPU. Nothing here measures speed.
import { resolve } from "node:path";
import { openSoftwareGpu } from "./software-gpu.ts";
import { TINY_EXPERTS, TINY_VOCAB, makeTinyPack } from "./tiny-pack.ts";

const [treeA, treeB, slots = String(TINY_EXPERTS), extra = "{}"] = process.argv.slice(2);
if (!treeA || !treeB) throw new Error("Usage: bun compare-engines.ts <treeA> <treeB> [slots] [options]");
const options = JSON.parse(extra);
const { device, errors } = await openSoftwareGpu();
const { pack, expertBytes } = makeTinyPack(1, options.moeFormat === "cptc" ? "cptc" : "q25");
// Dawn reuses a compiled kernel only while something still holds it.
const compiled: GPUComputePipeline[] = [], create = device.createComputePipeline.bind(device);
device.createComputePipeline = (d) => { const p = create(d); compiled.push(p); return p; };

// The engine picks its kernels by prompt length. 70 tokens use three that 169 do not, and the last token of a prompt runs alone.
const tokens = (n: number, step: number) => Array.from({ length: n }, (_, i) => (i * step + 5) % TINY_VOCAB);
const first = [...tokens(165, 379), 7, 7, 0, TINY_VOCAB - 1], second = tokens(69, 211);
// When experts don't fit, a layer either streams experts 0..n-1 or seeds a chosen list. Even layers prewarm the last
// three experts so the seeding path runs with expert != slot; odd layers keep the stream. Pass prewarmExperts to override.
const bounded = Number(slots) < TINY_EXPERTS;
const prewarmExperts = Array.from({ length: 12 }, (_, l) => [1, 2, 3].map(k => ({ layer: 2 * l, expert: TINY_EXPERTS - k }))).flat();

async function run(tree: string) {
	const { InklingRealEngine } = await import(resolve(tree, "inference/runtime/inkling-real-engine.ts"));
	const engine = await InklingRealEngine.fromPack(device, pack, {
		denseFormat: "q3a", lmHeadFormat: "q4", moeFormat: "q25", kvFormat: "kv35_hadamard", embedPlacement: "cpu", gpuQ4Embed: true,
		maxGlobalPositions: 2048, initialGlobalPositions: 1024, progressive: false, autoBackgroundFill: false, releaseQuantizedSources: true,
		...(bounded ? { maxExpertGpuBytes: Number(slots) * 24 * expertBytes, prewarmExperts } : {}), ...options,
	});
	const logits: Float32Array[] = [], out: number[] = [];
	const prompt = async (ids: number[]) => {
		const r = await engine.prefill(ids, { readLogits: true });
		if (!(r.logits instanceof Float32Array) || r.logits.length !== TINY_VOCAB)
			throw new Error(`${tree}: expected ${TINY_VOCAB} logits, got ${r.logits?.length}`);
		logits.push(r.logits.slice());
		out.push(r.nextToken);
		return r.nextToken as number;
	};
	const reply = async (from: number, n: number) => {
		const r = await engine.decodeStream(from, { maxNewTokens: n, stopTokenIds: [] });
		if (r.tokenIds.length !== n) throw new Error(`${tree}: expected ${n} tokens, got ${r.tokenIds.length}`);
		out.push(...r.tokenIds);
		return r.nextAnchor as number;
	};
	try {
		let next = await reply(await prompt(first), 5);
		next = await reply(await prompt([next, ...second]), 3);
		await prompt([next]);
		if (out.some(t => !Number.isInteger(t) || t < 0 || t >= TINY_VOCAB)) throw new Error(`${tree}: invalid output token`);
		return { logits, out, gpuBytes: engine.residentGpuBufferBytes as number };
	} finally {
		engine.destroy();
	}
}

const a = await run(treeA), b = await run(treeB);
let different = 0, values = 0;
a.logits.forEach((x, i) => x.forEach((v, j) => { values++; if (!Object.is(v, b.logits[i]![j]) || !Number.isFinite(v)) different++; }));
const same = a.out.join() === b.out.join();
console.log(`tokens ${same ? "identical" : "DIFFERENT"}: ${a.out.join(" ")}${same ? "" : ` | ${b.out.join(" ")}`}`);
console.log(`logits: ${different} of ${values} differ or are not finite`);
console.log(`GPU memory: ${(a.gpuBytes / 2 ** 20).toFixed(2)} -> ${(b.gpuBytes / 2 ** 20).toFixed(2)} MiB | GPU errors: ${errors.length}${errors[0] ? ` (${errors[0].slice(0, 200)})` : ""}`);
process.exit(same && different === 0 && errors.length === 0 ? 0 : 1);
