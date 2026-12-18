/**
 * Temperature sampling for the local model, shared by the target engines and the DSpark drafter.
 *
 * pick = argmax_i(logit_i + T * g_i), with g_i standard Gumbel noise, is an exact sample from softmax(logit / T).
 * g_i depends only on (seed, position of the token being predicted, token id). Every verify width, the pipelined
 * K=1 path, the wide prefill and the drafter therefore see the same noise for the same token, so speculative
 * decoding stays exact (a draft is accepted only when it equals the target's sampled pick) and a drafter that adds
 * the same noise keeps acceptance high.
 *
 * Greedy decoding never runs this code: the sampled kernels are separate pipelines built from the greedy kernel text
 * on first use, and greedy turns write no sampling uniforms.
 */

/** Sampling for one turn. Greedy decoding is `null`, never a temperature of 0. */
export interface InklingSampling {
	/** Finite and in (0, MAX_SAMPLING_TEMPERATURE]. */
	temperature: number;
	/** Any u32. The same seed and prompt replay the same tokens. */
	seed: number;
}

/** Highest accepted temperature, as in the OpenAI API. */
export const MAX_SAMPLING_TEMPERATURE = 2;

/**
 * Request `temperature` and `seed` (raw JSON values) -> turn sampling. Temperature 0, null or omitted is greedy
 * (`null`). Without a seed each request draws a fresh random one.
 */
export function resolveSampling(temperature: unknown, seed: unknown): InklingSampling | null {
	if (seed !== undefined && seed !== null && !Number.isSafeInteger(seed)) throw new RangeError("`seed` must be an integer");
	if (temperature === undefined || temperature === null || temperature === 0) return null;
	if (typeof temperature !== "number" || !(temperature > 0 && temperature <= MAX_SAMPLING_TEMPERATURE)) {
		throw new RangeError(`\`temperature\` must be a number from 0 to ${MAX_SAMPLING_TEMPERATURE}`);
	}
	return { temperature, seed: typeof seed === "number" ? foldSeed(seed) : randomSeed() };
}

function randomSeed(): number {
	const out = new Uint32Array(1);
	crypto.getRandomValues(out);
	return out[0]!;
}

/** A safe integer -> u32, mixing in the high bits so seeds that differ only above bit 31 still differ. */
function foldSeed(seed: number): number {
	const hi = Math.floor(seed / 4294967296);
	return (seed ^ Math.imul(hi | 0, 0x9e3779b1)) >>> 0;
}

function validateSampling(temperature: number, seed: number): void {
	if (typeof temperature !== "number" || !(temperature > 0 && temperature <= MAX_SAMPLING_TEMPERATURE)) {
		throw new RangeError(`\`temperature\` must be a finite number in (0, ${MAX_SAMPLING_TEMPERATURE}]`);
	}
	if (!Number.isSafeInteger(seed)) {
		throw new RangeError("`seed` must be a safe integer");
	}
}

/** Capture one turn before an asynchronous pipeline compile or a handoff between engines. */
export function snapshotSampling(s: InklingSampling | null): InklingSampling | null {
	if (s === null) return null;
	const { temperature, seed } = s;
	validateSampling(temperature, seed);
	return { temperature, seed: seed >>> 0 };
}

/** `SampleParams` uniform: seed, position predicted by row 0 (row k predicts basePos + k), temperature. */
export const SAMPLE_PARAMS_BYTES = 16;

export function writeSampleParams(dst: ArrayBuffer, byteOffset: number, s: InklingSampling, basePos: number): void {
	if (!Number.isSafeInteger(byteOffset) || byteOffset < 0 || byteOffset % 4 !== 0 || byteOffset + SAMPLE_PARAMS_BYTES > dst.byteLength) {
		throw new RangeError(`byteOffset (${byteOffset}) must be 4-byte aligned with ${SAMPLE_PARAMS_BYTES} bytes available`);
	}
	const { temperature, seed } = s;
	validateSampling(temperature, seed);
	if (!Number.isSafeInteger(basePos) || basePos < 0 || basePos > 0xffffffff) {
		throw new RangeError(`\`basePos\` (${basePos}) must be a u32 integer`);
	}
	const u = new Uint32Array(dst, byteOffset, 4);
	u[0] = seed >>> 0;
	u[1] = basePos >>> 0;
	u[3] = 0;
	new Float32Array(dst, byteOffset + 8, 1)[0] = temperature;
}

export function sampleParams(s: InklingSampling, basePos: number): ArrayBuffer {
	const ab = new ArrayBuffer(SAMPLE_PARAMS_BYTES);
	writeSampleParams(ab, 0, s, basePos);
	return ab;
}

/**
 * Noise in WGSL. The row key hashes once per row; the noise for token i of that row is one more hash.
 * u = (k + 0.5) / 2^23 is never 0 or 1, and 1 - u is exact. Near u = 1, -log(u) comes from its series in w = 1 - u:
 * a GPU log's absolute error near 1 can exceed -log(u) itself there and make it zero or negative (infinite noise).
 */
export const GUMBEL_WGSL = /* wgsl */ `
fn smpl_pcg(v: u32) -> u32 {
	let s = v * 747796405u + 2891336453u;
	let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
	return (w >> 22u) ^ w;
}
fn smpl_row_key(seed: u32, pos: u32) -> u32 { return smpl_pcg(smpl_pcg(seed) + pos); }
fn smpl_gumbel(rowKey: u32, i: u32) -> f32 {
	let k = smpl_pcg(rowKey + i) >> 9u;
	let u = (f32(k) + 0.5) * (1.0 / 8388608.0);
	let w = (f32(8388607u - k) + 0.5) * (1.0 / 8388608.0);
	let series = w * (1.0 + w * (0.5 + w * (0.33333334 + w * 0.25)));
	let e = select(-log(u), series, w < 0.015625);
	return -log(e);
}`;

export function sampleParamsWGSL(binding: number): string {
	return `struct SampleParams { seed: u32, basePos: u32, temperature: f32, _p0: u32 }
@group(0) @binding(${binding}) var<uniform> sp: SampleParams;${GUMBEL_WGSL}`;
}

/**
 * Compile a sampled kernel. A failure rejects with a plain message, so the chat handler reports it as an error
 * instead of mistaking it for a lost device (which would reload the model).
 */
export async function compileSampledPipeline(device: GPUDevice, label: string, code: string): Promise<GPUComputePipeline> {
	try {
		return await device.createComputePipelineAsync({ label, layout: "auto", compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" } });
	} catch (cause) {
		throw new Error(`Sampling is unavailable on this GPU: ${label} did not compile`, { cause });
	}
}

function replaceExact(text: string, from: string, to: string, expected: number, what: string): string {
	const n = text.split(from).length - 1;
	if (n !== expected) throw new Error(`sampled kernel build: expected ${expected} x ${what}, found ${n}`);
	return text.split(from).join(to);
}

/**
 * Sampled chunked argmax pass 1 for the M5 verifier (`SPEC_ARGMAX_PASS1_WGSL` or its workgroup form): row `k` of the
 * batch predicts position `sp.basePos + k`. Sample params are binding 4.
 */
export function sampledSpecArgmaxPass1WGSL(greedy: string): string {
	const loads = greedy.split("let v = Logits[rowBase + i];").length - 1;
	if (loads < 1) throw new Error("sampled kernel build: no logit load found");
	let t = replaceExact(greedy, "@group(0) @binding(0) var<uniform> p: ArgmaxParams;",
		`@group(0) @binding(0) var<uniform> p: ArgmaxParams;\n${sampleParamsWGSL(4)}`, 1, "params binding");
	t = replaceExact(t, "\tlet rowBase = k * p.stride;\n",
		"\tlet rowBase = k * p.stride;\n\tlet rowKey = smpl_row_key(sp.seed, sp.basePos + k);\n", 1, "rowBase line");
	return replaceExact(t, "let v = Logits[rowBase + i];",
		"let v = Logits[rowBase + i] + sp.temperature * smpl_gumbel(rowKey, i);", loads, "logit load");
}

/**
 * Sampled chunked argmax pass 1 for arbitrary speculative trees (`W <= 8`, GPU or CPU): row `k` predicts
 * `sp.basePos + depth(k)` where `depth(k) = (Meta[k] >> 20u) & 7u` from binding 5 (`Meta[9]`).
 * Works on both `SPEC_ARGMAX_PASS1_WGSL` (subgroup) and `SPEC_ARGMAX_PASS1_WG_WGSL` (workgroup fallback);
 * on linear chains (`depth(k) == k`), noise is bit-identical to `sampledSpecArgmaxPass1WGSL`.
 */
export function sampledSpecTreeArgmaxPass1WGSL(greedy: string): string {
	const loads = greedy.split("let v = Logits[rowBase + i];").length - 1;
	if (loads < 1) throw new Error("sampled kernel build: no logit load found");
	let t = replaceExact(
		greedy,
		"@group(0) @binding(0) var<uniform> p: ArgmaxParams;",
		`@group(0) @binding(0) var<uniform> p: ArgmaxParams;\n${sampleParamsWGSL(4)}\n@group(0) @binding(5) var<storage, read> Meta: array<u32>;`,
		1,
		"params binding",
	);
	t = replaceExact(
		t,
		"\tlet rowBase = k * p.stride;\n",
		"\tlet rowBase = k * p.stride;\n\tvar depth = k;\n\tif (k < 8u && arrayLength(&Meta) >= 9u) { depth = (Meta[k] >> 20u) & 7u; }\n\tlet rowKey = smpl_row_key(sp.seed, sp.basePos + depth);\n",
		1,
		"rowBase line",
	);
	return replaceExact(
		t,
		"let v = Logits[rowBase + i];",
		"let v = Logits[rowBase + i] + sp.temperature * smpl_gumbel(rowKey, i);",
		loads,
		"logit load",
	);
}

/** Sampled single-row argmax pass 1 for the 16 GB engine: the row predicts `sp.basePos`. Sample params are binding 4. */
export function sampledRealArgmaxPass1WGSL(greedy: string): string {
	let t = replaceExact(greedy, "@group(0) @binding(0) var<uniform> p: ArgmaxParams;",
		`@group(0) @binding(0) var<uniform> p: ArgmaxParams;\n${sampleParamsWGSL(4)}`, 1, "params binding");
	t = replaceExact(t, "\tlet stride = p.numGroups * 256u;\n",
		"\tlet stride = p.numGroups * 256u;\n\tlet rowKey = smpl_row_key(sp.seed, sp.basePos);\n", 1, "stride line");
	return replaceExact(t, "let v = Logits[idx];", "let v = Logits[idx] + sp.temperature * smpl_gumbel(rowKey, idx);", 1, "logit load");
}

/**
 * Sampled DSpark screened fold: noise goes on each candidate's softcapped logit before the per-block best is kept
 * (adding it later would keep the wrong block winner). The draft step predicts `sp.basePos`.
 * `ids` names the vocabulary-id variable of each logit (`logit` -> `v` for the BF16 fold, `logitA` -> `vA` and
 * `logitB` -> `vB` for the Q4 fold).
 */
export function sampledScreenedFoldWGSL(greedy: string, lastBinding: string, binding: number, ids: Record<string, string>): string {
	if (!lastBinding) throw new RangeError("sampledScreenedFoldWGSL: lastBinding must be non-empty");
	if (!Number.isSafeInteger(binding) || binding < 0) {
		throw new RangeError(`sampledScreenedFoldWGSL: binding (${binding}) must be a non-negative integer`);
	}
	const entries = Object.entries(ids);
	if (entries.length === 0) throw new RangeError("sampledScreenedFoldWGSL: ids must contain at least one logit/id pair");
	let t = replaceExact(greedy, lastBinding, `${lastBinding}\n${sampleParamsWGSL(binding)}`, 1, "last binding");
	for (const [logit, id] of entries) {
		const raw = logit.replace("logit", "raw");
		const softcap = `${logit} = select(${raw}, p.softcap * tanh(clamp(${raw} / p.softcap, -20.0, 20.0)), p.softcap > 0.0);`;
		t = replaceExact(t, softcap, `${softcap}\n\t\t\t${logit} += sp.temperature * smpl_gumbel(smpl_row_key(sp.seed, sp.basePos), ${id});`, 1, `${logit} softcap`);
	}
	return t;
}
