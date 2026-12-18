// A made-up 36 MiB Inkling 2 pack with random weights. Same layer plan as the real 16 GB pack (24 layers, the middle 12
// looped 3 times, Q3A attention, Q2.5 experts, Q4 head) at 1/9 of the width, so the real loader and engine run it as is.
// With moeFormat "cptc" the experts use the 8gb-cptc-v1 format instead: 2-bit trellis codes with that pack's own codebook.
// Its replies mean nothing. They are repeatable, so two versions of the engine can be compared bit for bit.
const H = 256, HEADS = 2, KV_HEADS = 1, HEAD_DIM = 128, D_REL = 16, EXPERTS = 32, INTER = 128, VOCAB = 1024, WINDOW = 128, RANK = 64;
const LAYERS = 24, LOOP_START = 6, LOOP_END = 18, KERNEL = 4, SHARD = 2 ** 20;
const NQ = HEADS * HEAD_DIM, NKV = KV_HEADS * HEAD_DIM, SIGMA = 1 / Math.sqrt(H);
const isSliding = (layer: number) => layer % 6 !== 5;

export const TINY_VOCAB = VOCAB - 8;
export const TINY_EXPERTS = EXPERTS;

/** Codebook and block sizes of the published 8gb-cptc-v1 pack (pack_aff94306fce1, manifest 1375a849…). */
export const TINY_CPTC_CONFIG = {
	a0: 30672, a1: 51104, w13BlockSize: 128, w13ScaleGroupSize: 256, w2BlockSize: 128, w2ScaleGroupSize: 128,
	lut127: [
		-3.4375, -3.5625, -3.0625, -2.8125, -2.8125, -2.75, -2.625, -2.375, -2.4375, -2.3125, -2.25, -2.125, -2.125, -2.0, -1.9375, -1.90625,
		-1.9375, -1.8125, -1.78125, -1.71875, -1.71875, -1.5625, -1.53125, -1.53125, -1.5, -1.40625, -1.375, -1.375, -1.34375, -1.28125, -1.25, -1.15625,
		-1.15625, -1.125, -1.09375, -1.03125, -1.0, -0.921875, -0.9375, -0.890625, -0.875, -0.8125, -0.78125, -0.75, -0.71875, -0.65625, -0.640625, -0.625,
		-0.5625, -0.546875, -0.515625, -0.453125, -0.390625, -0.390625, -0.34375, -0.3125, -0.265625, -0.234375, -0.1875, -0.171875, -0.109375, -0.09375, -0.046875, 0.0,
		0.046875, 0.09375, 0.109375, 0.171875, 0.1875, 0.234375, 0.265625, 0.3125, 0.34375, 0.390625, 0.390625, 0.453125, 0.515625, 0.546875, 0.5625, 0.625,
		0.640625, 0.65625, 0.71875, 0.75, 0.78125, 0.8125, 0.875, 0.890625, 0.9375, 0.921875, 1.0, 1.03125, 1.09375, 1.125, 1.15625, 1.15625,
		1.25, 1.28125, 1.34375, 1.375, 1.375, 1.40625, 1.5, 1.53125, 1.53125, 1.5625, 1.71875, 1.71875, 1.78125, 1.8125, 1.9375, 1.90625,
		1.9375, 2.0, 2.125, 2.125, 2.25, 2.3125, 2.4375, 2.375, 2.625, 2.75, 2.8125, 2.8125, 3.0625, 3.5625, 3.4375,
	],
};

export type TinyMoeFormat = "q25" | "cptc";

export function makeTinyPack(seed = 1, moeFormat: TinyMoeFormat = "q25") {
	// Seeded random numbers.
	let s = seed >>> 0 || 1;
	const bits = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s; };
	const uniform = () => bits() / 2 ** 32;
	const normal = () => Math.sqrt(-2 * Math.log(uniform() + 1e-12)) * Math.cos(2 * Math.PI * uniform());
	const weight = () => SIGMA * normal(), nearOne = () => 1 + 0.1 * normal(), smooth = () => 0.25 + 0.1 * normal();

	const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
	const bf16 = (x: number) => { f32[0] = x; return u32[0]! >>> 16; };
	const f16 = (x: number) => { f32[0] = x; const v = u32[0]!, e = ((v >>> 23) & 255) - 112; return ((v >>> 16) & 0x8000) | (e > 0 ? (e << 10) | ((v >>> 13) & 0x3ff) : 0); };
	const f16Pair = (a: number, b: number) => (f16(a) | (f16(b) << 16)) >>> 0;
	const spanAndMin = () => { const w = SIGMA * (0.8 + 0.4 * uniform()); return f16Pair(4 * w, -2 * w); };
	const scales = () => f16Pair(SIGMA * (0.8 + 0.4 * uniform()), SIGMA * (0.8 + 0.4 * uniform()));

	const parts: Uint8Array[] = [], tensors: Record<string, any>[] = [];
	let at = 0;
	const add = (name: string, encoding: string, shape: number[], data: Uint8Array) => {
		const pad = -at & 4095;
		if (pad) parts.push(new Uint8Array(pad));
		tensors.push({ name, encoding, shape, bytes: data.byteLength, globalOffset: at + pad });
		parts.push(data);
		at += pad + data.byteLength;
	};
	const count = (shape: number[]) => shape.reduce((a, b) => a * b, 1);
	const raw = (name: string, shape: number[], value: () => number) => add(name, "raw_bf16", shape, new Uint8Array(Uint16Array.from({ length: count(shape) }, () => bf16(value())).buffer));
	const rawF32 = (name: string, shape: number[], value: () => number) => add(name, "raw_f32", shape, new Uint8Array(Float32Array.from({ length: count(shape) }, value).buffer));
	const words = (name: string, encoding: string, shape: number[], value: () => number) => add(name, encoding, shape, new Uint8Array(Uint32Array.from({ length: count(shape) }, value).buffer));
	const q3a = (name: string, rows: number, cols: number) => {
		words(`${name}.q3a_lo2`, "q3a_g64_lo2", [rows, cols / 16], bits);
		words(`${name}.q3a_hi1`, "q3a_g64_hi1", [rows, cols / 32], bits);
		words(`${name}.q3a_meta`, "q3a_g64_meta", [rows, cols / 64], spanAndMin);
	};
	const q25 = (name: string, rows: number, cols: number) => {
		// 64 weights are 16 base-5 codes of 10 bits: three per word, and the last one spread over the top bits of five words.
		const packed = new Uint32Array(EXPERTS * rows * (cols / 64) * 5), code = () => bits() % 625;
		for (let g = 0; g < packed.length; g += 5) {
			const last = code();
			for (let w = 0; w < 5; w++) packed[g + w] = (code() | (code() << 10) | (code() << 20) | (((last >> (2 * w)) & 3) << 30)) >>> 0;
		}
		add(`${name}.q25_packed`, "q25_g64_packed", [EXPERTS, rows, (cols / 64) * 5], new Uint8Array(packed.buffer));
		words(`${name}.q25_scales`, "q25_g64_scales", [EXPERTS, rows, cols / 128], scales);
	};
	const cptc = (name: string, rows: number, cols: number, scaleGroupSize: number) => {
		// Any bits are valid trellis codes. Weight = codebook value (about +-3.5) times a scale, two f16 scales per word.
		words(`${name}.cptc_packed`, "cptc_k2_packed", [EXPERTS, rows, cols / 16], bits);
		words(`${name}.cptc_scales`, "cptc_k2_scales", [EXPERTS, (rows * cols) / (2 * scaleGroupSize)], scales);
	};

	const M = "model.llm";
	raw(`${M}.embed.weight`, [VOCAB, H], normal);
	raw(`${M}.embed_norm.weight`, [H], nearOne);
	raw(`${M}.norm.weight`, [H], nearOne);
	rawF32(`${M}.attn_res.output_query`, [H], weight);
	rawF32(`${M}.middle_cycle_cross_pass_queries`, [2 * (LOOP_END - LOOP_START), H], weight);
	rawF32(`${M}.middle_cycle_cross_pass_kv_queries`, [2 * (LOOP_END - LOOP_START), H], weight);
	words(`${M}.unembed.weight.q4_lo4`, "q4_g64_lo4", [VOCAB, H / 8], bits);
	words(`${M}.unembed.weight.q4_meta`, "q4_g64_meta", [VOCAB, H / 64], spanAndMin);
	for (let i = 0; i < LAYERS; i++) {
		const p = `${M}.layers.${i}`, a = `${p}.attn`;
		if (i > 0) rawF32(`${M}.attn_res.attn_queries.${i - 1}`, isSliding(i) ? [H] : [3, H], weight);
		rawF32(`${M}.attn_res.mlp_queries.${i}`, [H], weight);
		for (const [name, rows] of [["wk_dv", NKV], ["wv_dv", NKV], ["wq_du", NQ], ["gate_attn", NQ], ["wr_du", HEADS * D_REL], ["attn_sink_proj", HEADS]] as const) q3a(`${a}.${name}.weight`, rows, H);
		q3a(`${a}.wo_ud.weight`, H, NQ);
		raw(`${a}.q_l2_clip.scale`, [HEADS, HEAD_DIM], nearOne);
		raw(`${a}.rel_l2_clip.scale`, [HEADS, D_REL], nearOne);
		raw(`${a}.rel_logits_proj.proj`, [D_REL, WINDOW], () => 0.2 * normal());
		raw(`${p}.attn_sconv.weight`, [H, 1, KERNEL], smooth);
		raw(`${p}.mlp_norm.weight`, [H], nearOne);
		raw(`${p}.mlp_sconv.weight`, [H, 1, KERNEL], smooth);
		raw(`${p}.mlp.gate.weight`, [EXPERTS, H], weight);
		rawF32(`${p}.mlp.gate.bias`, [EXPERTS], () => 0.1 * normal());
		if (isSliding(i)) {
			raw(`${p}.attn_norm.weight`, [H], nearOne);
			for (const x of ["k", "v"]) raw(`${a}.${x}_sconv.weight`, [NKV, 1, KERNEL], smooth);
		} else {
			for (const x of ["q", "k", "v"]) raw(`${p}.${x}_input_norm.weight`, [H], nearOne);
			for (const x of ["k", "v"]) {
				raw(`${a}.${x}_sconv.static_w`, [KERNEL, NKV], smooth);
				q3a(`${a}.${x}_sconv.weight_proj`, KV_HEADS * KERNEL, H);
			}
		}
		if (i >= LOOP_START && i < LOOP_END) for (const role of ["attn", "k", "v", "mlp"]) {
			raw(`${p}.controllers.${role}.down_weight`, [RANK, 2 * H], weight);
			raw(`${p}.controllers.${role}.forget_weight`, [H, RANK], weight);
			raw(`${p}.controllers.${role}.gain_weight`, [H, RANK], weight);
		}
		if (moeFormat === "cptc") {
			cptc(`${p}.mlp.experts.w13_weight`, 2 * INTER, H, TINY_CPTC_CONFIG.w13ScaleGroupSize);
			cptc(`${p}.mlp.experts.w2_weight`, H, INTER, TINY_CPTC_CONFIG.w2ScaleGroupSize);
		} else {
			q25(`${p}.mlp.experts.w13_weight`, 2 * INTER, H);
			q25(`${p}.mlp.experts.w2_weight`, H, INTER);
		}
	}

	const bytes = new Uint8Array(at);
	let end = 0;
	for (const part of parts) { bytes.set(part, end); end += part.byteLength; }
	const config = new TextEncoder().encode(JSON.stringify({
		eos_token_id: VOCAB - 30,
		text_config: {
			hidden_size: H, num_hidden_layers: LAYERS, vocab_size: VOCAB, unpadded_vocab_size: TINY_VOCAB, num_attention_heads: HEADS,
			num_key_value_heads: KV_HEADS, head_dim: HEAD_DIM, d_rel: D_REL, rel_extent: WINDOW, sliding_window_size: WINDOW,
			local_layer_ids: Array.from({ length: LAYERS }, (_, i) => i).filter(isSliding), n_routed_experts: EXPERTS,
			num_experts_per_tok: 8, intermediate_size: INTER, loop_config: { core_start: LOOP_START, core_end: LOOP_END, num_passes: 3, gate_rank: RANK },
		},
	}));
	const sha256 = (n: number) => n.toString(16).padStart(64, "0"); // the loader wants distinct digests; nothing checks them here
	const manifest = {
		schemaVersion: 1, modelId: "inkling-2-mini", profile: moeFormat === "cptc" ? "8gb-cptc-v1" : "16gb-q25-v1", source: {}, shardBytes: SHARD, totalShardBytes: at, totalBytes: at,
		runtimeConfig: {
			engine: "real", denseFormat: "q3a", lmHeadFormat: "q4", moeFormat, kvFormat: "kv35_hadamard", embedPlacement: "cpu", drafterFormat: null,
			...(moeFormat === "cptc" ? { cptcConfig: TINY_CPTC_CONFIG } : {}),
		},
		files: { config: { file: "config.json", bytes: config.byteLength, sha256: sha256(1) } },
		shards: Array.from({ length: Math.ceil(at / SHARD) }, (_, i) => ({ index: i, file: `shards/${i}.bin`, bytes: Math.min(SHARD, at - i * SHARD), sha256: sha256(i + 2) })),
		tensors,
	};
	const read = async (offset: number, length: number, opts?: { signal?: AbortSignal }) => {
		opts?.signal?.throwIfAborted();
		return bytes.slice(offset, offset + length);
	};
	/** Stands in for an `OpenPack` whose shards are all stored locally. */
	const pack = {
		manifest, source: { base: "tiny/" }, progress: {}, isShardCached: () => true, readGlobal: read, readTensorSlice: read,
		readObject: async () => config,
		readTensorSlices: (slices: { globalOffset: number; length: number }[], opts?: { signal?: AbortSignal }) => Promise.all(slices.map((x) => read(x.globalOffset, x.length, opts))),
	};
	const expertBytes = tensors.filter((t) => t.name.startsWith(`${M}.layers.0.mlp.experts.`)).reduce((sum, t) => sum + t.bytes / EXPERTS, 0);
	return { pack, expertBytes };
}
