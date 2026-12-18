// SPDX-License-Identifier: Apache-2.0
// Adapted from blixt/phonon (Copyright 2026 Blixt) for Uncommons TalkerV9.
// Phonon flow language model graph (6 transformer layers + 6-block adaLN flow head).

import { STATE, type Align, type AlignRows, type Cache, type CodecGraph, type Encoder, type Graph } from "./graph.ts";

export const H = 512;
const FF = 2048;
export const PROMPT = 125;
export const S_MAX = 1024;
export const F_MAX = 768;
export const TEXT_MAX = 240;
const PREFILL = [64, 128, 192, 256];
const BOS = 0xfffffffe;
const PAD = 0xffffffff;
const LN_EPS = "1e-5";
const FLOW_LN_EPS = "1e-6";
const ROPE_THETA = "10000.0";
const EOS_THRESHOLD = "4.0";
const SPLITS = 8;

export interface Rows<B> {
	x: B;
	h: B;
	qkv: B;
	q: B;
	att: B;
	ff: B;
}

export function rowBuffers<B>(g: CodecGraph<B, unknown>, rows: number): Rows<B> {
	const r = (n: number) => g.buffer(rows * n * 4);
	return { x: r(H), h: r(H), qkv: r(3 * H), q: r(H), att: r(H), ff: r(FF) };
}

export function layerRows<B, O>(
	g: CodecGraph<B, O>,
	pre: string,
	o: {
		B: Rows<B>;
		rows: number;
		kc: B;
		vc: B;
		cache: Cache;
		pos0: number;
		kvOnly?: boolean;
		out?: { buf: B; yo: number };
		text?: boolean;
	},
): O[] {
	const { B, rows, cache } = o;
	const gate = cache.kind === "codec" ? "chunk" : o.text ? "text" : "none";
	const at = { rows, pos0: o.pos0 };
	const kv = [
		g.layernorm(B.x, B.h, rows, `${pre}.ln1.w`, `${pre}.ln1.b`, LN_EPS, gate),
		...g.gemm(B.h, `${pre}.qkv`, B.qkv, { M: rows, K: H, N: 3 * H, gate }),
		g.ropeKV(B.qkv, B.q, o.kc, o.vc, at, { theta: ROPE_THETA, cache, gate }),
	];
	if (o.kvOnly) return kv;
	return [
		...kv,
		g.attention(B.q, o.kc, o.vc, B.att, at, { cache, gate }),
		...g.gemm(B.att, `${pre}.o`, B.x, { M: rows, K: H, N: H, res: "add", rbuf: B.x, gate }),
		g.layernorm(B.x, B.h, rows, `${pre}.ln2.w`, `${pre}.ln2.b`, LN_EPS, gate),
		...g.gemm(B.h, `${pre}.fc1`, B.ff, { M: rows, K: H, N: FF, act: "gelu", gate }),
		...g.gemm(B.ff, `${pre}.fc2`, o.out?.buf ?? B.x, {
			M: rows,
			K: FF,
			N: H,
			res: "add",
			rbuf: B.x,
			yo: o.out?.yo ?? 0,
			gate,
		}),
	];
}

export class LanguageModel<B, O> {
	readonly lats: B;
	readonly step: O[];
	readonly align: B;
	private readonly g: Graph<B, O>;
	private readonly rows: Rows<B>;
	private readonly kc: B[];
	private readonly vc: B[];
	private readonly ids: B;
	private readonly bos: B;
	private readonly voiceIn: B;
	private readonly voiceOps: O[];
	private readonly prefills: Map<number, O[]>;
	private readonly tail: O[];
	private readonly cond: B;
	private readonly ada: B;
	private readonly fh: B;
	private readonly ft: B;
	private readonly z: B;
	private readonly lat: B;
	private readonly parts: B;
	private readonly depth: number;
	private readonly alignLayer: number;
	private readonly alignAt: AlignRows;

	constructor(g: Graph<B, O>, depth: number, align: Align) {
		this.g = g;
		this.depth = depth;
		this.alignLayer = align.layer;
		this.alignAt = { lo: PROMPT, width: TEXT_MAX, head: align.head };
		const rows = PREFILL[PREFILL.length - 1]!;
		this.rows = rowBuffers(g, rows);
		this.kc = Array.from({ length: depth }, () => g.buffer(S_MAX * H * g.kvBytes));
		this.vc = Array.from({ length: depth }, () => g.buffer(S_MAX * H * g.kvBytes));
		this.cond = g.buffer(H * 4);
		this.ada = g.buffer(10240 * 4);
		this.fh = g.buffer(H * 4);
		this.ft = g.buffer(H * 4);
		this.z = g.buffer(32 * 4);
		this.lat = g.buffer(32 * 4);
		this.lats = g.buffer(F_MAX * 32 * 4);
		this.ids = g.buffer(rows * 4);
		this.bos = g.buffer(H * 4);
		this.parts = g.buffer(SPLITS * 8 * 66 * 4);
		this.voiceIn = g.buffer(PROMPT * H * 4);
		this.align = g.buffer(F_MAX * TEXT_MAX * 4);
		this.tail = this.tailOps();
		this.step = [...Array.from({ length: depth }, (_, i) => this.stepLayer(i)).flat(), ...this.tail];
		this.voiceOps = [
			...g.gemm(this.voiceIn, "prompt_proj", this.rows.x, { M: PROMPT, K: H, N: H, gate: "none" }),
			...this.layers(PROMPT),
		];
		this.prefills = new Map(
			PREFILL.map((n) => [
				n,
				[g.embedRows(this.ids, this.rows.x, n, { bos: BOS, pad: PAD }), ...this.layers(n, PROMPT)],
			]),
		);
	}

	private layers(rows: number, pos0 = 0): O[] {
		const { g } = this;
		return Array.from({ length: this.depth }, (_, i) => [
			...layerRows(g, `l${i}`, {
				B: this.rows,
				rows,
				kc: this.kc[i]!,
				vc: this.vc[i]!,
				cache: { kind: "lm" },
				pos0,
				kvOnly: !pos0 && i === this.depth - 1,
				text: pos0 > 0,
			}),
			...(pos0 && i === this.alignLayer ? [g.alignRow(this.rows.q, this.kc[i]!, this.align, this.alignAt)] : []),
		]).flat();
	}

	voice(latents: Float32Array<ArrayBuffer>): B {
		const { g } = this;
		const bytes = PROMPT * H * g.kvBytes;
		const kv = g.buffer(2 * this.depth * bytes);
		g.write(this.voiceIn, 0, latents);
		const enc = g.encoder();
		enc.run(this.voiceOps);
		for (let i = 0; i < this.depth; i++) {
			enc.copy(this.kc[i]!, 0, kv, 2 * i * bytes, bytes);
			enc.copy(this.vc[i]!, 0, kv, (2 * i + 1) * bytes, bytes);
		}
		enc.submit();
		return kv;
	}

	start(
		enc: Encoder<B, O>,
		ids: number[],
		voice: B,
		seed: number,
		temperature: number,
		framesAfterEos: number,
	) {
		const { g } = this;
		const n = PREFILL.find((p) => p > ids.length)!;
		const padded = new Uint32Array(n).fill(PAD);
		padded.set(ids);
		padded[ids.length] = BOS;
		g.write(this.ids, 0, padded);
		const state = new Uint32Array(8);
		state[STATE.pos] = PROMPT + ids.length;
		state[STATE.after] = framesAfterEos;
		state[STATE.text] = ids.length;
		state[STATE.seed] = seed >>> 0;
		new Float32Array(state.buffer)[STATE.scale] = Math.sqrt(temperature);
		g.write(g.state, 0, state);
		const bytes = PROMPT * H * g.kvBytes;
		for (let i = 0; i < this.depth; i++) {
			enc.copy(voice, 2 * i * bytes, this.kc[i]!, 0, bytes);
			enc.copy(voice, (2 * i + 1) * bytes, this.vc[i]!, 0, bytes);
		}
		enc.run(this.prefills.get(n)!);
		enc.copy(this.rows.x, ids.length * H * 4, this.bos, 0, H * 4);
		enc.copy(this.bos, 0, this.rows.x, 0, H * 4);
		enc.run(this.tail);
	}

	private stepLayer(i: number): O[] {
		const { g } = this;
		const B = this.rows;
		const pre = `l${i}`;
		return [
			g.gemv(B.x, `${pre}.qkv`, B.qkv, {
				K: H,
				N: 3 * H,
				ln: { w: `${pre}.ln1.w`, b: `${pre}.ln1.b`, eps: LN_EPS },
			}),
			g.attnStep(B.qkv, this.kc[i]!, this.vc[i]!, this.parts, {
				splits: SPLITS,
				theta: ROPE_THETA,
				align: i === this.alignLayer ? { at: this.alignAt, buf: this.align } : undefined,
			}),
			g.gemv(null, `${pre}.o`, B.x, {
				K: H,
				N: H,
				res: "add",
				rbuf: B.x,
				combine: { splits: SPLITS, parts: this.parts },
			}),
			g.gemv(B.x, `${pre}.fc1`, B.ff, {
				K: H,
				N: FF,
				act: "gelu",
				ln: { w: `${pre}.ln2.w`, b: `${pre}.ln2.b`, eps: LN_EPS },
			}),
			g.gemv(B.ff, `${pre}.fc2`, B.x, { K: FF, N: H, res: "add", rbuf: B.x }),
		];
	}

	private tailOps(): O[] {
		const { g } = this;
		const x = this.rows.x;
		const blocks = Array.from({ length: 6 }, (_, i) => {
			const a = i * 1536;
			return [
				g.gemv(this.fh, `fh${i}.fc1.w`, this.ft, {
					K: H,
					N: H,
					bias: `fh${i}.fc1.b`,
					act: "silu",
					ln: {
						w: `fh${i}.ln.w`,
						b: `fh${i}.ln.b`,
						eps: FLOW_LN_EPS,
						mod: this.ada,
						ho: a,
						so: a + 512,
					},
				}),
				g.gemv(this.ft, `fh${i}.fc2.w`, this.fh, {
					K: H,
					N: H,
					bias: `fh${i}.fc2.b`,
					res: "gate",
					rbuf: this.fh,
					gbuf: this.ada,
					go: a + 1024,
				}),
			];
		}).flat();
		const fa = 6 * 1536;
		return [
			g.gemv(x, "fh.cond.w", this.cond, {
				K: H,
				N: H,
				bias: "fh.cond.b",
				act: "silu",
				ln: { w: "norm.w", b: "norm.b", eps: LN_EPS },
			}),
			g.gemv(this.cond, "fh.ada.w", this.ada, { K: H, N: 10240, bias: "fh.ada.b" }),
			g.noise(this.z),
			g.gemv(this.z, "fh.in.w", this.fh, { K: 32, N: H, bias: "fh.in.b" }),
			...blocks,
			g.gemv(this.fh, "fh.out.w", this.lat, {
				K: H,
				N: 32,
				bias: "fh.out.b",
				res: "add",
				rbuf: this.z,
				ln: { eps: FLOW_LN_EPS, mod: this.ada, ho: fa, so: fa + 512 },
			}),
			g.finishStep(x, this.lat, this.lats, { eps: LN_EPS, threshold: EOS_THRESHOLD }),
			g.gemv(this.lat, "latent_proj", x, { K: 32, N: H, res: "vec", vname: "cond" }),
		];
	}
}
