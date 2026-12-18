// SPDX-License-Identifier: Apache-2.0
// Adapted from blixt/phonon (Copyright 2026 Blixt) for Uncommons TalkerV9.

export interface Align {
	readonly layer: number;
	readonly head: number;
	readonly lag: number;
}

export type Act = "none" | "gelu" | "silu";
export type Residual = "none" | "add" | "add_y" | "gate" | "gate_y" | "vec";

export const STATE = { pos: 0, frame: 1, end: 2, chunk: 3, text: 4, after: 5, seed: 6, scale: 7 } as const;

export interface AlignRows {
	lo: number;
	width: number;
	head: number;
}

export type Gate = "none" | "step" | "chunk" | "text";
export type Cache = { kind: "lm" } | { kind: "codec"; window: number; ring: number };
export const Q8_GROUP = 32;

export interface ConvShape {
	cin: number;
	k?: number;
	dil?: number;
	elu?: boolean;
	stride?: number;
}

export interface Gemv<B> {
	K: number;
	N: number;
	xo?: number;
	act?: Act;
	bias?: string;
	res?: Residual;
	rbuf?: B;
	gbuf?: B;
	go?: number;
	vname?: string;
	ln?: { w?: string; b?: string; eps: string; mod?: B; so?: number; ho?: number };
	combine?: { splits: number; parts: B };
}

export interface Gemm<B> {
	M: number;
	K: number;
	N: number;
	gate: Gate;
	act?: Act;
	bias?: string;
	res?: Residual;
	rbuf?: B;
	yo?: number;
	ro?: number;
	load?: "linear" | "conv" | "convT";
	conv?: ConvShape;
}

export interface Rows {
	rows: number;
	pos0: number;
}

export interface Stage<B> {
	ctx: number;
	rate: number;
	ch: number;
	buf: B;
}

export interface Staging {
	map(): Promise<void>;
	range(): ArrayBuffer;
	unmap(): void;
}

export interface Encoder<B, O> {
	run(ops: O[]): void;
	copy(src: B, srcOffset: number, dst: B, dstOffset: number, bytes: number): void;
	clear(buf: B, offset: number, bytes: number): void;
	read(src: B, srcOffset: number, dst: Staging, dstOffset: number, bytes: number): void;
	submit(): void;
}

export interface Graph<B, O> {
	readonly weights: B;
	readonly state: B;
	readonly depth: number;
	readonly kvBytes: number;
	buffer(bytes: number): B;
	write(buf: B, offset: number, data: ArrayBufferView<ArrayBuffer>): void;
	encoder(): Encoder<B, O>;
	staging(bytes: number): Staging;
	ready(): Promise<void>;

	gemv(x: B | null, w: string, y: B, o: Gemv<B>): O;
	gemm(x: B, w: string, y: B, o: Gemm<B>): O[];
	layernorm(x: B, y: B, rows: number, w: string, b: string, eps: string, gate: Gate): O;
	ropeKV(qkv: B, q: B, kc: B, vc: B, at: Rows, o: { theta: string; cache: Cache; gate?: Gate }): O;
	attention(q: B, kc: B, vc: B, out: B, at: Rows, o: { cache: Cache; gate?: Gate }): O;
	attnStep(
		qkv: B,
		kc: B,
		vc: B,
		parts: B,
		o: { splits: number; theta: string; align?: { at: AlignRows; buf: B } },
	): O;
	alignRow(q: B, kc: B, al: B, at: AlignRows): O;
	embedRows(ids: B, x: B, rows: number, o: { bos: number; pad: number }): O;
	noise(z: B): O;
	finishStep(x: B, lat: B, lats: B, o: { eps: string; threshold: string }): O;
	upsample(lats: B, y: B, T: number): O;
	shiftRows(stages: Stage<B>[], T: number): O;
}

/** The streaming decoder only requires the row and convolution operations. */
export type CodecGraph<B, O> = Pick<Graph<B, O>,
	"buffer" | "gemm" | "layernorm" | "ropeKV" | "attention" |
	"state" | "write" | "upsample" | "shiftRows"
>;
