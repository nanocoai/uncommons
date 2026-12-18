// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Mimi streaming encode + decode of one 80 ms frame (1,920 samples at 24 kHz) for row-bench.ts, at the exact
// kyutai/mimi shapes (safetensors header, config.json): SEANet convs with ratios 4·5·6·8, an 8-layer 512-wide
// transformer (8 heads, 2048 GELU MLP, 250-position window) on each side at 25 Hz, a stride-2 conv to 12.5 Hz,
// and split RVQ (1 semantic + 7 acoustic 2048-entry codebooks, dim 256). Packed f16 weights, f32 activations.
// Streaming state: every conv input keeps (kernel − stride) history rows, shifted after the row; KV caches hold
// a full 250-position window. Weight layouts are our load-time choice ([out, k, in] convs, [dim, entry] books).
// Only the timing harness uses random weights and prefilled history.
export type MimiCheckpoint = {
	tensor: (name: string) => Float32Array<ArrayBuffer> | Uint16Array<ArrayBuffer>;
	clock: (side: "encoder" | "decoder") => GPUBuffer;
	remember: (b: GPUBuffer) => void;
};
type Bind = GPUBuffer | GPUBufferBinding;
export type MimiCtx = {
	device: GPUDevice;
	checkpoint?: MimiCheckpoint;
	buf: (bytes: number) => GPUBuffer;
	uni: (...vals: number[]) => GPUBuffer;
	fill: (b: GPUBuffer, words: number, f16pairs: boolean) => void;
	push: (pipe: GPUComputePipeline, bs: Bind[], x: number, y?: number, tag?: string) => void;
};

const ELU = 1, GELU = 2, ADD_Y = 4, ADD_R = 8, TRANSPOSED = 16;
const D = 512, FF = 2048, WIN = 250, TL = 8, CBK = 2048, CBD = 256, NQ = 8, SAMPLES = 1920;

const WGSL = {
	// y[t, o] = b[o] + Σ_k Σ_i W[o, k, i] · act(x[t·s + k, i]); transposed (k = 2s): x rows n = t/s + 1 − q, k = t%s + q·s.
	// Each workgroup covers one output channel and up to eight positions. 64 threads split f16 input pairs.
	conv: /* wgsl */ `@group(0) @binding(0) var<storage, read> X: array<f32>; @group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>; @group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<storage, read> R: array<f32>;
struct U { cin: u32, cout: u32, k: u32, s: u32, tout: u32, yoff: u32, flags: u32, roff: u32 } @group(0) @binding(5) var<uniform> u: U;
override TIMES: u32 = 8u;
var<workgroup> red: array<f32, 512>;
fn act(x: f32) -> f32 { if ((u.flags & 1u) != 0u) { return select(exp(min(x, 0.0)) - 1.0, x, x > 0.0); } return x; }
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) {
	let o = w.x; let t0 = w.y * TIMES; let hc = u.cin / 2u;
	// Only the two-position pipeline has a statically full tile, including the last workgroup.
	let nt = select(min(TIMES, u.tout - t0), 2u, TIMES == 2u);
	var acc: array<f32, 8>;
	if ((u.flags & 16u) == 0u) {
		for (var k = 0u; k < u.k; k++) { let wb = (o * u.k + k) * hc;
			for (var ip = t; ip < hc; ip += 64u) { let wv = unpack2x16float(W[wb + ip]);
				for (var j = 0u; j < nt; j++) { let xb = ((t0 + j) * u.s + k) * u.cin + ip * 2u; acc[j] += wv.x * act(X[xb]) + wv.y * act(X[xb + 1u]); } } }
	} else {
		for (var j = 0u; j < nt; j++) { let tt = t0 + j;
			for (var q = 0u; q < 2u; q++) { let wb = (o * u.k + tt % u.s + q * u.s) * hc; let xr = (tt / u.s + 1u - q) * u.cin;
				for (var ip = t; ip < hc; ip += 64u) { let wv = unpack2x16float(W[wb + ip]); acc[j] += wv.x * act(X[xr + ip * 2u]) + wv.y * act(X[xr + ip * 2u + 1u]); } } }
	}
	for (var j = 0u; j < TIMES; j++) { red[j * 64u + t] = acc[j]; }
	workgroupBarrier();
	for (var st = 32u; st > 0u; st >>= 1u) { if (t < st) { for (var j = 0u; j < TIMES; j++) { red[j * 64u + t] += red[j * 64u + t + st]; } } workgroupBarrier(); }
	if (t < nt) {
		let tt = t0 + t; var v = red[t * 64u] + Bias[o];
		if ((u.flags & 2u) != 0u) { let z = clamp(0.7978845608 * (v + 0.044715 * v * v * v), -15.0, 15.0); v = 0.5 * v * (1.0 + tanh(z)); }
		let yi = (u.yoff + tt) * u.cout + o;
		if ((u.flags & 4u) != 0u) { v += Y[yi]; }
		if ((u.flags & 8u) != 0u) { v += R[(u.roff + tt) * u.cout + o]; }
		Y[yi] = v;
	}
}`,
	// same conv for small reductions (cin/2 < 64, not transposed): one thread per output (t, o), o fastest, no barriers.
	// The tiled kernel above leaves 32–63 of its 64 threads idle on these and pays a 6-step reduction per 8 outputs.
	convs: /* wgsl */ `@group(0) @binding(0) var<storage, read> X: array<f32>; @group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>; @group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<storage, read> R: array<f32>;
struct U { cin: u32, cout: u32, k: u32, s: u32, tout: u32, yoff: u32, flags: u32, roff: u32 } @group(0) @binding(5) var<uniform> u: U;
fn act(x: f32) -> f32 { if ((u.flags & 1u) != 0u) { return select(exp(min(x, 0.0)) - 1.0, x, x > 0.0); } return x; }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
	let i = g.x + g.y * nw.x * 64u; if (i >= u.tout * u.cout) { return; }
	let o = i % u.cout; let tt = i / u.cout; let hc = u.cin / 2u; var v = Bias[o];
	for (var k = 0u; k < u.k; k++) { let wb = (o * u.k + k) * hc; let xb = (tt * u.s + k) * u.cin;
		for (var ip = 0u; ip < hc; ip++) { let wv = unpack2x16float(W[wb + ip]); v += wv.x * act(X[xb + ip * 2u]) + wv.y * act(X[xb + ip * 2u + 1u]); } }
	if ((u.flags & 2u) != 0u) { let z = clamp(0.7978845608 * (v + 0.044715 * v * v * v), -15.0, 15.0); v = 0.5 * v * (1.0 + tanh(z)); }
	let yi = (u.yoff + tt) * u.cout + o;
	if ((u.flags & 4u) != 0u) { v += Y[yi]; }
	if ((u.flags & 8u) != 0u) { v += R[(u.roff + tt) * u.cout + o]; }
	Y[yi] = v;
}`,
	// streaming state: move the last h rows to the front (one thread per channel, ascending rows, so overlap is safe)
	shift: /* wgsl */ `@group(0) @binding(0) var<storage, read_write> X: array<f32>;
struct U { c: u32, h: u32, tin: u32, _p: u32 } @group(0) @binding(1) var<uniform> u: U;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let c = g.x; if (c >= u.c) { return; } for (var r = 0u; r < u.h; r++) { X[r * u.c + c] = X[(r + u.tin) * u.c + c]; }
}`,
	copy: /* wgsl */ `@group(0) @binding(0) var<storage, read> A: array<f32>; @group(0) @binding(1) var<storage, read_write> B: array<f32>;
struct U { n: u32, off: u32, _a: u32, _b: u32 } @group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < u.n) { B[u.off + g.x] = A[g.x]; } }`,
	// Unlike the SEANet convolutions, Mimi's final stride-2 layer uses
	// replicate padding. At startup both missing slots are the first vector.
	downsampleInput: /* wgsl */ `@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> Y: array<f32>;
struct U { pos: u32, n: u32, _a: u32, _b: u32 } @group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	Y[1024u + g.x] = X[g.x];
	if (u.pos == 0u) { Y[g.x] = X[g.x % 512u]; }
}`,
	// LayerNorm with bias over 512 dims, workgroup per row; G = [weight 512, bias 512]
	lnorm: /* wgsl */ `@group(0) @binding(0) var<storage, read> X: array<f32>; @group(0) @binding(1) var<storage, read_write> Y: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
var<workgroup> s: array<f32, 256>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) t: u32) {
	let b = w.x * 512u; let a0 = X[b + t]; let a1 = X[b + t + 256u];
	s[t] = a0 + a1; workgroupBarrier(); for (var k = 128u; k > 0u; k >>= 1u) { if (t < k) { s[t] += s[t + k]; } workgroupBarrier(); }
	let m = s[0] / 512.0; workgroupBarrier();
	s[t] = (a0 - m) * (a0 - m) + (a1 - m) * (a1 - m); workgroupBarrier(); for (var k = 128u; k > 0u; k >>= 1u) { if (t < k) { s[t] += s[t + k]; } workgroupBarrier(); }
	let r = inverseSqrt(s[0] / 512.0 + 1e-5);
	Y[b + t] = (a0 - m) * r * G[t] + G[512u + t]; Y[b + t + 256u] = (a1 - m) * r * G[t + 256u] + G[768u + t];
}`,
	// rotate q, k (8 heads × 64) for T positions and append k, v (f16) to the 250-slot ring cache
	mrope: /* wgsl */ `override SLOTS: u32 = 250u;
@group(0) @binding(0) var<storage, read_write> P: array<f32>; @group(0) @binding(1) var<storage, read_write> K: array<u32>;
@group(0) @binding(2) var<storage, read_write> V: array<u32>;
struct U { pos: u32, n: u32, _a: u32, _b: u32 } @group(0) @binding(3) var<uniform> u: U;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	if (g.x >= u.n * 512u) { return; }
	let t = g.x / 512u; let part = (g.x % 512u) / 256u; let pi = g.x % 256u; let p = pi % 32u;
	let off = t * 1536u + part * 512u + pi * 2u; let ang = f32(u.pos + t) * pow(10000.0, -f32(p) / 32.0);
	let a = P[off]; let b = P[off + 1u]; let ra = a * cos(ang) - b * sin(ang); let rb = a * sin(ang) + b * cos(ang);
	P[off] = ra; P[off + 1u] = rb;
	if (part == 1u) { let slot = ((u.pos + t) % SLOTS) * 256u + pi; K[slot] = pack2x16float(vec2<f32>(ra, rb));
		V[slot] = pack2x16float(vec2<f32>(P[t * 1536u + 1024u + pi * 2u], P[t * 1536u + 1025u + pi * 2u])); }
}`,
	// windowed attention: workgroup per (head, query row); thread p scores ring slot p, then threads 0..63 own a dim
	mattn: /* wgsl */ `override SLOTS: u32 = 250u;
@group(0) @binding(0) var<storage, read> P: array<f32>; @group(0) @binding(1) var<storage, read> K: array<u32>;
@group(0) @binding(2) var<storage, read> V: array<u32>; @group(0) @binding(3) var<storage, read_write> O: array<f32>;
struct U { pos: u32, n: u32, _a: u32, _b: u32 } @group(0) @binding(4) var<uniform> u: U;
var<workgroup> sc: array<f32, 256>; var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) p: u32) {
	let h = w.x; let t = w.y; var s = -1e30;
	var future = false; for (var f = t + 1u; f < u.n; f++) { future = future || p == (u.pos + f) % 250u; }
	// Streaming writes a pair at once. Keep one spare slot so the second key
	// cannot overwrite the oldest key still visible to the first query.
	if (SLOTS > 250u) {
		let age = ((u.pos + t) % SLOTS + SLOTS - p) % SLOTS;
		future = age >= min(250u, u.pos + t + 1u);
	}
	if (p < SLOTS && !future) { var a = 0.0; for (var i = 0u; i < 32u; i++) { let k = unpack2x16float(K[p * 256u + h * 32u + i]);
		a += k.x * P[t * 1536u + h * 64u + i * 2u] + k.y * P[t * 1536u + h * 64u + i * 2u + 1u]; } s = a * 0.125; }
	red[p] = s; workgroupBarrier(); for (var k = 128u; k > 0u; k >>= 1u) { if (p < k) { red[p] = max(red[p], red[p + k]); } workgroupBarrier(); }
	let m = red[0]; workgroupBarrier(); let e = select(0.0, exp(s - m), s > -1e29); sc[p] = e; red[p] = e; workgroupBarrier();
	for (var k = 128u; k > 0u; k >>= 1u) { if (p < k) { red[p] += red[p + k]; } workgroupBarrier(); }
	if (p < 64u) { var acc = 0.0; for (var j = 0u; j < SLOTS; j++) { let v = unpack2x16float(V[j * 256u + h * 32u + p / 2u]); acc += sc[j] * select(v.x, v.y, (p & 1u) == 1u); }
		O[t * 512u + h * 64u + p] = acc / red[0]; }
}`,
	// RVQ encode, distances: thread per entry pair, ||c||² − 2 x·c, codebook stored [dim][entry] so reads coalesce
	vqdist: /* wgsl */ `@group(0) @binding(0) var<storage, read> Z: array<f32>; @group(0) @binding(1) var<storage, read> B: array<u32>;
@group(0) @binding(2) var<storage, read_write> Dist: array<f32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let e = g.x; var a = 0.0; var b = 0.0;
	for (var d = 0u; d < 256u; d++) { let c = unpack2x16float(B[d * 1024u + e]); let x = 2.0 * Z[d]; a += c.x * (c.x - x); b += c.y * (c.y - x); }
	Dist[e * 2u] = a; Dist[e * 2u + 1u] = b;
}`,
	// RVQ encode, pick: argmin over 2048, write the code, subtract the chosen entry from the residual
	vqpick: /* wgsl */ `@group(0) @binding(0) var<storage, read> Dist: array<f32>; @group(0) @binding(1) var<storage, read> B: array<u32>;
@group(0) @binding(2) var<storage, read_write> Z: array<f32>; @group(0) @binding(3) var<storage, read_write> Codes: array<u32>;
struct U { slot: u32, _a: u32, _b: u32, _c: u32 } @group(0) @binding(4) var<uniform> u: U;
var<workgroup> bv: array<f32, 256>; var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) t: u32) {
	var v = 3.4e38; var idx = 0u; for (var i = t; i < 2048u; i += 256u) { if (Dist[i] < v) { v = Dist[i]; idx = i; } }
	bv[t] = v; bi[t] = idx; workgroupBarrier();
	for (var k = 128u; k > 0u; k >>= 1u) { if (t < k && bv[t + k] < bv[t]) { bv[t] = bv[t + k]; bi[t] = bi[t + k]; } workgroupBarrier(); }
	let e = bi[0]; let c = unpack2x16float(B[t * 1024u + e / 2u]); Z[t] -= select(c.x, c.y, (e & 1u) == 1u);
	if (t == 0u) { Codes[u.slot] = e; }
}`,
	// RVQ decode: semantic entry → row 0, sum of 7 acoustic entries → row 1 (codes are the depth steps' Ids[1..8])
	vqdec: /* wgsl */ `@group(0) @binding(0) var<storage, read> Ids: array<u32>; @group(0) @binding(1) var<storage, read> B: array<u32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) d: u32) {
	var acc = 0.0;
	for (var q = 0u; q < 8u; q++) { let e = Ids[1u + q] % 2048u; let c = unpack2x16float(B[q * 262144u + d * 1024u + e / 2u]);
		let v = select(c.x, c.y, (e & 1u) == 1u); if (q == 0u) { Out[d] = v; } else { acc += v; } }
	Out[256u + d] = acc;
}`,
	// depthwise transposed conv (upsample to 25 Hz, k 4, stride 2, 512 channels); W f32 [c, k]
	dwt: /* wgsl */ `@group(0) @binding(0) var<storage, read> X: array<f32>; @group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
	let t = g.x / 512u; let c = g.x % 512u; if (t >= 2u) { return; }
	Y[t * 512u + c] = W[c * 4u + t % 2u] * X[(t / 2u + 1u) * 512u + c] + W[c * 4u + t % 2u + 2u] * X[(t / 2u) * 512u + c];
}`,
};

export function buildMimi(c: MimiCtx, { pos = 3000, smallConv = true } = {}) {
	const P: Record<string, GPUComputePipeline> = {};
	const slots = c.checkpoint ? WIN + 1 : WIN;
	for (const [k, code] of Object.entries(WGSL)) {
		if (k === "downsampleInput" && !c.checkpoint) continue;
		const constants = c.checkpoint && (k === "mrope" || k === "mattn") ? { SLOTS: slots } : undefined;
		const module = c.device.createShaderModule({ code });
		P[k] = c.device.createComputePipeline({ label: `mimi ${k}`, layout: "auto",
			compute: { module, entryPoint: "main", constants } });
		// A 25 Hz projection produces just two positions per frame. Skip six empty reductions.
		if (k === "conv") P.conv2 = c.device.createComputePipeline({ label: "mimi conv2", layout: "auto",
			compute: { module, entryPoint: "main", constants: { TIMES: 2 } } });
	}
	let params = 0;
	const sizes = new Map<GPUBuffer, number>();
	const buf = (bytes: number) => { const b = c.buf(bytes); sizes.set(b, bytes); return b; };
	const weight = (name: string, n: number, half = true) => {
		const b = buf(n * (half ? 2 : 4));
		if (c.checkpoint) {
			const data = c.checkpoint.tensor(name);
			if (data.length !== n || data.byteLength !== b.size) throw new Error(`mimi: wrong tensor size for ${name}`);
			c.device.queue.writeBuffer(b, 0, data);
		} else if (half) c.fill(b, Math.ceil(n / 2), true);
		params += n;
		return b;
	};
	const zeros = buf(FF * 4);
	const shifts: Array<() => void> = [];
	const act = (ch: number, h: number, tin: number) => {
		const b = buf((h + tin) * ch * 4);
		if (h) c.checkpoint?.remember(b);
		if (h) shifts.push(() => c.push(P.shift!, [b, c.uni(ch, h, tin)], Math.ceil(ch / 64)));
		return b;
	};
	const need = (b: Bind, bytes: number, what: string) => {
		const have = "size" in b && typeof (b as GPUBufferBinding).size === "number" && !sizes.has(b as GPUBuffer) ? (b as GPUBufferBinding).size! : sizes.get(("buffer" in b ? b.buffer : b) as GPUBuffer)!;
		if (have < bytes) throw new Error(`mimi ${what}: buffer ${have} B < ${bytes} B`);
	};
	// conv: x has (rows read) × cin; y gets rows [yoff, yoff + tout) × cout
	const conv = (name: string, x: Bind, cin: number, cout: number, k: number, s: number, tout: number, y: GPUBuffer, yoff: number, flags = 0, r?: GPUBuffer, roff = 0, bias = true) => {
		const rows = flags & TRANSPOSED ? tout / s + 1 : (tout - 1) * s + k;
		need(x, rows * cin * 4, `conv ${cin}→${cout} k${k} input`); need(y, (yoff + tout) * cout * 4, `conv ${cin}→${cout} output`);
		if (r) need(r, (roff + tout) * cout * 4, "residual");
		const w = weight(name + ".weight", cout * k * cin);
		const b = bias ? weight(name + ".bias", cout, false) : zeros;
		const u = c.uni(cin, cout, k, s, tout, yoff, flags, roff), tag = `conv ${cin}→${cout} k${k}${flags & TRANSPOSED ? "T" : ""} t${tout}`;
		if (smallConv && cin / 2 < 64 && !(flags & TRANSPOSED)) {
			const wgs = Math.ceil((tout * cout) / 64), gx = Math.min(wgs, 65535);
			c.push(P.convs!, [x, w, b, y, r ?? zeros, u], gx, Math.ceil(wgs / gx), tag + " small");
		} else c.push(tout === 2 ? P.conv2! : P.conv!, [x, w, b, y, r ?? zeros, u], cout, Math.ceil(tout / 8), tag);
	};
	const ones = buf(2 * D * 4); c.device.queue.writeBuffer(ones, 0, new Float32Array(2 * D).map((_, i) => (i < D ? 1 : 0)));
	const transformer = (side: "encoder" | "decoder", x: GPUBuffer) => {
		const xn = buf(2 * D * 4), qkv = buf(2 * 3 * D * 4), ao = buf(2 * D * 4), hid = buf(2 * FF * 4), p = c.checkpoint ? c.checkpoint.clock(side) : c.uni(pos, 2);
		for (let l = 0; l < TL; l++) {
			const key = `${side}_transformer.layers.${l}.`;
			const K = buf(slots * D * 2), V = buf(slots * D * 2);
			if (c.checkpoint) { c.checkpoint.remember(K); c.checkpoint.remember(V); }
			else { c.fill(K, (WIN * D) / 2, true); c.fill(V, (WIN * D) / 2, true); }
			params += (c.checkpoint ? 2 : 6) * D; // layer scales folded into projections
			const norm = (name: string) => c.checkpoint ? weight(key + name, 2 * D, false) : ones;
			c.push(P.lnorm!, [x, xn, norm("input_layernorm")], 2);
			conv(key + "self_attn.qkv", xn, D, 3 * D, 1, 1, 2, qkv, 0, 0, undefined, 0, false);
			c.push(P.mrope!, [qkv, K, V, p], (2 * 512) / 64);
			c.push(P.mattn!, [qkv, K, V, ao, p], 8, 2);
			conv(key + "self_attn.o_proj", ao, D, D, 1, 1, 2, x, 0, ADD_Y, undefined, 0, false);
			c.push(P.lnorm!, [x, xn, norm("post_attention_layernorm")], 2);
			conv(key + "mlp.fc1", xn, D, FF, 1, 1, 2, hid, 0, GELU, undefined, 0, false);
			conv(key + "mlp.fc2", hid, FF, D, 1, 1, 2, x, 0, ADD_Y, undefined, 0, false);
		}
	};
	const books = weight("books", NQ * CBK * CBD); // [quantizer][dim][entry]
	const bookAt = (q: number): GPUBufferBinding => ({ buffer: books, offset: q * CBK * CBD * 2, size: CBK * CBD * 2 });

	// ---- encode: 1,920 samples → 8 codes ----
	const audioIn = act(2, 6, SAMPLES); // channel 1 is a zero pad so every conv reads f16 pairs
	const codes = buf(64), lat = buf(D * 4); // lat: the 12.5 Hz latent before RVQ (read back as a kernel-change receipt)
	const encode = () => {
		let t = SAMPLES, a = act(64, 2, t), ch = 64;
		conv("encoder.layers.0.conv", audioIn, 2, 64, 7, 1, t, a, 2);
		const ratios = [4, 5, 6, 8];
		let last!: GPUBuffer;
		for (const [i, r] of ratios.entries()) {
			const block = `encoder.layers.${3 * i + 1}.block`;
			const tmp = act(ch / 2, 0, t), d = act(ch, r, t);
			conv(block + ".1.conv", a, ch, ch / 2, 3, 1, t, tmp, 0, ELU);
			conv(block + ".3.conv", tmp, ch / 2, ch, 1, 1, t, d, r, ELU | ADD_R, a, 2);
			t /= r;
			last = act(2 * ch, 2, t);
			conv(`encoder.layers.${3 * i + 3}.conv`, d, ch, 2 * ch, 2 * r, r, t, last, 2, ELU);
			a = last; ch *= 2;
		}
		const stream = buf(2 * D * 4);
		conv("encoder.layers.14.conv", last, 1024, D, 3, 1, 2, stream, 0, ELU);
		transformer("encoder", stream);
		const ds = act(D, 2, 2);
		const zs = buf(CBD * 4), za = buf(CBD * 4), dist = buf(CBK * 4);
		if (c.checkpoint) c.push(P.downsampleInput!, [stream, ds, c.checkpoint.clock("encoder")], (2 * D) / 64);
		else c.push(P.copy!, [stream, ds, c.uni(2 * D, 2 * D)], (2 * D) / 64);
		conv("downsample.conv", ds, D, D, 4, 2, 1, lat, 0, 0, undefined, 0, false);
		if (c.checkpoint) return; // the native caller path uses continuous features, before RVQ
		conv("semantic.input_proj", lat, D, CBD, 1, 1, 1, zs, 0, 0, undefined, 0, false);
		conv("acoustic.input_proj", lat, D, CBD, 1, 1, 1, za, 0, 0, undefined, 0, false);
		for (let q = 0; q < NQ; q++) {
			const z = q === 0 ? zs : za;
			c.push(P.vqdist!, [z, bookAt(q), dist], CBK / 2 / 256);
			c.push(P.vqpick!, [dist, bookAt(q), z, codes, c.uni(q)], 1);
		}
	};

	// ---- decode: the model's 8 codes → 1,920 samples ----
	const audioOut = buf(SAMPLES * 4);
	const decode = (ids: GPUBuffer, afterProjection?: (input: GPUBuffer) => void) => {
		const dec = buf(2 * CBD * 4), up = act(D, 1, 1), stream = buf(2 * D * 4), wdw = weight("upsample.conv.weight", D * 4, false);
		if (!c.checkpoint) c.device.queue.writeBuffer(wdw, 0, new Float32Array(D * 4).fill(0.5));
		c.push(P.vqdec!, [ids, books, dec], 1);
		conv("quantizer.semantic_residual_vector_quantizer.output_proj", { buffer: dec, offset: 0, size: CBD * 4 }, CBD, D, 1, 1, 1, up, 1, 0, undefined, 0, false);
		conv("quantizer.acoustic_residual_vector_quantizer.output_proj", { buffer: dec, offset: CBD * 4, size: CBD * 4 }, CBD, D, 1, 1, 1, up, 1, ADD_Y, undefined, 0, false);
		// Continuous input can enter here. The first half of up is the previous row.
		afterProjection?.(up);
		c.push(P.dwt!, [up, wdw, stream], (2 * D) / 64);
		transformer("decoder", stream);
		const c0 = act(D, 6, 2);
		c.push(P.copy!, [stream, c0, c.uni(2 * D, 6 * D)], (2 * D) / 64);
		let t = 2, ch = 1024, y = act(ch, 1, t);
		conv("decoder.layers.0.conv", c0, D, ch, 7, 1, t, y, 1);
		const outs = [512, 256, 128, 64], ratios = [8, 6, 5, 4];
		for (let i = 0; i < 4; i++) {
			const r = ratios[i]!, out = outs[i]!;
			const block = `decoder.layers.${3 * i + 3}.block`;
			t *= r;
			const a = act(out, 2, t), tmp = act(out / 2, 0, t), h = i < 3 ? 1 : 2, n = act(out, h, t);
			conv(`decoder.layers.${3 * i + 2}.conv`, y, ch, out, 2 * r, r, t, a, 2, ELU | TRANSPOSED);
			conv(block + ".1.conv", a, out, out / 2, 3, 1, t, tmp, 0, ELU);
			conv(block + ".3.conv", tmp, out / 2, out, 1, 1, t, n, h, ELU | ADD_R, a, 2);
			y = n; ch = out;
		}
		if (t !== SAMPLES) throw new Error(`mimi decoder ends at ${t} samples`);
		conv("decoder.layers.14.conv", y, 64, 1, 3, 1, SAMPLES, audioOut, 0, ELU);
	};
	const shift = () => { for (const s of shifts.splice(0)) s(); };
	// audio frames are written as [sample, 0] pairs after the 6 history rows
	const writeAudio = (samples: Float32Array) => {
		const pairs = new Float32Array(SAMPLES * 2); for (let i = 0; i < SAMPLES; i++) pairs[i * 2] = samples[i]!;
		c.device.queue.writeBuffer(audioIn, 6 * 2 * 4, pairs);
	};
	return { encode, decode, shift, writeAudio, audioOut, codes, lat, params: () => params };
}
