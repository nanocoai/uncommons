// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// kyutai/mimi @ 89091b3e (CC BY 4.0). Streams one 80 ms frame at a time.
// The native projector takes the 512 pre-RVQ features plus their causal delta.
// Decode eight IDs or one continuous 512-value frame into the same stream.
import { parseSafetensorsBuffer } from "../../../inference/loader/safetensors.ts";
import { floatToF16Bits } from "../../../inference/webgpu/inkling-prefill.ts";
import { buildMimi, type MimiCtx } from "./mimi-ops.ts";

const SHA256 = "bac7e85083dcded655d24eaadde7e6eea34c0da1b35fa2d284e641bd2b942a5e";
const D = 512, SAMPLES = 1920;

function tensors(buffer: ArrayBuffer) {
	const { tensors } = parseSafetensorsBuffer(new Uint8Array(buffer));
	function get(name: string) {
		const t = tensors.get(name);
		if (!t || t.dtype !== "F32") throw new Error("Missing Mimi parameter " + name);
		return new Float32Array(buffer, t.fileOffset, t.numel);
	}
	const quantizer = (q: number) => "quantizer." + (q ? "acoustic" : "semantic") + "_residual_vector_quantizer";
	return (name: string) => {
		if (name === "books") {
			const books = new Uint16Array(8 * 256 * 2048);
			for (let q = 0; q < 8; q++) {
				const prefix = `${quantizer(q)}.layers.${q ? q - 1 : 0}.codebook.`;
				const sum = get(prefix + "embed_sum"), usage = get(prefix + "cluster_usage");
				for (let e = 0; e < 2048; e++) {
					const n = Math.max(usage[e]!, 1e-5);
					for (let j = 0; j < 256; j++) books[(q * 256 + j) * 2048 + e] = floatToF16Bits(sum[e * 256 + j]! / n);
				}
			}
			return books;
		}
		if (name.endsWith("_layernorm")) {
			const norm = new Float32Array(2 * D);
			norm.set(get(name + ".weight")); norm.set(get(name + ".bias"), D);
			return norm;
		}
		if (name.endsWith(".bias") || name === "upsample.conv.weight") return get(name);
		if (name.endsWith(".qkv.weight")) {
			const qkv = new Uint16Array(3 * D * D);
			for (const [part, projection] of ["q_proj", "k_proj", "v_proj"].entries()) {
				const w = get(name.replace("qkv", projection));
				for (let o = 0; o < D; o++) {
					// HF rotates split halves. The shader rotates adjacent pairs. V stays in order.
					const row = part === 2 ? o : (o & ~63) + ((o & 63) >> 1) + (o & 1) * 32;
					for (let i = 0; i < D; i++) qkv[(part * D + o) * D + i] = floatToF16Bits(w[row * D + i]!);
				}
			}
			return qkv;
		}
		const w = get(name), shape = tensors.get(name)!.shape;
		if (shape.length === 2) {
			const scale = name.endsWith(".fc1.weight") ? null :
				get(name.replace(/\.(self_attn\.o_proj|mlp\.fc2)\.weight$/, name.endsWith(".fc2.weight") ? ".mlp_layer_scale.scale" : ".self_attn_layer_scale.scale"));
			const out = new Uint16Array(w.length);
			for (let o = 0; o < shape[0]!; o++) {
				const s = scale ? scale[o]! : 1;
				for (let i = o * shape[1]!; i < (o + 1) * shape[1]!; i++) out[i] = floatToF16Bits(w[i]! * s);
			}
			return out;
		}
		// Pack [out,in,k] or transposed [in,out,k] into [out,k,in].
		const transpose = /^decoder\.layers\.(2|5|8|11)\.conv\./.test(name);
		const cin = shape[transpose ? 0 : 1]!, cout = shape[transpose ? 1 : 0]!, k = shape[2]!;
		const stride = Math.max(2, cin); // zero second channel on the microphone input
		const out = new Uint16Array(cout * k * stride);
		for (let o = 0; o < cout; o++) for (let i = 0; i < cin; i++) {
			const src = (transpose ? i * cout + o : o * cin + i) * k;
			for (let t = 0; t < k; t++) out[(o * k + t) * stride + i] = floatToF16Bits(w[src + t]!);
		}
		return out;
	};
}

type Op = (pass: GPUComputePassEncoder) => void;

/** Load the published model.safetensors once. No network or Python calls per frame. */
export async function createStreamingMimi(device: GPUDevice, checkpoint: ArrayBuffer) {
	if (checkpoint.byteLength !== 384649828) throw new RangeError("Wrong Mimi checkpoint size");
	const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", checkpoint));
	if (Array.from(hash, b => b.toString(16).padStart(2, "0")).join("") !== SHA256) throw new Error("Wrong Mimi checkpoint digest");
	const buffers: GPUBuffer[] = [];
	const make = (size: number, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) => {
		const b = device.createBuffer({ size, usage });
		buffers.push(b); return b;
	};
	function uni(...values: number[]) {
		const b = make(Math.ceil(values.length / 4) * 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
		device.queue.writeBuffer(b, 0, new Uint32Array(values));
		return b;
	}
	function side(n: number) {
		return { clock: uni(0, 2), history: [] as GPUBuffer[], ops: [] as Op[], pos: 0,
			read: make(n * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ), busy: false };
	}
	let destroyed = false;
	function destroy() { destroyed = true; for (const b of buffers.splice(0)) b.destroy(); }
	try {
		const enc = side(D), dec = side(SAMPLES), ids = make(9 * 4);
		let current = enc;
		const ctx: MimiCtx = {
			device, buf: make, uni,
			checkpoint: { tensor: tensors(checkpoint), clock: s => s === "encoder" ? enc.clock : dec.clock,
				remember: b => current.history.push(b) },
			fill: () => { throw new Error("Random initialization is disabled for streaming Mimi"); },
			push(pipe, bindings, x, y = 1) {
				const group = device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
					entries: bindings.map((b, binding) => ({ binding, resource: "buffer" in b ? b : { buffer: b } })) });
				current.ops.push(pass => { pass.setPipeline(pipe); pass.setBindGroup(0, group); pass.dispatchWorkgroups(x, y); });
			},
		};
		const graph = buildMimi(ctx);
		graph.encode(); graph.shift();
		current = dec;
		let latent!: GPUBuffer, firstDecodeOp = 0;
		graph.decode(ids, input => {
			latent = input;
			firstDecodeOp = dec.ops.length;
		});
		graph.shift();
		// All packed weights have been uploaded. Let the caller drop the original file.
		ctx.checkpoint = undefined;
		let prev: Float32Array | undefined;
		function ready(s: typeof enc) {
			if (destroyed || s.busy) throw new Error("Mimi stream is busy or closed");
		}
		function clear(s: typeof enc) {
			const cmd = device.createCommandEncoder();
			for (const b of s.history) cmd.clearBuffer(b);
			device.queue.submit([cmd.finish()]); s.pos = 0;
		}
		async function step(s: typeof enc, output: GPUBuffer, start = 0) {
			s.busy = true;
			try {
				device.queue.writeBuffer(s.clock, 0, new Uint32Array([s.pos, 2]));
				const cmd = device.createCommandEncoder(), pass = cmd.beginComputePass();
				for (let i = start; i < s.ops.length; i++) s.ops[i]!(pass);
				pass.end();
				cmd.copyBufferToBuffer(output, 0, s.read, 0, s.read.size);
				device.queue.submit([cmd.finish()]);
				await s.read.mapAsync(GPUMapMode.READ);
				const result = new Float32Array(s.read.getMappedRange()).slice();
				s.read.unmap(); s.pos += 2;
				if (!result.every(Number.isFinite)) throw new Error("Nonfinite Mimi frame");
				return result;
			} finally { s.busy = false; }
		}
		return {
			async encode(pcm: Float32Array) {
				ready(enc);
				if (!(pcm instanceof Float32Array) || pcm.length !== SAMPLES || !pcm.every(Number.isFinite))
					throw new RangeError("Expected 1,920 finite audio samples");
				graph.writeAudio(pcm);
				const v = await step(enc, graph.lat);
				const frame = new Float32Array(2 * D);
				frame.set(v);
				if (prev) for (let i = 0; i < D; i++) frame[D + i] = v[i]! - prev[i]!;
				prev = v;
				return frame;
			},
			async decode(codes: Uint32Array) {
				ready(dec);
				if (!(codes instanceof Uint32Array) || codes.length !== 8 || codes.some(i => i >= 2048))
					throw new RangeError("Expected eight Mimi codes in [0, 2048)");
				device.queue.writeBuffer(ids, 4, codes.buffer as ArrayBuffer, codes.byteOffset, codes.byteLength);
				return step(dec, graph.audioOut);
			},
			/** Write the current 12.5 Hz latent, preserving the previous row for the upsampler. */
			async decodeLatent(frame: Float32Array) {
				ready(dec);
				if (!(frame instanceof Float32Array) || frame.length !== D || !frame.every(Number.isFinite))
					throw new RangeError("Expected 512 finite Mimi features");
				device.queue.writeBuffer(latent, D * 4, frame.buffer as ArrayBuffer, frame.byteOffset, frame.byteLength);
				return step(dec, graph.audioOut, firstDecodeOp);
			},
			resetDecoder() { ready(dec); clear(dec); },
			reset() { ready(enc); ready(dec); clear(enc); clear(dec); prev = undefined; },
			destroy,
		};
	} catch (error) { destroy(); throw error; }
}
