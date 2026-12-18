// SPDX-License-Identifier: MIT
import { type Add, kernels } from "./kernels.ts";
import { type ConvFillRead, upload } from "./weights.ts";

type Step = (pass: GPUComputePassEncoder) => void;
const width = 576;
const prefix = 24 + 4;
export const tokenLimit = 24;
const vocab = 49152;

// All dispatches for one prediction share a single compute pass. No host KV copies.
export async function createDecoderGPU(device: GPUDevice, read: ConvFillRead) {
	if (!device.features.has("shader-f16")) throw new Error("ConvFill requires shader-f16");
	const usage = GPUBufferUsage;
	const buffers = new Set<GPUBuffer>();
	const weights = new Map<string, GPUBuffer>();
	const pipes = new Map<string, GPUComputePipeline>();
	function close() {
		for (const b of buffers) b.destroy();
		buffers.clear();
	}
	function buffer(size: number, flags = usage.STORAGE, bytes?: Uint8Array) {
		const b = device.createBuffer({ size, usage: flags, mappedAtCreation: !!bytes });
		buffers.add(b);
		if (bytes) {
			new Uint8Array(b.getMappedRange()).set(bytes);
			b.unmap();
		}
		return b;
	}
	function weight(name: string) {
		const b = weights.get(name);
		if (!b) throw new Error("Missing ConvFill tensor " + name);
		return b;
	}

	function record(list: Step[]): Add {
		return (args, body, blocks, threads = 64, globals = "") => {
			const declarations = args.map(([, name, type = "f32", write], i) =>
				`@group(0) @binding(${i}) var<storage,${write ? "read_write" : "read"}> ${name}: array<${type}>;`);
			const code = `enable f16;
				${declarations.join("\n")}
				${globals}
				@compute @workgroup_size(${threads})
				fn main(@builtin(global_invocation_id) gid:vec3u, @builtin(local_invocation_index) j:u32,
					@builtin(workgroup_id) bid:vec3u) {
					let b = bid.x;
					let g = gid.x;
					${body}
				}`;
			let pipe = pipes.get(code);
			if (!pipe) {
				const module = device.createShaderModule({ code });
				pipe = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });
				pipes.set(code, pipe);
			}
			const group = device.createBindGroup({
				layout: pipe.getBindGroupLayout(0),
				entries: args.map(([b], binding) => ({ binding, resource: { buffer: b } })),
			});
			list.push(pass => {
				pass.setPipeline(pipe);
				pass.setBindGroup(0, group);
				pass.dispatchWorkgroups(blocks);
			});
		};
	}

	try {
		await upload(read, (k, b) => weights.set(k, buffer(b.byteLength, usage.STORAGE, b)));
		const scratch = (n: number) => buffer(4 * n);
		const states = buffer(24 * 2304 * 4, usage.STORAGE | usage.COPY_DST);
		const pos = buffer((3 + 24) * 4, usage.STORAGE | usage.COPY_DST);
		const hn = scratch(24*2304), down = scratch(24*1152), active = scratch(24*1152);
		const rows = () => scratch(prefix * width);
		const x = rows(), y = rows(), z = rows(), res = rows();
		const qkv = scratch(prefix * 960), gu = scratch(prefix * 3072), mid = scratch(prefix * 1536);
		const cache = Array.from({ length: 30 }, () => scratch((prefix + tokenLimit) * 384));
		const logits = buffer(4 * vocab, usage.STORAGE | usage.COPY_SRC);
		const mapped = buffer(logits.size, usage.MAP_READ | usage.COPY_DST);

		function program(n: number) {
			const list: Step[] = [];
			const add = record(list);
			const { norm, project, attend, head } = kernels(add, weight);
			if (n === 1) {
				add([[weight("head"), "w", "vec4<f16>"], [x, "x", "vec4f", true], [pos, "pos", "u32"]],
					"x[g] = vec4f(w[pos[2]*144u+g]);", 9, 16);
			} else {
				norm(states, hn, "", 2304, 24);
				project(hn, down, "h_down", 2304, 1152, 24, weight("h_downb"), true);
				norm(down, active, "h_norm", 1152, 24, true, true);
				project(active, y, "h_up", 1152, 576, 24, weight("h_upb"), true);
				norm(y, z, "h_out_ln", 576, 24, true);
				// Four cue rows follow the valid states. Right padding is never attended to.
				add([[z, "z"], [weight("cue"), "cue"], [pos, "pos", "u32"], [x, "x", "f32", true]], `
					let row = g / 576u;
					let k = pos[1]-3u;
					var value = 0.;
					if (row < k) {
						if (pos[3u+row] != 0u) { value = z[g]; }
					} else if (row <= pos[1]) {
						value = cue[g-k*576u];
					}
					x[g] = value;`, n*9);
			}
			for (let l = 0; l < cache.length; l++) {
				norm(x, y, "a"+l, 576, n);
				project(y, qkv, "qkv"+l, 576, 960, n);
				attend(qkv, cache[l]!, pos, z, n);
				project(z, res, "o"+l, 576, 576, n, x);
				norm(res, y, "m"+l, 576, n);
				project(y, gu, "gu"+l, 576, 3072, n);
				add([[gu, "u"], [mid, "m", "f32", true]], `
					let i = g + (g / 1536u) * 1536u;
					let v = u[i];
					m[g] = v / (1.+exp(-v)) * u[i+1536u];`, n*24);
				project(mid, x, "d"+l, 1536, 576, n, res);
			}
			norm(x, y, "norm", 576, n);
			head(y, pos, logits);
			return list;
		}

		const prefill = program(prefix), decode = program(1);
		const positions = new Uint32Array(27);
		async function predict(h: Float32Array<ArrayBuffer>, ids: readonly number[]) {
			const k = h.length / 2304;
			const n = ids.length;
			positions[0] = n ? k + 4 + n - 1 : 0;
			positions[1] = n ? 0 : k + 3;
			positions[2] = ids[n-1] ?? 0;
			if (!n) {
				for (let i = 0; i < k; i++) {
					positions[3+i] = Number(h.subarray(i*2304, (i+1)*2304).some(v => v !== 0));
				}
				device.queue.writeBuffer(states, 0, h);
			}
			device.queue.writeBuffer(pos, 0, positions);
			const encoder = device.createCommandEncoder();
			const pass = encoder.beginComputePass();
			for (const run of n ? decode : prefill) run(pass);
			pass.end();
			encoder.copyBufferToBuffer(logits, 0, mapped, 0, logits.size);
			device.queue.submit([encoder.finish()]);
			await mapped.mapAsync(GPUMapMode.READ);
			try {
				const scores = new Float32Array(mapped.getMappedRange());
				for (const id of new Set(ids)) {
					const s = scores[id]!;
					scores[id] = s > 0 ? s / 1.12 : s * 1.12;
				}
				let best = -Infinity, second = -Infinity, id = -1;
				for (let i = 0; i < scores.length; i++) {
					const s = scores[i]!;
					if (!Number.isFinite(s)) throw new Error("Non-finite ConvFill score");
					if (s > best) {
						second = best;
						best = s;
						id = i;
					} else if (s > second) second = s;
				}
				if (id < 0 || best === second && best === 0) throw new Error("Invalid ConvFill scores");
				return { id, margin: best - second };
			} finally {
				mapped.unmap();
			}
		}
		return { predict, close, allocatedBytes: Array.from(buffers).reduce((s, b) => s + b.size, 0) };
	} catch (error) {
		close();
		throw error;
	}
}
