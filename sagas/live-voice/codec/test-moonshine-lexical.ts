// SPDX-License-Identifier: MIT
import { parseSafetensorsHeader } from "../../../inference/loader/safetensors.ts";
import { createMoonshineManifoldWebGpu } from "./moonshine-webgpu.ts";

// Borrow only the tensor shapes from a verified v7-iq projector. Set every
// weight to zero. Only blank and the very last class can carry probability.
function testHead(source: Uint8Array, pieces: number) {
	const n = Number(new DataView(source.buffer, source.byteOffset, 8).getBigUint64(0, true));
	const meta = parseSafetensorsHeader(new TextDecoder().decode(source.subarray(8, 8 + n)), n, source.length);
	const fields: Record<string, { dtype: string; shape: number[]; data_offsets: number[] }> = {};
	let bytes = 0;
	for (const [name, tensor] of meta.tensors) {
		const shape = tensor.shape.slice();
		if (name === "lex_head.weight" || name === "lex_head.bias") shape[0] = pieces + 1;
		const start = bytes;
		bytes += 2 * shape.reduce((a, b) => a * b, 1);
		fields[name] = { dtype: "F16", shape, data_offsets: [start, bytes] };
	}
	const json = new TextEncoder().encode(JSON.stringify(fields));
	const base = 8 + Math.ceil(json.length / 8) * 8;
	const out = new Uint8Array(base + bytes);
	new DataView(out.buffer).setBigUint64(0, BigInt(base - 8), true);
	out.fill(32, 8, base);
	out.set(json, 8);
	const body = new Uint16Array(out.buffer, base);
	const bias = fields["lex_head.bias"]!.data_offsets[0]! / 2;
	const blank = fields["e_blank"]!.data_offsets[0]! / 2;
	body.fill(0xd000, bias + 1, bias + pieces); // -32, leaving the two target logits equal at 0
	body.fill(0xb800, blank, blank + 2304); // -0.5
	return out;
}

/** Pass an idle WebGPU device, Moonshine encoder and authenticated projector. This tests layout only. */
export async function testMoonshineLexical(device: GPUDevice, encoderWeights: Uint8Array, source: Uint8Array) {
	const width = 2304;
	for (const k of [2800, 8191, 8192]) {
		const subEmbeddings = new Float32Array(width * k);
		for (let j = 0; j < width; j++) subEmbeddings[(k - 1) * width + j] = j % 3;
		const opts = { device, encoderWeights, manifoldWeights: testHead(source, k), maxPackets80ms: 9, endpoint: true };
		try {
			const invalid = await createMoonshineManifoldWebGpu({ ...opts, subEmbeddings: subEmbeddings.subarray(width) });
			invalid.dispose();
			throw new Error("Accepted a missing lexical row");
		} catch (e) {
			if (!(e instanceof RangeError)) throw e;
		}
		const listener = await createMoonshineManifoldWebGpu({ ...opts, subEmbeddings });
		try {
			const endpoint = listener.endpoint!;
			const wave = new Float32Array(9 * 1280);
			await endpoint.update(wave.subarray(0, 8 * 1280));
			const { latents, features } = await endpoint.update(wave);
			if (latents.length !== width * 9 || features.length !== 3508 * 9) throw new Error("Unexpected dimensions");
			for (let i = 0; i < 9; i++) {
				const f = i * 3508 + 3504;
				if (!(Math.abs(features[f]! - 0.5) < 1e-5 && Math.abs(features[f + 1]! - Math.LN2) < 1e-5))
					throw new Error(`Blank or entropy mismatch at K=${k} row ${i}`);
				for (let j = 0; j < width; j++) {
					const expected = 0.5 * (j % 3 - 0.5);
					if (!(Math.abs(latents[i * width + j]! - expected) < 1e-5))
						throw new Error(`Last class lost at K=${k} row ${i} column ${j}`);
				}
			}
		} finally {
			listener.dispose();
		}
	}
}
