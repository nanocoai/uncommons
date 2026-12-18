// SPDX-License-Identifier: Apache-2.0
// Public, pinned V7.1 + Juniper components for an isolated replay. Reused
// objects live under their source packs, as specified by the pack manifests.
import { sha256Hex, type ChunkStorage, type OpenPack } from "../../../inference/loader/inkling-opfs-store.ts";
import { decodeBf16ToF32 } from "../../../inference/loader/safetensors.ts";
import { createMoonshineManifoldWebGpu } from "../codec/moonshine-webgpu.ts";
import { TALKER_V9_PACK } from "../codec/talker-v9/adapter.ts";
import { createTalkerV9 } from "../codec/talker-v9/voice.ts";

export interface ReplayAssets {
	/** Use this store exclusively if supplied, including on an offline worker. */
	packStorage?: Pick<ChunkStorage, "read">;
	signal?: AbortSignal;
}

type ObjectPin = { bytes: number; sha256: string };
async function read({ packStorage, signal }: ReplayAssets, pack: string, pin: ObjectPin) {
	signal?.throwIfAborted();
	let bytes: Uint8Array;
	if (packStorage) {
		const value = await packStorage.read(pin.sha256, signal);
		if (value.byteLength !== pin.bytes) throw new Error("Wrong voice object size");
		bytes = new Uint8Array(value);
	} else {
		const url = `https://models.uncommons-sandbox.dev/packs/${pack}/chunks/${pin.sha256}`;
		const response = await fetch(url, { signal, credentials: "omit", redirect: "error" });
		if (!response.ok || !response.body) throw new Error("Voice object unavailable");
		const reader = response.body.getReader();
		bytes = new Uint8Array(pin.bytes);
		let offset = 0;
		try {
			for (;;) {
				const { done, value } = await reader.read();
				if (done) break;
				bytes.set(value, offset);
				offset += value.length;
			}
			if (offset !== pin.bytes) throw new Error("Short voice object");
		} finally {
			await reader.cancel();
		}
	}
	if (await sha256Hex(bytes) !== pin.sha256) throw new Error("Voice object digest mismatch");
	signal?.throwIfAborted();
	return bytes;
}

const juniper = "pack_d82138998a42";
export async function replaySpeaker(source: ReplayAssets, id = juniper) {
	const { files, packId, manifestSha256 } = TALKER_V9_PACK;
	if (id !== juniper && id !== packId) throw new Error("Unsupported replay speaker pack");
	const current = id === juniper;
	const weightsInt8 = await read(source, current ? juniper : packId, current
		? { bytes: 43690044, sha256: "92bdfca279a9c6dfb39d9b3fbed8b48408ab1d325bc8e147f25e53b47fee96b8" }
		: files.weightsInt8);
	const voiceSafetensors = await read(source, current ? "pack_365847f62a3b" : "pack_08d54e6df88e", current
		? { bytes: 256088, sha256: "594d537600a5cd33c9d7996d36eabb856330109a410eecb97e6292b3d751571b" }
		: files.voiceJuniper);
	const shared = "pack_7ede44722edb";
	const speaker = await createTalkerV9({
		weightsInt8, voiceSafetensors, tokenizerJson: await read(source, shared, files.tokenizer),
		wasmSimd: await read(source, shared, files.wasmSimd),
		wasmRelaxed: await read(source, shared, files.wasmRelaxed),
	});
	return { speaker, sha256: current ? "7cd7f01acb710534c41c12f40181f5a78556d523a1254125ccf5ae0a96e1fe71" : manifestSha256 };
}

// The listener projects onto a fixed subset of the original BF16 embeddings,
// even if token generation uses GPU Q4. Read in the model's subset order.
async function table(source: ReplayAssets, pack: OpenPack, ids: number[]) {
	const tensor = pack.manifest.tensors?.find(t => (t as { name?: string })?.name === "model.llm.embed.weight") as
		{ encoding: string; shape: number[]; globalOffset: number; bytes: number } | undefined;
	if (tensor?.encoding !== "raw_bf16" || tensor.shape?.length !== 2 || tensor.shape[1] !== 2304 ||
		!Number.isSafeInteger(tensor.globalOffset) || tensor.globalOffset < 0 || !Number.isSafeInteger(tensor.bytes) ||
		tensor.shape[0]! * 4608 !== tensor.bytes || !pack.readTensorSlice) {
		throw new Error("Replay requires the raw Inkling input table");
	}
	const { signal } = source;
	const stride = 2304 * 2;
	const output = new Float32Array(ids.length * 2304);
	for (let i = 0; i < ids.length; i += 64) {
		signal?.throwIfAborted();
		const slices = ids.slice(i, i + 64).map(id => {
			if ((id + 1) * stride > tensor.bytes) throw new RangeError("Missing voice embedding");
			return { globalOffset: tensor.globalOffset + id * stride, length: stride };
		});
		const rows = pack.readTensorSlices ? await pack.readTensorSlices(slices, { signal }) :
			await Promise.all(slices.map(s => pack.readTensorSlice!(s.globalOffset, s.length, { signal })));
		if (rows.length !== slices.length) throw new Error("Incomplete embedding batch");
		for (const [j, row] of rows.entries()) {
			if (row.length !== stride) throw new Error("Short voice embedding");
			output.set(decodeBf16ToF32(row), (i + j) * 2304);
		}
	}
	if (await sha256Hex(new Uint8Array(output.buffer)) !== "537980028a9bf0e59714046126204beebde5cf51d0d48c61df37856468955aba") {
		throw new Error("Unexpected voice embeddings");
	}
	return output;
}

export async function replayListener(source: ReplayAssets, device: GPUDevice, pack: OpenPack, endpoint = false) {
	const manifold = "pack_e46ba5bf5ed3", encoder = "pack_25c39e4de85e";
	const config = await read(source, manifold, {
		bytes: 32746, sha256: "896a2aacf7664430264aecd6a651af645c0aa65309291fdf63d8164b897ccda9",
	});
	const subEmbeddings = await table(source, pack, JSON.parse(new TextDecoder().decode(config)).sub_inkling_ids);
	const encoderWeights = new Uint8Array(102568620);
	encoderWeights.set(await read(source, encoder, {
		bytes: 57671680, sha256: "1abbed8f680c44f37cc783ea70584609d0dbbfeb44eb74fda69fbe058153cb05",
	}));
	encoderWeights.set(await read(source, encoder, {
		bytes: 44896940, sha256: "e1693ee7c1e532f7e3397c3434c85c58267157956145cdf7a028bb8f0243b604",
	}), 57671680);
	const manifoldWeights = await read(source, manifold, {
		bytes: 34510004, sha256: "5b1f3ea7d6a81b8cc7b00162c1e7354c2d085bc988fd0c4b24f7e9c2b6c07590",
	});
	return createMoonshineManifoldWebGpu({ device, encoderWeights, manifoldWeights, subEmbeddings, maxPackets80ms: 140, endpoint });
}
