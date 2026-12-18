// SPDX-License-Identifier: Apache-2.0
// Worker-local public fixture. HeySQuAD Human, Yijing Wu et al. (CC BY 4.0).
// https://huggingface.co/datasets/yijingwu/HeySQuAD_human/tree/2a9aff6032a76185b98eff703144a2a896313e49
// https://creativecommons.org/licenses/by/4.0/  Resampled, padded, cropped and
// scaled as in art_ef92925ffc. Rebuild locally with art_812f8944c7.
import { sha256Hex } from "../../../inference/loader/inkling-opfs-store.ts";

export const HEY_SHA256 = "9c69eb21831b9856cfbcaa27f0d539e02dc164967071fce150e299793b8605bd";
export const HEY_BYTES = 1253 * 1920 * 4;

// Input packets, then earlier serial output tokens, samples, UTF-8 and PCM
// digests (art_19b21998ee). No words or grades. Compare only after generation.
const rows: readonly [number, number, number, string, string][] = [
	[56, 16, 88320, "25ac6b3158ac7c5f4ebf23996bc00c0b1787d65431c6947d9c3ba449db45cc4c", "ca224d083cbbe989b163799663e29fe27124027d6169c184ef095d30a68b18ad"],
	[57, 4, 26880, "3f476b71a7a230fc0da6a7c24d941484aa8478443ca2f324580bd458381b65f0", "c6b06bec67fe3198a5c92cfe5a67f8fec8058636a1f84a8014aa80279e7715f1"],
	[60, 14, 71040, "eb9b1ee9fe47690bde912ac260a50a11f2fa8123810b7deadc1f2068f6b67da9", "5d711fa20e4680f4112001a324c1e24422431960a089e74ef193baaaac53a41a"],
	[47, 15, 94080, "f3844b027aaf23a8f42d53c548b53b02a3a9029e0065f73cf3e337877f862242", "500a15d05043fdf709ba27fe86c05cc3fda514ce8b9387dc080c698c4c1808bb"],
	[57, 14, 86400, "afd9575f9f01ec74eb47173a3ed25cbf248e835a0182160fdefdec90fedd04af", "092c67f46f619fa18d0acac904396ef6b12b55d075cdc8fddecdcf702dbe0dc3"],
	[24, 23, 134400, "e37530315f635462439872485f41dd47af0b192a7ccd7a17fdfa0407584604ff", "5119d12f9ef063acc652d23cb38c568975840735437d7c9b6c6529e2fd2cc513"],
	[31, 15, 71040, "ee1fa36124d7a60057da64f8523232723f3d07686975923f910824816969ddc4", "9adc9190cdf88eded3f7a8b5bbd39df50487de4ecb93f14f2bec8b6519f0770f"],
	[44, 19, 88320, "ff45c8c4fe566b95c4a2c1650d7c7b889f7e0619cf9ca76d40cc4cb9d695cc17", "9772de0cfd90057d32d7d85a9457d0bc36b0b857546e3306e70e2fb0847c1e6b"],
	[22, 9, 48000, "25d8ddf5ebbcf7a0d55e16c9fa25dc1d465247aa9820fe1c24f05ca721306451", "eae04ffa98b04eb78560da621662056940d10d62425bac77acb92071bd85934b"],
	[32, 7, 26880, "4a270e17fe49ba3cac0870c7ee9b63ad7ac26fb52bde3d1855ee74731a0bfd92", "b53ce75e377a3102a66a72ce2d0fd8b394f767b46e0602a1fca05e11f0057dad"],
	[37, 10, 67200, "4c0dd56ecbbc8535c101897019ffe5bed3b1039052ddc0b294d13a4edd03ca18", "b74257ac98e424c380e0cd8fc90a897e3c0aa7304e28d90c0241ecc5a07ab2c7"],
	[35, 30, 193920, "69c6e25de0801a40607560409985b0f4a0036b76f20b65c5948eaac20a28ba87", "a68c79700a96286640fb53cc32a735f40cfb07261878af71def3177138262059"],
	[39, 45, 149760, "1bee7fc8d3fffb551bdd7c3f749754d53574c4ae47457409a2dfae934536b2d8", "516a91c10a89aafb4c8f32bcef10147ffb0054ab93f991aec4ce42420687daee"],
	[51, 12, 84480, "6e3c37269d8991ed505415ef1ad622d0bbd1b11c650d4b34a925df632b4179fd", "b82f1b05e5472e0b3c82d78e5730436b6041416ce48eceaec93a669c4095016e"],
	[60, 19, 113280, "094fd601461684a5d07715646a29705a1606461cf9bf0217e8e74f2e70c736c5", "4dcfd6d1cb3f149597827f1c387d3db8b353509474373a7806e6275cbb6eb9c8"],
	[40, 9, 61440, "b84709b7a0e2c264340be27fa042fb974cc184d812de42e1ab421c353572d2de", "44e45a576feecddefc3f94b0a825f31bb8b0951a61810850c0977f2ac30c37b0"],
	[60, 17, 86400, "584cabc33a6be28e1b36ef9574e1f3549f2fb833dd0ae7133ae54b33f4ffcd29", "db26af70423e7fee24d6940548a6e8f12e47e812ca2899a2f44b2790c0e4906b"],
	[30, 12, 69120, "b031a7d065356013c4e07e8cdec65ff53eb082cabcbf6f32a812759e112beb6f", "9accc32e725ee35fbd6e0e12c3aee725394446d4a3cae8055f795e3bb82d3dff"],
	[47, 9, 55680, "5247316ac0e335901046a023569849d92f1e1e6edfc0c316211aa015a1dc0e65", "fa39ee15f4909b2cbd1967688bb80d63b48ad9a62ec2aac4af8776fea2a47a3d"],
	[33, 11, 67200, "089c8cbd2b89fad53ae54715624e7bb8749ca894584c992ac07def147b8f39d4", "ab80f23ca9941b7e79fd72ba8ecd3e5c1b1ee48da21171dfa0581af30b1e3062"],
	[35, 13, 78720, "112210a7badbe78585aa0ee33f006ce6362365faf072acbb9866055ceee99f41", "e3c9b4287de3d06a9f7ab53ba0ce26a50851932f6609231fa2c91d28ee2c7b5a"],
	[39, 20, 119040, "0d677d8d0c3424af9d3e24709236abfce4d826732668ec94cb5d679facd2e5d1", "81f70dac12f752141a2bed7fe28f55e7f398b404e1a157afcbd335c558e6bf38"],
	[58, 21, 155520, "29df21d4efbbc73d7d83af2808be74ca7979bea4df19d54831269bccdb7c0531", "c12e6b8f9b50a2fe1e48312a4cbfd191dffaa271d256cfbc5ab8b288860ee826"],
	[48, 17, 80640, "74931992bd4d93ed7c62cff6c8a91489fcf4776f3b1a8ae76214a340bc597fc7", "1130b008fc798889f055aab8a5b22b8300e990cd1731dc354856691e2c175ee1"],
	[40, 48, 314880, "f21f70293d76ca0780a3e4d929bb9b1b0c4e26d3a5bc4f9aaa6b5aa2805e2450", "19b7079d0c88824a89040fa739f0c1f4497480e782971bd9e810f3e9f6be2a40"],
	[31, 23, 130560, "ca75c0a40db17b38a008c9d0a322026b5e894e2b13d795c916160c697d3f7577", "366397e5340b157f9c2c5d54b7f62e3df829a71a4d9456acfeca998001b83eab"],
	[57, 13, 80640, "2291683788d325de806cd968c2289f6176afc85892319f039f1f7c0e62cb72d1", "a0a0775178fc43c189bf5186adc0963cd3e10d8dfb4ea64014c3639bcc2f2321"],
	[33, 14, 71040, "2944530229ff8a7304784048bd867d7c70a3836498a8a2212287432ede9fec82", "54876345303333088287831b4c9c485bbe93f42a6350d2e07e0a66a4d5aa2e2c"],
	[50, 13, 80640, "0232d1668baa0b4863a7db5ef52e066db9a833aa21291cbe2a0e77b4f15f2319", "caf621f2e2d9a1ce6298b2bc1150a69bababd52c64698e36c3345ced6e9652d7"],
];

export function heyRange(offset: number, turns: number) {
	if (!Number.isInteger(offset) || offset < 0 || !Number.isInteger(turns) || turns < 1 || turns > 5 || offset + turns > rows.length) {
		throw new RangeError("Expected 1 to 5 consecutive recorded questions");
	}
	return {
		offset,
		// The caller already owns and hash-checked this exact-length byte copy.
		questions(bytes: Uint8Array) {
			if (new Uint8Array(new Uint32Array([1]).buffer)[0] !== 1) throw new Error("Expected little-endian floats");
			const samples = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
			let end = 0;
			const questions = rows.map(([packets]) => {
				const start = end;
				end += packets * 1920;
				return samples.subarray(start, end);
			});
			if (end !== samples.length) throw new Error("Incomplete recording table");
			return questions.slice(offset, offset + turns);
		},
		reference(index: number) {
			const [, tokens, samples, text, pcm] = rows[offset + index]!;
			return { tokens, samples, text, pcm };
		},
	};
}

// The owner must opt in on the worker. Only the public HEY suite can supply
// this callback. It receives generated replies after both arms have finished.
// Borrow the samples only for this check. Do not copy, transfer or retain them.
interface QueuedReply {
	arm: "prefix" | "whole";
	turn: number;
	questionId: number;
	sampleRate: 24000;
	samples: Float32Array;
	answerText: string;
	generatedTokens: number;
	answerComplete: boolean;
}
export interface GeneratedReply extends QueuedReply {
	modelManifestSha256: string;
	speakerManifestSha256: string;
}
type Receipt = { commitmentSha256: string };
export type ReplyCheck = (reply: GeneratedReply) => Promise<Receipt>;

export interface PendingReply {
	reply: QueuedReply;
	question: Float32Array;
	textHash: string;
	pcmHash: string;
}
const publicModel = "9b0a2c6ac9240dbe2605d5dcd2c3d938ae4dc914d13c929b3807a0350228e9c4";
const publicSpeaker = "7cd7f01acb710534c41c12f40181f5a78556d523a1254125ccf5ae0a96e1fe71";

export function checkReplyAssets(model?: string, speaker?: string) {
	if (model !== publicModel || speaker !== publicSpeaker) throw new Error("Expected public HEY voice assets");
}

async function verifyOne(item: PendingReply, send: ReplyCheck, signal?: AbortSignal) {
	const { reply, question, textHash, pcmHash } = item;
	const { samples, questionId, answerComplete, generatedTokens } = reply;
	const input = await sha256Hex(new Uint8Array(question.buffer, question.byteOffset, question.byteLength));
	const bytes = new TextEncoder().encode(JSON.stringify([
		"voice-answer-v1", HEY_SHA256, questionId, input, publicModel, publicSpeaker,
		answerComplete, generatedTokens, samples.length, textHash, pcmHash,
	]));
	const expected = await sha256Hex(bytes);
	signal?.throwIfAborted();
	let cancel!: () => void;
	const aborted = new Promise<never>((_, reject) => {
		cancel = () => reject(new Error("Cancelled"));
		signal?.addEventListener("abort", cancel, { once: true });
	});
	try {
		const response = await Promise.race([aborted, Promise.resolve().then(() => {
			signal?.throwIfAborted();
			return send(Object.freeze({
				...reply, modelManifestSha256: publicModel, speakerManifestSha256: publicSpeaker,
			}));
		})]);
		if (response?.commitmentSha256 !== expected || !samples.byteLength ||
			await sha256Hex(new Uint8Array(samples.buffer)) !== pcmHash) throw new Error("Unverified reply");
		return expected;
	} finally {
		signal?.removeEventListener("abort", cancel);
	}
}

export async function verifyReplies(
	items: PendingReply[], turns: number, send: ReplyCheck, signal?: AbortSignal,
) {
	const proofs: Record<string, string>[] = Array.from({ length: turns }, () => ({}));
	try {
		if (items.length !== 2 * turns) throw new Error("Missing replies");
		for (const item of items) {
			const row = proofs[item.reply.turn - 1]!;
			const key = item.reply.arm + "_reply_commitment_sha256";
			if (key in row) throw new Error("Duplicate reply");
			row[key] = await verifyOne(item, send, signal);
			if (item.reply.samples.byteLength) item.reply.samples.fill(0);
		}
		signal?.throwIfAborted();
		return proofs;
	} catch {
		if (signal?.aborted) throw new DOMException("Replay cancelled", "AbortError");
		throw new Error("Local voice reply check failed");
	}
}
