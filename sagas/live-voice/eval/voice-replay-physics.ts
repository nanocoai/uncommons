// SPDX-License-Identifier: Apache-2.0
// Worker-local public fixture only. No recordings or answer text in this module.
// HeySQuAD Human, Yijing Wu et al. (CC BY 4.0), validation rows 4058 and 4076.
// https://huggingface.co/datasets/yijingwu/HeySQuAD_human/tree/2a9aff6032a76185b98eff703144a2a896313e49
// https://creativecommons.org/licenses/by/4.0/  Resampled, padded, cropped and
// scaled as in art_ef92925ffc. Offline reconstruction kit: art_8e8485d7ad.
export const PHYSICS_SHA256 = "c6399db4189fc908f951ea1c164f13e6bdc70788f4faa162f3901636856f0bc6";
export const PHYSICS_BYTES = (24 + 35) * 1920 * 4;

// The caller already owns and hash-checked this exact-length byte copy.
export function physicsQuestions(bytes: Uint8Array) {
	if (new Uint8Array(new Uint32Array([1]).buffer)[0] !== 1) throw new Error("Expected little-endian floats");
	const samples = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
	return [samples.subarray(0, 24 * 1920), samples.subarray(24 * 1920)];
}

// Previously measured serial outputs 5 and 11 in art_11d7c0c73a.
// Only used after generation. Matching an earlier answer is not a grade.
export const physicsReferences = [
	{
		text: "e37530315f635462439872485f41dd47af0b192a7ccd7a17fdfa0407584604ff",
		pcm: "5119d12f9ef063acc652d23cb38c568975840735437d7c9b6c6529e2fd2cc513",
		tokens: 23, samples: 134400,
	},
	{
		text: "69c6e25de0801a40607560409985b0f4a0036b76f20b65c5948eaac20a28ba87",
		pcm: "a68c79700a96286640fb53cc32a735f40cfb07261878af71def3177138262059",
		tokens: 30, samples: 193920,
	},
] as const;
