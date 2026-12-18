// SPDX-License-Identifier: Apache-2.0
// Adapted from blixt/phonon (Copyright 2026 Blixt) for Uncommons TalkerV9.
// Phonon duration_delta pace conditioning (negative = faster, positive = slower).

export interface PaceWeights {
	speakers: Float32Array;
	speakersProj: Float32Array;
	durationProj: Float32Array;
	latentProj: Float32Array;
	bos: Float32Array;
}

const H = 512;

function matvec(w: Float32Array, x: Float32Array, rows: number): Float32Array {
	const cols = x.length;
	const y = new Float32Array(rows);
	for (let r = 0; r < rows; r++) {
		let s = 0;
		for (let c = 0; c < cols; c++) s += w[r * cols + c]! * x[c]!;
		y[r] = s;
	}
	return y;
}

export function paceVectors(
	p: PaceWeights,
	delta: number,
): { cond: Float32Array; bos: Float32Array } {
	const half = 64;
	const phases = new Float32Array(2 * half);
	for (let i = 0; i < half; i++) {
		const a = (1000 * delta) / 10000 ** (i / (half - 1));
		phases[i] = Math.cos(a);
		phases[half + i] = Math.sin(a);
	}
	const cond = matvec(p.speakersProj, p.speakers, H);
	const dur = matvec(p.durationProj, phases, H);
	for (let i = 0; i < H; i++) cond[i] = cond[i]! + dur[i]!;
	const bos = matvec(p.latentProj, p.bos, H);
	for (let i = 0; i < H; i++) bos[i] = bos[i]! + cond[i]!;
	return { cond, bos };
}

const PACE: [speed: number, delta: number][] = [
	[0.77, 0.6],
	[0.8, 0.45],
	[0.84, 0.3],
	[0.93, 0.15],
	[1, 0],
	[1.07, -0.15],
	[1.22, -0.3],
	[1.3, -0.45],
];

export function paceForSpeed(speed: number): number {
	const at = PACE.findIndex(([s]) => speed <= s);
	if (at === 0) return PACE[0]![1];
	if (at < 0) return PACE[PACE.length - 1]![1];
	const [s0, d0] = PACE[at - 1]!;
	const [s1, d1] = PACE[at]!;
	return d0 + ((speed - s0) / (s1 - s0)) * (d1 - d0);
}
