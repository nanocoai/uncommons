// SPDX-License-Identifier: Apache-2.0
// Adapted from blixt/phonon (Copyright 2026 Blixt) for Uncommons TalkerV9.
// Streaming Phonon synthesis engine over a backend Graph (CpuGraph on 1 CPU WASM thread).

import { paceVectors } from "./pace.ts";
import { lmLayers, toF16, type PhononModel } from "./checkpoint.ts";
import { STATE, type Align, type Graph, type Staging } from "./graph.ts";
import { F_MAX, H, LanguageModel, PROMPT, S_MAX, TEXT_MAX } from "./lm.ts";
import { CHUNKS, Codec, FRAME } from "./codec.ts";

export { TEXT_MAX };
const TEMPERATURE = 0.3;
const FRAMES_AFTER_EOS = 1;
const FRAMES_AFTER_EOS_SHORT = 3;
const SHORT_TEXT_WORDS = 4;
const FRAMES_PER_SECOND = 12.5;
const AUDIO_AT = 16;
const ROWS = Math.max(...CHUNKS);

export interface Synthesis {
	chunks: Float32Array[];
}

export interface SynthesizeOptions {
	seed?: number;
	pace?: number;
	temperature?: number;
	latents?: Float32Array<ArrayBuffer>;
	words?: number;
	cancelled?: () => boolean;
	onChunk?: (samples: Float32Array) => void | Promise<void>;
	onRows?: (rows: Float32Array) => void;
}

export interface Engine {
	hasVoice(name: string): boolean;
	synthesize(ids: number[], voice: string, options?: SynthesizeOptions): Promise<Synthesis | null>;
}

export class PhononEngine<B, O> implements Engine {
	private readonly g: Graph<B, O>;
	private readonly model: PhononModel;
	private readonly lm: LanguageModel<B, O>;
	private readonly codec: Codec<B, O>;
	private readonly voices = new Map<string, B>();
	private readonly stages: Staging[];
	private readonly rowsAt: number;
	private pace = Number.NaN;
	private turn: Promise<void> = Promise.resolve();

	constructor(g: Graph<B, O>, model: PhononModel, align: Align) {
		this.model = model;
		this.g = g;
		this.lm = new LanguageModel(this.g, lmLayers(model), align);
		this.codec = new Codec(this.g, this.lm.lats);
		this.rowsAt = AUDIO_AT + ROWS * FRAME * 4;
		this.stages = Array.from({ length: g.depth }, () => g.staging(this.rowsAt + ROWS * TEXT_MAX * 4));
		this.setPace(0);
	}

	ready() {
		return this.g.ready();
	}

	preloadVoice(name: string, latents: Float32Array<ArrayBuffer>) {
		if (!this.voices.has(name)) this.addVoice(name, latents);
	}

	private addVoice(name: string, latents: Float32Array<ArrayBuffer>) {
		if (latents.length !== PROMPT * H) {
			throw new Error(`Voice ${name} has ${latents.length} values`);
		}
		this.voices.set(name, this.lm.voice(latents));
	}

	hasVoice(name: string) {
		return this.voices.has(name);
	}

	private setPace(delta: number) {
		if (delta === this.pace) return;
		this.pace = delta;
		const { cond, bos } = paceVectors(this.model.pace, delta);
		for (const [name, values] of [
			["cond", cond],
			["bos_embed", bos],
		] as const) {
			const tensor = this.model.tensors[name];
			if (!tensor) throw new Error(`Missing Phonon pace tensor ${name}`);
			this.g.write(this.g.weights, tensor.offset, toF16(values));
		}
	}

	synthesize(ids: number[], voice: string, options: SynthesizeOptions = {}): Promise<Synthesis | null> {
		const next = this.turn.then(() => this.run(ids, voice, options));
		this.turn = next.then(
			() => {},
			() => {},
		);
		return next;
	}

	private async run(
		ids: number[],
		voice: string,
		{ seed = 1, words = Infinity, pace = 0, temperature, latents, cancelled = () => false, onChunk, onRows }: SynthesizeOptions,
	): Promise<Synthesis | null> {
		if (temperature !== undefined && (!Number.isFinite(temperature) || temperature < 0)) {
			throw new RangeError(`Invalid synthesis temperature: ${temperature}`);
		}
		const resolvedTemperature = temperature ?? TEMPERATURE;
		if (!this.voices.has(voice)) {
			if (!latents) throw new Error(`Unknown voice ${voice}`);
			this.addVoice(voice, latents);
		}
		const kv = this.voices.get(voice)!;
		this.setPace(pace);
		if (!ids.length) return { chunks: [] };
		if (ids.length > TEXT_MAX) throw new Error(`Text too long: ${ids.length} tokens`);
		const { g, lm, codec } = this;
		const maxFrames = Math.min(
			F_MAX,
			S_MAX - PROMPT - ids.length - 1,
			Math.ceil((ids.length / 3 + 2) * FRAMES_PER_SECOND),
		);
		const after = words <= SHORT_TEXT_WORDS ? FRAMES_AFTER_EOS_SHORT : FRAMES_AFTER_EOS;
		let enc = g.encoder();
		codec.reset(enc);
		lm.start(enc, ids, kv, seed, resolvedTemperature, after);
		enc.submit();
		let issued = 1;
		let decoded = 0;
		let made = 0;
		let rowsCopied = 0;
		let end: number | null = null;
		const chunks: Float32Array[] = [];
		const free = [...this.stages];
		const inflight: {
			stage: Staging;
			f0: number;
			size: number;
			n: number;
			r0: number;
			ready: Promise<void>;
		}[] = [];

		const issue = () => {
			const stage = free.pop()!;
			enc = g.encoder();
			const size = CHUNKS[Math.min(made, CHUNKS.length - 1)]!;
			const target = Math.min(maxFrames, end ?? Math.max(issued, decoded + size));
			const steps = [];
			for (; issued < target; issued++) steps.push(...lm.step);
			enc.run(steps);
			const avail = end ?? issued;
			let f0 = -1;
			if (decoded < avail && (decoded + size <= avail || end !== null)) {
				f0 = decoded;
				codec.encodeChunk(enc, f0, size);
				decoded += size;
				made++;
			}
			enc.read(g.state, 0, stage, 0, 16);
			if (f0 >= 0) enc.read(codec.audio, 0, stage, AUDIO_AT, size * FRAME * 4);
			const r0 = rowsCopied;
			if (issued > r0) {
				if (issued - r0 > ROWS) throw new Error(`${issued - r0} alignment rows in one submit`);
				const bytes = TEXT_MAX * 4;
				enc.read(lm.align, r0 * bytes, stage, this.rowsAt, (issued - r0) * bytes);
				rowsCopied = issued;
			}
			enc.submit();
			inflight.push({ stage, f0, size, n: issued, r0, ready: stage.map() });
		};

		const drain = async () => {
			const job = inflight.shift()!;
			await job.ready;
			const m = job.stage.range();
			const keep = new Uint32Array(m, 0, 4)[STATE.end]!;
			if (end === null && keep) end = Math.min(keep, maxFrames);
			if (end === null && job.n >= maxFrames) end = maxFrames;
			const r1 = Math.min(job.n, end ?? Infinity);
			if (onRows && r1 > job.r0) {
				const n = ids.length;
				const rows = new Float32Array(m, this.rowsAt, (job.n - job.r0) * TEXT_MAX);
				const out = new Float32Array((r1 - job.r0) * n);
				for (let r = 0; r < r1 - job.r0; r++) out.set(rows.subarray(r * TEXT_MAX, r * TEXT_MAX + n), r * n);
				onRows(out);
			}
			let emittedChunk: Float32Array | null = null;
			if (job.f0 >= 0 && (end === null || job.f0 < end)) {
				const frames = Math.min(job.size, (end ?? Infinity) - job.f0);
				emittedChunk = new Float32Array(m, AUDIO_AT, frames * FRAME).slice();
				chunks.push(emittedChunk);
			}
			job.stage.unmap();
			free.push(job.stage);
			if (emittedChunk && onChunk && !cancelled()) {
				await onChunk(emittedChunk);
			}
		};

		const finished = () => end !== null && decoded >= end && issued >= end;
		for (;;) {
			while (!cancelled() && inflight.length < g.depth && !finished()) issue();
			if (!inflight.length) break;
			await drain();
		}
		if (cancelled()) return null;
		return { chunks };
	}
}
