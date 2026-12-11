// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// Track B (2b.4): load-time expert pre-warm manifest.
// Turns recorded router traces into a per-physical-layer list of expert IDs ranked by how
// often they were picked, so a bounded expert cache can be filled with the most-used experts
// at load instead of starting cold. Pure data, no GPU; feed `prewarmOrder(m, layer, slots)`
// into a cache's preload hook. Purely additive (no engine edits).

export interface RouteTraceCase {
	/** Expert IDs in [position][visit][topKRank] order, length = positions * visitToLayer.length * topK. */
	expertIds: Uint8Array;
	positions: number;
	/** visitToLayer[v] = physical layer of visit v (Inkling 2 Mini: 48 visits over 24 layers). */
	visitToLayer: readonly number[];
	topK: number;
}

export interface ExpertPrewarmManifest {
	version: 1;
	experts: number;
	layers: number;
	sourceCases: number;
	totalPicks: number;
	/** ranked[layer] = expert IDs with >= 1 pick, most-picked first (ties: lower ID first). */
	ranked: number[][];
	/** counts[layer][i] = picks of ranked[layer][i]. */
	counts: number[][];
}

function isIntIn(x: unknown, lo: number, hi: number): x is number {
	return Number.isInteger(x) && (x as number) >= lo && (x as number) <= hi;
}

export function buildExpertPrewarmManifest(
	cases: readonly RouteTraceCase[],
	opts: { experts?: number; layers?: number } = {},
): ExpertPrewarmManifest {
	const experts = opts.experts ?? 128;
	const layers = opts.layers ?? 24;
	if (!isIntIn(experts, 1, 256) || !isIntIn(layers, 1, 4096)) throw new RangeError("experts must be 1..256 and layers 1..4096");
	const tally = Array.from({ length: layers }, () => new Float64Array(experts));
	let totalPicks = 0;
	for (const [ci, c] of cases.entries()) {
		const visits = c.visitToLayer.length;
		if (!isIntIn(c.positions, 0, 1 << 24) || !isIntIn(c.topK, 1, experts) || visits === 0) {
			throw new RangeError(`case ${ci}: invalid positions/topK/visitToLayer`);
		}
		if (c.expertIds.length !== c.positions * visits * c.topK) {
			throw new RangeError(`case ${ci}: expertIds length ${c.expertIds.length} != positions*visits*topK`);
		}
		for (const [v, l] of c.visitToLayer.entries()) {
			if (!isIntIn(l, 0, layers - 1)) throw new RangeError(`case ${ci}: visit ${v} maps to invalid layer ${l}`);
		}
		for (let i = 0; i < c.expertIds.length; i++) {
			const e = c.expertIds[i]!;
			if (e >= experts) throw new RangeError(`case ${ci}: expert id ${e} >= ${experts}`);
			const visit = Math.floor(i / c.topK) % visits;
			tally[c.visitToLayer[visit]!]![e]!++;
		}
		totalPicks += c.expertIds.length;
	}
	const ranked: number[][] = [];
	const counts: number[][] = [];
	for (const t of tally) {
		const order = [...t.keys()].filter((e) => t[e]! > 0).sort((a, b) => t[b]! - t[a]! || a - b);
		ranked.push(order);
		counts.push(order.map((e) => t[e]!));
	}
	return { version: 1, experts, layers, sourceCases: cases.length, totalPicks, ranked, counts };
}

/** First `maxSlots` experts to pre-warm for `layer` (fewer if the layer saw fewer distinct experts). */
export function prewarmOrder(m: ExpertPrewarmManifest, layer: number, maxSlots: number): number[] {
	if (!isIntIn(layer, 0, m.layers - 1)) throw new RangeError(`layer ${layer} out of range`);
	if (!isIntIn(maxSlots, 0, m.experts)) throw new RangeError(`maxSlots ${maxSlots} must be 0..${m.experts}`);
	return m.ranked[layer]!.slice(0, maxSlots);
}

/** Validate an untrusted manifest (e.g. fetched JSON) before use; throws on any inconsistency. */
export function parseExpertPrewarmManifest(raw: unknown): ExpertPrewarmManifest {
	const m = raw as Partial<ExpertPrewarmManifest> | null;
	if (!m || m.version !== 1) throw new TypeError("unsupported prewarm manifest version");
	const { experts, layers, ranked, counts } = m;
	if (!isIntIn(experts, 1, 256) || !isIntIn(layers, 1, 4096)) throw new RangeError("invalid experts/layers");
	if (!isIntIn(m.sourceCases, 0, Number.MAX_SAFE_INTEGER) || !isIntIn(m.totalPicks, 0, Number.MAX_SAFE_INTEGER)) {
		throw new RangeError("invalid sourceCases/totalPicks");
	}
	if (!Array.isArray(ranked) || !Array.isArray(counts) || ranked.length !== layers || counts.length !== layers) {
		throw new RangeError("ranked/counts must have one entry per layer");
	}
	let totalPicks = 0;
	for (let l = 0; l < layers; l++) {
		const r = ranked[l], c = counts[l];
		if (!Array.isArray(r) || !Array.isArray(c) || r.length !== c.length || r.length > experts) {
			throw new RangeError(`layer ${l}: ranked/counts mismatch`);
		}
		const seen = new Set<number>();
		for (let i = 0; i < r.length; i++) {
			if (!isIntIn(r[i], 0, experts - 1) || seen.has(r[i]!)) throw new RangeError(`layer ${l}: bad or duplicate expert id`);
			seen.add(r[i]!);
			if (!isIntIn(c[i], 1, Number.MAX_SAFE_INTEGER) || (i > 0 && c[i]! > c[i - 1]!)) {
				throw new RangeError(`layer ${l}: counts must be positive and non-increasing`);
			}
			if (i > 0 && c[i] === c[i - 1] && r[i]! < r[i - 1]!) {
				throw new RangeError(`layer ${l}: ties must be ordered by ascending expert id`);
			}
			totalPicks += c[i]!;
		}
	}
	if (totalPicks !== m.totalPicks || (m.sourceCases === 0 && totalPicks !== 0)) {
		throw new RangeError("totalPicks must match the summed counts from source cases");
	}
	return m as ExpertPrewarmManifest;
}

/**
 * SHA-256 of the packed 24x128 uint8 default Inkling 2 Mini hot-expert prewarm table below,
 * derived via `buildExpertPrewarmManifest()` from verified full-checkpoint routing traces
 * (`art_102f66bada`, 8 cases, 702,720 total picks, ascending-ID tie-breaks + ascending tail).
 */
export const INKLING_2_MINI_DEFAULT_PREWARM_SHA256 =
	"84b3d648e14077ba2d18364c6478bd1cc2bdf42afe28d01de9bdb6452e578a86";

const INKLING_2_MINI_DEFAULT_PREWARM_LAYERS = 24;
const INKLING_2_MINI_DEFAULT_PREWARM_EXPERTS = 128;

// Packed 24 * 128 = 3,072 bytes (base64): layer l occupies bytes [l*128 .. (l+1)*128 - 1]
// in descending pick-frequency order (each layer is a complete permutation of 0..127).
const INKLING_2_MINI_DEFAULT_PREWARM_B64 =
	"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";

let cachedDefaultOrder: readonly Uint8Array[] | null = null;

function decodeDefaultInkling2MiniPrewarmOrder(): readonly Uint8Array[] {
	if (cachedDefaultOrder) return cachedDefaultOrder;
	const binary = atob(INKLING_2_MINI_DEFAULT_PREWARM_B64);
	const expectedBytes = INKLING_2_MINI_DEFAULT_PREWARM_LAYERS * INKLING_2_MINI_DEFAULT_PREWARM_EXPERTS;
	if (binary.length !== expectedBytes) {
		throw new RangeError(`Default prewarm table decoded to ${binary.length} bytes, expected ${expectedBytes}`);
	}
	const perLayer: Uint8Array[] = [];
	for (let l = 0; l < INKLING_2_MINI_DEFAULT_PREWARM_LAYERS; l++) {
		const row = new Uint8Array(INKLING_2_MINI_DEFAULT_PREWARM_EXPERTS);
		const seen = new Uint8Array(INKLING_2_MINI_DEFAULT_PREWARM_EXPERTS);
		const base = l * INKLING_2_MINI_DEFAULT_PREWARM_EXPERTS;
		for (let i = 0; i < INKLING_2_MINI_DEFAULT_PREWARM_EXPERTS; i++) {
			const e = binary.charCodeAt(base + i);
			if (e >= INKLING_2_MINI_DEFAULT_PREWARM_EXPERTS || seen[e]) {
				throw new RangeError(`Default prewarm table invalid expert ${e} at layer ${l}`);
			}
			seen[e] = 1;
			row[i] = e;
		}
		perLayer.push(row);
	}
	cachedDefaultOrder = perLayer;
	return perLayer;
}

/** True iff `cfg` matches the published Inkling 2 Mini MoE geometry (24L x 128E, H=2304, I=1152, loop 6..18). */
export function isInkling2MiniPublishedGeometry(cfg: {
	readonly hiddenSize: number;
	readonly numHiddenLayers: number;
	readonly nRoutedExperts: number;
	readonly numExpertsPerTok: number;
	readonly intermediateSize: number;
	readonly loopStart: number;
	readonly loopEnd: number;
}): boolean {
	return (
		cfg.hiddenSize === 2304 &&
		cfg.numHiddenLayers === INKLING_2_MINI_DEFAULT_PREWARM_LAYERS &&
		cfg.nRoutedExperts === INKLING_2_MINI_DEFAULT_PREWARM_EXPERTS &&
		cfg.numExpertsPerTok === 8 &&
		cfg.intermediateSize === 1152 &&
		cfg.loopStart === 6 &&
		cfg.loopEnd === 18
	);
}

/** First `maxSlots` experts from the built-in Inkling 2 Mini frequency-ranked prewarm prior for `layer`. */
export function defaultInkling2MiniPrewarmLayerOrder(
	layer: number,
	maxSlots = INKLING_2_MINI_DEFAULT_PREWARM_EXPERTS,
): number[] {
	if (!isIntIn(layer, 0, INKLING_2_MINI_DEFAULT_PREWARM_LAYERS - 1)) {
		throw new RangeError(`layer ${layer} out of range [0, ${INKLING_2_MINI_DEFAULT_PREWARM_LAYERS})`);
	}
	if (!isIntIn(maxSlots, 0, INKLING_2_MINI_DEFAULT_PREWARM_EXPERTS)) {
		throw new RangeError(`maxSlots ${maxSlots} must be 0..${INKLING_2_MINI_DEFAULT_PREWARM_EXPERTS}`);
	}
	const row = decodeDefaultInkling2MiniPrewarmOrder()[layer]!;
	const out: number[] = new Array(maxSlots);
	for (let i = 0; i < maxSlots; i++) out[i] = row[i]!;
	return out;
}
