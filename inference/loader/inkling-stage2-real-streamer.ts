// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors
//
// inference/loader/inkling-stage2-real-streamer.ts
//
// Track B (2b.8, purely additive in inference/loader/ — zero edits to inkling-real-engine.ts,
// inkling-spec-engine.ts, or any landed quant/cache/kv module):
//
// Connects the verified Stage 2 single-dispatch (`wgY=8`) per-layer slab OPFS SyncAccessHandle
// runtime (`inkling-stage2-perlayer-slab.ts`, 59eb9a8 / 15e90bb) and load-time hot-expert pre-warm
// manifest (`inkling-expert-prewarm-manifest.ts`, 83f70f7) directly to REAL published
// `thinkingmachines/Inkling-2-Mini @ fcd43a4` checkpoint expert weights (NVFP4 L0..19 + MXFP8 L20..23):
//
//   1. `parsePublishedExpertMap`: fail-closed parser validating all 24 layers / 176 native expert
//      tensors (`15,670,464,672 B` exact match to `art_00a8a65ee5`) & per-expert HTTP 206 byte ranges.
//   2. `fetchRealExpertBatch` + `dequantizeRealExpertCpu`: bounded RFC 9110 Range reader + exact
//      CPU reference matching `InklingRealEngine` (`amax[e] / outer_scale_denominator`).
//   3. `GpuRealExpertQuantizer`: bounded `<= 64 MiB` staging GPU requantizer wrapping landed
//      `nvfp4ToQ25` / `mxfp8ToQ25` / `nvfp4ToQ3` / `mxfp8ToQ3` pipelines directly into exact
//      256B-aligned `Q25ExpertSlabLayout` (`2.61 MiB`) / `Q3ExpertSlabLayout` (`3.08 MiB`) OPFS blobs.
//   4. `decodeArt102f66badaCases` + `buildLooPrewarmManifest` + `replayFull24LayerLooTraceStats`:
//      SHA-256-verified real 8-trace routing loader & strict Leave-One-Out (zero-leakage) pre-warm
//      replay across all 24 physical layers under strict `<= 9.5 GiB` GPU+JS ceilings.

import {
	INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
	type ColdExpertStore,
} from "./inkling-expert-cache.ts";
import {
	prewarmOrder,
	type ExpertPrewarmManifest,
} from "./inkling-expert-prewarm-manifest.ts";
import {
	INKLING_EXPERTS,
	INKLING_H,
	INKLING_I,
	INKLING_PHYSICAL_LAYERS,
	INKLING_TOPK,
	balanced93GibLayerFormats,
	computeQ25ExpertSlabLayout,
	computeQ3ExpertSlabLayout,
	packQ25ExpertBlob,
	packQ3ExpertBlob,
	type Q25ExpertSlabLayout,
	type Q3ExpertSlabLayout,
	type Stage2ExpertFormat,
} from "./inkling-stage2-envelope.ts";
import {
	planDemandSizedLayerSlots,
	planPerLayerStage2Slabs,
	type PerLayerSlabBudgetPlan,
	type Stage2PerLayerSlabRuntime,
} from "./inkling-stage2-perlayer-slab.ts";
import {
	buildPostPrefillPrewarmManifest,
	summarizeLatencies,
	type LatencySummary,
	type PostPrefillRouteTraceCase,
} from "./inkling-stage2-prewarm-e2e.ts";
import {
	mxfp8ToQ25WGSL,
	nvfp4ToQ25WGSL,
	q25RequantDispatch,
	type MixedDensePrecision,
} from "../quant/inkling-mixed-moe-quant.ts";
import { dequantizeMXFP8, dequantizeNVFP4 } from "../webgpu/fp-formats.ts";
import { fetchExactRange } from "./safetensors.ts";
import {
	mxfp8ToQ3WGSL,
	nvfp4ToQ3WGSL,
	q3RequantDispatch,
} from "../webgpu/inkling-q3-kstep-moe.ts";

export const INKLING_FCD43A4_HF_URL =
	"https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/model-00001-of-00001.safetensors";

export const INKLING_NVFP4_EXPERT_RAW_BYTES = 4_478_984;
export const INKLING_MXFP8_EXPERT_RAW_BYTES = 8_211_456;
/** Exact sum of all 176 native expert tensors in published `fcd43a4` (reconciled with `art_00a8a65ee5`). */
export const INKLING_ALL_EXPERTS_NATIVE_BYTES = 15_670_464_672;

export type PublishedExpertFormat = "nvfp4" | "mxfp8";

export interface RawSafetensorsEntry {
	dtype: string;
	shape: number[];
	data_offsets: [number, number];
}

export interface TensorFileSpan {
	readonly name: string;
	readonly dtype: string;
	readonly shape: readonly number[];
	readonly fileStart: number;
	readonly byteLength: number;
	readonly bytesPerExpert: number;
}

export interface PublishedLayerExpertMap {
	readonly physicalLayer: number;
	readonly format: PublishedExpertFormat;
	readonly experts: number;
	readonly rawBytesPerExpert: number;
	readonly layerSharedOverheadBytes: number;
	readonly w13Weight: TensorFileSpan;
	readonly w13Scale: TensorFileSpan;
	readonly w2Weight: TensorFileSpan;
	readonly w2Scale: TensorFileSpan;
	readonly w13Amax?: TensorFileSpan;
	readonly w13Denom?: TensorFileSpan;
	readonly w2Amax?: TensorFileSpan;
	readonly w2Denom?: TensorFileSpan;
}

export interface PublishedExpertMap {
	readonly dataStart: number;
	readonly layerCount: number;
	readonly tensorCount: number;
	readonly totalNativeExpertBytes: number;
	readonly layers: readonly PublishedLayerExpertMap[];
}

export interface ExpertByteRange {
	readonly key: string;
	readonly fileStart: number;
	readonly byteLength: number;
}

export interface RealExpertRawBatch {
	readonly physicalLayer: number;
	readonly format: PublishedExpertFormat;
	readonly expertStart: number;
	readonly expertCount: number;
	readonly w13Weight: Uint8Array;
	readonly w13Scale: Uint8Array;
	readonly w2Weight: Uint8Array;
	readonly w2Scale: Uint8Array;
	readonly w13ExpertScales?: Float32Array;
	readonly w2ExpertScales?: Float32Array;
	readonly totalRawBytes: number;
}

export interface GpuRealExpertQuantizerStats {
	readonly maxBatchExperts: number;
	readonly peakStagingGpuBytes: number;
	readonly expertsQuantized: number;
	readonly totalGpuQuantMs: number;
	readonly totalPackReadbackMs: number;
}

export interface RealLayerIngestResult {
	readonly physicalLayer: number;
	readonly sourceFormat: PublishedExpertFormat;
	readonly targetFormat: Stage2ExpertFormat;
	readonly expertsIngested: number;
	readonly totalRawBytesFetched: number;
	readonly totalPackedOpfsBytes: number;
	readonly compressionRatio: number;
	readonly fetchMs: number;
	readonly gpuQuantAndPackMs: number;
	readonly opfsWriteMs: number;
	readonly peakStagingGpuBytes: number;
	readonly sampleParity: readonly {
		expertId: number;
		w13WeightCosSim: number;
		w13SqnrDb: number;
		w2WeightCosSim: number;
		w2SqnrDb: number;
		gpuVsCpuWordMismatches: number;
	}[];
}

export interface Art102f66badaRawCase {
	caseId: string;
	consumedPositions: number;
	firstGeneratedRoutePosition: number;
	visitMap: ReadonlyArray<{ visit: number; physicalLayer: number; pass?: number }>;
	expertIdsU8GzipBase64: string;
	expertIdsU8Bytes: number;
	expertIdsU8Sha256: string;
}

export interface DecodedRealRouteCase extends PostPrefillRouteTraceCase {
	readonly caseId: string;
	readonly sha256Verified: boolean;
	readonly sha256Hex: string;
}

export interface Full24LayerLooSummary {
	readonly label: string;
	readonly ceilingGiB: number;
	readonly contextTokens: number;
	readonly denseFormat: MixedDensePrecision;
	readonly q3DenseExtraQ25Slots: number;
	readonly totalHotSlots: number;
	readonly totalExperts: number;
	readonly hotCoveragePct: number;
	readonly totalAccountedGpuBytes: number;
	readonly withinHardCeiling: boolean;
	readonly coldWholeRunMissesPerTok: number;
	readonly coldSteadyMissesPerTok: number;
	readonly uniformLooWholeRunMissesPerTok: number;
	readonly uniformLooSteadyMissesPerTok: number;
	readonly demandLooWholeRunMissesPerTok: number;
	readonly demandLooSteadyMissesPerTok: number;
	readonly wholeRunMissReductionUniform: number;
	readonly wholeRunMissReductionDemand: number;
	readonly coldP95ColdMiBPerTok: number;
	readonly coldP99ColdMiBPerTok: number;
	readonly demandLooP95ColdMiBPerTok: number;
	readonly demandLooP99ColdMiBPerTok: number;
	readonly perCase: readonly {
		caseId: string;
		genTokens: number;
		coldWholeRunMisses: number;
		uniformLooWholeRunMisses: number;
		demandLooWholeRunMisses: number;
		coldHitPct: number;
		demandLooHitPct: number;
	}[];
}

export interface Strict95GiBEnvelopeCheck {
	readonly pass: boolean;
	readonly hardCeilingBytes: number;
	readonly totalAccountedGpuBytes: number;
	readonly peakAccountedGpuBytes: number;
	readonly peakQuantizerStagingGpuBytes: number;
	readonly combinedRuntimePlusStagingBytes: number;
	readonly withinHardCeiling: boolean;
	readonly combinedWithinHardCeiling: boolean;
	readonly singleSlabPerLayerInvariant: boolean;
	readonly zeroPeakOverhead: boolean;
	readonly jsHeapUsedMiB: number | null;
	readonly reasons: readonly string[];
}

function assertSafeInt(name: string, val: number, min: number, max: number): void {
	if (!Number.isSafeInteger(val) || val < min || val > max) {
		throw new RangeError(`${name} (${val}) must be a safe integer in [${min}, ${max}]`);
	}
}

function toOwnedAB(view: ArrayBufferView): ArrayBuffer {
	const ab = new ArrayBuffer(view.byteLength);
	new Uint8Array(ab).set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
	return ab;
}

function align4(n: number): number {
	return Math.ceil(n / 4) * 4;
}

// ------------------------------------------------------------------ 1. Published fcd43a4 Expert Byte Map

/**
 * Parse the published `thinkingmachines/Inkling-2-Mini @ fcd43a4` safetensors header into an exact,
 * fail-closed 24-layer / 176-tensor native expert map (`15,670,464,672 B` total).
 */
export function parsePublishedExpertMap(
	input: Uint8Array | { dataStart: number; tensors: Record<string, RawSafetensorsEntry> },
): PublishedExpertMap {
	let dataStart: number;
	let tensors: Record<string, RawSafetensorsEntry>;

	if (input instanceof Uint8Array) {
		if (input.byteLength < 10) {
			throw new RangeError(`Safetensors header too short (${input.byteLength} B)`);
		}
		const dv = new DataView(input.buffer, input.byteOffset, input.byteLength);
		const headerLenBig = dv.getBigUint64(0, true);
		if (headerLenBig <= 0n || headerLenBig > 64n * 1024n * 1024n) {
			throw new RangeError(`Unreasonable safetensors header length (${headerLenBig.toString()})`);
		}
		const headerLen = Number(headerLenBig);
		if (8 + headerLen > input.byteLength) {
			throw new RangeError(`Truncated safetensors header: need ${8 + headerLen} B, got ${input.byteLength} B`);
		}
		dataStart = 8 + headerLen;
		const parsed = JSON.parse(new TextDecoder().decode(input.subarray(8, dataStart))) as Record<
			string,
			RawSafetensorsEntry
		>;
		if (!parsed || typeof parsed !== "object") {
			throw new TypeError("Safetensors header JSON is not an object");
		}
		tensors = parsed;
	} else {
		assertSafeInt("dataStart", input.dataStart, 8, 64 * 1024 * 1024);
		dataStart = input.dataStart;
		tensors = input.tensors;
	}

	const expectTensor = (
		name: string,
		expectedDtype: string,
		expectedShape: readonly number[],
		expectedBytes: number,
		perExpertDivisor: number,
	): TensorFileSpan => {
		const entry = tensors[name];
		if (!entry || typeof entry !== "object") {
			throw new RangeError(`Missing required published expert tensor "${name}"`);
		}
		if (entry.dtype !== expectedDtype) {
			throw new RangeError(`Tensor "${name}" dtype mismatch: got ${entry.dtype}, expected ${expectedDtype}`);
		}
		if (
			!Array.isArray(entry.shape) ||
			entry.shape.length !== expectedShape.length ||
			entry.shape.some((d, i) => d !== expectedShape[i])
		) {
			throw new RangeError(
				`Tensor "${name}" shape mismatch: got [${String(entry.shape)}], expected [${expectedShape.join(",")}]`,
			);
		}
		if (!Array.isArray(entry.data_offsets) || entry.data_offsets.length !== 2) {
			throw new RangeError(`Tensor "${name}" has invalid data_offsets`);
		}
		const [off0, off1] = entry.data_offsets;
		if (!Number.isSafeInteger(off0) || !Number.isSafeInteger(off1) || off0 < 0 || off1 < off0) {
			throw new RangeError(`Tensor "${name}" has invalid offsets [${off0}, ${off1}]`);
		}
		const byteLength = off1 - off0;
		if (byteLength !== expectedBytes) {
			throw new RangeError(`Tensor "${name}" byteLength mismatch: got ${byteLength}, expected ${expectedBytes}`);
		}
		return {
			name,
			dtype: entry.dtype,
			shape: [...entry.shape],
			fileStart: dataStart + off0,
			byteLength,
			bytesPerExpert: perExpertDivisor > 0 ? byteLength / perExpertDivisor : 0,
		};
	};

	const layers: PublishedLayerExpertMap[] = [];
	let tensorCount = 0;
	let totalNativeExpertBytes = 0;

	for (let l = 0; l < INKLING_PHYSICAL_LAYERS; l++) {
		const p = `model.llm.layers.${l}.mlp.experts`;
		if (l < 20) {
			const w13Weight = expectTensor(`${p}.w13_weight`, "U8", [128, 2304, 1152], 339_738_624, 128);
			const w13Scale = expectTensor(`${p}.w13_weight_scale`, "F8_E4M3", [128, 2304, 144], 42_467_328, 128);
			const w13Amax = expectTensor(`${p}.w13_weight_amax`, "F32", [128], 512, 128);
			const w13Denom = expectTensor(`${p}.w13_weight_outer_scale_denominator`, "F32", [1], 4, 0);
			const w2Weight = expectTensor(`${p}.w2_weight`, "U8", [128, 2304, 576], 169_869_312, 128);
			const w2Scale = expectTensor(`${p}.w2_weight_scale`, "F8_E4M3", [128, 2304, 72], 21_233_664, 128);
			const w2Amax = expectTensor(`${p}.w2_weight_amax`, "F32", [128], 512, 128);
			const w2Denom = expectTensor(`${p}.w2_weight_outer_scale_denominator`, "F32", [1], 4, 0);
			tensorCount += 8;
			const layerTotal =
				w13Weight.byteLength +
				w13Scale.byteLength +
				w13Amax.byteLength +
				w13Denom.byteLength +
				w2Weight.byteLength +
				w2Scale.byteLength +
				w2Amax.byteLength +
				w2Denom.byteLength;
			totalNativeExpertBytes += layerTotal;
			layers.push({
				physicalLayer: l,
				format: "nvfp4",
				experts: INKLING_EXPERTS,
				rawBytesPerExpert: INKLING_NVFP4_EXPERT_RAW_BYTES,
				layerSharedOverheadBytes: 8,
				w13Weight,
				w13Scale,
				w2Weight,
				w2Scale,
				w13Amax,
				w13Denom,
				w2Amax,
				w2Denom,
			});
		} else {
			const w13Weight = expectTensor(`${p}.w13_weight`, "F8_E4M3", [128, 2304, 2304], 679_477_248, 128);
			const w13Scale = expectTensor(`${p}.w13_weight_scale`, "U8", [128, 2304, 72], 21_233_664, 128);
			const w2Weight = expectTensor(`${p}.w2_weight`, "F8_E4M3", [128, 2304, 1152], 339_738_624, 128);
			const w2Scale = expectTensor(`${p}.w2_weight_scale`, "U8", [128, 2304, 36], 10_616_832, 128);
			tensorCount += 4;
			const layerTotal =
				w13Weight.byteLength + w13Scale.byteLength + w2Weight.byteLength + w2Scale.byteLength;
			totalNativeExpertBytes += layerTotal;
			layers.push({
				physicalLayer: l,
				format: "mxfp8",
				experts: INKLING_EXPERTS,
				rawBytesPerExpert: INKLING_MXFP8_EXPERT_RAW_BYTES,
				layerSharedOverheadBytes: 0,
				w13Weight,
				w13Scale,
				w2Weight,
				w2Scale,
			});
		}
	}

	if (totalNativeExpertBytes !== INKLING_ALL_EXPERTS_NATIVE_BYTES) {
		throw new RangeError(
			`Published native expert byte total mismatch: got ${totalNativeExpertBytes}, expected ${INKLING_ALL_EXPERTS_NATIVE_BYTES}`,
		);
	}

	return {
		dataStart,
		layerCount: layers.length,
		tensorCount,
		totalNativeExpertBytes,
		layers,
	};
}

/** Plan exact contiguous file byte ranges for experts `[expertStart .. expertStart + expertCount - 1]`. */
export function planExpertHttpRanges(
	layer: PublishedLayerExpertMap,
	expertStart: number,
	expertCount: number,
): ExpertByteRange[] {
	assertSafeInt("expertStart", expertStart, 0, layer.experts - 1);
	assertSafeInt("expertCount", expertCount, 1, layer.experts - expertStart);

	const sliceOf = (key: string, span: TensorFileSpan): ExpertByteRange => ({
		key,
		fileStart: span.fileStart + expertStart * span.bytesPerExpert,
		byteLength: expertCount * span.bytesPerExpert,
	});

	const ranges: ExpertByteRange[] = [
		sliceOf("w13Weight", layer.w13Weight),
		sliceOf("w13Scale", layer.w13Scale),
		sliceOf("w2Weight", layer.w2Weight),
		sliceOf("w2Scale", layer.w2Scale),
	];

	if (layer.format === "nvfp4") {
		if (!layer.w13Amax || !layer.w13Denom || !layer.w2Amax || !layer.w2Denom) {
			throw new RangeError(`NVFP4 layer ${layer.physicalLayer} missing amax/denom spans`);
		}
		ranges.push(
			sliceOf("w13Amax", layer.w13Amax),
			{ key: "w13Denom", fileStart: layer.w13Denom.fileStart, byteLength: layer.w13Denom.byteLength },
			sliceOf("w2Amax", layer.w2Amax),
			{ key: "w2Denom", fileStart: layer.w2Denom.fileStart, byteLength: layer.w2Denom.byteLength },
		);
	}
	return ranges;
}

export type RangeFetcher = (fileStart: number, byteLength: number, key: string) => Promise<Uint8Array>;

/** Create a strict RFC 9110 HTTP 206 Range fetcher for any URL serving the safetensors file. */
export function createHttpRangeFetcher(
	url: string,
	fetchFn: typeof fetch = fetch,
	signal?: AbortSignal,
): RangeFetcher {
	const doFetch: typeof fetch = signal
		? (((input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) =>
				fetchFn(input, { ...init, signal })) as typeof fetch)
		: fetchFn;
	let checkpointBytes: number | undefined;
	return async (fileStart: number, byteLength: number, key: string): Promise<Uint8Array> => {
		assertSafeInt(`fileStart for ${key}`, fileStart, 0, Number.MAX_SAFE_INTEGER);
		assertSafeInt(`byteLength for ${key}`, byteLength, 1, 128 * 1024 * 1024);
		const { bytes, total } = await fetchExactRange(url, fileStart, fileStart + (byteLength - 1), doFetch, checkpointBytes);
		// Another request can pin the checkpoint length while this read is in flight.
		checkpointBytes ??= total;
		if (total !== checkpointBytes) throw new RangeError(`Checkpoint length changed for ${key}: expected ${checkpointBytes}, got ${total}`);
		return bytes;
	};
}

/**
 * Fetch exact published native bytes for a contiguous batch of experts `[expertStart .. +expertCount)`
 * and compute exact `amax[e] / outer_scale_denominator` scales matching `InklingRealEngine`.
 */
export async function fetchRealExpertBatch(
	layer: PublishedLayerExpertMap,
	expertStart: number,
	expertCount: number,
	fetchRange: RangeFetcher,
): Promise<RealExpertRawBatch> {
	const ranges = planExpertHttpRanges(layer, expertStart, expertCount);
	const fetched = new Map<string, Uint8Array>();
	const results = await Promise.all(
		ranges.map(async (r) => {
			const bytes = await fetchRange(r.fileStart, r.byteLength, r.key);
			if (bytes.byteLength !== r.byteLength) {
				throw new RangeError(
					`Range fetcher returned ${bytes.byteLength} B for ${r.key}, expected ${r.byteLength} B`,
				);
			}
			return [r.key, bytes] as const;
		}),
	);
	for (const [k, b] of results) fetched.set(k, b);

	const w13Weight = fetched.get("w13Weight")!;
	const w13Scale = fetched.get("w13Scale")!;
	const w2Weight = fetched.get("w2Weight")!;
	const w2Scale = fetched.get("w2Scale")!;
	let totalRawBytes = w13Weight.byteLength + w13Scale.byteLength + w2Weight.byteLength + w2Scale.byteLength;

	if (layer.format === "nvfp4") {
		const w13AmaxBytes = fetched.get("w13Amax")!;
		const w13DenomBytes = fetched.get("w13Denom")!;
		const w2AmaxBytes = fetched.get("w2Amax")!;
		const w2DenomBytes = fetched.get("w2Denom")!;
		totalRawBytes +=
			w13AmaxBytes.byteLength + w13DenomBytes.byteLength + w2AmaxBytes.byteLength + w2DenomBytes.byteLength;

		const amax13 = new Float32Array(toOwnedAB(w13AmaxBytes));
		const den13 = new Float32Array(toOwnedAB(w13DenomBytes))[0]!;
		const amax2 = new Float32Array(toOwnedAB(w2AmaxBytes));
		const den2 = new Float32Array(toOwnedAB(w2DenomBytes))[0]!;
		const w13ExpertScales = new Float32Array(expertCount);
		const w2ExpertScales = new Float32Array(expertCount);
		for (const [projection, amax, denominator, scales] of [
			["w13", amax13, den13, w13ExpertScales],
			["w2", amax2, den2, w2ExpertScales],
		] as const) {
			if (!Number.isFinite(denominator) || denominator <= 0) {
				throw new RangeError(
					`Invalid NVFP4 layer ${layer.physicalLayer} expert ${expertStart} ${projection} outer_scale_denominator: ${denominator}`,
				);
			}
			for (let i = 0; i < expertCount; i++) {
				const scale = Math.fround(amax[i]! / denominator);
				if (!Number.isFinite(scale) || scale <= 0) {
					throw new RangeError(
						`Invalid NVFP4 global scale on layer ${layer.physicalLayer} expert ${expertStart + i} ${projection}: ${scale}`,
					);
				}
				scales[i] = scale;
			}
		}
		return {
			physicalLayer: layer.physicalLayer,
			format: "nvfp4",
			expertStart,
			expertCount,
			w13Weight,
			w13Scale,
			w2Weight,
			w2Scale,
			w13ExpertScales,
			w2ExpertScales,
			totalRawBytes,
		};
	}

	return {
		physicalLayer: layer.physicalLayer,
		format: "mxfp8",
		expertStart,
		expertCount,
		w13Weight,
		w13Scale,
		w2Weight,
		w2Scale,
		totalRawBytes,
	};
}

/** Exact CPU dequantization of one published expert from a fetched raw batch (matches `fp-formats.ts`). */
export function dequantizeRealExpertCpu(
	batch: RealExpertRawBatch,
	localIdx: number,
): { w13: Float32Array; w2: Float32Array } {
	assertSafeInt("localIdx", localIdx, 0, batch.expertCount - 1);
	const w13WPer = batch.w13Weight.byteLength / batch.expertCount;
	const w13SPer = batch.w13Scale.byteLength / batch.expertCount;
	const w2WPer = batch.w2Weight.byteLength / batch.expertCount;
	const w2SPer = batch.w2Scale.byteLength / batch.expertCount;

	const w13W = batch.w13Weight.subarray(localIdx * w13WPer, (localIdx + 1) * w13WPer);
	const w13S = batch.w13Scale.subarray(localIdx * w13SPer, (localIdx + 1) * w13SPer);
	const w2W = batch.w2Weight.subarray(localIdx * w2WPer, (localIdx + 1) * w2WPer);
	const w2S = batch.w2Scale.subarray(localIdx * w2SPer, (localIdx + 1) * w2SPer);

	if (batch.format === "nvfp4") {
		const w13 = dequantizeNVFP4({
			experts: 1,
			rowsPerExpert: 2 * INKLING_I,
			cols: INKLING_H,
			weight: w13W,
			scales: w13S,
			expertScales: new Float32Array([batch.w13ExpertScales![localIdx]!]),
		});
		const w2 = dequantizeNVFP4({
			experts: 1,
			rowsPerExpert: INKLING_H,
			cols: INKLING_I,
			weight: w2W,
			scales: w2S,
			expertScales: new Float32Array([batch.w2ExpertScales![localIdx]!]),
		});
		return { w13, w2 };
	}

	const w13 = dequantizeMXFP8({
		experts: 1,
		rowsPerExpert: 2 * INKLING_I,
		cols: INKLING_H,
		weight: w13W,
		scales: w13S,
	});
	const w2 = dequantizeMXFP8({
		experts: 1,
		rowsPerExpert: INKLING_H,
		cols: INKLING_I,
		weight: w2W,
		scales: w2S,
	});
	return { w13, w2 };
}

/** Cosine similarity and SQNR (dB) between two Float32 weight vectors of equal length. */
export function weightFidelityMetrics(ref: Float32Array, approx: Float32Array): { cosSim: number; sqnrDb: number } {
	if (ref.length !== approx.length || ref.length === 0) {
		throw new RangeError(`Length mismatch: ${ref.length} vs ${approx.length}`);
	}
	let dot = 0;
	let r2 = 0;
	let a2 = 0;
	let e2 = 0;
	for (let i = 0; i < ref.length; i++) {
		const rv = ref[i]!;
		const av = approx[i]!;
		if (!Number.isFinite(rv)) throw new RangeError(`Non-finite reference weight at index ${i}`);
		if (!Number.isFinite(av)) throw new RangeError(`Non-finite approximation weight at index ${i}`);
		dot += rv * av;
		r2 += rv * rv;
		a2 += av * av;
		const d = rv - av;
		e2 += d * d;
	}
	const cosSim = r2 > 0 && a2 > 0 ? dot / Math.sqrt(r2 * a2) : Number(r2 === a2);
	const sqnrDb = e2 > 0 ? 10 * Math.log10(r2 / e2) : 99;
	return { cosSim, sqnrDb };
}

// ------------------------------------------------------------------ 2. Bounded GPU Streaming Requantizer

/**
 * Bounded-memory WebGPU streaming requantizer (`<= 64 MiB` peak staging VRAM for `maxBatchExperts = 4`)
 * that converts real published `fcd43a4` NVFP4 (`L0..19`) and MXFP8 (`L20..23`) expert batches directly
 * into exact 256B-aligned `Q25_G64` (`2.61 MiB`) or `Q3_G64` (`3.08 MiB`) blobs ready for Chrome OPFS
 * `FileSystemSyncAccessHandle` and `Stage2PerLayerSlabRuntime`.
 */
export class GpuRealExpertQuantizer {
	readonly maxBatchExperts: number;
	readonly q25Layout: Q25ExpertSlabLayout;
	readonly q3Layout: Q3ExpertSlabLayout;

	private readonly device: GPUDevice;
	private readonly pNvfp4ToQ25: GPUComputePipeline;
	private readonly pMxfp8ToQ25: GPUComputePipeline;
	private readonly pNvfp4ToQ3: GPUComputePipeline;
	private readonly pMxfp8ToQ3: GPUComputePipeline;

	// Reusable bounded staging buffers (sized for maxBatchExperts of worst-case MXFP8 w13 + Q3 output)
	private readonly srcWBuf: GPUBuffer;
	private readonly srcSBuf: GPUBuffer;
	private readonly expertScalesBuf: GPUBuffer;
	private readonly uniformBuf: GPUBuffer;
	private readonly dstA: GPUBuffer; // Q25 packed OR Q3 lo2
	private readonly dstB: GPUBuffer; // Q25 scales OR Q3 hi1
	private readonly dstC: GPUBuffer; // Q3 scales
	private readonly readA: GPUBuffer;
	private readonly readB: GPUBuffer;
	private readonly readC: GPUBuffer;
	private readonly peakStagingGpuBytes: number;

	private expertsQuantized = 0;
	private totalGpuQuantMs = 0;
	private totalPackReadbackMs = 0;
	private destroyed = false;
	private inFlight = false;

	constructor(device: GPUDevice, maxBatchExperts = 4) {
		assertSafeInt("maxBatchExperts", maxBatchExperts, 1, 16);
		this.device = device;
		this.maxBatchExperts = maxBatchExperts;
		this.q25Layout = computeQ25ExpertSlabLayout(INKLING_H, INKLING_I);
		this.q3Layout = computeQ3ExpertSlabLayout(INKLING_H, INKLING_I);

		const makePipe = (code: string, label: string) =>
			device.createComputePipeline({
				label,
				layout: "auto",
				compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" },
			});
		this.pNvfp4ToQ25 = makePipe(nvfp4ToQ25WGSL(), "2b8-nvfp4-to-q25");
		this.pMxfp8ToQ25 = makePipe(mxfp8ToQ25WGSL(), "2b8-mxfp8-to-q25");
		this.pNvfp4ToQ3 = makePipe(nvfp4ToQ3WGSL(), "2b8-nvfp4-to-q3");
		this.pMxfp8ToQ3 = makePipe(mxfp8ToQ3WGSL(), "2b8-mxfp8-to-q3");

		// Worst-case single matrix per batch is MXFP8 w13 (5,308,416 B/expert) & NVFP4 w13 scale (331,776 B/expert)
		const maxSrcWBytes = maxBatchExperts * 5_308_416;
		const maxSrcSBytes = maxBatchExperts * 331_776;
		const maxExpScBytes = Math.max(16, align4(maxBatchExperts * 4));
		const maxDstABytes = maxBatchExperts * Math.max(this.q25Layout.gateUpPackedBytes, this.q3Layout.gateUpLo2Bytes);
		const maxDstBBytes = maxBatchExperts * Math.max(this.q25Layout.gateUpScBytes, this.q3Layout.gateUpHi1Bytes);
		const maxDstCBytes = maxBatchExperts * this.q3Layout.gateUpScBytes;

		const created: GPUBuffer[] = [];
		const alloc = (size: number, usage: GPUBufferUsageFlags, label: string): GPUBuffer => {
			const b = device.createBuffer({ label, size, usage });
			created.push(b);
			return b;
		};
		try {
			this.srcWBuf = alloc(maxSrcWBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, "2b8-srcW");
			this.srcSBuf = alloc(maxSrcSBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, "2b8-srcS");
			this.expertScalesBuf = alloc(maxExpScBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, "2b8-expSc");
			this.uniformBuf = alloc(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "2b8-u");
			this.dstA = alloc(maxDstABytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "2b8-dstA");
			this.dstB = alloc(maxDstBBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "2b8-dstB");
			this.dstC = alloc(maxDstCBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, "2b8-dstC");
			this.readA = alloc(maxDstABytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, "2b8-readA");
			this.readB = alloc(maxDstBBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, "2b8-readB");
			this.readC = alloc(maxDstCBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, "2b8-readC");
		} catch (err) {
			for (const b of created) b.destroy();
			throw err;
		}
		this.peakStagingGpuBytes =
			maxSrcWBytes +
			maxSrcSBytes +
			maxExpScBytes +
			32 +
			(maxDstABytes + maxDstBBytes + maxDstCBytes) * 2;
	}

	stats(): GpuRealExpertQuantizerStats {
		return {
			maxBatchExperts: this.maxBatchExperts,
			peakStagingGpuBytes: this.peakStagingGpuBytes,
			expertsQuantized: this.expertsQuantized,
			totalGpuQuantMs: this.totalGpuQuantMs,
			totalPackReadbackMs: this.totalPackReadbackMs,
		};
	}

	private async readbackPlanes(planes: readonly (readonly [GPUBuffer, number])[]): Promise<Uint32Array[]> {
		try {
			const results = await Promise.allSettled(planes.map(async ([buffer, size]) => {
				await buffer.mapAsync(GPUMapMode.READ, 0, size);
				return new Uint32Array(buffer.getMappedRange(0, size).slice(0));
			}));
			return results.map((result) => {
				if (result.status === "rejected") throw result.reason;
				return result.value;
			});
		} finally {
			for (const [buffer] of planes) if (buffer.mapState === "mapped") buffer.unmap();
		}
	}

	private async quantizeSingleMatrixQ25(
		srcFormat: PublishedExpertFormat,
		experts: number,
		rowsPerExpert: number,
		cols: number,
		srcW: Uint8Array,
		srcS: Uint8Array,
		expertScales?: Float32Array,
	): Promise<{ packed: Uint32Array; scales: Uint32Array }> {
		const disp = q25RequantDispatch(srcFormat, experts, rowsPerExpert, cols);
		this.device.queue.writeBuffer(this.srcWBuf, 0, toOwnedAB(srcW));
		this.device.queue.writeBuffer(this.srcSBuf, 0, toOwnedAB(srcS));
		this.device.queue.writeBuffer(this.uniformBuf, 0, disp.uniform);
		let pipe: GPUComputePipeline;
		let entries: GPUBindGroupEntry[];
		if (srcFormat === "nvfp4") {
			this.device.queue.writeBuffer(this.expertScalesBuf, 0, toOwnedAB(expertScales!));
			pipe = this.pNvfp4ToQ25;
			entries = [
				{ binding: 0, resource: { buffer: this.srcWBuf, size: srcW.byteLength } },
				{ binding: 1, resource: { buffer: this.srcSBuf, size: srcS.byteLength } },
				{ binding: 2, resource: { buffer: this.expertScalesBuf, size: align4(expertScales!.byteLength) } },
				{ binding: 3, resource: { buffer: this.dstA, size: disp.packedBytes } },
				{ binding: 4, resource: { buffer: this.dstB, size: disp.scalesBytes } },
				{ binding: 5, resource: { buffer: this.uniformBuf } },
			];
		} else {
			pipe = this.pMxfp8ToQ25;
			entries = [
				{ binding: 0, resource: { buffer: this.srcWBuf, size: srcW.byteLength } },
				{ binding: 1, resource: { buffer: this.srcSBuf, size: srcS.byteLength } },
				{ binding: 2, resource: { buffer: this.dstA, size: disp.packedBytes } },
				{ binding: 3, resource: { buffer: this.dstB, size: disp.scalesBytes } },
				{ binding: 4, resource: { buffer: this.uniformBuf } },
			];
		}
		const bg = this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
		const t0 = performance.now();
		const enc = this.device.createCommandEncoder({ label: "stage2_quantize_q25" });
		const pass = enc.beginComputePass();
		pass.setPipeline(pipe);
		pass.setBindGroup(0, bg);
		pass.dispatchWorkgroups(disp.wgX, disp.wgY, 1);
		pass.end();
		enc.copyBufferToBuffer(this.dstA, 0, this.readA, 0, disp.packedBytes);
		enc.copyBufferToBuffer(this.dstB, 0, this.readB, 0, disp.scalesBytes);
		this.device.queue.submit([enc.finish()]);
		const [packed, scales] = await this.readbackPlanes([[this.readA, disp.packedBytes], [this.readB, disp.scalesBytes]]);
		const t1 = performance.now();
		this.totalGpuQuantMs += t1 - t0;
		return { packed: packed!, scales: scales! };
	}

	private async quantizeSingleMatrixQ3(
		srcFormat: PublishedExpertFormat,
		experts: number,
		rowsPerExpert: number,
		cols: number,
		srcW: Uint8Array,
		srcS: Uint8Array,
		expertScales?: Float32Array,
	): Promise<{ lo2: Uint32Array; hi1: Uint32Array; scales: Uint32Array }> {
		const disp = q3RequantDispatch(srcFormat, experts, rowsPerExpert, cols);
		this.device.queue.writeBuffer(this.srcWBuf, 0, toOwnedAB(srcW));
		this.device.queue.writeBuffer(this.srcSBuf, 0, toOwnedAB(srcS));
		this.device.queue.writeBuffer(this.uniformBuf, 0, disp.uniform);
		let pipe: GPUComputePipeline;
		let entries: GPUBindGroupEntry[];
		if (srcFormat === "nvfp4") {
			this.device.queue.writeBuffer(this.expertScalesBuf, 0, toOwnedAB(expertScales!));
			pipe = this.pNvfp4ToQ3;
			entries = [
				{ binding: 0, resource: { buffer: this.srcWBuf, size: srcW.byteLength } },
				{ binding: 1, resource: { buffer: this.srcSBuf, size: srcS.byteLength } },
				{ binding: 2, resource: { buffer: this.expertScalesBuf, size: align4(expertScales!.byteLength) } },
				{ binding: 3, resource: { buffer: this.dstA, size: disp.loBytes } },
				{ binding: 4, resource: { buffer: this.dstB, size: disp.hiBytes } },
				{ binding: 5, resource: { buffer: this.dstC, size: disp.scalesBytes } },
				{ binding: 6, resource: { buffer: this.uniformBuf } },
			];
		} else {
			pipe = this.pMxfp8ToQ3;
			entries = [
				{ binding: 0, resource: { buffer: this.srcWBuf, size: srcW.byteLength } },
				{ binding: 1, resource: { buffer: this.srcSBuf, size: srcS.byteLength } },
				{ binding: 2, resource: { buffer: this.dstA, size: disp.loBytes } },
				{ binding: 3, resource: { buffer: this.dstB, size: disp.hiBytes } },
				{ binding: 4, resource: { buffer: this.dstC, size: disp.scalesBytes } },
				{ binding: 5, resource: { buffer: this.uniformBuf } },
			];
		}
		const bg = this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
		const t0 = performance.now();
		const enc = this.device.createCommandEncoder({ label: "stage2_quantize_q3" });
		const pass = enc.beginComputePass();
		pass.setPipeline(pipe);
		pass.setBindGroup(0, bg);
		pass.dispatchWorkgroups(disp.wgX, disp.wgY, 1);
		pass.end();
		enc.copyBufferToBuffer(this.dstA, 0, this.readA, 0, disp.loBytes);
		enc.copyBufferToBuffer(this.dstB, 0, this.readB, 0, disp.hiBytes);
		enc.copyBufferToBuffer(this.dstC, 0, this.readC, 0, disp.scalesBytes);
		this.device.queue.submit([enc.finish()]);
		const [lo2, hi1, scales] = await this.readbackPlanes([
			[this.readA, disp.loBytes], [this.readB, disp.hiBytes], [this.readC, disp.scalesBytes],
		]);
		const t1 = performance.now();
		this.totalGpuQuantMs += t1 - t0;
		return { lo2: lo2!, hi1: hi1!, scales: scales! };
	}

	/** Quantize a fetched real-checkpoint batch on GPU and pack each expert into an exact 256B-aligned slab blob. */
	async quantizeBatchToSlabs(batch: RealExpertRawBatch, targetFormat: Stage2ExpertFormat): Promise<Uint8Array[]> {
		if (this.destroyed) throw new Error("GpuRealExpertQuantizer has been destroyed");
		if (batch.expertCount > this.maxBatchExperts) {
			throw new RangeError(`batch.expertCount (${batch.expertCount}) exceeds maxBatchExperts (${this.maxBatchExperts})`);
		}

		if (this.inFlight) throw new Error("GpuRealExpertQuantizer already has a batch in progress");
		this.inFlight = true;
		try {
			const n = batch.expertCount;
			const blobs: Uint8Array[] = [];

			if (targetFormat === "q25") {
				const gu = await this.quantizeSingleMatrixQ25(
					batch.format,
					n,
					2 * INKLING_I,
					INKLING_H,
					batch.w13Weight,
					batch.w13Scale,
					batch.w13ExpertScales,
				);
				const dn = await this.quantizeSingleMatrixQ25(
					batch.format,
					n,
					INKLING_H,
					INKLING_I,
					batch.w2Weight,
					batch.w2Scale,
					batch.w2ExpertScales,
				);
				const tPack = performance.now();
				const guPWords = this.q25Layout.gateUpPackedBytes / 4;
				const guSWords = this.q25Layout.gateUpScBytes / 4;
				const dnPWords = this.q25Layout.downPackedBytes / 4;
				const dnSWords = this.q25Layout.downScBytes / 4;
				for (let i = 0; i < n; i++) {
					blobs.push(
						packQ25ExpertBlob(
							this.q25Layout,
							{
								packed: gu.packed.subarray(i * guPWords, (i + 1) * guPWords),
								scales: gu.scales.subarray(i * guSWords, (i + 1) * guSWords),
							},
							{
								packed: dn.packed.subarray(i * dnPWords, (i + 1) * dnPWords),
								scales: dn.scales.subarray(i * dnSWords, (i + 1) * dnSWords),
							},
						),
					);
				}
				this.totalPackReadbackMs += performance.now() - tPack;
			} else {
				const gu = await this.quantizeSingleMatrixQ3(
					batch.format,
					n,
					2 * INKLING_I,
					INKLING_H,
					batch.w13Weight,
					batch.w13Scale,
					batch.w13ExpertScales,
				);
				const dn = await this.quantizeSingleMatrixQ3(
					batch.format,
					n,
					INKLING_H,
					INKLING_I,
					batch.w2Weight,
					batch.w2Scale,
					batch.w2ExpertScales,
				);
				const tPack = performance.now();
				const guLo = this.q3Layout.gateUpLo2Bytes / 4;
				const guHi = this.q3Layout.gateUpHi1Bytes / 4;
				const guSc = this.q3Layout.gateUpScBytes / 4;
				const dnLo = this.q3Layout.downLo2Bytes / 4;
				const dnHi = this.q3Layout.downHi1Bytes / 4;
				const dnSc = this.q3Layout.downScBytes / 4;
				for (let i = 0; i < n; i++) {
					blobs.push(
						packQ3ExpertBlob(
							this.q3Layout,
							{
								lo2: gu.lo2.subarray(i * guLo, (i + 1) * guLo),
								hi1: gu.hi1.subarray(i * guHi, (i + 1) * guHi),
								scales: gu.scales.subarray(i * guSc, (i + 1) * guSc),
							},
							{
								lo2: dn.lo2.subarray(i * dnLo, (i + 1) * dnLo),
								hi1: dn.hi1.subarray(i * dnHi, (i + 1) * dnHi),
								scales: dn.scales.subarray(i * dnSc, (i + 1) * dnSc),
							},
						),
					);
				}
				this.totalPackReadbackMs += performance.now() - tPack;
			}

			this.expertsQuantized += n;
			return blobs;
		} finally {
			this.inFlight = false;
		}
	}

	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		this.srcWBuf.destroy();
		this.srcSBuf.destroy();
		this.expertScalesBuf.destroy();
		this.uniformBuf.destroy();
		this.dstA.destroy();
		this.dstB.destroy();
		this.dstC.destroy();
		this.readA.destroy();
		this.readB.destroy();
		this.readC.destroy();
	}
}

/**
 * Unpack a single `Q25_G64` or `Q3_G64` slab blob back to its constituent `Uint32Array` planes
 * (for real-weight GPU-vs-CPU parity verification and SQNR audit).
 */
export function unpackQ25ExpertBlob(
	layout: Q25ExpertSlabLayout,
	blob: Uint8Array,
): { gateUp: { packed: Uint32Array; scales: Uint32Array }; down: { packed: Uint32Array; scales: Uint32Array } } {
	if (blob.byteLength !== layout.totalBytes) {
		throw new RangeError(`Q25 blob length (${blob.byteLength}) !== ${layout.totalBytes}`);
	}
	const u32Slice = (off: number, bytes: number) =>
		new Uint32Array(toOwnedAB(blob.subarray(off, off + bytes)));
	return {
		gateUp: {
			packed: u32Slice(layout.gateUpPackedOffset, layout.gateUpPackedBytes),
			scales: u32Slice(layout.gateUpScOffset, layout.gateUpScBytes),
		},
		down: {
			packed: u32Slice(layout.downPackedOffset, layout.downPackedBytes),
			scales: u32Slice(layout.downScOffset, layout.downScBytes),
		},
	};
}

export function unpackQ3ExpertBlob(
	layout: Q3ExpertSlabLayout,
	blob: Uint8Array,
): {
	gateUp: { lo2: Uint32Array; hi1: Uint32Array; scales: Uint32Array };
	down: { lo2: Uint32Array; hi1: Uint32Array; scales: Uint32Array };
} {
	if (blob.byteLength !== layout.totalBytes) {
		throw new RangeError(`Q3 blob length (${blob.byteLength}) !== ${layout.totalBytes}`);
	}
	const u32Slice = (off: number, bytes: number) =>
		new Uint32Array(toOwnedAB(blob.subarray(off, off + bytes)));
	return {
		gateUp: {
			lo2: u32Slice(layout.gateUpLo2Offset, layout.gateUpLo2Bytes),
			hi1: u32Slice(layout.gateUpHi1Offset, layout.gateUpHi1Bytes),
			scales: u32Slice(layout.gateUpScOffset, layout.gateUpScBytes),
		},
		down: {
			lo2: u32Slice(layout.downLo2Offset, layout.downLo2Bytes),
			hi1: u32Slice(layout.downHi1Offset, layout.downHi1Bytes),
			scales: u32Slice(layout.downScOffset, layout.downScBytes),
		},
	};
}

// ------------------------------------------------------------------ 3. Real art_102f66bada Trace Decoder & LOO Replay

function base64ToBytes(b64: string): Uint8Array {
	const bin = atob(b64);
	const out = new Uint8Array(bin.length);
	for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
	return out;
}

async function gunzipBytes(compressed: Uint8Array): Promise<Uint8Array> {
	const ds = new DecompressionStream("gzip");
	const writer = ds.writable.getWriter();
	const writeP = writer.write(new Uint8Array(toOwnedAB(compressed))).then(() => writer.close());
	const reader = ds.readable.getReader();
	const chunks: Uint8Array[] = [];
	let total = 0;
	while (true) {
		const { done, value } = await reader.read();
		if (done) break;
		chunks.push(value);
		total += value.byteLength;
	}
	await writeP;
	const out = new Uint8Array(total);
	let off = 0;
	for (const c of chunks) {
		out.set(c, off);
		off += c.byteLength;
	}
	return out;
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
	const digest = await crypto.subtle.digest("SHA-256", toOwnedAB(bytes));
	const view = new Uint8Array(digest);
	let hex = "";
	for (let i = 0; i < view.length; i++) hex += view[i]!.toString(16).padStart(2, "0");
	return hex;
}

/**
 * Decode & SHA-256-verify `@codex-1`'s real 8-case published routing traces (`art_102f66bada`)
 * using 100% browser+Bun Web-standard `DecompressionStream("gzip")` + `crypto.subtle.digest`.
 */
export async function decodeArt102f66badaCases(raw: {
	cases: readonly Art102f66badaRawCase[];
}): Promise<DecodedRealRouteCase[]> {
	if (!raw || !Array.isArray(raw.cases) || raw.cases.length === 0) {
		throw new RangeError("art_102f66bada payload must contain a non-empty cases[] array");
	}
	const cases: readonly Art102f66badaRawCase[] = raw.cases;
	const decoded: DecodedRealRouteCase[] = [];
	for (const c of cases) {
		const gz = base64ToBytes(c.expertIdsU8GzipBase64);
		const bytes = await gunzipBytes(gz);
		if (bytes.byteLength !== c.expertIdsU8Bytes) {
			throw new RangeError(
				`Trace ${c.caseId} decompressed byteLength (${bytes.byteLength}) !== expected (${c.expertIdsU8Bytes})`,
			);
		}
		const hex = await sha256Hex(bytes);
		if (hex !== c.expertIdsU8Sha256) {
			throw new RangeError(`Trace ${c.caseId} SHA-256 mismatch: got ${hex}, expected ${c.expertIdsU8Sha256}`);
		}
		const visitToLayer = c.visitMap.map((v) => v.physicalLayer);
		if (visitToLayer.length !== 48) {
			throw new RangeError(`Trace ${c.caseId} visitMap length (${visitToLayer.length}) !== 48`);
		}
		decoded.push({
			caseId: c.caseId,
			expertIds: bytes,
			positions: c.consumedPositions,
			firstGeneratedPosition: c.firstGeneratedRoutePosition,
			visitToLayer,
			topK: INKLING_TOPK,
			sha256Verified: true,
			sha256Hex: hex,
		});
	}
	return decoded;
}

/**
 * Build a strict Leave-One-Out post-prefill `ExpertPrewarmManifest` trained ONLY on the other
 * `N - 1` real traces (zero leakage from `heldOutIndex`).
 */
export function buildLooPrewarmManifest(
	cases: readonly DecodedRealRouteCase[],
	heldOutIndex: number,
): ExpertPrewarmManifest {
	assertSafeInt("heldOutIndex", heldOutIndex, 0, cases.length - 1);
	if (cases.length < 2) {
		throw new RangeError("Leave-One-Out pre-warm requires at least 2 trace cases");
	}
	const caseIds = new Set<string>();
	const verifiedHashes = new Set<string>();
	for (const trace of cases) {
		if (caseIds.has(trace.caseId)) throw new RangeError(`Duplicate case ID: ${trace.caseId}`);
		caseIds.add(trace.caseId);
		if (!trace.sha256Verified) continue;
		if (verifiedHashes.has(trace.sha256Hex)) throw new RangeError(`Duplicate route trace: ${trace.caseId}`);
		verifiedHashes.add(trace.sha256Hex);
	}
	const train = cases.filter((_, i) => i !== heldOutIndex);
	return buildPostPrefillPrewarmManifest(train, {
		experts: INKLING_EXPERTS,
		layers: INKLING_PHYSICAL_LAYERS,
	});
}

/**
 * Exact 24-layer / 48-visit real-trace Leave-One-Out LRU miss & cold-MiB/token replay across ALL
 * `cases` (`art_102f66bada`) under a strict `<= 9.5 GiB` per-layer slab budget, optionally adding
 * extra Q25 slots freed by `2b.6` `Q3S_G64` dense + LM head (`-173.0 MB` = `+63` Q25 slots!).
 */
export function replayFull24LayerLooTraceStats(
	cases: readonly DecodedRealRouteCase[],
	opts: {
		label: string;
		maxTotalGpuBytes: number;
		contextTokens?: number;
		denseFormat?: MixedDensePrecision;
		/** Optional extra Q25 slots freed by additive 2b.6 Q3S dense+LM byte cut (0..128, default 0). */
		q3DenseExtraQ25Slots?: number;
		steadyWarmupTokens?: number;
	},
): Full24LayerLooSummary {
	for (const trace of cases) {
		const generatedPositions = trace.positions - trace.firstGeneratedPosition;
		if (!Number.isSafeInteger(generatedPositions) || generatedPositions <= 0) {
			throw new RangeError(`Replay case ${trace.caseId} has no generated positions`);
		}
	}

	const layerFormats = balanced93GibLayerFormats();
	const contextTokens = opts.contextTokens ?? 32768;
	const denseFormat = opts.denseFormat ?? "q4";
	const q3DenseExtraQ25Slots = opts.q3DenseExtraQ25Slots ?? 0;
	const steadyWarmupTokens = opts.steadyWarmupTokens ?? 48;
	const Q3S_DENSE_SAVED_BYTES = 172_959_120;
	const MAX_Q3S_EXTRA_Q25_SLOTS = Math.floor(Q3S_DENSE_SAVED_BYTES / computeQ25ExpertSlabLayout(INKLING_H, INKLING_I).totalBytes); // 63
	assertSafeInt("q3DenseExtraQ25Slots", q3DenseExtraQ25Slots, 0, MAX_Q3S_EXTRA_Q25_SLOTS);

	const q25LayerCount = layerFormats.filter((f) => f === "q25").length;
	const q3LayerCount = layerFormats.filter((f) => f === "q3").length;
	const q25ExpertBytes = computeQ25ExpertSlabLayout(INKLING_H, INKLING_I).totalBytes;
	const q3ExpertBytes = computeQ3ExpertSlabLayout(INKLING_H, INKLING_I).totalBytes;

	const budget: PerLayerSlabBudgetPlan = planPerLayerStage2Slabs({
		maxTotalGpuBytes: opts.maxTotalGpuBytes,
		contextTokens,
		denseFormat,
		q25LayerCount,
		q3LayerCount,
		expertsPerLayer: INKLING_EXPERTS,
		topK: INKLING_TOPK,
	});

	// If 2b.6 Q3S dense+LM head is enabled, credit the exact freed bytes (-173.0 MB) into Q25 hot slots
	const maxQ25SlotsTotal = q25LayerCount * INKLING_EXPERTS;
	const effectiveQ25TotalSlots = Math.min(maxQ25SlotsTotal, budget.q25TotalSlots + q3DenseExtraQ25Slots);
	const effectiveQ3TotalSlots = budget.q3TotalSlots;
	const uniformSlots = layerFormats.map((f, idx) => {
		if (f === "q3") return budget.q3SlotsPerLayer;
		const base = Math.floor(effectiveQ25TotalSlots / q25LayerCount);
		const rem = effectiveQ25TotalSlots - base * q25LayerCount;
		let q25Rank = 0;
		for (let j = 0; j < idx; j++) if (layerFormats[j] === "q25") q25Rank++;
		return Math.min(INKLING_EXPERTS, base + (q25Rank < rem ? 1 : 0));
	});

	const simulateCase = (
		c: DecodedRealRouteCase,
		slotsPerLayer: readonly number[],
		preloadByLayer: readonly (readonly number[])[] | null,
	) => {
		// Exact per-layer LRU cache via Int32Array lastUsed ticks (zero per-visit Map/Set GC churn;
		// exact match to Map insertion-order LRU: lastUsed[e] === -1 means absent, >= 0 is monotonic tick).
		const caches = slotsPerLayer.map((cap, l) => {
			const lastUsed = new Int32Array(INKLING_EXPERTS).fill(-1);
			let size = 0;
			let tick = 1;
			if (preloadByLayer) {
				const list = preloadByLayer[l]!;
				// Preload least-hot first so hottest ends up with highest tick (MRU)
				for (let i = list.length - 1; i >= 0; i--) {
					const e = list[i]!;
					if (size < cap && lastUsed[e] === -1) {
						lastUsed[e] = tick++;
						size++;
					}
				}
			}
			return { cap, lastUsed, size, tick };
		});

		const genTokens = c.positions - c.firstGeneratedPosition;
		let wholeRunMisses = 0;
		let steadyMisses = 0;
		let steadyTokens = 0;
		const tokenColdMiB: number[] = [];
		const activeMark = new Int32Array(INKLING_EXPERTS);
		const visitUnique = new Uint8Array(INKLING_TOPK);
		let visitStamp = 1;

		for (let t = 0; t < genTokens; t++) {
			const pos = c.firstGeneratedPosition + t;
			let tokColdBytes = 0;
			let tokMisses = 0;
			for (let v = 0; v < 48; v++) {
				const l = c.visitToLayer[v]!;
				const cache = caches[l]!;
				const expBytes = layerFormats[l] === "q25" ? q25ExpertBytes : q3ExpertBytes;
				const base = (pos * 48 + v) * INKLING_TOPK;
				const stamp = ++visitStamp;
				let uLen = 0;
				for (let k = 0; k < INKLING_TOPK; k++) {
					const e = c.expertIds[base + k]!;
					if (activeMark[e] !== stamp) {
						activeMark[e] = stamp;
						visitUnique[uLen++] = e;
					}
				}
				const lu = cache.lastUsed;
				for (let ui = 0; ui < uLen; ui++) {
					const e = visitUnique[ui]!;
					if (lu[e]! >= 0) {
						lu[e] = cache.tick++;
					} else {
						tokMisses++;
						tokColdBytes += expBytes;
						if (cache.size >= cache.cap) {
							let victim = -1;
							let minTick = 0x7fffffff;
							for (let cand = 0; cand < INKLING_EXPERTS; cand++) {
								const ct = lu[cand]!;
								if (ct >= 0 && ct < minTick && activeMark[cand] !== stamp) {
									minTick = ct;
									victim = cand;
								}
							}
							if (victim >= 0) {
								lu[victim] = -1;
								cache.size--;
							}
						}
						lu[e] = cache.tick++;
						cache.size++;
					}
				}
			}
			wholeRunMisses += tokMisses;
			if (t >= steadyWarmupTokens) {
				steadyMisses += tokMisses;
				steadyTokens++;
			}
			tokenColdMiB.push(tokColdBytes / (1024 * 1024));
		}

		return {
			genTokens,
			wholeRunMisses,
			steadyMisses,
			steadyTokens,
			tokenColdMiB,
		};
	};

	let coldWholeTot = 0;
	let coldSteadyTot = 0;
	let unifWholeTot = 0;
	let unifSteadyTot = 0;
	let demWholeTot = 0;
	let demSteadyTot = 0;
	let totGenTokens = 0;
	let totSteadyTokens = 0;
	const allColdMiB: number[] = [];
	const allDemMiB: number[] = [];
	const perCase: Full24LayerLooSummary["perCase"][number][] = [];

	for (let ci = 0; ci < cases.length; ci++) {
		const held = cases[ci]!;
		const manifest = buildLooPrewarmManifest(cases, ci);
		const freqs = manifest.ranked.map((r, l) => {
			const f = new Float64Array(INKLING_EXPERTS);
			const cnt = manifest.counts[l]!;
			for (let i = 0; i < r.length; i++) f[r[i]!] = cnt[i]!;
			return f;
		});
		const demandSlots = planDemandSizedLayerSlots(
			layerFormats,
			effectiveQ25TotalSlots,
			effectiveQ3TotalSlots,
			freqs,
			INKLING_TOPK,
			INKLING_EXPERTS,
		);
		const uniformPreload = uniformSlots.map((cap, l) => prewarmOrder(manifest, l, cap));
		const demandPreload = demandSlots.map((cap, l) => prewarmOrder(manifest, l, cap));

		const coldRes = simulateCase(held, uniformSlots, null);
		const unifRes = simulateCase(held, uniformSlots, uniformPreload);
		const demRes = simulateCase(held, demandSlots, demandPreload);

		coldWholeTot += coldRes.wholeRunMisses;
		coldSteadyTot += coldRes.steadyMisses;
		unifWholeTot += unifRes.wholeRunMisses;
		unifSteadyTot += unifRes.steadyMisses;
		demWholeTot += demRes.wholeRunMisses;
		demSteadyTot += demRes.steadyMisses;
		totGenTokens += coldRes.genTokens;
		totSteadyTokens += coldRes.steadyTokens;
		allColdMiB.push(...coldRes.tokenColdMiB);
		allDemMiB.push(...demRes.tokenColdMiB);

		const picks = coldRes.genTokens * 48 * INKLING_TOPK;
		perCase.push({
			caseId: held.caseId,
			genTokens: coldRes.genTokens,
			coldWholeRunMisses: coldRes.wholeRunMisses,
			uniformLooWholeRunMisses: unifRes.wholeRunMisses,
			demandLooWholeRunMisses: demRes.wholeRunMisses,
			coldHitPct: ((picks - coldRes.wholeRunMisses) / picks) * 100,
			demandLooHitPct: ((picks - demRes.wholeRunMisses) / picks) * 100,
		});
	}

	const coldStats: LatencySummary = summarizeLatencies(allColdMiB);
	const demStats: LatencySummary = summarizeLatencies(allDemMiB);
	const totalHotSlots = effectiveQ25TotalSlots + effectiveQ3TotalSlots;
	const totalExperts = INKLING_PHYSICAL_LAYERS * INKLING_EXPERTS;
	const addedQ25Slots = effectiveQ25TotalSlots - budget.q25TotalSlots;
	const q3DenseSavedBytes = q3DenseExtraQ25Slots > 0 ? Q3S_DENSE_SAVED_BYTES : 0;
	const totalAccountedGpuBytes = budget.totalAccountedGpuBytes - q3DenseSavedBytes + addedQ25Slots * q25ExpertBytes;

	return {
		label: opts.label,
		ceilingGiB: Number((opts.maxTotalGpuBytes / 1024 ** 3).toFixed(2)),
		contextTokens,
		denseFormat,
		q3DenseExtraQ25Slots: addedQ25Slots,
		totalHotSlots,
		totalExperts,
		hotCoveragePct: (totalHotSlots / totalExperts) * 100,
		totalAccountedGpuBytes,
		withinHardCeiling:
			totalAccountedGpuBytes <= INKLING_EXPERT_CACHE_HARD_CEILING_BYTES &&
			totalAccountedGpuBytes <= opts.maxTotalGpuBytes,
		coldWholeRunMissesPerTok: coldWholeTot / totGenTokens,
		coldSteadyMissesPerTok: coldSteadyTot / Math.max(1, totSteadyTokens),
		uniformLooWholeRunMissesPerTok: unifWholeTot / totGenTokens,
		uniformLooSteadyMissesPerTok: unifSteadyTot / Math.max(1, totSteadyTokens),
		demandLooWholeRunMissesPerTok: demWholeTot / totGenTokens,
		demandLooSteadyMissesPerTok: demSteadyTot / Math.max(1, totSteadyTokens),
		wholeRunMissReductionUniform: unifWholeTot > 0 ? coldWholeTot / unifWholeTot : Infinity,
		wholeRunMissReductionDemand: demWholeTot > 0 ? coldWholeTot / demWholeTot : Infinity,
		coldP95ColdMiBPerTok: coldStats.p95Ms,
		coldP99ColdMiBPerTok: coldStats.p99Ms,
		demandLooP95ColdMiBPerTok: demStats.p95Ms,
		demandLooP99ColdMiBPerTok: demStats.p99Ms,
		perCase,
	};
}

// ------------------------------------------------------------------ 4. Strict <= 9.5 GiB Envelope Verifier

/** Fail-closed verification that runtime slabs + KV + fixed dense + staging stay strictly inside `<= 9.5 GiB`. */
export function verifyStrict95GiBEnvelope(
	runtime: Stage2PerLayerSlabRuntime,
	opts: { peakQuantizerStagingGpuBytes?: number; jsHeapUsedMiB?: number | null } = {},
): Strict95GiBEnvelopeCheck {
	const tel = runtime.telemetry();
	const staging = opts.peakQuantizerStagingGpuBytes ?? 0;
	assertSafeInt("peakQuantizerStagingGpuBytes", staging, 0, INKLING_EXPERT_CACHE_HARD_CEILING_BYTES);
	const combined = tel.peakAccountedGpuBytes + staging;
	const zeroPeakOverhead = tel.peakAccountedGpuBytes === tel.totalAccountedGpuBytes;
	const combinedWithinHardCeiling = combined <= INKLING_EXPERT_CACHE_HARD_CEILING_BYTES;
	const reasons: string[] = [];
	if (!tel.withinHardCeiling) {
		reasons.push(`Accounted GPU bytes (${tel.totalAccountedGpuBytes}) exceed 9.5 GiB ceiling`);
	}
	if (!combinedWithinHardCeiling) {
		reasons.push(`Combined runtime + staging (${combined}) exceed 9.5 GiB ceiling`);
	}
	if (!tel.singleSlabPerLayerInvariant) {
		reasons.push("Single-slab-per-layer invariant violated");
	}
	if (!zeroPeakOverhead) {
		reasons.push(`Peak GPU bytes (${tel.peakAccountedGpuBytes}) > steady (${tel.totalAccountedGpuBytes})`);
	}
	return {
		pass: reasons.length === 0,
		hardCeilingBytes: INKLING_EXPERT_CACHE_HARD_CEILING_BYTES,
		totalAccountedGpuBytes: tel.totalAccountedGpuBytes,
		peakAccountedGpuBytes: tel.peakAccountedGpuBytes,
		peakQuantizerStagingGpuBytes: staging,
		combinedRuntimePlusStagingBytes: combined,
		withinHardCeiling: tel.withinHardCeiling,
		combinedWithinHardCeiling,
		singleSlabPerLayerInvariant: tel.singleSlabPerLayerInvariant,
		zeroPeakOverhead,
		jsHeapUsedMiB: opts.jsHeapUsedMiB ?? null,
		reasons,
	};
}

/** Convenience helper to write a batch of packed expert blobs into a `ColdExpertStore` sequentially or in parallel. */
export async function writePackedBlobsToColdStore(
	coldStore: ColdExpertStore,
	expertStart: number,
	blobBytes: number,
	blobs: readonly Uint8Array[],
): Promise<void> {
	for (let i = 0; i < blobs.length; i++) {
		const blob = blobs[i]!;
		if (blob.byteLength !== blobBytes) {
			throw new RangeError(`Blob[${i}] length (${blob.byteLength}) !== ${blobBytes}`);
		}
		await coldStore.writeExpert((expertStart + i) * blobBytes, blob);
	}
}
