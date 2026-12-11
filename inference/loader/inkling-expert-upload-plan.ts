// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Uncommons contributors

/** Contiguous slices of one native [expert, row, column] tensor and its block scales. */
export interface InklingExpertUploadBatch {
	firstExpert: number;
	experts: number;
	weightOffset: number;
	weightBytes: number;
	scaleOffset: number;
	scaleBytes: number;
	/** NVFP4 outer scales are one f32 per expert. Both fields are zero for MXFP8. */
	coefficientOffset: number;
	coefficientBytes: number;
}

export interface InklingExpertUploadPlan {
	weightBytes: number;
	scaleBytes: number;
	stagingWeightBytes: number;
	stagingScaleBytes: number;
	stagingCoefficientBytes: number;
	/** Source staging only; excludes quantized output scratch and uniforms. */
	stagingBytes: number;
	batches: ReadonlyArray<InklingExpertUploadBatch>;
}

export function inklingExpertUploadBatchSize(value: number | undefined): number {
	const size = value ?? 8;
	if (!Number.isSafeInteger(size) || size < 1 || size > 65535) {
		throw new RangeError("expertUploadBatchSize must be an integer in 1..65535");
	}
	return size;
}

/**
 * Plan whole-expert uploads for the existing native -> Q3/Q25 requantizers.
 * Offsets are bytes relative to each source tensor. Output scratch must be copied into the final
 * quantized buffers: an odd row count need not give each expert a 256-byte-aligned storage binding.
 * This planner does not allocate GPU resources or implement streaming.
 */
export function planInklingExpertUploads(opts: {
	srcFormat: "nvfp4" | "mxfp8";
	experts: number;
	rowsPerExpert: number;
	cols: number;
	maxBatchExperts?: number;
}): InklingExpertUploadPlan {
	const { srcFormat, experts, rowsPerExpert, cols } = opts;
	if (srcFormat !== "nvfp4" && srcFormat !== "mxfp8") throw new RangeError("Unknown native expert format");
	const integer = (name: string, value: number, max: number) => {
		if (!Number.isSafeInteger(value) || value < 1 || value > max) {
			throw new RangeError(`${name} must be an integer in 1..${max}`);
		}
	};
	integer("experts", experts, 65535);
	integer("rowsPerExpert", rowsPerExpert, 0xffffff);
	integer("cols", cols, 0xffffff);
	if (cols % 128 !== 0) throw new RangeError("Native expert requantization requires cols divisible by 128");
	const maxBatchExperts = inklingExpertUploadBatchSize(opts.maxBatchExperts);
	const elements = experts * rowsPerExpert * cols;
	if (!Number.isSafeInteger(elements)) throw new RangeError("Native expert tensor size exceeds safe integer range");
	const weightPerExpert = rowsPerExpert * cols / (srcFormat === "nvfp4" ? 2 : 1);
	const scalePerExpert = rowsPerExpert * cols / (srcFormat === "nvfp4" ? 16 : 32);
	const coefficientPerExpert = srcFormat === "nvfp4" ? 4 : 0;
	const batchSize = Math.min(experts, maxBatchExperts);
	const stagingWeightBytes = batchSize * weightPerExpert;
	const stagingScaleBytes = batchSize * scalePerExpert;
	const stagingCoefficientBytes = batchSize * coefficientPerExpert;
	const stagingBytes = stagingWeightBytes + stagingScaleBytes + stagingCoefficientBytes;
	if (!Number.isSafeInteger(stagingBytes)) throw new RangeError("Expert staging size exceeds safe integer range");
	const batches: InklingExpertUploadBatch[] = [];
	for (let firstExpert = 0; firstExpert < experts; firstExpert += batchSize) {
		const count = Math.min(batchSize, experts - firstExpert);
		batches.push({
			firstExpert,
			experts: count,
			weightOffset: firstExpert * weightPerExpert,
			weightBytes: count * weightPerExpert,
			scaleOffset: firstExpert * scalePerExpert,
			scaleBytes: count * scalePerExpert,
			coefficientOffset: firstExpert * coefficientPerExpert,
			coefficientBytes: count * coefficientPerExpert,
		});
	}
	return {
		weightBytes: experts * weightPerExpert,
		scaleBytes: experts * scalePerExpert,
		stagingWeightBytes,
		stagingScaleBytes,
		stagingCoefficientBytes,
		stagingBytes,
		batches,
	};
}
