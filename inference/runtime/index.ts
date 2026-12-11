// SPDX-License-Identifier: MIT
// Public entrypoint for the 2.2c Looped-MoE 24->48 WebGPU runtime & CPU reference.

export {
  buildLoopedSchedule,
  buildWeightShardManifest,
  computeCheckpointLayout,
  DEFAULT_CHROME_CONFIG,
  INKLING_TOPOLOGY_CONFIG,
  validateConfig,
  type CheckpointTensorOffsets,
  type LinearMatVecKernel,
  type LogicalLayerSlot,
  type LoopedMoeConfig,
  type LoopedScheduleMode,
} from "./types.ts";

export {
  argmax,
  cosineSimilarity,
  CpuLoopedMoeReference,
  createPrng,
  createSyntheticLoopedMoeCheckpoint,
  maxAbsDiff,
  type KvBankChecksum,
} from "./reference.ts";

export { WebGpuLoopedMoeEngine } from "./webgpu-engine.ts";
