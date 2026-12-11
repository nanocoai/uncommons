#!/usr/bin/env bun
// SPDX-License-Identifier: MIT
// Hash-bound CPU goldens and token-sequence quantization loss for the named scaffold.
import fs from "node:fs";
import path from "node:path";
import { createHash, randomUUID } from "node:crypto";
import { CpuQ4LoopedMoeReference, validateQ4Config, type Q4CheckpointManifest, type Q4MatrixSlice } from "../../inference/runtime/q4-layout.ts";

const sha = (bytes: Uint8Array | string) => createHash("sha256").update(bytes).digest("hex");
const readJson = (file: string) => JSON.parse(fs.readFileSync(file, "utf8"));
const integer = (value: unknown): value is number => Number.isSafeInteger(value);
function requireValue(ok: unknown, message: string): asserts ok { if (!ok) throw new Error(message); }
function matrixNames(manifest: Q4CheckpointManifest): [string, Q4MatrixSlice][] {
  return [["lmHead", manifest.lmHead], ...manifest.layers.flatMap((layer, i) =>
    (["qkv", "wo", "expertGateUp", "expertDown"] as const).map((name): [string, Q4MatrixSlice] => [`layers.${i}.${name}`, layer[name]]))];
}
function argmax(values: Float32Array): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i]! > values[best]!) best = i;
  return best;
}
function tokenList(value: unknown, vocab: number, limit: number, minimum: number): number[] {
  requireValue(Array.isArray(value) && value.length >= minimum && value.length <= limit &&
    value.every((n) => integer(n) && n >= 0 && n < vocab), `Token lists need ${minimum}..${limit} integer IDs in [0, ${vocab})`);
  return value;
}
function nll(logits: Float32Array, target: number): number {
  requireValue(logits.every(Number.isFinite), "Non-finite reference logits");
  let max = -Infinity;
  for (const value of logits) max = Math.max(max, value);
  let sum = 0;
  for (const value of logits) sum += Math.exp(value - max);
  return max + Math.log(sum) - logits[target]!;
}

export function writeGolden(directory: string, tokenFile: string, output: string): unknown {
  const bytes = Uint8Array.from(fs.readFileSync(path.join(directory, "weights.bin")));
  const manifestText = fs.readFileSync(path.join(directory, "manifest.json"), "utf8");
  const manifest: Q4CheckpointManifest = JSON.parse(manifestText);
  const receipt = readJson(path.join(directory, "receipt.json"));
  const shard = readJson(path.join(directory, "shard.json"));
  requireValue(manifest.version === 1 && manifest.format === "q4g64_inkling_scaffold" && manifest.totalBytes === bytes.length, "Invalid scaffold manifest/byte length");
  validateQ4Config(manifest.config);
  requireValue(sha(bytes) === receipt.shard_sha256, "Shard does not match exporter receipt");
  requireValue(shard.byteLength === bytes.length && integer(shard.chunkBytes) && shard.chunkBytes > 0 &&
    Array.isArray(shard.sha256) && shard.sha256.length === Math.ceil(bytes.length / shard.chunkBytes) &&
    shard.sha256.every((digest: string, i: number) => digest === sha(bytes.subarray(i * shard.chunkBytes, (i + 1) * shard.chunkBytes))), "Ordered loader chunk digests do not match");
  const manifestHash = sha(manifestText), shardHash = sha(bytes);
  const tokenText = fs.readFileSync(tokenFile, "utf8"), input = JSON.parse(tokenText);
  requireValue(input && !Array.isArray(input) && typeof input === "object", "Tokens must be an object with prompt and optional evaluation sequences");
  const cfg = manifest.config, prompt = tokenList(input.prompt, cfg.vocabSize, cfg.maxSeqLen, 1);
  const model = new CpuQ4LoopedMoeReference(bytes, manifest);
  const steps = prompt.map((token, pos) => {
    const { logits, dsparkTaps } = model.forwardToken(token, pos);
    requireValue(logits.every(Number.isFinite) && dsparkTaps.every(Number.isFinite), "Non-finite golden output");
    return { pos, inputToken: token, argmax: argmax(logits), logits: Array.from(logits), dsparkTaps: Array.from(dsparkTaps) };
  });
  let evaluation: Record<string, number> | undefined;
  if (input.evaluation !== undefined) {
    requireValue(Array.isArray(input.evaluation) && input.evaluation.length > 0, "Evaluation must contain token sequences");
    const sequences = input.evaluation.map((s: unknown) => tokenList(s, cfg.vocabSize, cfg.maxSeqLen + 1, 2));
    const reference = readJson(path.join(directory, "reference-fp32.json"));
    const originalBytes = Uint8Array.from(fs.readFileSync(path.join(directory, "reference-fp32.bin")));
    requireValue(reference.version === 1 && reference.format === "fp32_matrix_overlay" &&
      reference.source_sha256 === receipt.source_sha256 && reference.shard_sha256 === shardHash &&
      reference.manifest_sha256 === manifestHash && reference.weights_sha256 === sha(originalBytes), "FP32 baseline hashes do not match this export");
    const original = new Map<Q4MatrixSlice, Float32Array>();
    for (const [name, matrix] of matrixNames(manifest)) {
      const slice = reference.matrices[name];
      requireValue(slice && slice.rows === matrix.rows && slice.cols === matrix.cols && integer(slice.offset) && slice.offset >= 0 &&
        slice.offset % 4 === 0 && slice.byteLength === matrix.rows * matrix.cols * 4 && slice.offset + slice.byteLength <= originalBytes.length, `Invalid FP32 matrix ${name}`);
      original.set(matrix, new Float32Array(originalBytes.buffer, slice.offset, slice.byteLength / 4));
    }
    const baseline = new CpuQ4LoopedMoeReference(bytes, manifest, (matrix) => {
      requireValue(original.has(matrix), "Missing original matrix");
      return original.get(matrix);
    });
    let q4Loss = 0, fp32Loss = 0, count = 0, sameArgmax = 0, maxLogitDelta = 0;
    for (const sequence of sequences) {
      model.resetState(); baseline.resetState();
      for (let pos = 0; pos < sequence.length - 1; pos++) {
        const q4 = model.forwardToken(sequence[pos]!, pos).logits;
        const fp32 = baseline.forwardToken(sequence[pos]!, pos).logits;
        q4Loss += nll(q4, sequence[pos + 1]!); fp32Loss += nll(fp32, sequence[pos + 1]!); count++;
        if (argmax(q4) === argmax(fp32)) sameArgmax++;
        for (let i = 0; i < q4.length; i++) maxLogitDelta = Math.max(maxLogitDelta, Math.abs(q4[i]! - fp32[i]!));
      }
    }
    const q4Ppl = Math.exp(q4Loss / count), fp32Ppl = Math.exp(fp32Loss / count);
    requireValue(Number.isFinite(q4Ppl) && Number.isFinite(fp32Ppl), "Perplexity exceeds finite range");
    evaluation = { token_count: count, q4_mean_nll: q4Loss / count, fp32_mean_nll: fp32Loss / count,
      q4_perplexity: q4Ppl, fp32_perplexity: fp32Ppl, perplexity_delta: q4Ppl - fp32Ppl,
      relative_perplexity_change: q4Ppl / fp32Ppl - 1, argmax_agreement: sameArgmax / count, max_logit_delta: maxLogitDelta };
  }
  const golden = { version: 1, source_sha256: receipt.source_sha256, shard_sha256: shardHash, manifest_sha256: manifestHash,
    tokens_sha256: sha(tokenText), config: cfg, prompt, steps, evaluation,
    scope: "Named scaffold CPU reference; supplied token-sequence perplexity, not production Inkling or natural-language quality. FP32/Q4 share the same forward graph." };
  fs.mkdirSync(path.dirname(output), { recursive: true });
  const temporary = `${output}.tmp-${randomUUID()}`;
  try { fs.writeFileSync(temporary, JSON.stringify(golden, null, 2) + "\n", { flag: "wx" }); fs.linkSync(temporary, output); }
  finally { fs.rmSync(temporary, { force: true }); }
  return golden;
}

if (import.meta.main) {
  try {
    const args = process.argv.slice(2), values = new Map<string, string>();
    for (let i = 0; i < args.length; i += 2) {
      requireValue(["--export", "--tokens", "--out"].includes(args[i]!) && args[i + 1] && !values.has(args[i]!), "Usage: bun training/export/golden.ts --export DIR --tokens TOKENS.json --out golden.json");
      values.set(args[i]!, args[i + 1]!);
    }
    requireValue(values.size === 3, "Required: --export DIR --tokens TOKENS.json --out golden.json");
    writeGolden(values.get("--export")!, values.get("--tokens")!, values.get("--out")!);
    console.log(JSON.stringify({ out: values.get("--out"), ok: true }));
  } catch (error) { console.error(`Golden failed: ${error instanceof Error ? error.message : String(error)}`); process.exitCode = 2; }
}
