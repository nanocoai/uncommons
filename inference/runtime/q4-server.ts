// SPDX-License-Identifier: MIT
// Local Bun HTTP 206 Range server & CPU verifier for unified 2.2 Q4G64 Looped-MoE WebGPU scaffold.

import { join } from "node:path";
import { validateWeightShard } from "../loader/weights.ts";
import { argmax, cosineSimilarity, maxAbsDiff } from "./reference.ts";
import { buildWeightShardManifest } from "./types.ts";
import {
  BUFFER_ALIGN,
  CpuQ4LoopedMoeReference,
  DEFAULT_Q4_INKLING_CONFIG,
  packSyntheticQ4Checkpoint,
} from "./q4-layout.ts";

const DIR = import.meta.dir;

async function runCpuVerify(): Promise<void> {
  const cfg = DEFAULT_Q4_INKLING_CONFIG;
  const { bytes, manifest } = packSyntheticQ4Checkpoint(cfg);
  if (manifest.shardCount < 2) {
    throw new Error(`Expected multi-GPUBuffer shardCount >= 2, got ${manifest.shardCount}`);
  }
  // Verify every Q4 tensor is 256-byte aligned and never crosses a bufferSegmentBytes boundary
  const checkSlice = (s: { offset: number; byteLength: number }, name: string) => {
    if (s.offset % BUFFER_ALIGN !== 0) throw new Error(`${name} not 256-byte aligned`);
    const segA = Math.floor(s.offset / manifest.bufferSegmentBytes);
    const segB = Math.floor((s.offset + s.byteLength - 1) / manifest.bufferSegmentBytes);
    if (segA !== segB) throw new Error(`${name} straddles GPUBuffer segment ${segA}->${segB}`);
  };
  checkSlice(manifest.embed, "embed");
  checkSlice(manifest.bankGain, "bankGain");
  checkSlice(manifest.finalNorm, "finalNorm");
  checkSlice(manifest.lmHead.qweight, "lmHead.qweight");
  checkSlice(manifest.lmHead.scaleBias, "lmHead.scaleBias");
  manifest.layers.forEach((l, i) => {
    checkSlice(l.qkv.qweight, `L${i}.qkv.qweight`);
    checkSlice(l.expertGateUp.qweight, `L${i}.gateUp.qweight`);
    checkSlice(l.expertDown.qweight, `L${i}.down.qweight`);
  });

  const shard = await buildWeightShardManifest(bytes, "http://127.0.0.1/api/checkpoint.bin", 4 * 1024 * 1024);
  validateWeightShard(shard);

  const cpu = new CpuQ4LoopedMoeReference(bytes, manifest);
  const prompt = [7, 41, 129, 13];
  let last = cpu.forwardToken(prompt[0]!, 0);
  const out = [argmax(last.logits)];
  for (let i = 1; i < prompt.length; i++) {
    last = cpu.forwardToken(prompt[i]!, i);
    out.push(argmax(last.logits));
  }
  const slots = cpu.getSlotGroupChecksums(prompt.length);
  if (slots.length !== 5 || !(slots[1]!.kSumAbs > 1 && slots[2]!.kSumAbs > 1 && slots[3]!.kSumAbs > 1)) {
    throw new Error("Expected 5 populated visit groups across 48 slots");
  }
  if (Math.abs(slots[1]!.kSumAbs - slots[2]!.kSumAbs) < 1 || Math.abs(slots[2]!.kSumAbs - slots[3]!.kSumAbs) < 1) {
    throw new Error("Expected 3 middle passes to diverge via prelude-restart + bank-mix + conv4");
  }

  cpu.resetState();
  let replay = cpu.forwardToken(prompt[0]!, 0);
  for (let i = 1; i < prompt.length; i++) replay = cpu.forwardToken(prompt[i]!, i);
  if (maxAbsDiff(last.logits, replay.logits) !== 0 || cosineSimilarity(last.dsparkTaps, replay.dsparkTaps) < 0.999999) {
    throw new Error("Deterministic replay failed");
  }

  console.log(
    JSON.stringify(
      {
        ok: true,
        totalBytes: manifest.totalBytes,
        shardCount: manifest.shardCount,
        q4CompressionRatio: Number((manifest.equivalentFp32Bytes / manifest.q4WeightBytes).toFixed(2)),
        chunkCount: shard.sha256.length,
        outputs: out,
        slots,
      },
      null,
      2,
    ),
  );
}

async function startServer(port: number, compact = false): Promise<void> {
  const cfg = compact
    ? {
        ...DEFAULT_Q4_INKLING_CONFIG,
        vocabSize: 64,
        hiddenSize: 64,
        numHeads: 4,
        numKvHeads: 2,
        headDim: 16,
        numExperts: 4,
        expertIntermediateSize: 64,
        maxSeqLen: 64,
        bufferSegmentBytes: 256 * 1024,
      }
    : DEFAULT_Q4_INKLING_CONFIG;
  const { bytes, manifest } = packSyntheticQ4Checkpoint(cfg);
  const shard = await buildWeightShardManifest(bytes, "./api/checkpoint.bin", compact ? 256 * 1024 : 4 * 1024 * 1024);
  validateWeightShard(shard);

  const built = await Bun.build({
    entrypoints: [join(DIR, "q4-bench-ui.ts")],
    target: "browser",
    format: "esm",
  });
  if (!built.success) {
    throw new Error("q4-bench-ui.ts build failed:\n" + built.logs.map((l) => l.message).join("\n"));
  }
  const uiJs = await built.outputs[0]!.text();
  const html = await Bun.file(join(DIR, "q4-bench.html")).text();
  let latestReport: unknown = null;

  const server = Bun.serve({
    hostname: "127.0.0.1",
    port,
    async fetch(req) {
      const url = new URL(req.url);
      if (url.pathname === "/favicon.ico") return new Response(null, { status: 204 });
      if (url.pathname === "/" || url.pathname === "/index.html") {
        return new Response(html, { headers: { "Content-Type": "text/html; charset=utf-8" } });
      }
      if (url.pathname === "/q4-bench-ui.js") {
        return new Response(uiJs, { headers: { "Content-Type": "application/javascript; charset=utf-8" } });
      }
      if (url.pathname === "/api/manifest") {
        return Response.json({ manifest, shard });
      }
      if (url.pathname === "/api/checkpoint-raw") {
        return new Response(bytes, {
          headers: { "Content-Type": "application/octet-stream", "Content-Length": String(bytes.byteLength) },
        });
      }
      if (url.pathname === "/api/checkpoint.bin") {
        const range = req.headers.get("range");
        if (range) {
          const m = /^bytes=(\d+)-(\d+)$/.exec(range.trim());
          if (!m) return new Response("Invalid Range", { status: 416 });
          const start = Number(m[1]);
          const end = Number(m[2]);
          if (start > end || end >= bytes.byteLength) {
            return new Response("Range Not Satisfiable", {
              status: 416,
              headers: { "Content-Range": `bytes */${bytes.byteLength}` },
            });
          }
          const slice = bytes.subarray(start, end + 1);
          return new Response(slice, {
            status: 206,
            headers: {
              "Content-Type": "application/octet-stream",
              "Accept-Ranges": "bytes",
              "Content-Range": `bytes ${start}-${end}/${bytes.byteLength}`,
              "Content-Length": String(slice.byteLength),
            },
          });
        }
        return new Response(bytes, {
          headers: {
            "Content-Type": "application/octet-stream",
            "Accept-Ranges": "bytes",
            "Content-Length": String(bytes.byteLength),
          },
        });
      }
      if (url.pathname === "/api/report") {
        if (req.method === "POST") {
          latestReport = await req.json();
          return Response.json({ ok: true });
        }
        return Response.json(latestReport);
      }
      return new Response("Not Found", { status: 404 });
    },
  });

  console.log(
    `2.2 Q4G64 scaffold listening on http://127.0.0.1:${server.port} (${(bytes.byteLength / 1048576).toFixed(1)} MiB across ${manifest.shardCount} GPUBuffers, ${shard.sha256.length} chunks)`,
  );
}

const args = process.argv.slice(2);
if (args.includes("--cpu-verify")) {
  await runCpuVerify();
} else {
  const idx = args.indexOf("--port");
  const port = idx >= 0 ? Number(args[idx + 1]) || 4199 : 4199;
  await startServer(port, args.includes("--compact"));
}
