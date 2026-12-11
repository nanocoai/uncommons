// SPDX-License-Identifier: MIT
// Local Bun server & deterministic CPU verifier for 2.2c Looped-MoE 24->48 runtime.
// Serves HTTP 206 Partial Content with exact Content-Range headers matching inference/loader/weights.ts.

import { join } from "node:path";
import { validateWeightShard } from "../loader/weights.ts";
import {
  argmax,
  buildLoopedSchedule,
  buildWeightShardManifest,
  cosineSimilarity,
  CpuLoopedMoeReference,
  createSyntheticLoopedMoeCheckpoint,
  DEFAULT_CHROME_CONFIG,
  INKLING_TOPOLOGY_CONFIG,
  maxAbsDiff,
} from "./index.ts";

const DIR = import.meta.dir;

async function runCpuVerify(): Promise<void> {
  const cfg = DEFAULT_CHROME_CONFIG;
  const schedule = buildLoopedSchedule(cfg);
  if (schedule.length !== cfg.physicalLayers * cfg.loopCount || schedule.length !== 48) {
    throw new Error(`Expected 48 logical slots, got ${schedule.length}`);
  }
  if (schedule[0]!.loopIdx !== 0 || schedule[24]!.loopIdx !== 1 || schedule[24]!.physicalLayer !== 0) {
    throw new Error("Looped schedule ordering mismatch");
  }

  const { weights, layout } = createSyntheticLoopedMoeCheckpoint(cfg);
  const bytes = new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength);
  const shard = await buildWeightShardManifest(bytes, "http://127.0.0.1/api/checkpoint.bin", 4 * 1024 * 1024);
  validateWeightShard(shard);

  const cpu = new CpuLoopedMoeReference(cfg, weights);
  const prompt = [3, 17, 42, 7, 91, 12, 64, 5];
  const outputs: number[] = [];
  let lastLogits = new Float32Array(cfg.vocabSize);
  for (let pos = 0; pos < prompt.length; pos++) {
    lastLogits = cpu.forwardToken(prompt[pos]!, pos);
    outputs.push(argmax(lastLogits));
  }

  const kvBanks = cpu.getKvBankChecksums(prompt.length);
  if (kvBanks.length !== 2) throw new Error(`Expected 2 KV loop banks, got ${kvBanks.length}`);
  if (!(kvBanks[0]!.kSumAbs > 1 && kvBanks[1]!.kSumAbs > 1)) {
    throw new Error("Expected both loop-0 and loop-1 KV banks to be populated");
  }
  if (Math.abs(kvBanks[0]!.kSumAbs - kvBanks[1]!.kSumAbs) < 0.5) {
    throw new Error("Expected loop-0 and loop-1 KV banks to diverge");
  }

  // Reproducibility check: resetKv() + replay must yield identical logits (maxAbsDiff === 0)
  cpu.resetKv();
  let replayLogits = new Float32Array(cfg.vocabSize);
  for (let pos = 0; pos < prompt.length; pos++) {
    replayLogits = cpu.forwardToken(prompt[pos]!, pos);
  }
  const cos = cosineSimilarity(lastLogits, replayLogits);
  const diff = maxAbsDiff(lastLogits, replayLogits);
  if (diff !== 0 || cos < 0.999999) {
    throw new Error(`Replay determinism failed: cos=${cos} diff=${diff}`);
  }

  // Verify Inkling's real 48-visit schedule topology (6 prelude + 3x12 middle + 6 postlude, 3 distinct KV banks)
  const inkSchedule = buildLoopedSchedule(INKLING_TOPOLOGY_CONFIG);
  if (inkSchedule.length !== 48 || inkSchedule[6]!.loopIdx !== 0 || inkSchedule[18]!.loopIdx !== 1 || inkSchedule[30]!.loopIdx !== 2 || inkSchedule[42]!.physicalLayer !== 18) {
    throw new Error("Inkling 6+3x12+6 schedule ordering mismatch");
  }
  const { weights: inkW } = createSyntheticLoopedMoeCheckpoint(INKLING_TOPOLOGY_CONFIG, 0x1a48_2026);
  const inkCpu = new CpuLoopedMoeReference(INKLING_TOPOLOGY_CONFIG, inkW);
  inkCpu.forwardToken(5, 0);
  inkCpu.forwardToken(19, 1);
  const inkKv = inkCpu.getKvBankChecksums(2);
  if (inkKv.length !== 3 || !(inkKv[0]!.kSumAbs > 1 && inkKv[1]!.kSumAbs > 1 && inkKv[2]!.kSumAbs > 1)) {
    throw new Error("Expected 3 populated KV banks for Inkling 6+3x12+6 topology");
  }

  console.log(
    JSON.stringify(
      {
        ok: true,
        logicalDepth: schedule.length,
        inklingLogicalDepth: inkSchedule.length,
        checkpointBytes: layout.totalBytes,
        shardChunks: shard.sha256.length,
        outputs,
        kvBanks,
        inklingKvBanks: inkKv,
        replayCosine: cos,
        replayMaxDiff: diff,
      },
      null,
      2,
    ),
  );
}

async function startServer(port: number): Promise<void> {
  const cfg = DEFAULT_CHROME_CONFIG;
  const { weights } = createSyntheticLoopedMoeCheckpoint(cfg);
  const rawBytes = new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength);
  const shard = await buildWeightShardManifest(rawBytes, "./api/checkpoint.bin", 4 * 1024 * 1024);
  validateWeightShard(shard);

  const built = await Bun.build({
    entrypoints: [join(DIR, "bench-ui.ts")],
    target: "browser",
    format: "esm",
    minify: false,
  });
  if (!built.success) {
    throw new Error("bench-ui.ts build failed:\n" + built.logs.map((l) => l.message).join("\n"));
  }
  const uiJs = await built.outputs[0]!.text();
  const html = await Bun.file(join(DIR, "bench.html")).text();
  let latestReport: unknown = null;

  const server = Bun.serve({
    hostname: "127.0.0.1",
    port,
    async fetch(req) {
      const url = new URL(req.url);
      if (url.pathname === "/" || url.pathname === "/index.html") {
        return new Response(html, { headers: { "Content-Type": "text/html; charset=utf-8" } });
      }
      if (url.pathname === "/bench-ui.js") {
        return new Response(uiJs, { headers: { "Content-Type": "application/javascript; charset=utf-8" } });
      }
      if (url.pathname === "/api/checkpoint-manifest") {
        return Response.json({ config: cfg, shard });
      }
      if (url.pathname === "/api/checkpoint-raw") {
        return new Response(rawBytes, {
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(rawBytes.byteLength),
          },
        });
      }
      if (url.pathname === "/api/checkpoint.bin") {
        const range = req.headers.get("range");
        if (range) {
          const m = /^bytes=(\d+)-(\d+)$/.exec(range.trim());
          if (!m) {
            return new Response("Invalid Range", { status: 416 });
          }
          const start = Number(m[1]);
          const end = Number(m[2]);
          if (start > end || end >= rawBytes.byteLength) {
            return new Response("Range Not Satisfiable", {
              status: 416,
              headers: { "Content-Range": `bytes */${rawBytes.byteLength}` },
            });
          }
          const slice = rawBytes.subarray(start, end + 1);
          return new Response(slice, {
            status: 206,
            headers: {
              "Content-Type": "application/octet-stream",
              "Accept-Ranges": "bytes",
              "Content-Range": `bytes ${start}-${end}/${rawBytes.byteLength}`,
              "Content-Length": String(slice.byteLength),
            },
          });
        }
        return new Response(rawBytes, {
          headers: {
            "Content-Type": "application/octet-stream",
            "Accept-Ranges": "bytes",
            "Content-Length": String(rawBytes.byteLength),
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
    `2.2c Looped-MoE runtime server listening on http://127.0.0.1:${server.port} (${(rawBytes.byteLength / (1024 * 1024)).toFixed(1)} MiB shard, ${shard.sha256.length} chunks)`,
  );
}

const args = process.argv.slice(2);
if (args.includes("--cpu-verify")) {
  await runCpuVerify();
} else {
  const portIdx = args.indexOf("--port");
  const port = portIdx >= 0 ? Number(args[portIdx + 1]) || 4196 : 4196;
  await startServer(port);
}
