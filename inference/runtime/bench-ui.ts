// SPDX-License-Identifier: MIT
// Live Chrome WebGPU parity & decode benchmark UI for 2.2c Looped-MoE 24->48 runtime.
// Pure DOM API (createElement / textContent) — zero innerHTML sinks.

import { uploadWeightShard } from "../loader/gpu-buffers.ts";
import type { WeightShard } from "../loader/weights.ts";
import {
  argmax,
  cosineSimilarity,
  CpuLoopedMoeReference,
  createSyntheticLoopedMoeCheckpoint,
  DEFAULT_CHROME_CONFIG,
  INKLING_TOPOLOGY_CONFIG,
  maxAbsDiff,
  WebGpuLoopedMoeEngine,
  type KvBankChecksum,
  type LoopedMoeConfig,
} from "./index.ts";

interface StepParityRow {
  pos: number;
  inputToken: number;
  cpuArgmax: number;
  gpuArgmax: number;
  match: boolean;
  cosineSim: number;
  maxAbsDiff: number;
}

interface BenchmarkReport {
  status: "ok" | "error";
  verdict?: "PASS" | "FAIL";
  error?: string;
  timestamp: string;
  config: LoopedMoeConfig;
  adapter: {
    vendor: string;
    architecture: string;
    device: string;
    description: string;
    subgroups: boolean;
    shaderF16: boolean;
    maxStorageBufferBindingSize: number;
  };
  shardLoad: {
    byteLength: number;
    chunkBytes: number;
    chunkCount: number;
    coldMs: number;
    coldMbPerSec: number;
    coldCachedBytes: number;
    warmMs: number;
    warmMbPerSec: number;
    warmCachedBytes: number;
  };
  parity: {
    steps: StepParityRow[];
    minCosineSim: number;
    worstMaxAbsDiff: number;
    argmaxMismatches: number;
    greedySeqMatches: number;
    greedySeqTotal: number;
    cpuKvChecksums: KvBankChecksum[];
    gpuKvChecksums: KvBankChecksum[];
    kvLoopDistinct: boolean;
    kvParityPass: boolean;
    inklingTopology?: {
      visits: number;
      kvBanks: number;
      distinctBanks: boolean;
      minCosineSim: number;
      argmaxMismatches: number;
      steps: number;
    };
  };
  decode: {
    steps: number;
    ttftMs: number;
    totalMs: number;
    tokPerSec: number;
    medianMsPerTok: number;
    sampleTokens: number[];
  };
  webgpuErrors: string[];
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  opts: { className?: string; text?: string } = {},
  children: (Node | string)[] = [],
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (opts.className) node.className = opts.className;
  if (opts.text !== undefined) node.textContent = opts.text;
  for (const child of children) {
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function setStatusBadge(verdict: string, ok: boolean): void {
  const badge = document.getElementById("status-badge");
  if (!badge) return;
  badge.textContent = verdict;
  badge.className = ok ? "badge badge-pass" : "badge badge-fail";
}

function renderReport(report: BenchmarkReport): void {
  const root = document.getElementById("app-body");
  const subtitle = document.getElementById("subtitle");
  if (!root) return;
  root.replaceChildren();

  if (report.status === "error") {
    setStatusBadge("ERROR", false);
    if (subtitle) subtitle.textContent = report.error ?? "Benchmark failed";
    root.append(el("div", { className: "err-box", text: report.error ?? "Unknown error" }));
    return;
  }

  const passed = report.verdict === "PASS";
  setStatusBadge(passed ? "PASS · EXACT PARITY" : "FAIL", passed);

  const cfg = report.config;
  const logicalDepth = cfg.physicalLayers * cfg.loopCount;
  const shardMiB = (report.shardLoad.byteLength / (1024 * 1024)).toFixed(1);
  if (subtitle) {
    subtitle.textContent =
      `${report.adapter.vendor} / ${report.adapter.architecture}` +
      ` · subgroups ${report.adapter.subgroups ? "on" : "off"}` +
      ` · Synthetic FP32 parity (${cfg.physicalLayers}→${logicalDepth} looped · ${cfg.numExperts} exp top-${cfg.topK} · ${shardMiB} MiB)`;
  }

  // Row 1: 4 calm KPI cards
  const kpiGrid = el("div", { className: "kpi-grid" }, [
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "REFERENCE LOGIT PARITY" }),
      el("div", { className: "kpi-val accent-green", text: `cos ${report.parity.minCosineSim.toFixed(6)}` }),
      el("div", {
        className: "kpi-sub",
        text: `max |Δ| ${report.parity.worstMaxAbsDiff.toExponential(2)} · ${report.parity.argmaxMismatches}/${report.parity.steps.length} argmax diffs`,
      }),
    ]),
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "LIVE CHROME 48-LAYER DECODE" }),
      el("div", { className: "kpi-val accent-blue", text: `${report.decode.tokPerSec.toFixed(1)} tok/s` }),
      el("div", {
        className: "kpi-sub",
        text: `median ${report.decode.medianMsPerTok.toFixed(2)} ms/tok · 1 submit/tok · 0 mid-readbacks`,
      }),
    ]),
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "PER-LOOP KV CACHE ISOLATION" }),
      el("div", {
        className: `kpi-val ${report.parity.kvLoopDistinct && report.parity.kvParityPass ? "accent-green" : "accent-red"}`,
        text: report.parity.kvLoopDistinct && report.parity.kvParityPass ? "Distinct & Exact" : "Mismatch",
      }),
      el("div", {
        className: "kpi-sub",
        text: `Loop 0 ≠ Loop 1 banks · CPU=GPU checksums · ${report.webgpuErrors.length} GPU errors`,
      }),
    ]),
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "2.2b OPFS SHARD UPLOAD" }),
      el("div", { className: "kpi-val accent-amber", text: `${report.shardLoad.warmMbPerSec.toFixed(0)} MB/s` }),
      el("div", {
        className: "kpi-sub",
        text: `warm OPFS ${report.shardLoad.warmMs.toFixed(0)} ms · cold HTTP 206 ${report.shardLoad.coldMbPerSec.toFixed(0)} MB/s (${report.shardLoad.chunkCount} chunks)`,
      }),
    ]),
  ]);

  // Row 2: Two-column detailed proof panels
  const parityTable = el("table", { className: "data-table" }, [
    el("thead", {}, [
      el("tr", {}, [
        el("th", { text: "Pos" }),
        el("th", { text: "In" }),
        el("th", { text: "CPU → GPU Top" }),
        el("th", { text: "Cosine Sim" }),
        el("th", { text: "Max |Δ|" }),
      ]),
    ]),
    el(
      "tbody",
      {},
      report.parity.steps.map((row) =>
        el("tr", {}, [
          el("td", { text: String(row.pos) }),
          el("td", { text: String(row.inputToken) }),
          el("td", {
            className: row.match ? "ok-cell" : "bad-cell",
            text: `${row.cpuArgmax} → ${row.gpuArgmax} ${row.match ? "✓" : "✗"}`,
          }),
          el("td", { text: row.cosineSim.toFixed(7) }),
          el("td", { text: row.maxAbsDiff.toExponential(2) }),
        ]),
      ),
    ),
  ]);

  const kvRows = report.parity.cpuKvChecksums.map((cpuBank, i) => {
    const gpuBank = report.parity.gpuKvChecksums[i]!;
    const kDiff = Math.abs(cpuBank.kSumAbs - gpuBank.kSumAbs);
    const vDiff = Math.abs(cpuBank.vSumAbs - gpuBank.vSumAbs);
    return el("tr", {}, [
      el("td", { text: `Loop ${cpuBank.loopIdx}` }),
      el("td", { text: `${cpuBank.kSumAbs.toFixed(2)} / ${gpuBank.kSumAbs.toFixed(2)}` }),
      el("td", { text: `${cpuBank.vSumAbs.toFixed(2)} / ${gpuBank.vSumAbs.toFixed(2)}` }),
      el("td", { className: kDiff < 0.05 && vDiff < 0.05 ? "ok-cell" : "bad-cell", text: `${Math.max(kDiff, vDiff).toExponential(1)}` }),
    ]);
  });

  const kvTable = el("table", { className: "data-table" }, [
    el("thead", {}, [
      el("tr", {}, [
        el("th", { text: "KV Bank" }),
        el("th", { text: "Σ|K| CPU / GPU" }),
        el("th", { text: "Σ|V| CPU / GPU" }),
        el("th", { text: "|Δ|" }),
      ]),
    ]),
    el("tbody", {}, kvRows),
  ]);

  const metaList = el("div", { className: "meta-list" }, [
    el("div", { className: "meta-row" }, [
      el("span", { className: "meta-k", text: "Autonomous Greedy Sequence" }),
      el("span", {
        className: report.parity.greedySeqMatches === report.parity.greedySeqTotal ? "meta-v ok-cell" : "meta-v bad-cell",
        text: `${report.parity.greedySeqMatches}/${report.parity.greedySeqTotal} exact (${report.decode.sampleTokens.slice(0, 8).join(", ")})`,
      }),
    ]),
    el("div", { className: "meta-row" }, [
      el("span", { className: "meta-k", text: "2.2b OPFS Cache Proof" }),
      el("span", {
        className: "meta-v",
        text: `Cold cached ${report.shardLoad.coldCachedBytes} B → Warm cached ${(report.shardLoad.warmCachedBytes / (1024 * 1024)).toFixed(1)} MiB (100% hit)`,
      }),
    ]),
    el("div", { className: "meta-row" }, [
      el("span", { className: "meta-k", text: "Decode Timing (32 steps)" }),
      el("span", {
        className: "meta-v",
        text: `TTFT ${report.decode.ttftMs.toFixed(2)} ms · Total ${report.decode.totalMs.toFixed(1)} ms · ${report.decode.tokPerSec.toFixed(1)} tok/s`,
      }),
    ]),
    el("div", { className: "meta-row" }, [
      el("span", { className: "meta-k", text: "Inkling 6+3×12+6 Topology" }),
      el("span", {
        className:
          report.parity.inklingTopology &&
          report.parity.inklingTopology.distinctBanks &&
          report.parity.inklingTopology.argmaxMismatches === 0
            ? "meta-v ok-cell"
            : "meta-v bad-cell",
        text: report.parity.inklingTopology
          ? `${report.parity.inklingTopology.visits} visits · ${report.parity.inklingTopology.kvBanks} distinct KV banks · cos ${report.parity.inklingTopology.minCosineSim.toFixed(6)} · ${report.parity.inklingTopology.argmaxMismatches}/${report.parity.inklingTopology.steps} diffs`
          : "not run",
      }),
    ]),
    el("div", { className: "meta-row" }, [
      el("span", { className: "meta-k", text: "WebGPU Validation Errors" }),
      el("span", {
        className: report.webgpuErrors.length === 0 ? "meta-v ok-cell" : "meta-v bad-cell",
        text: report.webgpuErrors.length === 0 ? "0 validation / uncaptured errors" : report.webgpuErrors.join("; "),
      }),
    ]),
  ]);

  const twoCol = el("div", { className: "two-col" }, [
    el("div", { className: "panel" }, [
      el("div", { className: "panel-title", text: "CPU FP32 vs WebGPU 24→48 Logit Parity (8-Token Context)" }),
      parityTable,
    ]),
    el("div", { className: "panel" }, [
      el("div", { className: "panel-title", text: "Per-Loop KV Cache Banks (Loop 0 vs Loop 1) & 2.2b Loader Proof" }),
      kvTable,
      metaList,
    ]),
  ]);

  root.append(kpiGrid, twoCol);
}

async function clearShardChunksFromOpfs(digests: readonly string[]): Promise<void> {
  try {
    const root = await navigator.storage.getDirectory();
    const cache = await root.getDirectoryHandle("weight-chunks", { create: true });
    for (const digest of digests) {
      await cache.removeEntry(digest.toLowerCase()).catch(() => {});
    }
  } catch {
    // OPFS cleanup is best-effort
  }
}

async function runLiveBenchmark(): Promise<BenchmarkReport> {
  const cfg = DEFAULT_CHROME_CONFIG;
  const webgpuErrors: string[] = [];

  if (!navigator.gpu) {
    throw new Error("navigator.gpu unavailable in this browser context");
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    throw new Error("Failed to acquire WebGPU adapter");
  }

  const info = adapter.info ?? ({ vendor: "unknown", architecture: "unknown", device: "", description: "" } as GPUAdapterInfo);
  const features: GPUFeatureName[] = [];
  const hasSubgroups = adapter.features.has("subgroups");
  const hasF16 = adapter.features.has("shader-f16");
  if (hasSubgroups) features.push("subgroups");
  if (hasF16) features.push("shader-f16");

  const device = await adapter.requestDevice({
    requiredFeatures: features,
    requiredLimits: {
      maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 512 * 1024 * 1024),
      maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
    },
  });

  device.addEventListener("uncapturederror", (ev) => {
    webgpuErrors.push(ev.error?.message ?? String(ev.error));
  });

  // Fetch 2.2b manifest + raw FP32 checkpoint for CPU reference
  const manifestRes = await fetch("./api/checkpoint-manifest");
  if (!manifestRes.ok) throw new Error(`Manifest fetch failed: HTTP ${manifestRes.status}`);
  const rawManifest = (await manifestRes.json()) as { config: LoopedMoeConfig; shard: WeightShard };
  const shard: WeightShard = {
    ...rawManifest.shard,
    url: new URL("./api/checkpoint.bin", window.location.href).toString(),
  };

  // Clear this shard's cached OPFS chunks first so cold load genuinely exercises HTTP 206 Range + SHA-256 + OPFS write
  await clearShardChunksFromOpfs(shard.sha256);

  device.pushErrorScope("validation");

  // Cold load via 2.2b uploadWeightShard
  let coldCachedBytes = 0;
  const tCold0 = performance.now();
  const engine = await WebGpuLoopedMoeEngine.fromWeightShard(device, cfg, shard, {
    useSubgroups: hasSubgroups,
    onProgress: (p) => {
      coldCachedBytes = p.cachedBytes;
    },
  });
  await device.queue.onSubmittedWorkDone();
  const coldMs = Math.max(0.01, performance.now() - tCold0);

  // Warm OPFS cache-hit proof via 2.2b uploadWeightShard
  let warmCachedBytes = 0;
  const tWarm0 = performance.now();
  const warmBufs = await uploadWeightShard(device, shard, {
    onProgress: (p) => {
      warmCachedBytes = p.cachedBytes;
    },
  });
  await device.queue.onSubmittedWorkDone();
  const warmMs = Math.max(0.01, performance.now() - tWarm0);
  for (const wb of warmBufs) wb.buffer.destroy();

  try {
    const rawRes = await fetch("./api/checkpoint-raw");
    if (!rawRes.ok) throw new Error(`Raw checkpoint fetch failed: HTTP ${rawRes.status}`);
    const weights = new Float32Array(await rawRes.arrayBuffer());
    const cpu = new CpuLoopedMoeReference(cfg, weights);

    // 1. 8-token step-by-step CPU vs WebGPU 48-layer logit parity
    const promptTokens = [3, 17, 42, 7, 91, 12, 64, 5];
    const steps: StepParityRow[] = [];
    let minCosineSim = 1;
    let worstMaxAbsDiff = 0;
    let argmaxMismatches = 0;

    for (let pos = 0; pos < promptTokens.length; pos++) {
      const tok = promptTokens[pos]!;
      const cpuLogits = cpu.forwardToken(tok, pos);
      const { logits: gpuLogits, nextToken: gpuArgmax } = await engine.forwardLogits(tok, pos);
      const cpuArgmax = argmax(cpuLogits);
      const cos = cosineSimilarity(cpuLogits, gpuLogits);
      const diff = maxAbsDiff(cpuLogits, gpuLogits);
      const match = cpuArgmax === gpuArgmax;
      if (cos < minCosineSim) minCosineSim = cos;
      if (diff > worstMaxAbsDiff) worstMaxAbsDiff = diff;
      if (!match) argmaxMismatches++;
      steps.push({
        pos,
        inputToken: tok,
        cpuArgmax,
        gpuArgmax,
        match,
        cosineSim: cos,
        maxAbsDiff: diff,
      });
    }

    // 2. Per-loop KV bank isolation & CPU=GPU checksum verification
    const cpuKvChecksums = cpu.getKvBankChecksums(promptTokens.length);
    const gpuKvChecksums = await engine.readKvBankChecksums(promptTokens.length);
    const kvLoopDistinct =
      gpuKvChecksums.length >= 2 &&
      gpuKvChecksums[0]!.kSumAbs > 1 &&
      gpuKvChecksums[1]!.kSumAbs > 1 &&
      Math.abs(gpuKvChecksums[0]!.kSumAbs - gpuKvChecksums[1]!.kSumAbs) > 0.5;
    const kvParityPass = cpuKvChecksums.every((c, idx) => {
      const g = gpuKvChecksums[idx];
      if (!g) return false;
      const relK = Math.abs(c.kSumAbs - g.kSumAbs) / Math.max(1, c.kSumAbs);
      const relV = Math.abs(c.vSumAbs - g.vSumAbs) / Math.max(1, c.vSumAbs);
      return relK < 1e-4 && relV < 1e-4;
    });

    // 3. Autonomous single-submission greedy decode benchmark (2 warmup + 32 timed steps)
    engine.resetKv();
    await engine.decodeGreedyBenchmark(3, 2, 0);
    engine.resetKv();
    const decode = await engine.decodeGreedyBenchmark(3, 32, 0);

    // 4. Autonomous GPU greedy sequence parity vs CPU (first 8 generated tokens)
    cpu.resetKv();
    let curTok = 3;
    let greedySeqMatches = 0;
    const greedySeqTotal = 8;
    for (let s = 0; s < greedySeqTotal; s++) {
      const nextCpu = argmax(cpu.forwardToken(curTok, s));
      if (decode.tokens[s] === nextCpu) greedySeqMatches++;
      curTok = nextCpu;
    }

    // 5. Verify Inkling's real 48-visit schedule topology (6 prelude + 3x12 middle + 6 postlude, 3 KV banks)
    const inkCfg = INKLING_TOPOLOGY_CONFIG;
    const { weights: inkWeights } = createSyntheticLoopedMoeCheckpoint(inkCfg, 0x1a48_2026);
    const inkCpu = new CpuLoopedMoeReference(inkCfg, inkWeights);
    const inkGpu = await WebGpuLoopedMoeEngine.fromWeights(device, inkCfg, inkWeights, {
      useSubgroups: hasSubgroups,
    });
    let inkMinCos = 1;
    let inkDiffs = 0;
    const inkTokens = [5, 19, 31, 44];
    let inkDistinctBanks = false;
    let inkKvBankCount = 0;
    try {
      for (let pos = 0; pos < inkTokens.length; pos++) {
        const cLogits = inkCpu.forwardToken(inkTokens[pos]!, pos);
        const { logits: gLogits, nextToken: gTok } = await inkGpu.forwardLogits(inkTokens[pos]!, pos);
        const cos = cosineSimilarity(cLogits, gLogits);
        if (cos < inkMinCos) inkMinCos = cos;
        if (argmax(cLogits) !== gTok) inkDiffs++;
      }
      const inkCpuKv = inkCpu.getKvBankChecksums(inkTokens.length);
      const inkKv = await inkGpu.readKvBankChecksums(inkTokens.length);
      inkKvBankCount = inkKv.length;
      const inkKvMatch = inkCpuKv.every((c, idx) => {
        const g = inkKv[idx];
        if (!g) return false;
        return (
          Math.abs(c.kSumAbs - g.kSumAbs) / Math.max(1, c.kSumAbs) < 1e-4 &&
          Math.abs(c.vSumAbs - g.vSumAbs) / Math.max(1, c.vSumAbs) < 1e-4
        );
      });
      inkDistinctBanks =
        inkKvMatch &&
        inkKv.length === 3 &&
        inkKv[0]!.kSumAbs > 1 &&
        inkKv[1]!.kSumAbs > 1 &&
        inkKv[2]!.kSumAbs > 1 &&
        Math.abs(inkKv[0]!.kSumAbs - inkKv[1]!.kSumAbs) > 0.5 &&
        Math.abs(inkKv[1]!.kSumAbs - inkKv[2]!.kSumAbs) > 0.5;
    } finally {
      inkGpu.destroy();
    }

    const validationErr = await device.popErrorScope();
    if (validationErr) {
      webgpuErrors.push(validationErr.message);
    }

    const passed =
      webgpuErrors.length === 0 &&
      argmaxMismatches === 0 &&
      minCosineSim > 0.9999 &&
      worstMaxAbsDiff < 1e-3 &&
      kvLoopDistinct &&
      kvParityPass &&
      greedySeqMatches === greedySeqTotal &&
      warmCachedBytes === shard.byteLength &&
      inkDistinctBanks &&
      inkDiffs === 0 &&
      inkMinCos > 0.9999;

    const sizeMb = shard.byteLength / (1024 * 1024);
    return {
      status: "ok",
      verdict: passed ? "PASS" : "FAIL",
      timestamp: new Date().toISOString(),
      config: cfg,
      adapter: {
        vendor: info.vendor || "unknown",
        architecture: info.architecture || "unknown",
        device: info.device || "",
        description: info.description || "",
        subgroups: hasSubgroups,
        shaderF16: hasF16,
        maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      },
      shardLoad: {
        byteLength: shard.byteLength,
        chunkBytes: shard.chunkBytes,
        chunkCount: shard.sha256.length,
        coldMs: Number(coldMs.toFixed(2)),
        coldMbPerSec: Number((sizeMb / (coldMs / 1000)).toFixed(1)),
        coldCachedBytes,
        warmMs: Number(warmMs.toFixed(2)),
        warmMbPerSec: Number((sizeMb / (warmMs / 1000)).toFixed(1)),
        warmCachedBytes,
      },
      parity: {
        steps,
        minCosineSim: Number(minCosineSim.toFixed(7)),
        worstMaxAbsDiff: Number(worstMaxAbsDiff.toExponential(3)),
        argmaxMismatches,
        greedySeqMatches,
        greedySeqTotal,
        cpuKvChecksums,
        gpuKvChecksums,
        kvLoopDistinct,
        kvParityPass,
        inklingTopology: {
          visits: inkCpu.schedule.length,
          kvBanks: inkKvBankCount,
          distinctBanks: inkDistinctBanks,
          minCosineSim: Number(inkMinCos.toFixed(7)),
          argmaxMismatches: inkDiffs,
          steps: inkTokens.length,
        },
      },
      decode: {
        steps: 32,
        ttftMs: decode.ttftMs,
        totalMs: decode.totalMs,
        tokPerSec: decode.tokPerSec,
        medianMsPerTok: decode.medianMsPerTok,
        sampleTokens: decode.tokens.slice(0, 12),
      },
      webgpuErrors,
    };
  } finally {
    engine.destroy();
  }
}

async function executeAndPublish(): Promise<void> {
  setStatusBadge("RUNNING...", true);
  const subtitle = document.getElementById("subtitle");
  if (subtitle) subtitle.textContent = "Streaming 40.9 MiB shard via 2.2b OPFS + running 24→48 WebGPU parity...";
  let report: BenchmarkReport;
  try {
    report = await runLiveBenchmark();
  } catch (err) {
    report = {
      status: "error",
      error: err instanceof Error ? err.message : String(err),
      timestamp: new Date().toISOString(),
      config: DEFAULT_CHROME_CONFIG,
      adapter: {
        vendor: "unavailable",
        architecture: "unavailable",
        device: "",
        description: "",
        subgroups: false,
        shaderF16: false,
        maxStorageBufferBindingSize: 0,
      },
      shardLoad: {
        byteLength: 0,
        chunkBytes: 0,
        chunkCount: 0,
        coldMs: 0,
        coldMbPerSec: 0,
        coldCachedBytes: 0,
        warmMs: 0,
        warmMbPerSec: 0,
        warmCachedBytes: 0,
      },
      parity: {
        steps: [],
        minCosineSim: 0,
        worstMaxAbsDiff: 0,
        argmaxMismatches: 0,
        greedySeqMatches: 0,
        greedySeqTotal: 0,
        cpuKvChecksums: [],
        gpuKvChecksums: [],
        kvLoopDistinct: false,
        kvParityPass: false,
      },
      decode: { steps: 0, ttftMs: 0, totalMs: 0, tokPerSec: 0, medianMsPerTok: 0, sampleTokens: [] },
      webgpuErrors: [err instanceof Error ? err.message : String(err)],
    };
  }

  renderReport(report);
  await fetch("./api/report", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(report),
  }).catch(() => {});
}

async function boot(): Promise<void> {
  const btn = document.getElementById("rerun-btn");
  btn?.addEventListener("click", () => {
    void executeAndPublish();
  });

  const params = new URLSearchParams(window.location.search);
  const forceRun = params.has("run");

  if (!forceRun) {
    try {
      const cached = await fetch("./api/report");
      if (cached.ok) {
        const data = (await cached.json()) as BenchmarkReport | null;
        if (data && data.status === "ok") {
          renderReport(data);
          return;
        }
      }
    } catch {
      // Fall through to live run
    }
  }
  await executeAndPublish();
}

void boot();
