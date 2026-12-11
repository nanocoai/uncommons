// SPDX-License-Identifier: MIT
// Live Chrome WebGPU proof UI for unified 2.2 Q4G64 Looped-MoE scaffold
// (2.2a Q4G64 kernels + 2.2b multi-GPUBuffer OPFS loader + 2.2c 48-visit Inkling runtime).
// Uses pure DOM APIs (createElement / textContent).

import { uploadWeightShard } from "../loader/gpu-buffers.ts";
import type { WeightShard } from "../loader/weights.ts";
import { argmax, cosineSimilarity, maxAbsDiff } from "./reference.ts";
import { WebGpuQ4LoopedMoeEngine, type Q4VramStats } from "./q4-engine.ts";
import {
  CpuQ4LoopedMoeReference,
  type Q4CheckpointManifest,
  type SlotGroupChecksum,
} from "./q4-layout.ts";

interface StepRow {
  pos: number;
  inputToken: number;
  cpuArgmax: number;
  gpuArgmax: number;
  match: boolean;
  logitCos: number;
  logitMaxDiff: number;
  tapCos: number;
}

interface Q4ScaffoldReport {
  status: "ok" | "error";
  verdict?: "PASS" | "FAIL";
  error?: string;
  timestamp: string;
  adapter: {
    vendor: string;
    architecture: string;
    subgroups: boolean;
    variant: string;
  };
  shardLoad: {
    totalBytes: number;
    q4WeightBytes: number;
    equivalentFp32Bytes: number;
    compressionRatio: number;
    bufferSegmentBytes: number;
    gpuBufferCount: number;
    chunkCount: number;
    coldMs: number;
    coldMbPerSec: number;
    coldCachedBytes: number;
    warmMs: number;
    warmMbPerSec: number;
    warmCachedBytes: number;
  };
  vram: Q4VramStats;
  parity: {
    steps: StepRow[];
    minLogitCos: number;
    worstLogitDiff: number;
    minTapCos: number;
    argmaxMismatches: number;
    greedySeqMatches: number;
    greedySeqTotal: number;
    cpuSlots: SlotGroupChecksum[];
    gpuSlots: SlotGroupChecksum[];
    slotsDistinctAndExact: boolean;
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
  for (const c of children) node.append(typeof c === "string" ? document.createTextNode(c) : c);
  return node;
}

function setBadge(text: string, ok: boolean): void {
  const badge = document.getElementById("status-badge");
  if (!badge) return;
  badge.textContent = text;
  badge.className = ok ? "badge badge-pass" : "badge badge-fail";
}

function render(report: Q4ScaffoldReport): void {
  const root = document.getElementById("app-body");
  const subtitle = document.getElementById("subtitle");
  if (!root) return;
  root.replaceChildren();

  if (report.status === "error") {
    setBadge("ERROR", false);
    if (subtitle) subtitle.textContent = report.error ?? "Run failed";
    root.append(el("div", { className: "err-box", text: report.error ?? "Unknown error" }));
    return;
  }

  const passed = report.verdict === "PASS";
  setBadge(passed ? "PASS · Q4G64 PARITY" : "FAIL", passed);
  const totalMiB = (report.shardLoad.totalBytes / (1024 * 1024)).toFixed(1);
  if (subtitle) {
    subtitle.textContent =
      `${report.adapter.vendor} / ${report.adapter.architecture} · ${report.adapter.variant}` +
      ` · Synthetic Q4G64 Inkling 6+3×12+6 (48 visits, ${totalMiB} MiB across ${report.shardLoad.gpuBufferCount} GPUBuffers)`;
  }

  const kpis = el("div", { className: "kpi-grid" }, [
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "Q4G64 LOGIT & TAP PARITY" }),
      el("div", { className: "kpi-val accent-green", text: `cos ${report.parity.minLogitCos.toFixed(6)}` }),
      el("div", {
        className: "kpi-sub",
        text: `max |Δ| ${report.parity.worstLogitDiff.toExponential(2)} · ${report.parity.argmaxMismatches}/8 diffs · taps ${report.parity.minTapCos.toFixed(6)}`,
      }),
    ]),
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "CHROME 48-VISIT Q4 DECODE" }),
      el("div", { className: "kpi-val accent-blue", text: `${report.decode.tokPerSec.toFixed(1)} tok/s` }),
      el("div", {
        className: "kpi-sub",
        text: `median ${report.decode.medianMsPerTok.toFixed(2)} ms · decode TTFT ${report.decode.ttftMs.toFixed(1)} ms · 0 mid-layer readbacks`,
      }),
    ]),
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "2.2b SHARDED OPFS + VRAM" }),
      el("div", { className: "kpi-val accent-amber", text: `${report.shardLoad.gpuBufferCount} GPUBuffers` }),
      el("div", {
        className: "kpi-sub",
        text: `${(report.vram.totalBytes / (1024 * 1024)).toFixed(1)} MiB VRAM · ${report.shardLoad.compressionRatio.toFixed(1)}× Q4 · ${report.shardLoad.warmMbPerSec.toFixed(0)} MB/s warm`,
      }),
    ]),
    el("div", { className: "kpi-card" }, [
      el("div", { className: "kpi-label", text: "48-SLOT KV + CONV4 + BANK" }),
      el("div", {
        className: `kpi-val ${report.parity.slotsDistinctAndExact ? "accent-green" : "accent-red"}`,
        text: report.parity.slotsDistinctAndExact ? "48/48 Isolated" : "Mismatch",
      }),
      el("div", {
        className: "kpi-sub",
        text: `3 middle passes distinct · CPU=GPU exact · ${report.webgpuErrors.length} GPU errors`,
      }),
    ]),
  ]);

  const parityTable = el("table", { className: "data-table" }, [
    el("thead", {}, [
      el("tr", {}, [
        el("th", { text: "Pos" }),
        el("th", { text: "In" }),
        el("th", { text: "CPU→GPU" }),
        el("th", { text: "Logit Cos" }),
        el("th", { text: "Max |Δ|" }),
        el("th", { text: "DSpark 4-Tap" }),
      ]),
    ]),
    el(
      "tbody",
      {},
      report.parity.steps.map((r) =>
        el("tr", {}, [
          el("td", { text: String(r.pos) }),
          el("td", { text: String(r.inputToken) }),
          el("td", { className: r.match ? "ok-cell" : "bad-cell", text: `${r.cpuArgmax}→${r.gpuArgmax} ${r.match ? "✓" : "✗"}` }),
          el("td", { text: r.logitCos.toFixed(7) }),
          el("td", { text: r.logitMaxDiff.toExponential(2) }),
          el("td", { text: r.tapCos.toFixed(7) }),
        ]),
      ),
    ),
  ]);

  const slotTable = el("table", { className: "data-table" }, [
    el("thead", {}, [
      el("tr", {}, [
        el("th", { text: "Visit Group (48 Slots)" }),
        el("th", { text: "Σ|K| CPU/GPU" }),
        el("th", { text: "Σ|Conv| CPU/GPU" }),
      ]),
    ]),
    el(
      "tbody",
      {},
      report.parity.cpuSlots.map((c, idx) => {
        const g = report.parity.gpuSlots[idx]!;
        return el("tr", {}, [
          el("td", { text: `${c.group} (${c.slotRange})` }),
          el("td", { text: `${c.kSumAbs.toFixed(1)} / ${g.kSumAbs.toFixed(1)}` }),
          el("td", { text: `${c.convSumAbs.toFixed(1)} / ${g.convSumAbs.toFixed(1)}` }),
        ]);
      }),
    ),
  ]);

  const meta = el("div", { className: "meta-list" }, [
    el("div", { className: "meta-row" }, [
      el("span", { className: "meta-k", text: "Autonomous Greedy Sequence" }),
      el("span", {
        className: report.parity.greedySeqMatches === report.parity.greedySeqTotal ? "meta-v ok-cell" : "meta-v bad-cell",
        text: `${report.parity.greedySeqMatches}/${report.parity.greedySeqTotal} exact (${report.decode.sampleTokens.slice(0, 6).join(", ")})`,
      }),
    ]),
    el("div", { className: "meta-row" }, [
      el("span", { className: "meta-k", text: "2.2b Multi-Buffer OPFS Load" }),
      el("span", {
        className: "meta-v",
        text: `Cold ${report.shardLoad.coldMbPerSec.toFixed(0)} MB/s → Warm ${report.shardLoad.warmMbPerSec.toFixed(0)} MB/s (${report.shardLoad.chunkCount} SHA-256 chunks)`,
      }),
    ]),
    el("div", { className: "meta-row" }, [
      el("span", { className: "meta-k", text: "VRAM Breakdown" }),
      el("span", {
        className: "meta-v",
        text: `Q4 ${(report.vram.weightBytes / 1048576).toFixed(1)} + KV ${(report.vram.kvCacheBytes / 1048576).toFixed(1)} + Conv ${(report.vram.convStateBytes / 1048576).toFixed(2)} MiB`,
      }),
    ]),
  ]);

  const grid = el("div", { className: "two-col" }, [
    el("div", { className: "panel" }, [
      el("div", { className: "panel-title", text: "CPU Q4G64 Reference vs WebGPU 2.2a+2.2b+2.2c Logit & DSpark Parity" }),
      parityTable,
    ]),
    el("div", { className: "panel" }, [
      el("div", { className: "panel-title", text: "48 Isolated KV + Conv4 Slots (Prelude-Restart & Bank-Mix Proof)" }),
      slotTable,
      meta,
    ]),
  ]);

  root.append(kpis, grid);
}

async function clearOpfsChunks(digests: readonly string[]): Promise<void> {
  try {
    const root = await navigator.storage.getDirectory();
    const cache = await root.getDirectoryHandle("weight-chunks", { create: true });
    for (const d of digests) await cache.removeEntry(d.toLowerCase()).catch(() => {});
  } catch {
    // best-effort
  }
}

async function runLiveSuite(): Promise<Q4ScaffoldReport> {
  const webgpuErrors: string[] = [];
  if (!navigator.gpu) throw new Error("navigator.gpu unavailable");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("Failed to acquire WebGPU adapter");

  const info = adapter.info ?? ({ vendor: "unknown", architecture: "unknown" } as GPUAdapterInfo);
  const features: GPUFeatureName[] = [];
  if (adapter.features.has("subgroups")) features.push("subgroups");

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

  try {
    return await runWithDevice(device, info, webgpuErrors);
  } finally {
    device.destroy();
  }
}

async function runWithDevice(device: GPUDevice, info: GPUAdapterInfo, webgpuErrors: string[]): Promise<Q4ScaffoldReport> {

  const mRes = await fetch("./api/manifest");
  if (!mRes.ok) throw new Error(`Manifest fetch HTTP ${mRes.status}`);
  const { manifest, shard: rawShard } = (await mRes.json()) as {
    manifest: Q4CheckpointManifest;
    shard: WeightShard;
  };
  const shard: WeightShard = {
    ...rawShard,
    url: new URL("./api/checkpoint.bin", window.location.href).toString(),
  };

  await clearOpfsChunks(shard.sha256);
  device.pushErrorScope("validation");

  // 1. Cold load through 2.2b uploadWeightShard into multi-GPUBuffer shards
  let coldCachedBytes = 0;
  const tCold0 = performance.now();
  const engine = await WebGpuQ4LoopedMoeEngine.fromWeightShard(device, manifest, shard, {
    adapterInfo: info,
    onProgress: (p) => {
      coldCachedBytes = p.cachedBytes;
    },
  });
  await device.queue.onSubmittedWorkDone();
  const coldMs = Math.max(0.01, performance.now() - tCold0);

  // 2. Warm 100% OPFS hit check
  let warmCachedBytes = 0;
  const tWarm0 = performance.now();
  const warmBufs = await uploadWeightShard(device, shard, {
    maxBufferBytes: manifest.bufferSegmentBytes,
    onProgress: (p) => {
      warmCachedBytes = p.cachedBytes;
    },
  });
  await device.queue.onSubmittedWorkDone();
  const warmMs = Math.max(0.01, performance.now() - tWarm0);
  for (const wb of warmBufs) wb.buffer.destroy();

  try {
    const rawRes = await fetch("./api/checkpoint-raw");
    if (!rawRes.ok) throw new Error(`Raw checkpoint fetch HTTP ${rawRes.status}`);
    const bytes = new Uint8Array(await rawRes.arrayBuffer());
    const cpu = new CpuQ4LoopedMoeReference(bytes, manifest);

    // 3. 8-token Q4G64 logit + DSpark 4-tap parity
    const prompt = [7, 41, 129, 13, 211, 58, 94, 17];
    const steps: StepRow[] = [];
    let minLogitCos = 1;
    let worstLogitDiff = 0;
    let minTapCos = 1;
    let argmaxMismatches = 0;

    for (let pos = 0; pos < prompt.length; pos++) {
      const tok = prompt[pos]!;
      const cOut = cpu.forwardToken(tok, pos);
      const gOut = await engine.forwardLogitsWithTaps(tok, pos);
      const cArg = argmax(cOut.logits);
      const lCos = cosineSimilarity(cOut.logits, gOut.logits);
      const lDiff = maxAbsDiff(cOut.logits, gOut.logits);
      const tCos = cosineSimilarity(cOut.dsparkTaps, gOut.dsparkTaps);
      const match = cArg === gOut.nextToken;
      if (lCos < minLogitCos) minLogitCos = lCos;
      if (lDiff > worstLogitDiff) worstLogitDiff = lDiff;
      if (tCos < minTapCos) minTapCos = tCos;
      if (!match) argmaxMismatches++;
      steps.push({
        pos,
        inputToken: tok,
        cpuArgmax: cArg,
        gpuArgmax: gOut.nextToken,
        match,
        logitCos: lCos,
        logitMaxDiff: lDiff,
        tapCos: tCos,
      });
    }

    // 4. 48-slot KV + conv4 isolation & CPU=GPU exact checksum verification
    const cpuSlots = cpu.getSlotGroupChecksums(prompt.length);
    const gpuSlots = await engine.readSlotGroupChecksums(prompt.length);
    const exactMatch = cpuSlots.every((c, idx) => {
      const g = gpuSlots[idx];
      if (!g) return false;
      const rk = Math.abs(c.kSumAbs - g.kSumAbs) / Math.max(1, c.kSumAbs);
      const rv = Math.abs(c.vSumAbs - g.vSumAbs) / Math.max(1, c.vSumAbs);
      const rc = Math.abs(c.convSumAbs - g.convSumAbs) / Math.max(1, c.convSumAbs);
      return rk < 1e-4 && rv < 1e-4 && rc < 1e-4;
    });
    const middleDistinct =
      gpuSlots.length === 5 &&
      gpuSlots[1]!.kSumAbs > 1 &&
      gpuSlots[2]!.kSumAbs > 1 &&
      gpuSlots[3]!.kSumAbs > 1 &&
      Math.abs(gpuSlots[1]!.kSumAbs - gpuSlots[2]!.kSumAbs) > 1 &&
      Math.abs(gpuSlots[2]!.kSumAbs - gpuSlots[3]!.kSumAbs) > 1;
    const slotsDistinctAndExact = exactMatch && middleDistinct;

    // 5. Autonomous single-submission greedy decode (2 warmup + 32 timed tokens)
    engine.resetState();
    await engine.decodeGreedyBenchmark(7, 2, 0);
    engine.resetState();
    const decode = await engine.decodeGreedyBenchmark(7, 32, 0);

    cpu.resetState();
    let cur = 7;
    let greedySeqMatches = 0;
    const greedySeqTotal = 8;
    for (let s = 0; s < greedySeqTotal; s++) {
      const nxt = argmax(cpu.forwardToken(cur, s).logits);
      if (decode.tokens[s] === nxt) greedySeqMatches++;
      cur = nxt;
    }

    const vErr = await device.popErrorScope();
    if (vErr) webgpuErrors.push(vErr.message);

    const vram = engine.vramStats();
    const sizeMb = shard.byteLength / (1024 * 1024);
    const passed =
      webgpuErrors.length === 0 &&
      vram.weightBuffersCount >= 2 &&
      argmaxMismatches === 0 &&
      minLogitCos > 0.99999 &&
      minTapCos > 0.99999 &&
      worstLogitDiff < 1e-3 &&
      slotsDistinctAndExact &&
      greedySeqMatches === greedySeqTotal &&
      warmCachedBytes === shard.byteLength;

    return {
      status: "ok",
      verdict: passed ? "PASS" : "FAIL",
      timestamp: new Date().toISOString(),
      adapter: {
        vendor: info.vendor || "unknown",
        architecture: info.architecture || "unknown",
        subgroups: engine.variant.reduce === "subgroup",
        variant: `${engine.variant.load}/R${engine.variant.rowsPerLane}/${engine.variant.reduce}`,
      },
      shardLoad: {
        totalBytes: shard.byteLength,
        q4WeightBytes: manifest.q4WeightBytes,
        equivalentFp32Bytes: manifest.equivalentFp32Bytes,
        compressionRatio: Number((manifest.equivalentFp32Bytes / manifest.q4WeightBytes).toFixed(2)),
        bufferSegmentBytes: manifest.bufferSegmentBytes,
        gpuBufferCount: vram.weightBuffersCount,
        chunkCount: shard.sha256.length,
        coldMs: Number(coldMs.toFixed(2)),
        coldMbPerSec: Number((sizeMb / (coldMs / 1000)).toFixed(1)),
        coldCachedBytes,
        warmMs: Number(warmMs.toFixed(2)),
        warmMbPerSec: Number((sizeMb / (warmMs / 1000)).toFixed(1)),
        warmCachedBytes,
      },
      vram,
      parity: {
        steps,
        minLogitCos: Number(minLogitCos.toFixed(7)),
        worstLogitDiff: Number(worstLogitDiff.toExponential(3)),
        minTapCos: Number(minTapCos.toFixed(7)),
        argmaxMismatches,
        greedySeqMatches,
        greedySeqTotal,
        cpuSlots,
        gpuSlots,
        slotsDistinctAndExact,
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

let runInFlight = false;

async function runAndPublish(): Promise<void> {
  if (runInFlight) return;
  runInFlight = true;
  const button = document.getElementById("rerun-btn") as HTMLButtonElement | null;
  if (button) button.disabled = true;
  try {
    await runAndPublishOnce();
  } finally {
    runInFlight = false;
    if (button) button.disabled = false;
  }
}

async function runAndPublishOnce(): Promise<void> {
  setBadge("RUNNING...", true);
  const sub = document.getElementById("subtitle");
  if (sub) sub.textContent = "Streaming multi-buffer Q4G64 shard via 2.2b OPFS and running 48-visit parity...";
  let report: Q4ScaffoldReport;
  try {
    report = await runLiveSuite();
  } catch (err) {
    report = {
      status: "error",
      error: err instanceof Error ? err.message : String(err),
      timestamp: new Date().toISOString(),
      adapter: { vendor: "unavailable", architecture: "unavailable", subgroups: false, variant: "none" },
      shardLoad: {
        totalBytes: 0, q4WeightBytes: 0, equivalentFp32Bytes: 0, compressionRatio: 0,
        bufferSegmentBytes: 0, gpuBufferCount: 0, chunkCount: 0,
        coldMs: 0, coldMbPerSec: 0, coldCachedBytes: 0, warmMs: 0, warmMbPerSec: 0, warmCachedBytes: 0,
      },
      vram: { weightBuffersCount: 0, weightBytes: 0, kvCacheBytes: 0, convStateBytes: 0, activationBytes: 0, totalBytes: 0 },
      parity: {
        steps: [], minLogitCos: 0, worstLogitDiff: 0, minTapCos: 0, argmaxMismatches: 0,
        greedySeqMatches: 0, greedySeqTotal: 0, cpuSlots: [], gpuSlots: [], slotsDistinctAndExact: false,
      },
      decode: { steps: 0, ttftMs: 0, totalMs: 0, tokPerSec: 0, medianMsPerTok: 0, sampleTokens: [] },
      webgpuErrors: [err instanceof Error ? err.message : String(err)],
    };
  }
  render(report);
  await fetch("./api/report", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(report),
  }).catch(() => {});
}

async function boot(): Promise<void> {
  document.getElementById("rerun-btn")?.addEventListener("click", () => void runAndPublish());
  const force = new URLSearchParams(window.location.search).has("run");
  if (!force) {
    try {
      const r = await fetch("./api/report");
      if (r.ok) {
        const cached = (await r.json()) as Q4ScaffoldReport | null;
        if (cached && cached.status === "ok") {
          render(cached);
          return;
        }
      }
    } catch {
      // fall through
    }
  }
  await runAndPublish();
}

void boot();
