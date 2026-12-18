// Per-80 ms-row time budget for a Moshi-style duplex voice model in browser WebGPU:
// a text backbone (one step per row) + an 8-step depth transformer + Mimi encode/decode.
// Bytes come from weights.json (real safetensors headers); speeds come from our M5 Max WebGPU benchmarks.
// Usage: bun budget.ts [--bpw 4.5] [--expert-bpw 4.5] [--depth-bpw 4.5] [--eff 0.7] [--prompt 1000] [--rows 3750] [--kv-bytes 2] [--json]
import W from "./weights.json";

const arg = (name: string, dflt: number) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? Number(process.argv[i + 1]) : dflt;
};
const bpw = arg("bpw", 4.5); // dense weights: Q4_G64 = 4.5 bits/weight, Q3A_G64 = 3.5
const opt = {
  bpw,
  expertBpw: arg("expert-bpw", bpw), // Inkling's 16 GB pack uses Q2.5; Q4 M5 uses Q3
  controllerBpw: arg("controller-bpw", 16), // Inkling MessageGate controllers stay BF16
  depthBpw: arg("depth-bpw", 4.5),
  eff: arg("eff", 0.7), // ASSUMED: effective Q4 streaming bandwidth / published bandwidth on unmeasured Macs
  prompt: arg("prompt", 1000), // system prompt tokens ahead of the call
  rows: arg("rows", 3750), // 5 minutes at 12.5 rows/s: worst case is the last row
  kvBytes: arg("kv-bytes", 2), // per K or V element: f16 = 2, the lab's Q4 KV = 0.5625
};
const TARGET_MS = 75; // p95 per 80 ms row
const COMFORT_MS = 60; // estimate at or under this leaves 15 ms for p95 jitter (assumed margin)

// Measured on Apple M5 Max, Chrome 158 WebGPU (docs/benchmarks/).
const M5 = {
  q4GBs: 447, // 2.2a-webgpu-q4-kernels: whole-model Q4G64 matvec chain, 2.49 GB in 5.57 ms
  kvGBs: 280, // sub12gb-inkling-q4-kv-attention: f16 decode attention 280-313 GB/s (low end)
  stateGBs: 137, // r6-qwen4-35b-a3b-webgpu-feasibility: f32 linear-attention state, 125.83 MB R+W in 0.918 ms
  gemmTflops: 4.34, // r5-webgpu-prefill-gemm: f16-tiled GEMM plateau
  dispatchUs: 4.0, // 2.2f-moe-residency-fp4-decode: 4.0-4.1 us per dependent dispatch
  hostMs: 2.8, // 2.4-automatic-power-baseline: per-step floor with every dispatch skipped, 2.5-2.8 ms
};
const ASSUMED = {
  convEff: 0.25, // Mimi's small streaming convs reach 1/4 of the GEMM plateau
  backboneDispatches: 12, // per layer, with fused QKV and gate+up like the Inkling engine
  depthDispatches: 9, // per depth-transformer layer per step
};

// Published unified-memory bandwidth (GB/s) of Macs sold with 16 GB, plus two faster references.
const DEVICES: { name: string; gbs: number; measured?: boolean }[] = [
  { name: "M1 16 GB", gbs: 68.25 },
  { name: "M2/M3 16 GB", gbs: 100 },
  { name: "M4 16 GB", gbs: 120 },
  { name: "M5 16 GB", gbs: 153 },
  { name: "M4 Pro 24 GB", gbs: 273 },
  { name: "M5 Max (lab kernels)", gbs: M5.q4GBs, measured: true },
];

type Backbone = (typeof W.backbones)[number];
const D = W.depth, C = W.codec;
const GB = 1e9;

function row(b: Backbone) {
  const layers = b.logical_layer_visits;
  const depthParams = D.layers_params + D.out_heads_params + D.steps * b.hidden * D.depformer_dim;
  const denseBytes = ((b.active_dense_params - b.active_controller_params) * opt.bpw) / 8;
  const controllerBytes = (b.active_controller_params * opt.controllerBpw) / 8;
  const expertBytes = (b.active_expert_params * opt.expertBpw) / 8;
  const lmHeadBytes = (b.lm_head_params * opt.bpw) / 8;
  const context = opt.prompt + opt.rows;
  const fullContext = b.full_attention_context_cap ? Math.min(context, b.full_attention_context_cap) : context;
  const slidingContext = Math.min(context, b.sliding_window_size);
  const bytes = {
    backbone: denseBytes + controllerBytes + expertBytes + lmHeadBytes,
    dense: denseBytes,
    controllers: controllerBytes,
    experts: expertBytes,
    lmHead: lmHeadBytes,
    depth: (depthParams * opt.depthBpw) / 8,
    mimi: (C.encoder_params + C.decoder_params) * 2, // f16
    state: b.linear_attention_layers * b.linear_v_heads * b.linear_k_dim * b.linear_v_dim * 4 * 2, // f32 read + write
    kv: (b.full_attention_layers * fullContext + b.sliding_attention_layers * slidingContext) * b.kv_heads * b.head_dim * 2 * opt.kvBytes,
    lookup: b.lookup_read_params * 2, // f16 Engram rows fetched from OPFS
  };
  const adapterWeightBytes = bytes.depth + D.lookup_params_excluded * 2 + C.total_params * 2;
  const mimiFlop = (C.encode_macs_per_s + C.decode_macs_per_s) * 0.08 * 2;
  const dispatches =
    layers * ASSUMED.backboneDispatches + 4 +
    D.steps * (D.layers * ASSUMED.depthDispatches + 5) +
    C.conv_layers + C.transformer_layers * ASSUMED.depthDispatches;
  // ms on M5 Max for the terms that scale with the device; dispatch and host costs stay fixed.
  const m5 = {
    backbone: ((bytes.backbone + bytes.lookup) / GB / M5.q4GBs) * 1e3,
    depth: (bytes.depth / GB / M5.q4GBs) * 1e3,
    state: (bytes.state / GB / M5.stateGBs) * 1e3,
    kv: (bytes.kv / GB / M5.kvGBs) * 1e3,
    mimi: (bytes.mimi / GB / M5.q4GBs) * 1e3 + (mimiFlop / (M5.gemmTflops * 1e12 * ASSUMED.convEff)) * 1e3,
  };
  const fixedMs = (dispatches * M5.dispatchUs) / 1e3 + M5.hostMs;
  const scaledMs = Object.values(m5).reduce((a, x) => a + x, 0);
  // Untied embeddings are resident but only one row is looked up per step.
  const untiedEmbeddingBytes = b.tied_embeddings ? 0 : (b.embedding_params * opt.bpw) / 8;
  // Qwen 4's 20.5B-parameter Engram table stays in OPFS; only 16 rows are read per token.
  const residentBodyBytes = ((b.body_params - b.expert_params - b.controller_params) * opt.bpw + b.controller_params * opt.controllerBpw + b.expert_params * opt.expertBpw) / 8;
  const residentGiB =
    (residentBodyBytes + lmHeadBytes + untiedEmbeddingBytes + adapterWeightBytes + bytes.kv + bytes.state / 2) / 2 ** 30;
  // Effective bandwidth at which the estimate reaches the comfort line.
  const needGBs = (M5.q4GBs * scaledMs) / (COMFORT_MS - fixedMs);
  return { b, bytes, adapterWeightBytes, m5, fixedMs, scaledMs, dispatches, residentGiB, needGBs, mimiFlop };
}

const rows = W.backbones.map(row);
const effGBs = (d: (typeof DEVICES)[number]) => (d.measured ? d.gbs : d.gbs * opt.eff);
const ms = (r: ReturnType<typeof row>, d: (typeof DEVICES)[number]) => r.fixedMs + r.scaledMs * (M5.q4GBs / effGBs(d));
const mark = (t: number) => (t <= COMFORT_MS ? "fits" : t <= TARGET_MS ? "tight" : "over");
const name = (r: ReturnType<typeof row>) => r.b.repo.split("/")[1];
const f1 = (x: number) => x.toFixed(1);

if (process.argv.includes("--json")) {
  console.log(JSON.stringify({
    options: opt,
    backbones: rows.map((r) => ({
      model: r.b.repo,
      row_bytes: r.bytes.backbone + r.bytes.depth + r.bytes.mimi + r.bytes.state + r.bytes.kv + r.bytes.lookup,
      row_gb: +((r.bytes.backbone + r.bytes.depth + r.bytes.mimi + r.bytes.state + r.bytes.kv + r.bytes.lookup) / GB).toFixed(3),
      backbone_bytes: r.bytes.backbone,
      active_dense_bytes: r.bytes.dense,
      active_controller_bytes: r.bytes.controllers,
      active_expert_bytes: r.bytes.experts,
      adapter_weight_bytes: r.adapterWeightBytes,
      adapter_weight_mb: +(r.adapterWeightBytes / 1e6).toFixed(3),
      resident_gib: +r.residentGiB.toFixed(2),
      dispatches: r.dispatches,
      need_effective_gbs: Math.round(r.needGBs),
      ms: Object.fromEntries(DEVICES.map((d) => [d.name, +ms(r, d).toFixed(1)])),
    })),
  }, null, 2));
} else {
  const o = opt;
  console.log(`Backbone ${o.bpw} bits/weight, routed experts ${o.expertBpw}, controllers ${o.controllerBpw}, depth ${o.depthBpw}, KV ${o.kvBytes} B/elem at ${o.prompt + o.rows} tokens, unmeasured Macs at ${o.eff} x published bandwidth.\n`);
  console.log(`Estimated ms per 80 ms row (fits <= ${COMFORT_MS}, tight <= ${TARGET_MS}, over > ${TARGET_MS})\n`);
  console.log(`| Mac (effective GB/s) | ${rows.map(name).join(" | ")} |`);
  console.log(`|---|${rows.map(() => "---:").join("|")}|`);
  for (const d of DEVICES) console.log(`| ${d.name} (${Math.round(effGBs(d))}) | ${rows.map((r) => `${f1(ms(r, d))} ${mark(ms(r, d))}`).join(" | ")} |`);
  console.log(`\nWhere the time goes on M5 Max, and what each needs\n`);
  console.log(`| ms on M5 Max | ${rows.map(name).join(" | ")} |`);
  console.log(`|---|${rows.map(() => "---:").join("|")}|`);
  const line = (label: string, f: (r: ReturnType<typeof row>) => string) => console.log(`| ${label} | ${rows.map(f).join(" | ")} |`);
  line("backbone weights (incl. LM head)", (r) => `${f1(r.m5.backbone)} (${f1(r.bytes.backbone / GB)} GB: dense ${f1(r.bytes.dense / GB)}, experts ${f1(r.bytes.experts / GB)}, LM head ${f1(r.bytes.lmHead / GB)})`);
  line("depth transformer, 8 steps", (r) => `${f1(r.m5.depth)} (${f1(r.bytes.depth / GB)} GB)`);
  line("linear-attention state", (r) => `${f1(r.m5.state)} (${f1(r.bytes.state / 1e6)} MB R+W)`);
  line("KV cache at last row", (r) => `${f1(r.m5.kv)} (${f1(r.bytes.kv / 1e6)} MB)`);
  line("Mimi encode + decode", (r) => `${f1(r.m5.mimi)} (${f1(r.mimiFlop / 1e9)} GFLOP)`);
  line("dispatch + host (fixed)", (r) => `${f1(r.fixedMs)} (${r.dispatches} dispatches)`);
  line("**total**", (r) => `**${f1(r.fixedMs + r.scaledMs)}**`);
  line(`effective GB/s needed for ${COMFORT_MS} ms`, (r) => `${Math.round(r.needGBs)}`);
  line("GPU-resident GiB", (r) => f1(r.residentGiB));
  line("adapter weights (depth + Mimi)", (r) => `${f1(r.adapterWeightBytes / 1e6)} MB`);
}
