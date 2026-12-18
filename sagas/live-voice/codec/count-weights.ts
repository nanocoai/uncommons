// Reads the safetensors headers of each model over HTTP Range (no weights are downloaded)
// and writes weights.json: the parameters each 80 ms row must stream, grouped for budget.ts.
// Usage: bun count-weights.ts [out=weights.json]
import { writeFileSync } from "node:fs";

const HF = "https://huggingface.co";

type Header = Record<string, { dtype: string; shape: number[] }>;

async function range(url: string, from: number, to: number): Promise<ArrayBuffer> {
  for (let attempt = 1; ; attempt++) {
    try {
      const r = await fetch(url, { headers: { Range: `bytes=${from}-${to}` } });
      if (r.status !== 206) throw new Error(`${url}: HTTP ${r.status}`);
      return await r.arrayBuffer();
    } catch (e) {
      if (attempt === 3) throw e;
    }
  }
}

async function header(repo: string, file: string): Promise<Header> {
  const url = `${HF}/${repo}/resolve/main/${file}`;
  const n = Number(new DataView(await range(url, 0, 7)).getBigUint64(0, true));
  const h = JSON.parse(new TextDecoder().decode(await range(url, 8, 7 + n)));
  delete h.__metadata__;
  return h;
}

async function tensors(repo: string, files?: string[]): Promise<Header> {
  if (!files) {
    const idx = await (await fetch(`${HF}/${repo}/resolve/main/model.safetensors.index.json`)).json() as any;
    files = [...new Set(Object.values(idx.weight_map as Record<string, string>))].sort();
  }
  const all: Header = {};
  for (const f of files) Object.assign(all, await header(repo, f));
  return all;
}

const count = (t: { shape: number[] }) => t.shape.reduce((a, b) => a * b, 1);

function sum(h: Header, keep: (name: string) => boolean): number {
  let s = 0;
  for (const [name, t] of Object.entries(h)) if (keep(name)) s += count(t);
  return s;
}

async function llm(repo: string) {
  const [h, cfgRaw] = await Promise.all([tensors(repo), fetch(`${HF}/${repo}/resolve/main/config.json`).then((r) => r.json() as any)]);
  const cfg = cfgRaw.text_config ?? cfgRaw;
  const tied = cfgRaw.tie_word_embeddings ?? cfg.tie_word_embeddings ?? false;
  const skip = (n: string) => /visual|vision|(^|\.)mtp\./.test(n);
  const embedName = (n: string) => /(?:embed_tokens|model\.llm\.embed)\.weight$/.test(n);
  const lmHeadName = (n: string) => /(?:lm_head|model\.llm\.unembed)\.weight$/.test(n);
  const routedName = (n: string) => n.includes(".mlp.experts.");
  const lookupName = (n: string) => n.includes(".ple_embedding.") || n.includes("ngram_embedding");
  const layer = (n: string) => Number(n.match(/(?:^|\.)layers\.(\d+)\./)?.[1] ?? -1);
  const embed = sum(h, (n) => !skip(n) && embedName(n));
  const lmHead = tied ? embed : sum(h, (n) => !skip(n) && lmHeadName(n));
  const types: string[] = cfg.layer_types ?? Array(cfg.num_hidden_layers).fill("full_attention");
  const local = new Set<number>(cfg.local_layer_ids ?? []);
  const loop = cfg.loop_config;
  const loopStart = loop?.core_start ?? cfg.num_hidden_layers;
  const loopEnd = loop?.core_end ?? cfg.num_hidden_layers;
  const passes = loop?.num_passes ?? 1;
  const visits = (i: number) => i >= loopStart && i < loopEnd ? passes : 1;
  const experts = cfg.n_routed_experts ?? cfg.num_experts ?? 0;
  const topK = cfg.num_experts_per_tok ?? 0;
  const expertParamsPerLayer = repo.includes("Inkling")
    ? experts * 3 * cfg.hidden_size * cfg.intermediate_size // native NVFP4/MXFP8 headers store packed elements
    : sum(h, (n) => !skip(n) && layer(n) === 0 && routedName(n));
  let denseBody = sum(h, (n) => !skip(n) && layer(n) < 0 && !embedName(n) && !lmHeadName(n) && !lookupName(n));
  let controllerBody = 0;
  let activeDense = denseBody;
  let activeControllers = 0;
  let activeExperts = 0;
  let full = 0, linear = 0, sliding = 0;
  for (let i = 0; i < cfg.num_hidden_layers; i++) {
    const dense = sum(h, (n) => !skip(n) && layer(n) === i && !routedName(n) && !lookupName(n) && !embedName(n) && !lmHeadName(n));
    const controllers = sum(h, (n) => !skip(n) && layer(n) === i && n.includes(".controllers."));
    denseBody += dense;
    controllerBody += controllers;
    activeDense += visits(i) * (dense - controllers) + (visits(i) - 1) * controllers;
    activeControllers += (visits(i) - 1) * controllers;
    if (experts) activeExperts += visits(i) * expertParamsPerLayer * topK / experts;
    const v = visits(i);
    if (local.has(i)) sliding += v;
    else if (types[i] === "linear_attention") linear += v;
    else full += v;
  }
  const lookupParams = sum(h, (n) => !skip(n) && lookupName(n));
  const storedTotal = sum(h, () => true);
  const storedRouted = sum(h, (n) => !skip(n) && routedName(n));
  const logicalExperts = cfg.num_hidden_layers * expertParamsPerLayer;
  const lookupReadParams = cfg.heads_per_ngram && cfg.ngram_size
    ? (cfg.ngram_size - 1) * cfg.heads_per_ngram * (cfg.ple_embed_dim / (cfg.ngram_size - 1) / cfg.heads_per_ngram)
    : 0;
  return {
    repo,
    total_params: storedTotal - storedRouted + logicalExperts,
    stored_tensor_elements: storedTotal,
    skipped_params: sum(h, skip),
    body_params: denseBody + logicalExperts,
    active_body_params: activeDense + activeExperts,
    active_dense_params: activeDense,
    active_controller_params: activeControllers,
    controller_params: controllerBody,
    active_expert_params: activeExperts,
    expert_params: logicalExperts,
    lm_head_params: lmHead,
    embedding_params: embed,
    lookup_params: lookupParams,
    lookup_read_params: lookupReadParams,
    tied_embeddings: tied,
    hidden: cfg.hidden_size,
    vocab: cfg.vocab_size,
    physical_layers: cfg.num_hidden_layers,
    logical_layer_visits: Array.from({ length: cfg.num_hidden_layers }, (_, i) => visits(i)).reduce((a, b) => a + b, 0),
    full_attention_layers: full,
    linear_attention_layers: linear,
    sliding_attention_layers: sliding,
    sliding_window_size: cfg.sliding_window_size ?? 0,
    local_layer_ids: [...local],
    full_attention_context_cap: cfg.indexer_budget ?? 0,
    num_attention_heads: cfg.num_attention_heads,
    kv_heads: cfg.num_key_value_heads,
    head_dim: cfg.head_dim ?? cfg.hidden_size / cfg.num_attention_heads,
    linear_v_heads: cfg.linear_num_value_heads ?? 0,
    linear_k_dim: cfg.linear_key_head_dim ?? 0,
    linear_v_dim: cfg.linear_value_head_dim ?? 0,
    n_routed_experts: experts,
    num_experts_per_tok: topK,
    moe_intermediate_size: cfg.moe_intermediate_size ?? cfg.intermediate_size ?? 0,
    shared_expert_intermediate_size: cfg.shared_expert_intermediate_size ?? 0,
    loop_start: loop?.core_start ?? 0,
    loop_end: loop?.core_end ?? 0,
    loop_passes: passes,
    gate_rank: loop?.gate_rank ?? 0,
    d_rel: cfg.d_rel ?? 0,
    hc_count: cfg.hc_count ?? 0,
    hc_lowrank: cfg.hc_lowrank ?? 0,
    indexer_heads: cfg.indexer_n_heads ?? 0,
    indexer_head_dim: cfg.indexer_head_dim ?? 0,
  };
}

async function moshiDepth() {
  const repo = "kyutai/moshiko-pytorch-bf16";
  const h = await tensors(repo, ["model.safetensors"]);
  const steps = new Set(Object.keys(h).filter((n) => n.startsWith("linears.")).map((n) => n.split(".")[1])).size;
  const inProj = sum(h, (n) => n.startsWith("depformer_in."));
  const sample = h[Object.keys(h).find((n) => n.startsWith("depformer_in."))!];
  return {
    repo,
    steps, // codebooks predicted per row, one sequential pass each
    layers_params: sum(h, (n) => n.startsWith("depformer.")), // per-step weights: all streamed once per row
    out_heads_params: sum(h, (n) => n.startsWith("linears.")),
    in_proj_params: inProj, // backbone hidden -> depformer dim, one per step
    in_proj_from_hidden: sample.shape[1],
    depformer_dim: sample.shape[0],
    layers: new Set(Object.keys(h).filter((n) => n.startsWith("depformer.layers.")).map((n) => n.split(".")[2])).size,
    lookup_params_excluded: sum(h, (n) => n.startsWith("depformer_emb") || n.startsWith("depformer_text_emb")),
  };
}

// Mimi MACs per second of audio, walked from the conv shapes: a conv whose kernel is 2x the next
// stride in upsampling_ratios is the strided one (transposed in the decoder, weight [in, out, k]).
async function mimi() {
  const repo = "kyutai/mimi";
  const [h, cfg] = await Promise.all([tensors(repo, ["model.safetensors"]), fetch(`${HF}/${repo}/resolve/main/config.json`).then((r) => r.json() as any)]);
  const convs = (prefix: string) =>
    Object.entries(h)
      .filter(([n]) => n.startsWith(prefix) && n.endsWith("conv.weight"))
      .map(([n, t]) => ({ idx: n.slice(prefix.length).split(".").map(Number).filter((x) => !isNaN(x)), shape: t.shape }))
      .sort((a, b) => a.idx[0] - b.idx[0] || (a.idx[1] ?? 0) - (b.idx[1] ?? 0));
  const matrices = (prefix: string) => sum(h, (n) => n.startsWith(prefix) && h[n].shape.length === 2);
  const latent = cfg.frame_rate * cfg.compress; // the transformers run at 2x the 12.5 Hz frame rate
  let rate = cfg.sampling_rate, ratios = [...cfg.upsampling_ratios].reverse(), encode = 0;
  for (const { shape: [o, i, k] } of convs("encoder.layers.")) {
    if (ratios.length && k === 2 * ratios[0]) rate /= ratios.shift()!;
    encode += o * i * k * rate;
  }
  encode += count(h["downsample.conv.weight"]) * cfg.frame_rate + matrices("encoder_transformer.") * latent;
  let decode = matrices("decoder_transformer.") * latent;
  rate = latent; ratios = [...cfg.upsampling_ratios];
  for (const { shape: [a, b, k] } of convs("decoder.layers.")) {
    if (ratios.length && k === 2 * ratios[0]) { const s = ratios.shift()!; rate *= s; decode += a * b * (k / s) * rate; }
    else decode += a * b * k * rate;
  }
  if (rate !== cfg.sampling_rate) throw new Error(`decoder ends at ${rate} Hz, expected ${cfg.sampling_rate}`);
  return {
    repo,
    total_params: sum(h, () => true),
    encoder_params: sum(h, (n) => /^(encoder|encoder_transformer|downsample)\./.test(n)),
    decoder_params: sum(h, (n) => /^(decoder|decoder_transformer|upsample)\./.test(n)),
    encode_macs_per_s: encode,
    decode_macs_per_s: decode,
    conv_layers: convs("encoder.layers.").length + convs("decoder.layers.").length + 2,
    transformer_layers: cfg.num_hidden_layers * 2,
  };
}

const out = {
  generated: new Date().toISOString().slice(0, 10),
  source: "safetensors headers read over HTTP Range from huggingface.co",
  backbones: await Promise.all(["thinkingmachines/Inkling-2-Mini", "Qwen/Qwen4-35B-A3B", "Qwen/Qwen3.5-4B"].map(llm)),
  depth: await moshiDepth(),
  codec: await mimi(),
};
writeFileSync(process.argv[2] ?? "weights.json", JSON.stringify(out, null, 2) + "\n");
console.log(JSON.stringify(out, null, 2));
