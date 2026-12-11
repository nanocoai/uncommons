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
  const embed = sum(h, (n) => !skip(n) && n.includes("embed_tokens"));
  const lmHead = tied ? embed : sum(h, (n) => !skip(n) && n.includes("lm_head"));
  const body = sum(h, (n) => !skip(n) && !n.includes("embed_tokens") && !n.includes("lm_head"));
  const types: string[] = cfg.layer_types ?? Array(cfg.num_hidden_layers).fill("full_attention");
  return {
    repo,
    total_params: sum(h, () => true),
    skipped_params: sum(h, skip),
    body_params: body, // decoder layers + final norm: streamed once per row
    lm_head_params: lmHead, // streamed once per row (the tied embedding when tied)
    embedding_params: embed,
    tied_embeddings: tied,
    hidden: cfg.hidden_size,
    vocab: cfg.vocab_size,
    full_attention_layers: types.filter((t) => t === "full_attention").length,
    linear_attention_layers: types.filter((t) => t === "linear_attention").length,
    kv_heads: cfg.num_key_value_heads,
    head_dim: cfg.head_dim ?? cfg.hidden_size / cfg.num_attention_heads,
    linear_v_heads: cfg.linear_num_value_heads ?? 0,
    linear_k_dim: cfg.linear_key_head_dim ?? 0,
    linear_v_dim: cfg.linear_value_head_dim ?? 0,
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
  backbones: await Promise.all(["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"].map(llm)),
  depth: await moshiDepth(),
  codec: await mimi(),
};
writeFileSync(process.argv[2] ?? "weights.json", JSON.stringify(out, null, 2) + "\n");
console.log(JSON.stringify(out, null, 2));
