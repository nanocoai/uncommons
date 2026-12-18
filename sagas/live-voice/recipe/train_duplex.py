# SPDX-License-Identifier: MIT
"""Train duplex heads on one aligned shard and optionally replay text rows."""

import argparse
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from duplex_training import (
    ADAPTER_FILES,
    AUDIO_VOCAB,
    CODEBOOKS,
    ENCODER_DIM,
    FRAME_SAMPLES,
    AudioProjector,
    DuplexHeads,
    FrozenRowInput,
    FrozenStub,
    LoRADelta,
    NativeDuplex,
    audio_projector_params,
    causal_config,
    joint_loss,
    load_emilia_shard,
    load_targets_index,
    output_vocab,
    ple_kwargs,
    require_backbone,
    save_adapters,
    text_logits,
)


def train(model, heads, optimizer, codes, text, assistant, features, replay,
          steps, rows, discrete_steps):
    """Cycle over contiguous windows of a shard in deterministic order."""
    windows = (codes.shape[1] + rows - 1) // rows
    for step in range(steps):
        start = step % windows * rows
        stop = start + rows
        audio = codes[:, start:stop]
        labels = text[:, start:stop]
        # Hybrid training starts with the discrete path and then adds the projector.
        continuous = features[:, start:stop] if features is not None and step >= discrete_steps else None
        optimizer.zero_grad(set_to_none=True)
        predictions = heads(
            lambda inputs, token_ids=None: model.base_model(
                inputs_embeds=inputs, use_cache=False, **ple_kwargs(model.base_model, token_ids)).last_hidden_state,
            audio, labels, assistant, continuous,
        )
        loss = heads.loss(*predictions, audio[:, :, assistant], labels)
        if replay is not None:
            replay_loss = model(input_ids=replay, labels=replay, use_cache=False).loss
            replay_rows = replay.shape[1] - 1
            duplex_rows = audio.shape[1]
            loss = (loss * duplex_rows + replay_loss * replay_rows) / (duplex_rows + replay_rows)
        if not torch.isfinite(loss):
            raise ValueError(f"non-finite loss at step {step + 1}")
        loss.backward()
        optimizer.step()
        print(json.dumps({"step": step + 1, "rows": audio.shape[1], "loss": loss.item()}))


def read_shard(path, targets, assistant, feature_mode, device):
    packed = torch.load(path, weights_only=True, map_location=device)
    codes = packed["codes"]
    if codes.ndim != 3 or codes.shape[1:] != (2, 8) or codes.dtype != torch.long or not codes.numel():
        raise ValueError("codes must be a nonempty int64 tensor of shape [rows, 2, 8]")
    if codes.min() < 0 or codes.max() >= 2048:
        raise ValueError("codec IDs must be in [0, 2048)")
    side = "ab"[assistant]
    with targets.open(encoding="utf-8") as handle:
        records = [row for line in handle if (row := json.loads(line))["conv"] == packed["conv"]
                   and row["first_frame"] == packed["first_frame"]]
    if len(records) != 1 or records[0]["frames"] != codes.shape[0] or records[0]["frame_hz"] != 12.5:
        raise ValueError("expected one matching 12.5 Hz text target shard")
    labels = records[0]["text_targets"][side]
    if len(labels) != codes.shape[0]:
        raise ValueError("text targets and codec rows have different lengths")
    text = torch.tensor([-1 if token is None else token for token in labels], device=device)
    features = packed["features"] if feature_mode else None
    if features is not None and (features.ndim != 3 or features.shape[:2] != codes.shape[:2]):
        raise ValueError("features must have shape [rows, 2, feature_dim]")
    return codes.unsqueeze(0), text.unsqueeze(0), features.unsqueeze(0) if features is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local Qwen3 causal model directory")
    parser.add_argument("shard", type=Path, help="PyTorch file with aligned audio rows")
    parser.add_argument("targets", type=Path, help="JSONL made by text_targets.py")
    parser.add_argument("output", type=Path, help="destination for trainable weights")
    parser.add_argument("--mode", choices=("discrete", "continuous", "hybrid"), default="discrete")
    parser.add_argument("--assistant", choices=("a", "b"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--discrete-steps", type=int, default=0, help="initial discrete-only steps for hybrid")
    parser.add_argument("--lora-rank", type=int, default=0, help="enable attention LoRA on the frozen backbone")
    parser.add_argument("--replay", type=Path, help="JSON array of text token IDs replayed each step")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="float32")
    args = parser.parse_args()
    if args.steps < 1 or args.rows < 1 or args.lora_rank < 0:
        parser.error("steps and rows must be positive and LoRA rank must be nonnegative")
    if not 0 <= args.discrete_steps < args.steps or (args.discrete_steps and args.mode != "hybrid"):
        parser.error("discrete steps must precede the end of hybrid training")
    if args.replay and not args.lora_rank:
        parser.error("text replay requires LoRA so its loss can update the backbone")

    torch.manual_seed(args.seed)
    assistant = "ab".index(args.assistant)
    codes, text, features = read_shard(args.shard, args.targets, assistant,
                                       args.mode != "discrete", args.device)
    model, _hf_config = _load_hf_causal_lm(args.model, device=args.device, dtype=args.dtype)
    dtype = model.get_input_embeddings().weight.dtype
    model.requires_grad_(False)
    if args.lora_rank:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank,
                                                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        model = model.get_base_model()
    heads = DuplexHeads(model.get_input_embeddings(), model.get_output_embeddings(), 2048, 8,
                        args.mode, features.shape[-1] if features is not None else None).to(args.device, dtype)
    if features is not None:
        features = features.to(dtype)
    if text.min() < -1 or text.max() >= heads.text_vocab:
        parser.error("text targets contain IDs outside the model vocabulary")
    trainable = {name: param for name, param in heads.named_parameters() if param.requires_grad}
    shared = {id(param) for param in trainable.values()}
    trainable.update({"backbone." + name: param for name, param in model.named_parameters()
                      if param.requires_grad and id(param) not in shared})
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr)
    replay = None
    if args.replay:
        ids = json.loads(args.replay.read_text(encoding="utf-8"))
        if (not isinstance(ids, list) or len(ids) < 2
                or any(type(token) is not int or not 0 <= token < heads.text_vocab for token in ids)):
            parser.error("text replay requires at least two valid model token IDs")
        replay = torch.tensor([ids], dtype=torch.long, device=args.device)
    train(model, heads, optimizer, codes, text, assistant, features, replay,
          args.steps, args.rows, args.discrete_steps)
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    with TemporaryDirectory(dir=args.output.parent) as temp:
        checkpoint = Path(temp) / "weights.pt"
        torch.save({"weights": {name: param.detach().cpu() for name, param in trainable.items()},
                    "settings": settings}, checkpoint)
        checkpoint.replace(args.output)


PUBLISHED_PROJECTOR_PARAMS = {"inkling": 7_674_368, "qwen4": 6_297_600}
SMOKE_HIDDEN = 64
SMOKE_VOCAB = 48
SMOKE_ROWS = 8
DEPTH_HEADS = 4
STAGES = ("joint", "projector", "adapters", "lora")


SUPPORTED_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def _resolve_train_dtype(dtype_spec):
    """Resolve --dtype ('auto', 'float32', 'bfloat16', or torch.dtype) to torch.dtype or None."""
    if isinstance(dtype_spec, torch.dtype):
        if dtype_spec not in SUPPORTED_DTYPES.values():
            raise ValueError(f"unsupported training dtype {dtype_spec} (use float32 or bfloat16)")
        return dtype_spec
    if dtype_spec is None or dtype_spec == "auto":
        return None
    if dtype_spec not in SUPPORTED_DTYPES:
        raise ValueError(f"dtype must be 'auto' or one of {', '.join(SUPPORTED_DTYPES)}")
    return SUPPORTED_DTYPES[dtype_spec]


def _reject_retired_hf_config(hf_config):
    model_type = str(getattr(hf_config, "model_type", "")).lower()
    if model_type in ("qwen3_5", "qwen3.5", "qwen35") or getattr(hf_config, "full_attention_layers", None) == 8:
        raise ValueError("refusing the retired Qwen3.5 8+24 backbone")


def _load_hf_causal_lm(model_dir, device="cpu", dtype=None):
    """Validate config before loading weights, then load a local HF causal LM without dtype deprecation.

    Under dtype='auto', preserves native bfloat16/float32 checkpoints across transformers 4.x and 5.x,
    and promotes native float16 checkpoints to float32 because unscaled float16 backward through
    frozen RMSNorm layers overflows on zero-initialized duplex adapters.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    resolved = _resolve_train_dtype(dtype)
    hf_config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    _reject_retired_hf_config(hf_config)
    hf_config = causal_config(hf_config)
    dtype_key = "dtype" if hasattr(hf_config, "dtype") else "torch_dtype"
    config_dtype = getattr(hf_config, dtype_key, None)
    if resolved is None and config_dtype in (torch.float16, "float16"):
        load_dtype = torch.float32
    else:
        load_dtype = resolved if resolved is not None else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        config=hf_config,
        local_files_only=True,
        **{dtype_key: load_dtype},
    )
    embed_layer = model.get_input_embeddings()
    if resolved is None and embed_layer is not None and embed_layer.weight.dtype == torch.float16:
        model = model.to(device=device, dtype=torch.float32)
    else:
        model = model.to(device)
    return model, hf_config


class FrozenHFBackbone:
    """Wrap a local frozen Hugging Face causal LM behind the NativeDuplex backbone contract."""

    def __init__(self, model_dir, device="cpu", dtype="float32"):
        model, hf_config = _load_hf_causal_lm(model_dir, device=device, dtype=dtype)
        model.requires_grad_(False)
        model.eval()
        embed_layer = model.get_input_embeddings()
        lm_head = model.get_output_embeddings()
        if embed_layer is None or lm_head is None:
            raise ValueError("Hugging Face causal backbone must expose input embeddings and an output LM head")
        self.model = model
        self.row_input = FrozenRowInput(model)
        self._lm_head = lm_head
        self.vocab = output_vocab(embed_layer, lm_head)
        self.hidden = int(embed_layer.embedding_dim)
        self.dtype = embed_layer.weight.dtype
        self.model_type = str(getattr(hf_config, "model_type", "unknown"))

    def embed(self, token_ids):
        with torch.no_grad():
            return self.row_input.lookup(token_ids)

    def forward_lm(self, hidden):
        return text_logits(self.model, self._lm_head, hidden.to(self.dtype))

    def __call__(self, inputs_embeds, token_ids=None):
        out = self.model.base_model(
            inputs_embeds=self.row_input.prepare(inputs_embeds),
            use_cache=False,
            **ple_kwargs(self.model.base_model, token_ids),
            return_dict=True,
        )
        return out.last_hidden_state.to(torch.float32)


def _resolve_shard_paths(shard_args):
    paths = []
    for raw in shard_args:
        path = Path(raw)
        if path.is_dir():
            found = sorted(p for p in path.iterdir() if p.is_file() and p.suffix == ".pt" and not p.name.startswith("."))
            if not found:
                raise ValueError(f"shard directory {path} contains no .pt files")
            paths.extend(found)
        elif path.is_file():
            paths.append(path)
        else:
            raise ValueError(f"shard path does not exist: {path}")
    if not paths:
        raise ValueError("at least one shard is required")
    return paths


def _shard_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def _load_replay_ids(path, vocab, device):
    ids = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(ids, list) or len(ids) < 2
            or any(type(token) is not int or not 0 <= token < vocab for token in ids)):
        raise ValueError("text replay requires a JSON array of at least two valid token IDs")
    return torch.tensor([ids], dtype=torch.long, device=device)


def _load_init_adapters(init_dir, backbone_name, hidden, vocab):
    from reload_adapters import _count_indexed, read_adapter_directory

    loaded, _ = read_adapter_directory(init_dir)
    lora_file = loaded["lora.pt"]
    if lora_file.get("backbone") != backbone_name:
        raise ValueError(f"init-from backbone {lora_file.get('backbone')!r} does not match {backbone_name!r}")
    if int(lora_file["train_hidden"]) != hidden or int(lora_file["train_vocab"]) != vocab:
        raise ValueError("init-from adapter width or vocab does not match the selected backbone")
    projector = loaded["audio_proj.pt"]["weights"]
    heads = loaded["heads.pt"]["weights"]
    if int(projector["norm.weight"].shape[0]) != ENCODER_DIM or int(heads["blank"].shape[0]) != hidden:
        raise ValueError("init-from adapter tensor shapes do not match the selected backbone")
    depth_dim = int(heads["depth.in_proj.weight"].shape[0])
    depth_layers = _count_indexed(heads, "depth.blocks")
    yield_layers = _count_indexed(heads, "yield_head.layers")
    yield_inner = int(heads["yield_head.proj.weight"].shape[0])
    yield_window = int(heads["yield_head.layers.0.weight"].shape[-1])
    state = {f"projector.{name}": value for name, value in projector.items()}
    state.update(heads)
    saved_rank = int(lora_file["rank"])
    lora_weights = lora_file["weights"]
    if saved_rank == 0:
        if lora_weights:
            raise ValueError("init-from rank 0 LoRA must have empty weights")
    else:
        if int(lora_file["alpha"]) != 2 * saved_rank:
            raise ValueError("init-from LoRA alpha must be twice the rank")
        if tuple(lora_weights["A"].shape) != (saved_rank, hidden) or tuple(lora_weights["B"].shape) != (hidden, saved_rank):
            raise ValueError("init-from LoRA shapes do not match rank and hidden size")
    return {
        "depth_dim": depth_dim,
        "depth_layers": depth_layers,
        "yield_layers": yield_layers,
        "yield_inner": yield_inner,
        "yield_window": yield_window,
        "state": state,
        "inkling_norm_after_sum": lora_file.get("inkling_norm_after_sum", False),
        "lora_rank": saved_rank,
        "lora_weights": lora_weights,
    }


def configure_stage(duplex, lora, stage):
    """Freeze/unfreeze NativeDuplex and LoRADelta parameters for the requested AmphionLive stage."""
    if stage not in STAGES:
        raise ValueError(f"unknown training stage: {stage}")
    duplex.requires_grad_(True)
    if lora is not None:
        lora.requires_grad_(True)
    if stage == "projector":
        duplex.depth.requires_grad_(False)
        duplex.code_up.requires_grad_(False)
        if lora is not None:
            lora.requires_grad_(False)
    elif stage == "adapters":
        if lora is not None:
            lora.requires_grad_(False)
    elif stage == "lora":
        duplex.requires_grad_(False)
        if lora is None:
            raise ValueError("stage 'lora' requires positive LoRA rank")
    params = [param for param in duplex.parameters() if param.requires_grad]
    if lora is not None and lora.A.requires_grad:
        params.extend((lora.A, lora.B))
    if not params:
        raise ValueError(f"stage {stage!r} left no trainable parameters")
    return params


def check_published_projectors():
    """Count both real projector shapes, then drop them. Smoke training stays small."""
    for name, expected in PUBLISHED_PROJECTOR_PARAMS.items():
        config = require_backbone(name)
        formula = audio_projector_params(config["hidden"])
        built = sum(parameter.numel() for parameter in AudioProjector(config["hidden"]).parameters())
        if formula != expected or built != expected:
            raise SystemExit(f"{name} projector is {built} parameters, expected {expected}")
        if config["layout"] in ("8+24", "8-full+24-linear"):
            raise SystemExit(f"{name} is using the retired Qwen3.5 layout")


def write_smoke_shard(directory):
    generator = torch.Generator().manual_seed(0)
    rows = SMOKE_ROWS
    frames = torch.randn(rows, 2, ENCODER_DIM, generator=generator) * 0.01
    shard = directory / "shard.pt"
    targets = directory / "targets.jsonl"
    torch.save({
        "conv": "smoke",
        "first_frame": 0,
        "codes": torch.zeros(rows, 2, CODEBOOKS, dtype=torch.long),
        "frames": frames,
        "samples": torch.zeros(rows, 2, FRAME_SAMPLES),
        "yield": torch.tensor([0.0] * (rows - 1) + [1.0]),
    }, shard)
    text = [1] * rows
    record = {
        "conv": "smoke", "first_frame": 0, "frames": rows, "frame_hz": 12.5,
        "text_targets": {"a": text, "b": text},
    }
    targets.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return shard, targets


def compute_roc_auc(scores, labels):
    """Exact Mann-Whitney ROC-AUC with average-rank tie handling; returns None if one class is absent."""
    pairs = [(float(s), 1 if float(y) > 0.5 else 0) for s, y in zip(scores, labels) if math.isfinite(float(s))]
    pos = sum(y for _, y in pairs)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return None
    pairs.sort(key=lambda item: item[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    return (rank_sum_pos - pos * (pos + 1) * 0.5) / (pos * neg)


def resolve_yield_pos_weight(spec, shard_tensors, max_auto=50.0):
    """Parse --yield-pos-weight ('auto' or positive float)."""
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        val = float(spec)
        if not math.isfinite(val) or val <= 0:
            raise ValueError("--yield-pos-weight must be a positive finite number or 'auto'")
        return val
    text = str(spec).strip().lower()
    if text == "auto":
        pos = 0
        total = 0
        for _f, _c, _t, y in shard_tensors:
            if y is not None:
                pos += int((y > 0.5).sum().item())
                total += int(y.numel())
        if pos <= 0 or pos >= total:
            return 1.0
        return min(float(max_auto), float(total - pos) / float(pos))
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError("--yield-pos-weight must be a positive finite number or 'auto'") from exc
    if not math.isfinite(val) or val <= 0:
        raise ValueError("--yield-pos-weight must be a positive finite number or 'auto'")
    return val


@torch.inference_mode()
def evaluate_duplex(duplex, stub, lora, shards, assistant, rows=None, *,
                    blank_weight=1.0, semantic_weight=1.0):
    """Report held-out losses, including unweighted teacher-forced CE for each Mimi codebook."""
    was_training = duplex.training
    duplex.eval()
    try:
        total_rows = 0
        text_weighted_sum = 0.0
        audio_weighted_sum = 0.0
        nonblank_loss_sum = 0.0
        nonblank_correct = 0
        nonblank_count = 0
        blank_pred_count = 0
        codebook_sums = torch.zeros(CODEBOOKS, dtype=torch.float64, device="cpu")
        active_sums = torch.zeros_like(codebook_sums)
        sampled_rows = active_rows = 0
        cb0_correct = 0
        yield_loss_sum = 0.0
        yield_rows = 0
        yield_scores = []
        yield_targets = []
        yield_pos_prob_sum = 0.0
        yield_pos_count = 0
        yield_neg_prob_sum = 0.0
        yield_neg_count = 0

        def backbone(inputs, token_ids=None, stub=stub, lora=lora):
            hidden = stub(inputs, token_ids)
            if lora is not None:
                hidden = hidden + lora.delta(inputs)
            return hidden

        for shard in shards:
            s_frames, s_codes, s_text, s_yield = shard[:4]
            activity = shard[4] if len(shard) == 5 else None
            n_rows = s_codes.shape[1]
            window = n_rows if rows is None else min(rows, n_rows)
            for start in range(0, n_rows, window):
                stop = start + window
                w_frames = s_frames[:, start:stop]
                w_codes = s_codes[:, start:stop]
                w_text = s_text[:, start:stop]
                w_yield = s_yield[:, start:stop] if s_yield is not None else None
                assistant_codes = w_codes[:, :, assistant]
                cur_rows = w_text.numel()

                text_logits, audio_logits, yield_logit = duplex(
                    backbone, stub, w_frames, w_codes, w_text, assistant
                )
                t_loss, a_loss = joint_loss(
                    text_logits, audio_logits, w_text, assistant_codes, stub.vocab,
                    blank_weight=blank_weight, semantic_weight=semantic_weight,
                )
                total_rows += cur_rows
                audio_weighted_sum += float(a_loss.item()) * cur_rows

                flat_t_logits = text_logits.flatten(0, 1).float()
                flat_t_targets = w_text.masked_fill(w_text < 0, stub.vocab).flatten()
                t_preds = flat_t_logits.argmax(dim=-1)
                blank_pred_count += int((t_preds == stub.vocab).sum().item())
                nb_mask = flat_t_targets != stub.vocab
                nb_n = int(nb_mask.sum().item())
                # Undo joint_loss's per-window normalization before combining windows.
                window_weight = nb_n + blank_weight * (cur_rows - nb_n)
                text_weighted_sum += float(t_loss.item()) * window_weight
                if nb_n > 0:
                    nb_ce = F.cross_entropy(flat_t_logits[nb_mask], flat_t_targets[nb_mask], reduction="sum")
                    nonblank_loss_sum += float(nb_ce.item())
                    nonblank_correct += int((t_preds[nb_mask] == flat_t_targets[nb_mask]).sum().item())
                    nonblank_count += nb_n

                token_ce = F.cross_entropy(
                    audio_logits.reshape(-1, AUDIO_VOCAB).float(), assistant_codes.reshape(-1), reduction="none"
                )
                row_ce = token_ce.reshape(-1, CODEBOOKS)
                codebook_sums += row_ce.sum(0).cpu()
                if activity is not None:
                    mask = activity[:, start:stop].reshape(-1)
                    sampled_rows += mask.numel()
                    active_rows += int(mask.sum())
                    active_sums += row_ce.cpu()[mask].sum(0)
                cb0_correct += int((audio_logits[:, :, 0].argmax(-1) == assistant_codes[:, :, 0]).sum().item())

                if w_yield is not None:
                    y_flat = w_yield.reshape(-1).float()
                    l_flat = yield_logit.reshape(-1).float()
                    yield_loss_sum += float(F.binary_cross_entropy_with_logits(l_flat, y_flat, reduction="sum").item())
                    probs = torch.sigmoid(l_flat)
                    yield_rows += int(y_flat.numel())
                    yield_scores.extend(probs.detach().cpu().tolist())
                    yield_targets.extend(y_flat.detach().cpu().tolist())
                    pos_mask = y_flat > 0.5
                    pos_n = int(pos_mask.sum().item())
                    neg_n = int(y_flat.numel()) - pos_n
                    if pos_n > 0:
                        yield_pos_prob_sum += float(probs[pos_mask].sum().item())
                        yield_pos_count += pos_n
                    if neg_n > 0:
                        yield_neg_prob_sum += float(probs[~pos_mask].sum().item())
                        yield_neg_count += neg_n

        if total_rows == 0:
            raise ValueError("validation shards contained zero rows")
        text_weight = nonblank_count + blank_weight * (total_rows - nonblank_count)
        avg_text = text_weighted_sum / text_weight if text_weight else 0.0
        avg_audio = audio_weighted_sum / total_rows
        codebook_losses = codebook_sums / total_rows
        metrics = {
            "rows": total_rows,
            "loss": round(avg_text + avg_audio, 6),
            "text": round(avg_text, 6),
            "audio": round(avg_audio, 6),
            "nonblank_rows": nonblank_count,
            "nonblank_loss": round(nonblank_loss_sum / nonblank_count, 6) if nonblank_count else None,
            "nonblank_acc": round(nonblank_correct / nonblank_count, 6) if nonblank_count else None,
            "blank_pred_rate": round(blank_pred_count / total_rows, 6),
            "codebook_losses": [round(loss, 6) for loss in codebook_losses.tolist()],
            "cb0_loss": round(codebook_losses[0].item(), 6),
            "cb0_acc": round(cb0_correct / total_rows, 6),
            "cb1_7_loss": round(codebook_losses[1:].mean().item(), 6),
        }
        if sampled_rows:
            metrics["sampled_rows"] = sampled_rows
            metrics["active_rows"] = active_rows
            metrics["active_codebook_losses"] = (
                [round(loss, 6) for loss in (active_sums / active_rows).tolist()] if active_rows else None
            )
        if yield_rows > 0:
            auc = compute_roc_auc(yield_scores, yield_targets)
            metrics["yield_rows"] = yield_rows
            metrics["yield_pos_rows"] = yield_pos_count
            metrics["yield_loss"] = round(yield_loss_sum / yield_rows, 6)
            metrics["yield_auc"] = round(auc, 6) if auc is not None else None
            metrics["yield_pos_mean"] = round(yield_pos_prob_sum / yield_pos_count, 6) if yield_pos_count else None
            metrics["yield_neg_mean"] = round(yield_neg_prob_sum / yield_neg_count, 6) if yield_neg_count else None
        return metrics
    finally:
        if was_training:
            duplex.train()


def compute_step_lr(step, total_steps, base_lr, warmup_steps=0, cosine_min_lr_ratio=1.0):
    """Compute step learning rate with optional linear warmup and cosine decay."""
    if warmup_steps == 0 and cosine_min_lr_ratio == 1.0:
        return float(base_lr)
    if warmup_steps > 0 and step < warmup_steps:
        return float(base_lr) * ((step + 1) / warmup_steps)
    decay_steps = total_steps - warmup_steps
    if decay_steps <= 0:
        return float(base_lr)
    if warmup_steps == 0:
        progress = 0.0 if decay_steps == 1 else step / (decay_steps - 1)
    else:
        progress = (step - warmup_steps + 1) / decay_steps
    progress = min(1.0, max(0.0, progress))
    scale = cosine_min_lr_ratio + 0.5 * (1.0 - cosine_min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
    return float(base_lr) * scale


def _iter_schedule(schedule, *, shuffle=False, seed=0):
    """Yield (shard_index, start, stop) windows either sequentially or per-epoch shuffled."""
    if not shuffle:
        idx = 0
        while True:
            yield schedule[idx % len(schedule)]
            idx += 1
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    while True:
        order = torch.randperm(len(schedule), generator=gen).tolist()
        for idx in order:
            yield schedule[idx]


def _snapshot_adapters(duplex, lora):
    """Deep-copy trainable adapter weights to CPU for best-validation checkpoint restoration."""
    duplex_state = {k: v.detach().cpu().clone() for k, v in duplex.state_dict().items()}
    lora_state = None
    if lora is not None:
        lora_state = (lora.A.detach().cpu().clone(), lora.B.detach().cpu().clone())
    return duplex_state, lora_state


def _restore_adapters(duplex, lora, snapshot):
    """Restore a CPU adapter snapshot into duplex (and optional lora) in-place."""
    duplex_state, lora_state = snapshot
    device = next(duplex.parameters()).device
    duplex.load_state_dict({k: v.to(device) for k, v in duplex_state.items()})
    if lora is not None and lora_state is not None:
        with torch.no_grad():
            lora.A.copy_(lora_state[0].to(device))
            lora.B.copy_(lora_state[1].to(device))


def _clip_native_gradients(params):
    try:
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    except RuntimeError as error:
        if "non-finite" not in str(error):
            raise
        # A finite fp32 gradient can overflow when squared. The failed clip
        # leaves gradients untouched. Rescale together to preserve direction
        # and keep the new norm well above the clipping threshold and epsilon.
        grads = [p.grad for p in params if p.grad is not None]
        peak = torch.stack([g.abs().amax() for g in grads]).amax()
        if not torch.isfinite(peak) or peak <= 1:
            raise
        scale = peak / 1024
        for grad in grads:
            grad.div_(scale)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)


def train_native(duplex, stub, lora, frames, codes, text, assistant, yield_labels, steps, lr,
                 rows=None, replay=None, stage="joint", yield_weight=0.1, shards=None,
                 blank_weight=1.0, semantic_weight=1.0, yield_pos_weight=1.0,
                 shuffle=False, seed=0, grad_accum=1, warmup_steps=0,
                 cosine_min_lr_ratio=1.0, val_shards=None, eval_every=0,
                 save_best=False, val_before=None, eval_out=None):
    if steps < 1:
        raise ValueError("steps must be positive")
    if grad_accum < 1:
        raise ValueError("grad_accum must be positive")
    if warmup_steps < 0 or warmup_steps > steps:
        raise ValueError("warmup_steps must be in [0, steps]")
    if not (0.0 < cosine_min_lr_ratio <= 1.0) or not math.isfinite(cosine_min_lr_ratio):
        raise ValueError("cosine_min_lr_ratio must be in (0, 1]")
    if eval_every < 0:
        raise ValueError("eval_every must be nonnegative")
    if (eval_every > 0 or save_best) and not val_shards:
        raise ValueError("eval_every and save_best require val_shards")
    params = configure_stage(duplex, lora, stage)
    optimizer = torch.optim.AdamW(params, lr=lr)
    losses = []
    shard_list = [(frames, codes, text, yield_labels)] if shards is None else list(shards)
    if not shard_list:
        raise ValueError("expected at least one shard for training")
    schedule = []
    for shard_index, (_f, s_codes, _t, _y) in enumerate(shard_list):
        total_rows = s_codes.shape[1]
        window = total_rows if rows is None else min(rows, total_rows)
        windows = (total_rows + window - 1) // window
        for win_index in range(windows):
            start = win_index * window
            schedule.append((shard_index, start, start + window))

    win_iter = _iter_schedule(schedule, shuffle=shuffle, seed=seed)
    use_lr_schedule = warmup_steps > 0 or cosine_min_lr_ratio < 1.0
    best_step = None
    best_loss = None
    best_metrics = None
    best_snapshot = None
    last_val_step = None
    last_val_metrics = None
    val_history = []
    if val_shards and save_best:
        init_metrics = val_before if val_before is not None else evaluate_duplex(
            duplex, stub, lora, val_shards, assistant, rows=rows,
            blank_weight=blank_weight, semantic_weight=semantic_weight,
        )
        best_step = 0
        best_loss = float(init_metrics["loss"])
        best_metrics = init_metrics
        best_snapshot = _snapshot_adapters(duplex, lora)

    def backbone(inputs, token_ids=None, stub=stub, lora=lora):
        hidden = stub(inputs, token_ids)
        if lora is not None:
            hidden = hidden + lora.delta(inputs)
        return hidden

    for step in range(steps):
        step_lr = compute_step_lr(
            step, steps, lr, warmup_steps=warmup_steps, cosine_min_lr_ratio=cosine_min_lr_ratio,
        )
        if use_lr_schedule:
            for group in optimizer.param_groups:
                group["lr"] = step_lr
        optimizer.zero_grad(set_to_none=True)

        loss_sum = 0.0
        text_sum = 0.0
        audio_sum = 0.0
        replay_sum = 0.0
        replay_count = 0
        yield_sum = 0.0
        yield_count = 0

        for _micro in range(grad_accum):
            shard_index, start, stop = next(win_iter)
            s_frames, s_codes, s_text, s_yield = shard_list[shard_index]
            w_frames = s_frames[:, start:stop]
            w_codes = s_codes[:, start:stop]
            w_text = s_text[:, start:stop]
            w_yield = s_yield[:, start:stop] if s_yield is not None else None
            assistant_codes = w_codes[:, :, assistant]

            text_logits, audio_logits, yield_logit = duplex(
                backbone, stub, w_frames, w_codes, w_text, assistant)
            text_loss, audio_loss = joint_loss(
                text_logits, audio_logits, w_text, assistant_codes, stub.vocab,
                blank_weight=blank_weight, semantic_weight=semantic_weight)
            loss = text_loss + audio_loss
            total = loss
            replay_loss = None
            if replay is not None:
                replay_in = stub.embed(replay[:, :-1])
                replay_hidden = backbone(replay_in, token_ids=replay[:, :-1])
                replay_logits = stub.forward_lm(replay_hidden)
                replay_loss = F.cross_entropy(
                    replay_logits.reshape(-1, stub.vocab).float(),
                    replay[:, 1:].reshape(-1),
                )
                replay_rows = replay.shape[1] - 1
                duplex_rows = w_codes.shape[1]
                total = (loss * duplex_rows + replay_loss * replay_rows) / (duplex_rows + replay_rows)
            yield_loss = None
            if w_yield is not None and yield_weight > 0:
                if yield_pos_weight == 1.0:
                    yield_loss = F.binary_cross_entropy_with_logits(yield_logit, w_yield)
                else:
                    pos_w = w_yield.new_tensor(float(yield_pos_weight))
                    yield_loss = F.binary_cross_entropy_with_logits(yield_logit, w_yield, pos_weight=pos_w)
                total = total + yield_weight * yield_loss
            if not torch.isfinite(total):
                raise ValueError(f"non-finite loss at step {step + 1}")
            scaled = total if grad_accum == 1 else (total / grad_accum)
            scaled.backward()
            loss_sum += loss.item()
            text_sum += text_loss.item()
            audio_sum += audio_loss.item()
            if replay_loss is not None:
                replay_sum += replay_loss.item()
                replay_count += 1
            if yield_loss is not None:
                yield_sum += yield_loss.item()
                yield_count += 1

        _clip_native_gradients(params)
        optimizer.step()
        avg_loss = loss_sum / grad_accum
        losses.append(avg_loss)
        record = {
            "step": step + 1,
            "loss": avg_loss,
            "text": text_sum / grad_accum,
            "audio": audio_sum / grad_accum,
        }
        if use_lr_schedule:
            record["lr"] = round(step_lr, 8)
        if replay_count:
            record["replay"] = replay_sum / replay_count
        if yield_count:
            record["yield"] = yield_sum / yield_count
        print(json.dumps(record))

        step_num = step + 1
        should_eval = bool(val_shards) and (
            (eval_every > 0 and step_num % eval_every == 0)
            or ((eval_every > 0 or save_best) and step_num == steps)
        )
        if should_eval:
            val_m = evaluate_duplex(
                duplex, stub, lora, val_shards, assistant, rows=rows,
                blank_weight=blank_weight, semantic_weight=semantic_weight,
            )
            last_val_step = step_num
            last_val_metrics = val_m
            val_history.append({"val_step": step_num, **val_m})
            print(json.dumps({"val_step": step_num, **val_m}))
            if save_best and float(val_m["loss"]) < best_loss:
                best_step = step_num
                best_loss = float(val_m["loss"])
                best_metrics = val_m
                best_snapshot = _snapshot_adapters(duplex, lora)

    if save_best and best_snapshot is not None:
        _restore_adapters(duplex, lora, best_snapshot)
    if eval_out is not None:
        eval_out["best_val_step"] = best_step
        eval_out["best_val_loss"] = best_loss
        eval_out["best_val_metrics"] = best_metrics
        eval_out["last_val_step"] = last_val_step
        eval_out["last_val_metrics"] = last_val_metrics
        eval_out["val_history"] = val_history
    return losses


def native_main(argv):
    parser = argparse.ArgumentParser(
        description="Train frozen-backbone duplex adapters for Inkling 2 Mini or Qwen 4.")
    parser.add_argument("--backbone", choices=("inkling", "qwen4"), required=True)
    parser.add_argument("--smoke", action="store_true",
                        help="CPU check on a tiny stub. Writes the same three adapter files.")
    parser.add_argument("--model", type=Path,
                        help="local frozen Hugging Face causal backbone directory (disables FrozenStub)")
    parser.add_argument("--shard", type=Path, action="append",
                        help="EmiliaDuplex shard .pt file or directory of .pt shards (repeatable)")
    parser.add_argument("--targets", type=Path, help="JSONL from text_targets.py")
    parser.add_argument("--out", type=Path, required=True, help="directory for the three adapter files")
    parser.add_argument("--init-from", type=Path,
                        help="optional adapter directory (lora.pt, audio_proj.pt, heads.pt) to continue from")
    parser.add_argument("--stage", choices=STAGES, default="joint",
                        help="AmphionLive training stage: joint, projector, adapters, or lora")
    parser.add_argument("--assistant", choices=("a", "b"), default="b")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--replay", type=Path, help="JSON array of text token IDs replayed each step")
    parser.add_argument("--yield-weight", type=float, default=0.1)
    parser.add_argument("--blank-weight", type=float, default=1.0,
                        help="relative loss weight on blank text rows (default 1.0; e.g. 0.15 balances sparse words)")
    parser.add_argument("--semantic-weight", type=float, default=1.0,
                        help="relative loss weight on Mimi semantic codebook 0 vs acoustic 1..7 (default 1.0)")
    parser.add_argument("--yield-pos-weight", default="1.0",
                        help="positive class weight for barge-in yield BCE ('auto' or positive float, default 1.0)")
    parser.add_argument("--val-shard", type=Path, action="append",
                        help="optional held-out validation shard .pt file or directory (repeatable)")
    parser.add_argument("--shuffle", action="store_true",
                        help="deterministically shuffle (shard, window) order each epoch using --seed")
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="micro-windows accumulated per optimizer step (default 1)")
    parser.add_argument("--warmup-steps", type=int, default=0,
                        help="linear LR warmup optimizer steps (default 0)")
    parser.add_argument("--cosine-min-lr-ratio", type=float, default=1.0,
                        help="final cosine-decay LR ratio in (0, 1] (default 1.0 = constant LR)")
    parser.add_argument("--eval-every", type=int, default=0,
                        help="evaluate --val-shard every N optimizer steps (0 = start/end only)")
    parser.add_argument("--save-best", action="store_true",
                        help="restore and save the lowest validation-loss adapter weights (requires --val-shard)")
    parser.add_argument("--depth-dim", type=int)
    parser.add_argument("--depth-layers", type=int)
    parser.add_argument("--yield-inner", type=int)
    parser.add_argument("--yield-window", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="float32")
    args = parser.parse_args(argv)
    config = require_backbone(args.backbone)
    if args.smoke and args.model is not None:
        parser.error("--smoke and --model cannot be combined")
    steps = 20 if args.steps is None and args.smoke else args.steps
    if steps is None or steps < 2 or args.rows < 1 or args.yield_weight < 0:
        parser.error("smoke or an explicit step count needs at least 2 steps; rows must be positive and yield-weight nonnegative")
    if args.blank_weight < 0 or not math.isfinite(args.blank_weight):
        parser.error("--blank-weight must be finite and nonnegative")
    if args.semantic_weight <= 0 or not math.isfinite(args.semantic_weight):
        parser.error("--semantic-weight must be finite and positive")
    if args.grad_accum < 1:
        parser.error("--grad-accum must be positive")
    if args.warmup_steps < 0 or args.warmup_steps > steps:
        parser.error("--warmup-steps must be between 0 and --steps")
    if not (0.0 < args.cosine_min_lr_ratio <= 1.0) or not math.isfinite(args.cosine_min_lr_ratio):
        parser.error("--cosine-min-lr-ratio must be finite and in (0, 1]")
    if args.eval_every < 0:
        parser.error("--eval-every must be nonnegative")
    if args.lora_rank is not None and args.lora_rank < 0:
        parser.error("LoRA rank must be nonnegative")
    if args.out.exists() and not args.out.is_dir():
        parser.error("output must be a directory")
    if not args.smoke and (not args.shard or args.targets is None):
        parser.error("a shard and text targets are required unless --smoke is set")
    if args.smoke and args.val_shard:
        parser.error("--val-shard cannot be combined with --smoke")
    if args.eval_every > 0 and not args.val_shard:
        parser.error("--eval-every requires --val-shard")
    if args.save_best and not args.val_shard:
        parser.error("--save-best requires --val-shard")

    check_published_projectors()
    torch.manual_seed(args.seed)
    assistant = "ab".index(args.assistant)
    resolved_dtype = "float32" if args.dtype == "auto" else args.dtype
    val_tensors = []

    if args.smoke:
        with TemporaryDirectory(prefix="duplex-smoke-") as temp:
            shard, targets = write_smoke_shard(Path(temp))
            shard_tensors = [load_emilia_shard(shard, targets, assistant, ENCODER_DIM, args.device)]
        hidden, vocab = SMOKE_HIDDEN, SMOKE_VOCAB
        base = FrozenStub(hidden, vocab, identity_text=True).to(args.device)
        backbone_mode = "stub"
        forward_desc = "one frozen stub step; published schedule is not loaded"
        default_depth_dim, default_depth_layers, default_yield_inner, default_yield_layers, default_yield_window = 32, 1, 32, 2, 8
    else:
        try:
            shard_paths = _resolve_shard_paths(args.shard)
            val_paths = _resolve_shard_paths(args.val_shard) if args.val_shard else []
            if val_paths:
                training_files = {_shard_identity(path) for path in shard_paths}
                for path in val_paths:
                    if _shard_identity(path) in training_files:
                        raise ValueError(f"validation shard {path} is also used for training")
            targets_index = load_targets_index(args.targets)
            training_calls = set()
            shard_tensors = []
            for path in shard_paths:
                conv, shard = load_emilia_shard(path, args.targets, assistant, ENCODER_DIM, args.device,
                                                 targets_index=targets_index, with_conversation=True)
                training_calls.add(conv)
                shard_tensors.append(shard)
            for path in val_paths:
                conv, shard = load_emilia_shard(path, args.targets, assistant, ENCODER_DIM, args.device,
                                                 targets_index=targets_index, with_activity=True,
                                                 with_conversation=True)
                if conv in training_calls:
                    raise ValueError(f"validation conversation {conv!r} is also used for training: {path}")
                val_tensors.append(shard)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if args.model is not None:
            try:
                base = FrozenHFBackbone(args.model, device=args.device, dtype=args.dtype)
            except (OSError, ValueError) as error:
                parser.error(str(error))
            if base.row_input.norm_after_sum and args.backbone != "inkling":
                parser.error("an Inkling checkpoint requires --backbone inkling")
            hidden, vocab = base.hidden, base.vocab
            resolved_dtype = str(base.dtype).replace("torch.", "")
            backbone_mode = "hf_frozen"
            forward_desc = f"frozen Hugging Face causal backbone ({base.model_type}, {resolved_dtype})"
        else:
            hidden = config["hidden"]
            highest = max(int(s[2].max().item()) for s in (*shard_tensors, *val_tensors))
            vocab = max(2, highest + 1)
            if vocab * hidden * 4 > 64 * 1024 * 1024:
                parser.error("text ids need a real backbone checkpoint; pass --model <hf-dir> or use --smoke")
            base = FrozenStub(hidden, vocab, identity_text=False).to(args.device)
            backbone_mode = "stub"
            forward_desc = "one frozen stub step; published schedule is not loaded"
        default_depth_dim, default_depth_layers, default_yield_inner, default_yield_layers, default_yield_window = 128, 2, 256, 2, 38

    for _f, _c, s_text, *_ in (*shard_tensors, *val_tensors):
        if int(s_text.min()) < -1 or int(s_text.max()) >= vocab:
            parser.error("text targets contain IDs outside the frozen text table")

    try:
        yield_pos_weight = resolve_yield_pos_weight(args.yield_pos_weight, shard_tensors)
    except ValueError as error:
        parser.error(str(error))

    init_info = None
    if args.init_from is not None:
        try:
            init_info = _load_init_adapters(args.init_from, args.backbone, hidden, vocab)
        except (OSError, ValueError) as error:
            parser.error(str(error))

    def _pick_dim(cli_val, init_key, default_val, label):
        if init_info is not None:
            saved_val = init_info[init_key]
            if cli_val is not None and cli_val != saved_val:
                parser.error(f"--{label} {cli_val} does not match --init-from ({saved_val})")
            return saved_val
        val = default_val if cli_val is None else cli_val
        if val < 1:
            parser.error(f"--{label} must be positive")
        return val

    depth_dim = _pick_dim(args.depth_dim, "depth_dim", default_depth_dim, "depth-dim")
    depth_layers = _pick_dim(args.depth_layers, "depth_layers", default_depth_layers, "depth-layers")
    yield_inner = _pick_dim(args.yield_inner, "yield_inner", default_yield_inner, "yield-inner")
    yield_window = _pick_dim(args.yield_window, "yield_window", default_yield_window, "yield-window")
    yield_layers = init_info["yield_layers"] if init_info is not None else default_yield_layers
    if depth_dim % DEPTH_HEADS:
        parser.error(f"--depth-dim ({depth_dim}) must be divisible by {DEPTH_HEADS}")

    if init_info is not None and init_info["lora_rank"] > 0:
        if args.lora_rank is not None and args.lora_rank != init_info["lora_rank"]:
            parser.error(f"--lora-rank {args.lora_rank} does not match --init-from ({init_info['lora_rank']})")
        rank = init_info["lora_rank"]
    elif args.lora_rank is None:
        rank = 4 if args.smoke else 0
    else:
        rank = args.lora_rank

    if args.stage == "lora" and rank == 0:
        parser.error("--stage lora requires --lora-rank > 0 (or an --init-from checkpoint with rank > 0)")

    replay = None
    if args.replay is not None:
        if rank == 0 or args.stage not in ("joint", "lora"):
            parser.error("text replay requires trainable LoRA (--lora-rank > 0 with --stage joint or lora)")
        try:
            replay = _load_replay_ids(args.replay, vocab, args.device)
        except (OSError, ValueError) as error:
            parser.error(str(error))

    lr = (1e-2 if args.smoke else 1e-4) if args.lr is None else args.lr
    if lr <= 0:
        parser.error("--lr must be positive")

    duplex = NativeDuplex(hidden, ENCODER_DIM, depth_dim, depth_layers, DEPTH_HEADS,
                          yield_inner, yield_layers, yield_window).to(args.device)
    if init_info is not None:
        duplex.load_state_dict(init_info["state"])
        if init_info["inkling_norm_after_sum"] and args.model is None:
            parser.error("this adapter requires a frozen Inkling checkpoint")
        if args.model is not None:
            base.row_input = FrozenRowInput(base.model, init_info["inkling_norm_after_sum"])
    elif args.model is not None and base.row_input.norm_after_sum:
        # A zero row can overflow the frozen loop's backward pass even with
        # finite forward losses. Start blank at the scale of a raw text token.
        token = 1 if base.row_input.layer.padding_idx == 0 else 0
        with torch.no_grad():
            duplex.blank.copy_(base.embed(torch.tensor([token], device=args.device))[0])
    lora = LoRADelta(hidden, rank).to(args.device) if rank else None
    if lora is not None and init_info is not None and init_info["lora_rank"] > 0:
        with torch.no_grad():
            lora.A.copy_(init_info["lora_weights"]["A"].to(args.device))
            lora.B.copy_(init_info["lora_weights"]["B"].to(args.device))

    val_before = None
    if val_tensors:
        val_before = evaluate_duplex(
            duplex, base, lora, val_tensors, assistant, rows=args.rows,
            blank_weight=args.blank_weight, semantic_weight=args.semantic_weight,
        )

    first_frames, first_codes, first_text, first_yield = shard_tensors[0]
    eval_info = {}
    losses = train_native(
        duplex, base, lora, first_frames, first_codes, first_text, assistant, first_yield,
        steps, lr, args.rows, replay=replay, stage=args.stage, yield_weight=args.yield_weight,
        shards=shard_tensors,
        blank_weight=args.blank_weight,
        semantic_weight=args.semantic_weight,
        yield_pos_weight=yield_pos_weight,
        shuffle=args.shuffle,
        seed=args.seed,
        grad_accum=args.grad_accum,
        warmup_steps=args.warmup_steps,
        cosine_min_lr_ratio=args.cosine_min_lr_ratio,
        val_shards=val_tensors,
        eval_every=args.eval_every,
        save_best=args.save_best,
        val_before=val_before,
        eval_out=eval_info,
    )
    val_after = None
    if val_tensors:
        if args.save_best and eval_info.get("best_val_metrics") is not None:
            val_after = eval_info["best_val_metrics"]
        elif eval_info.get("last_val_step") == steps and eval_info.get("last_val_metrics") is not None:
            val_after = eval_info["last_val_metrics"]
        else:
            val_after = evaluate_duplex(
                duplex, base, lora, val_tensors, assistant, rows=args.rows,
                blank_weight=args.blank_weight, semantic_weight=args.semantic_weight,
            )
    if args.smoke and not losses[-1] < losses[0] - 1e-4:
        raise SystemExit(f"smoke loss did not fall: {losses[0]:.6f} -> {losses[-1]:.6f}")
    meta = {
        "format": "uncommons-duplex-adapter-v1",
        "backbone": args.backbone,
        "backbone_mode": backbone_mode,
        "layout": config["layout"],
        "schedule": config["schedule"],
        "published_hidden": config["hidden"],
        "published_vocab": config["vocab"],
        "train_hidden": hidden,
        "train_vocab": vocab,
        "smoke": bool(args.smoke),
        "stage": args.stage,
        "dtype": resolved_dtype,
        "replay_tokens": int(replay.shape[1]) if replay is not None else 0,
        "forward": forward_desc,
        "encoder_dim": ENCODER_DIM,
        "frame_samples": FRAME_SAMPLES,
        "sample_rate": 16000,
        "mimi_samples": 1920,
        "mimi_rate": 24000,
        "codebooks": CODEBOOKS,
        "audio_vocab": AUDIO_VOCAB,
        "published_depth_dim": 1024,
        "published_depth_layers": 6,
        "depth_dim": depth_dim,
        "depth_layers": depth_layers,
        "yield_window": yield_window,
        "published_yield_window": 38,
    }
    if args.model is not None and base.row_input.norm_after_sum:
        meta["inkling_norm_after_sum"] = True
    sizes = save_adapters(args.out, duplex, lora, meta)
    if any(not (args.out / name).is_file() for name in ADAPTER_FILES):
        raise SystemExit("adapter directory is missing one of the three files")
    if (args.out / "bridge.pt").exists() or (args.out / "weights.pt").exists():
        raise SystemExit("trainer wrote a file outside lora.pt, audio_proj.pt, and heads.pt")
    for name in ADAPTER_FILES:
        loaded = torch.load(args.out / name, weights_only=True, map_location="cpu")
        if loaded.get("backbone") != args.backbone or loaded.get("published_hidden") != config["hidden"]:
            raise SystemExit(f"{name} is missing the published backbone record")
        if "weights" not in loaded:
            raise SystemExit(f"{name} has no weights")
    lora_file = torch.load(args.out / "lora.pt", weights_only=True, map_location="cpu")
    if rank and (lora_file["weights"]["A"].shape[0] != rank or lora_file["weights"]["B"].shape[1] != rank):
        raise SystemExit("lora.pt rank does not match A and B")
    summary = {
        "ok": True,
        "backbone": args.backbone,
        "backbone_mode": backbone_mode,
        "layout": config["layout"],
        "stage": args.stage,
        "dtype": resolved_dtype,
        "shards": len(shard_tensors),
        "replay_tokens": int(replay.shape[1]) if replay is not None else 0,
        "blank_weight": args.blank_weight,
        "semantic_weight": args.semantic_weight,
        "yield_pos_weight": round(yield_pos_weight, 4),
        "shuffle": bool(args.shuffle),
        "grad_accum": args.grad_accum,
        "warmup_steps": args.warmup_steps,
        "cosine_min_lr_ratio": args.cosine_min_lr_ratio,
        "published_hidden": config["hidden"],
        "train_hidden": hidden,
        "train_vocab": vocab,
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "bytes": sizes,
    }
    if val_tensors:
        summary["val_shards"] = len(val_tensors)
        summary["val_before"] = val_before
        summary["val_after"] = val_after
        if args.save_best:
            summary["best_val_step"] = eval_info.get("best_val_step")
            summary["best_val_loss"] = eval_info.get("best_val_loss")
            if eval_info.get("last_val_metrics") is not None:
                summary["val_final"] = eval_info["last_val_metrics"]
    print(json.dumps(summary))


if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1].startswith("-"):
        native_main(sys.argv[1:])
    else:
        main()
