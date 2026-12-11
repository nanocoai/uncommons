# SPDX-License-Identifier: MIT
"""Train duplex heads on one aligned shard and optionally replay text rows."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from duplex_training import DuplexHeads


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
            lambda inputs: model.base_model(inputs_embeds=inputs, use_cache=False).last_hidden_state,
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
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args()
    if args.steps < 1 or args.rows < 1 or args.lora_rank < 0:
        parser.error("steps and rows must be positive and LoRA rank must be nonnegative")
    if not 0 <= args.discrete_steps < args.steps or (args.discrete_steps and args.mode != "hybrid"):
        parser.error("discrete steps must precede the end of hybrid training")
    if args.replay and not args.lora_rank:
        parser.error("text replay requires LoRA so its loss can update the backbone")

    from transformers import AutoModelForCausalLM

    torch.manual_seed(args.seed)
    assistant = "ab".index(args.assistant)
    codes, text, features = read_shard(args.shard, args.targets, assistant,
                                       args.mode != "discrete", args.device)
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=dtype
    ).to(args.device)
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


if __name__ == "__main__":
    main()
