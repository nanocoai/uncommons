# SPDX-License-Identifier: MIT
"""Reload lora.pt, audio_proj.pt, and heads.pt and run one synthetic row.

The directory may contain only those three files. This does not load base
weights, read WAV audio, or time a row.
"""

import json
import sys
from pathlib import Path

import torch


def _training():
    """Import the native trainer. Older trees do not define these adapter modules."""
    try:
        import duplex_training as training
    except ImportError as error:
        raise RuntimeError("native duplex trainer is not available") from error
    required = (
        "ADAPTER_FILES", "AUDIO_VOCAB", "CODEBOOKS", "ENCODER_DIM", "FRAME_SAMPLES",
        "FrozenStub", "LoRADelta", "MIMI_SAMPLES", "NativeDuplex", "require_backbone",
    )
    missing = [name for name in required if not hasattr(training, name)]
    if missing:
        raise RuntimeError("native duplex trainer is not available: " + ", ".join(missing))
    return training

DEPTH_HEADS = 4
TEXT_TABLE_BYTES = 64 * 1024 * 1024
REJECTED = ("bridge.pt", "dots.tts", "qwen3-tts", "userchannelfusion")


def _meta(payload):
    return {key: value for key, value in payload.items() if key != "weights"}


def _reject_metadata(name, payload):
    blob = json.dumps(_meta(payload)).lower()
    for bad in REJECTED:
        if bad in blob:
            raise ValueError(f"{name} names a rejected module")
    for key in payload.get("weights", {}):
        lowered = str(key).lower().replace("-", "_")
        if any(token in lowered for token in ("bridge", "dots", "talker", "qwen3_tts", "fusion")):
            raise ValueError(f"{name} weight {key} is not an adapter")


def list_adapter_files(directory):
    """Return the three adapter paths. Anything else is an error."""
    training = _training()
    path = Path(directory)
    if not path.is_dir():
        raise ValueError("adapter path must be a directory")
    names = sorted(entry.name for entry in path.iterdir() if not entry.name.startswith("."))
    if names != sorted(training.ADAPTER_FILES):
        raise ValueError("directory must contain only lora.pt, audio_proj.pt, and heads.pt")
    return {name: path / name for name in training.ADAPTER_FILES}


def read_adapter_directory(directory):
    """Load the three files and check that they describe one backbone."""
    paths = list_adapter_files(directory)
    loaded = {}
    for name, path in paths.items():
        payload = torch.load(path, weights_only=True, map_location="cpu")
        if not isinstance(payload, dict) or not isinstance(payload.get("weights"), dict):
            raise ValueError(f"{name} has no weights")
        if payload.get("format") != "uncommons-duplex-adapter-v1":
            raise ValueError(f"{name} is not an uncommons duplex adapter")
        _reject_metadata(name, payload)
        loaded[name] = payload
    backbone = loaded["lora.pt"].get("backbone")
    config = _training().require_backbone(backbone)
    norm_after_sum = loaded["lora.pt"].get("inkling_norm_after_sum", False)
    if not isinstance(norm_after_sum, bool) or (norm_after_sum and backbone != "inkling"):
        raise ValueError("invalid inkling_norm_after_sum in adapter metadata")
    shared = ("backbone", "layout", "published_hidden", "train_hidden", "train_vocab", "smoke")
    for name, payload in loaded.items():
        if payload.get("inkling_norm_after_sum", False) is not norm_after_sum:
            raise ValueError(f"{name} does not match lora.pt on inkling_norm_after_sum")
        for key in shared:
            if payload.get(key) != loaded["lora.pt"].get(key):
                raise ValueError(f"{name} does not match lora.pt on {key}")
        if payload.get("published_hidden") != config["hidden"]:
            raise ValueError(f"{name} published hidden does not match {backbone}")
        if payload.get("layout") != config["layout"]:
            raise ValueError(f"{name} layout does not match {backbone}")
    return loaded, config


def _count_indexed(weights, prefix):
    indexes = set()
    marker = prefix + "."
    for key in weights:
        if not key.startswith(marker):
            continue
        index = key[len(marker):].split(".", 1)[0]
        if index.isdigit():
            indexes.add(int(index))
    if not indexes or indexes != set(range(len(indexes))):
        raise ValueError(f"{prefix} weights are not a dense stack")
    return len(indexes)


def build_modules(loaded):
    """Rebuild the projector, heads, and LoRA. Do not allocate the published text table."""
    training = _training()
    projector = loaded["audio_proj.pt"]["weights"]
    heads = loaded["heads.pt"]["weights"]
    lora_file = loaded["lora.pt"]
    hidden = int(heads["blank"].shape[0])
    encoder_dim = int(projector["norm.weight"].shape[0])
    train_hidden = int(loaded["lora.pt"]["train_hidden"])
    train_vocab = int(loaded["lora.pt"]["train_vocab"])
    if hidden != train_hidden or encoder_dim != training.ENCODER_DIM:
        raise ValueError("saved widths do not match the adapter record")
    if train_vocab < 2 or train_vocab * hidden * 4 > TEXT_TABLE_BYTES:
        raise ValueError("refusing to allocate the published text table")
    depth_dim = int(heads["depth.in_proj.weight"].shape[0])
    if depth_dim % DEPTH_HEADS:
        raise ValueError("saved depth width is not divisible by 4 heads")
    if tuple(heads["depth.in_proj.weight"].shape) != (depth_dim, hidden):
        raise ValueError("depth input projection does not match the trained width")
    depth_layers = _count_indexed(heads, "depth.blocks")
    yield_layers = _count_indexed(heads, "yield_head.layers")
    yield_inner = int(heads["yield_head.proj.weight"].shape[0])
    yield_window = int(heads["yield_head.layers.0.weight"].shape[-1])
    if yield_window < 1:
        raise ValueError("yield window must cover the current row")
    duplex = training.NativeDuplex(
        hidden, encoder_dim, depth_dim, depth_layers, DEPTH_HEADS,
        yield_inner, yield_layers, yield_window,
    )
    state = {f"projector.{name}": value for name, value in projector.items()}
    state.update(heads)
    duplex.load_state_dict(state)
    rank = int(lora_file["rank"])
    weights = lora_file["weights"]
    if rank == 0:
        if weights:
            raise ValueError("rank 0 LoRA must have empty weights")
        lora = None
    else:
        if int(lora_file["alpha"]) != 2 * rank:
            raise ValueError("LoRA alpha must be twice the rank")
        if tuple(weights["A"].shape) != (rank, hidden) or tuple(weights["B"].shape) != (hidden, rank):
            raise ValueError("LoRA shapes do not match the rank and hidden size")
        lora = training.LoRADelta(hidden, rank)
        with torch.no_grad():
            lora.A.copy_(weights["A"])
            lora.B.copy_(weights["B"])
    return duplex, lora, train_vocab


def synthetic_row(duplex, lora, vocab, rows, assistant=1):
    """One frozen-stub row on zeros. Not a recording and not a timed benchmark."""
    if rows < 1:
        raise ValueError("a synthetic row needs at least one frame")
    training = _training()
    stub = training.FrozenStub(duplex.hidden, vocab, identity_text=True)
    frames = torch.zeros(1, rows, 2, training.ENCODER_DIM)
    codes = torch.zeros(1, rows, 2, training.CODEBOOKS, dtype=torch.long)
    text = torch.full((1, rows), -1, dtype=torch.long)

    def backbone(inputs, token_ids=None, stub=stub, lora=lora):
        hidden = stub(inputs, token_ids)
        if lora is not None:
            hidden = hidden + lora.delta(inputs)
        return hidden

    duplex.eval()
    with torch.no_grad():
        text_logits, audio_logits, yield_logit = duplex(backbone, stub, frames, codes, text, assistant)
    if not all(torch.isfinite(value).all() for value in (text_logits, audio_logits, yield_logit)):
        raise ValueError("synthetic row produced a non-finite value")
    expected_text = (1, rows, vocab + 1)
    expected_audio = (1, rows, training.CODEBOOKS, training.AUDIO_VOCAB)
    expected_yield = (1, rows)
    if tuple(text_logits.shape) != expected_text or tuple(audio_logits.shape) != expected_audio:
        raise ValueError("synthetic row returned unexpected logit shapes")
    if tuple(yield_logit.shape) != expected_yield:
        raise ValueError("synthetic row returned an unexpected yield shape")
    return {
        "text": list(text_logits.shape),
        "audio": list(audio_logits.shape),
        "yield": list(yield_logit.shape),
        "finite": True,
    }


def reload_directory(directory, rows=2):
    loaded, config = read_adapter_directory(directory)
    record = loaded["lora.pt"]
    training = _training()
    if int(record.get("frame_samples", 0)) != training.FRAME_SAMPLES or int(record.get("mimi_samples", 0)) != training.MIMI_SAMPLES:
        raise ValueError("adapter record does not use 1280 encoder samples and 1920 Mimi samples")
    duplex, lora, vocab = build_modules(loaded)
    shapes = synthetic_row(duplex, lora, vocab, rows)
    return {
        "ok": True,
        "backbone": record["backbone"],
        "layout": config["layout"],
        "published_hidden": config["hidden"],
        "train_hidden": int(record["train_hidden"]),
        "files": list(training.ADAPTER_FILES),
        "audio_in": "synthetic encoder frames, not WAV",
        "audio_out": "codec logits only",
        **shapes,
    }


def main(argv):
    if len(argv) != 1 and not (len(argv) == 3 and argv[1] == "--rows"):
        raise SystemExit("usage: reload_adapters.py <adapter-dir> [--rows N]")
    directory = argv[0]
    rows = 2
    if len(argv) == 3:
        rows = int(argv[2])
    print(json.dumps(reload_directory(directory, rows)))


if __name__ == "__main__":
    main(sys.argv[1:])
