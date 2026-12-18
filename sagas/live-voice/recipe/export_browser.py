# SPDX-License-Identifier: MIT
"""Export a frozen Inkling fit for the native browser call page."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from reload_adapters import DEPTH_HEADS, read_adapter_directory
from stream_duplex import _build_modules_for_hf


def export_browser(source, out, profile):
    if out.resolve().is_relative_to(source.resolve()):
        raise ValueError("keep the export outside the three-file training directory")
    loaded, _ = read_adapter_directory(source)
    for record in loaded.values():
        if (record["backbone"] != "inkling" or record.get("backbone_mode") != "hf_frozen"
                or record["smoke"] is not False or record.get("inkling_norm_after_sum") is not True
                or (record["train_hidden"], record["train_vocab"]) != (2304, 200058)):
            raise ValueError("expected full-width frozen Inkling trained with embed_norm after summation")
    if loaded["lora.pt"]["rank"] != 0:
        raise ValueError("the browser backbone cannot apply a LoRA delta")
    duplex, _, _ = _build_modules_for_hf(loaded)
    del loaded
    state = duplex.state_dict()
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("nonfinite adapter weights")
    depth = {k: t for k, t in state.items() if k.startswith("depth.")}
    rows = {k: t for k, t in state.items() if k not in depth or k == "depth.embed.weight"}

    def write(name, tensors, metadata=None):
        path = out / name
        save_file(tensors, path, metadata=metadata)
        size = path.stat().st_size
        if size > 512 * 1024**2:
            raise ValueError(f"{name} exceeds the browser's 512 MiB limit")
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        return {"url": name, "bytes": size, "sha256": digest}

    out.mkdir()
    manifest = {
        "profile": profile,
        "mimi": {
            "url": "model.safetensors",
            "bytes": 384649828,
            "sha256": "bac7e85083dcded655d24eaadde7e6eea34c0da1b35fa2d284e641bd2b942a5e",
        },
        "rows": write("native-rows.safetensors", rows),
        "depth": write("depth.safetensors", depth, {"heads": str(DEPTH_HEADS)}),
    }
    (out / "voice-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="trainer output directory")
    parser.add_argument("out", type=Path, help="new directory for the browser files")
    parser.add_argument("--profile", required=True, choices=("16gb-q25-v1", "m5-spec-v1"))
    args = parser.parse_args()
    export_browser(args.source, args.out, args.profile)
