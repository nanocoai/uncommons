# SPDX-License-Identifier: MIT
"""Build the ConvFill v2 browser weights. Python 3.11+, NumPy. No model code is executed."""
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
ADAPTER = "convfill_v2_smollm2_135m_liveh_adapter_fp16.safetensors"
PINS = {
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    ADAPTER: "9175a1392557511970cd8b7e593be59e1adc04312a7b69dce97d09c21eaf4534",
    "convfill_v2_parity_trace.json": "d1f4da76fa5059f617a77389005a4f66109577307376d680be12c58f3019b4e0",
    "convfill_v2_val0_h_f32le.bin": "39db46cc3a8a2d9cae8727d66b2dbd68cf0e4b4481a317d64cce78b5d44f877f",
    "LICENSE.base.txt": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}
NOTICE = f"""SmolLM2-135M-Instruct by Hugging Face, {BASE} at {REV}.
Original model and tokenizer under Apache License 2.0. See LICENSE.base.txt.
Modified for Uncommons. ConvFillBridgeHead v2 from pack_06b86adc7917 by
runpod-pro6000-commoner was folded into all seven projections in each layer.
Base BF16 and adapter FP16 were repacked for WebGPU with FP16 matrices,
FP32 normalizations and gate. The tokenizer is unchanged.
Adapter training credit includes the ConvFill data (CC BY-SA 4.0).
https://convfill.cs.washington.edu/
https://creativecommons.org/licenses/by-sa/4.0/
"""


def verify(root):
    for key, expected in PINS.items():
        with (root / key).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected file hash for {key}")


class Weights:
    """Only called on the two pinned safetensors files. Map one projection at a time."""

    def __init__(self, path):
        self.path = path
        with path.open("rb") as stream:
            n = struct.unpack("<Q", stream.read(8))[0]
            self.meta = json.loads(stream.read(n))
            self.base = stream.tell()
        self.meta.pop("__metadata__", None)

    def take(self, name):
        entry = self.meta.pop(name)
        typ = entry["dtype"]
        start, end = entry["data_offsets"]
        dtype = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}[typ]
        x = np.memmap(self.path, dtype=dtype, offset=self.base + start, mode="r", shape=tuple(entry["shape"]))
        if x.nbytes != end - start:
            raise ValueError(name)
        if typ == "BF16":
            return (np.asarray(x, dtype="<u4") << 16).view("<f4")
        return np.asarray(x, dtype="<f4")


def tensors(data):
    header = {}
    parts = []
    n = 0
    for key, x in data.items():
        x = np.ascontiguousarray(x)
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite {key}")
        size = x.nbytes
        typ = {"<f4": "F32", "<f2": "F16"}[x.dtype.str]
        header[key] = dict(dtype=typ, shape=x.shape, data_offsets=[n, n + size])
        n += size
        parts.append(memoryview(x).cast("B"))
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    return b"".join([struct.pack("<Q", len(h)), h, *parts])


def build(src, dest):
    verify(src)
    dest.mkdir(parents=True, exist_ok=True)
    files = []

    def save(path, role, b):
        if not 0 < len(b) <= 64 * 1024**2:
            raise ValueError(f"Invalid object size for {path}")
        p = dest / path
        digest = hashlib.sha256(b).hexdigest()
        if p.exists():
            with p.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(f"Output exists and differs at {path}")
        else:
            with p.open("xb") as f:
                f.write(b)
        files.append(dict(path=path, role=role, bytes=len(b), sha256=digest))

    base = Weights(src / "model.safetensors")
    adapter = Weights(src / ADAPTER)
    # Input-major packing shares a layout between prefix and single-row kernels.
    def folded(i, k):
        name = f"model.layers.{i}.{k}_proj"
        a = adapter.take("lm." + name + ".lora_A")
        b = adapter.take("lm." + name + ".lora_B")
        # Accumulate the rank-32 correction in double precision, independent of BLAS.
        delta = np.einsum("ik,kj->ij", b, a, dtype="<f8")
        w = base.take(name + ".weight")
        return (w + 2 * delta).T.astype("<f2")

    gate = {k: adapter.take(k) for k in sorted(adapter.meta) if k.startswith("gate_")}
    save("gate.safetensors", "weights_shard", tensors(gate))
    prefix = {"cue": adapter.take("q_bridge")}
    for k in ("h_down", "h_up"):
        prefix[k] = adapter.take(k + ".weight").T.astype("<f2")
        prefix[k + "b"] = adapter.take(k + ".bias")
    for k in ("h_norm", "h_out_ln"):
        prefix[k] = np.stack([adapter.take(k + suffix) for suffix in (".weight", ".bias")])
    save("prefix.safetensors", "weights_shard", tensors(prefix))
    for start in range(0, 30, 8):
        shard = {}
        for i in range(start, min(30, start + 8)):
            for key, projections in (("qkv", ["self_attn." + t for t in "qkv"]), ("o", ["self_attn.o"]),
                                     ("gu", ["mlp.gate", "mlp.up"]), ("d", ["mlp.down"])):
                shard[key + str(i)] = np.concatenate([folded(i, k) for k in projections], axis=1)
            for key, kind in (("a", "input"), ("m", "post_attention")):
                shard[key + str(i)] = base.take(f"model.layers.{i}.{kind}_layernorm.weight")
        save(f"layers-{start}.safetensors", "weights_shard", tensors(shard))

    save("head.safetensors", "weights_shard", tensors({
        "norm": base.take("model.norm.weight"),
        "head": base.take("model.embed_tokens.weight").astype("<f2"),
    }))
    if base.meta or adapter.meta:
        raise ValueError("Unconsumed tensors")
    save("tokenizer.json", "tokenizer", (src / "tokenizer.json").read_bytes())
    for path in ("convfill_v2_parity_trace.json", "convfill_v2_val0_h_f32le.bin", "LICENSE.base.txt"):
        save(path, "other", (src / path).read_bytes())
    save("NOTICE.txt", "other", NOTICE.encode())
    return files


if __name__ == "__main__":
    files = build(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(files, indent=2))
