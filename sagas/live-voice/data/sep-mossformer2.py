#!/usr/bin/env python3
# Run the open MossFormer2_SS_16K separator (ClearerVoice-Studio, Apache-2.0) on sep-bench clips, on CPU.
# Writes OUT/<clip>.s1.wav and OUT/<clip>.s2.wav for `bun sep-bench.ts score --est OUT`.
#
# Setup (CPU-only torch, ~1 GB; the 670 MB checkpoint downloads once):
#   uv venv .venv && uv pip install --python .venv/bin/python "torch>=2.6" --index-url https://download.pytorch.org/whl/cpu
#   uv pip install --python .venv/bin/python numpy soundfile einops rotary_embedding_torch torchinfo huggingface_hub
#   # model code: clearvoice/clearvoice/models/mossformer2_ss/ from github.com/modelscope/ClearerVoice-Studio
#   .venv/bin/python sep-mossformer2.py --code DIR_CONTAINING_mossformer2_ss [--bench DIR] [--out DIR] [--threads 4]
#
# The pip package `clearvoice` pins numpy 1.26 (no Python 3.13 wheel), so only its model folder is used.

import argparse, json, os, sys, time
import numpy as np, soundfile as sf, torch

cache = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "live-voice")
ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True, help="directory that contains the mossformer2_ss package")
ap.add_argument("--bench", default=os.path.join(cache, "sep-bench"))
ap.add_argument("--out", default=os.path.join(cache, "sep-mossformer2"))
ap.add_argument("--ckpt", default=None, help="last_best_checkpoint.pt (default: download alibabasglab/MossFormer2_SS_16K)")
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--only", default=None, help="comma-separated conversation ids")
a = ap.parse_args()

sys.path.insert(0, a.code)
from mossformer2_ss.mossformer2 import MossFormer  # noqa: E402

torch.set_num_threads(a.threads)
ckpt = a.ckpt
if ckpt is None:
    from huggingface_hub import hf_hub_download
    ckpt = hf_hub_download(
        "alibabasglab/MossFormer2_SS_16K",
        "last_best_checkpoint.pt",
        revision="407cb030cd66340918ebb6c8cc63b18f8592cdbe",
        local_dir=os.path.join(cache, "models", "MossFormer2_SS_16K"),
    )
# same constructor arguments as ClearerVoice's MossFormer2_SS_16K wrapper and its inference config
model = MossFormer(in_channels=512, out_channels=512, num_blocks=24, kernel_size=16, norm="ln", num_spks=2,
                   skip_around_intra=True, use_global_pos_enc=True, max_length=20000)
state = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)["model"]
model.load_state_dict(state, strict=True)
del state
model.train(False)  # inference mode for dropout/norm layers

meta = json.load(open(os.path.join(a.bench, "clips.json")))
if meta["rate"] != 16000:
    sys.exit(f"bench rate is {meta['rate']} Hz; MossFormer2_SS_16K needs `bun sep-bench.ts build --rate 16000`")
clips = [c for c in meta["clips"] if not a.only or c["conv"] in a.only.split(",")]
os.makedirs(a.out, exist_ok=True)
t0, audio_s = time.time(), 0.0
with torch.inference_mode():
    for i, c in enumerate(clips):
        mix, sr = sf.read(os.path.join(a.bench, "clips", c["id"] + ".mix.wav"), dtype="float32")
        x = torch.from_numpy(mix)[None]
        peak = float(x.abs().max()) or 1.0
        s = model(x / peak)  # list of 2 tensors [1, T]
        for k in range(2):
            y = s[k][0, : len(mix)].numpy()
            y = y / max(1e-9, float(np.abs(y).max())) * min(0.99, peak)  # SI-SDR is scale-invariant; keep the int16 WAV unclipped
            sf.write(os.path.join(a.out, f"{c['id']}.s{k + 1}.wav"), y, sr, subtype="PCM_16")
        audio_s += len(mix) / sr
        if (i + 1) % 20 == 0 or i + 1 == len(clips):
            el = time.time() - t0
            print(f"{i + 1}/{len(clips)} clips, {audio_s:.0f} s audio in {el:.0f} s ({audio_s / el:.2f}x realtime)", file=sys.stderr, flush=True)
