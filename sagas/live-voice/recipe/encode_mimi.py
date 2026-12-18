# SPDX-License-Identifier: MIT
"""Encode one stereo WAV shard into Mimi rows for train_duplex.py.

The output contains the shard key, eight codes per speaker and row, and the
continuous features immediately before quantization. Each shard starts with
fresh encoder context.
"""

import argparse
from array import array
import inspect
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import wave
import zipfile

import torch

RATE = 24000
SAMPLES_PER_ROW = 1920
FRAME_RATE_16K = 16000
FRAME_SAMPLES_16K = 1280
CODEBOOKS = 8
CODEBOOK_SIZE = 2048
ENCODER_DIM = 1024
MIMI_FEATURE_DIM = 512
ROWS_PER_CHUNK = 64
FRAMES_SOURCE_MIMI_DELTA = "mimi_causal_512_plus_delta"


def resample_24k_to_16k(audio):
    """Strictly causal 3:2 block decimation from [2, 1, rows * 1920] (24 kHz) to [rows, 2, 1280] (16 kHz)."""
    if audio.ndim != 3 or audio.shape[:2] != (2, 1) or audio.shape[2] == 0 or audio.shape[2] % SAMPLES_PER_ROW:
        raise ValueError("expected stereo audio of shape [2, 1, rows * 1920]")
    rows = audio.shape[2] // SAMPLES_PER_ROW
    # 1,920 samples = 640 3-sample cells; 1,280 samples = 640 2-sample cells (t=0 and t=1.5 inside each cell).
    cells = audio[:, 0, :].reshape(2, rows, FRAME_SAMPLES_16K // 2, 3).float()
    y0 = cells[..., 0]
    y1 = 0.5 * (cells[..., 1] + cells[..., 2])
    out = torch.stack((y0, y1), dim=-1).reshape(2, rows, FRAME_SAMPLES_16K)
    return out.permute(1, 0, 2).contiguous()


def build_causal_frames(features):
    """Build strictly causal 1024-d frames [rows, 2, 1024] from Mimi 512-d features and their causal first difference."""
    if features.ndim != 3 or features.shape[1:] != (2, MIMI_FEATURE_DIM) or not features.numel():
        raise ValueError(f"expected nonempty Mimi features of shape [rows, 2, {MIMI_FEATURE_DIM}]")
    feats = features.float()
    delta = torch.zeros_like(feats)
    if feats.shape[0] > 1:
        delta[1:] = feats[1:] - feats[:-1]
    frames = torch.cat((feats, delta), dim=-1).contiguous()
    if frames.shape[-1] != ENCODER_DIM or not torch.isfinite(frames).all():
        raise ValueError("failed to construct finite 1024-d causal frames")
    return frames


def build_yield_labels(metadata, rows, assistant):
    """Derive strictly causal barge-in yield labels [rows] from shard VAD strings when present."""
    if assistant not in ("a", "b"):
        raise ValueError("assistant must be 'a' or 'b'")
    vad = metadata.get("vad")
    if vad is None:
        return None
    if not isinstance(vad, dict) or "a" not in vad or "b" not in vad:
        raise ValueError("metadata vad must provide both 'a' and 'b' activity strings")
    caller = "b" if assistant == "a" else "a"
    asst_vad = vad[assistant]
    caller_vad = vad[caller]
    if (not isinstance(asst_vad, str) or not isinstance(caller_vad, str)
            or len(asst_vad) != rows or len(caller_vad) != rows
            or any(ch not in ("0", "1") for ch in asst_vad)
            or any(ch not in ("0", "1") for ch in caller_vad)):
        raise ValueError("metadata vad strings must be '0'/'1' strings matching shard rows")
    labels = [
        1.0 if (caller_vad[i] == "1" and (asst_vad[i] == "1" or (i > 0 and asst_vad[i - 1] == "1"))) else 0.0
        for i in range(rows)
    ]
    return torch.tensor(labels, dtype=torch.float32)


def read_audio(path, rows):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (2, 2, RATE):
            raise ValueError("expected 24 kHz stereo PCM16 audio")
        if wav.getnframes() != rows * SAMPLES_PER_ROW:
            raise ValueError("WAV sample count does not match the shard rows")
        pcm = array("h")
        pcm.frombytes(wav.readframes(wav.getnframes()))
    if len(pcm) != rows * SAMPLES_PER_ROW * 2:
        raise ValueError("truncated WAV samples")
    # Treat speakers as separate mono examples, never as one mixed waveform.
    samples = torch.frombuffer(pcm, dtype=torch.int16).reshape(-1, 2)
    return samples.T.unsqueeze(1).contiguous().float() / 32768


@torch.inference_mode()
def encode_rows(model, audio):
    config = model.config
    if (config.sampling_rate != RATE or config.frame_rate != RATE / SAMPLES_PER_ROW
            or config.audio_channels != 1 or config.codebook_size != CODEBOOK_SIZE
            or not config.use_causal_conv or config.pad_mode != "constant"):
        raise ValueError("expected a causal mono Mimi checkpoint with 12.5 Hz, 2048-entry codebooks")
    captures = []
    cache_name = "encoder_cache" if "encoder_cache" in inspect.signature(model.encode).parameters else "encoder_past_key_values"

    def capture(_module, _inputs, output):
        captures.append(output)

    # In the Hugging Face Mimi encoder, downsampling feeds quantization directly.
    codes = []
    features = []
    key_values = padding = None
    downsample = model.encoder.downsample if hasattr(model, "encoder") and hasattr(model.encoder, "downsample") else model.downsample
    with downsample.register_forward_hook(capture):
        for chunk in audio.split(ROWS_PER_CHUNK * SAMPLES_PER_ROW, dim=-1):
            result = model.encode(chunk, num_quantizers=CODEBOOKS,
                                  **{cache_name: key_values}, padding_cache=padding,
                                  use_streaming=True, return_dict=True)
            key_values, padding = getattr(result, cache_name), result.padding_cache
            rows = chunk.shape[-1] // SAMPLES_PER_ROW
            block_codes = result.audio_codes.permute(2, 0, 1)
            if (key_values is None or padding is None or len(captures) != 1
                    or block_codes.shape != (rows, 2, CODEBOOKS)):
                raise ValueError("Mimi returned unexpected codebook rows or encoder state")
            block_features = captures.pop().permute(2, 0, 1)
            if block_features.shape[:2] != (rows, 2):
                raise ValueError("Mimi features and codebook rows are misaligned")
            codes.append(block_codes)
            features.append(block_features)
    return torch.cat(codes), torch.cat(features)


def _is_valid_encoded_shard(path, metadata, *, native_shard=False, assistant="b"):
    """Return True if an existing .pt shard matches metadata (and native fields when requested)."""
    if not path.is_file():
        return False
    try:
        packed = torch.load(path, weights_only=True, map_location="cpu")
    except (OSError, RuntimeError, ValueError, EOFError, IndexError, pickle.UnpicklingError, zipfile.BadZipFile):
        return False
    if not isinstance(packed, dict):
        return False
    rows = metadata["frames"]
    codes = packed.get("codes")
    features = packed.get("features")
    if (
        packed.get("conv") != metadata["conv"]
        or packed.get("first_frame") != metadata["first_frame"]
        or not isinstance(codes, torch.Tensor)
        or codes.dtype != torch.long
        or tuple(codes.shape) != (rows, 2, CODEBOOKS)
        or int(codes.min()) < 0 or int(codes.max()) >= CODEBOOK_SIZE
        or not isinstance(features, torch.Tensor)
        or not features.dtype.is_floating_point
        or tuple(features.shape) != (rows, 2, MIMI_FEATURE_DIM)
    ):
        return False
    if native_shard:
        frames = packed.get("frames")
        samples = packed.get("samples")
        if (
            not isinstance(frames, torch.Tensor)
            or not frames.dtype.is_floating_point
            or tuple(frames.shape) != (rows, 2, ENCODER_DIM)
            or not isinstance(samples, torch.Tensor)
            or not samples.dtype.is_floating_point
            or tuple(samples.shape) != (rows, 2, FRAME_SAMPLES_16K)
            or packed.get("frames_source") != FRAMES_SOURCE_MIMI_DELTA
            or packed.get("assistant") != assistant
        ):
            return False
        expected = build_yield_labels(metadata, rows, assistant)
        if expected is not None:
            y = packed.get("yield")
            if not isinstance(y, torch.Tensor) or not torch.equal(y, expected):
                return False
        elif "yield" in packed:
            return False
    return True


def encode_one_shard(model, wav_path, meta_path, out_path, *, device="cpu", native_shard=False, assistant="b",
                     metadata=None, audio_cpu=None):
    """Encode one stereo 24 kHz shard WAV + JSON into an atomically written .pt file."""
    if metadata is None:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    rows = metadata["frames"]
    if metadata["frame_hz"] != 12.5 or type(rows) is not int or rows <= 0:
        raise ValueError(f"{meta_path}: expected a nonempty 12.5 Hz shard")
    if audio_cpu is None:
        audio_cpu = read_audio(wav_path, rows)
    audio = audio_cpu.to(device)
    codes, features = encode_rows(model, audio)
    payload = {
        "conv": metadata["conv"],
        "first_frame": metadata["first_frame"],
        "codes": codes.cpu(),
        "features": features.cpu(),
    }
    if native_shard:
        payload["frames"] = build_causal_frames(features.cpu())
        payload["samples"] = resample_24k_to_16k(audio_cpu)
        payload["frames_source"] = FRAMES_SOURCE_MIMI_DELTA
        payload["assistant"] = assistant
        yield_labels = build_yield_labels(metadata, rows, assistant)
        if yield_labels is not None:
            payload["yield"] = yield_labels
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_path.parent) as temp:
        output = Path(temp) / "rows.pt"
        torch.save(payload, output)
        output.replace(out_path)
    return rows


def encode_batch(model_path, shards_dir, out_dir, *, device="cpu", native_shard=False,
                 assistant="b", resume=False, only=None, mimi_model=None):
    """Encode all matching <stem>.wav + <stem>.json shards in shards_dir with a single Mimi load."""
    if not shards_dir.is_dir():
        raise ValueError(f"batch source must be a directory: {shards_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"batch output must be a directory: {out_dir}")
    only_set = None
    if only is not None:
        only_set = {item.strip() for item in only.split(",") if item.strip()}
        if not only_set:
            raise ValueError("--only must name at least one conversation ID")

    candidates = []
    for meta_path in sorted(shards_dir.glob("*.json")):
        wav_path = meta_path.with_suffix(".wav")
        if not wav_path.is_file():
            continue
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        rows = metadata.get("frames")
        if (metadata.get("frame_hz") != 12.5 or type(rows) is not int or rows <= 0
                or "conv" not in metadata or "first_frame" not in metadata):
            raise ValueError(f"{meta_path}: expected a nonempty 12.5 Hz shard")
        if only_set is not None and metadata["conv"] not in only_set:
            continue
        out_path = out_dir / f"{meta_path.stem}.pt"
        candidates.append((wav_path, meta_path, metadata, out_path))
    if not candidates:
        raise ValueError(f"no matching 12.5 Hz shard WAV/JSON pairs found in {shards_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    model = mimi_model
    encoded = 0
    skipped = 0
    total_rows = 0
    for wav_path, meta_path, metadata, out_path in candidates:
        if resume and _is_valid_encoded_shard(out_path, metadata, native_shard=native_shard, assistant=assistant):
            skipped += 1
            total_rows += metadata["frames"]
            continue
        if model is None:
            from transformers import MimiModel

            model = MimiModel.from_pretrained(model_path, local_files_only=True, use_cache=True).to(device)
        total_rows += encode_one_shard(
            model, wav_path, meta_path, out_path,
            device=device, native_shard=native_shard, assistant=assistant,
        )
        encoded += 1
    return {
        "ok": True,
        "shards": len(candidates),
        "encoded": encoded,
        "skipped": skipped,
        "total_rows": total_rows,
        "native_shard": bool(native_shard),
        "assistant": assistant,
        "out": str(out_dir),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local Hugging Face Mimi checkpoint directory")
    parser.add_argument("source", type=Path, help="stereo 24 kHz WAV (single mode) or shards directory (--batch)")
    parser.add_argument("target", type=Path, help="matching shard JSON (single mode) or output directory (--batch)")
    parser.add_argument("output", type=Path, nargs="?", help="output .pt path (single-shard mode)")
    parser.add_argument("--batch", action="store_true",
                        help="encode all <stem>.wav + <stem>.json pairs in source dir into target dir using one Mimi load")
    parser.add_argument("--resume", action="store_true",
                        help="with --batch, skip shards whose valid output .pt already exists")
    parser.add_argument("--only", help="with --batch, comma-separated conversation IDs to encode")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--native-shard", action="store_true",
                        help="also write causal 1024-d frames, 16 kHz samples, and VAD yield labels for native duplex training")
    parser.add_argument("--assistant", choices=("a", "b"), default="b",
                        help="assistant channel for --native-shard VAD yield labels (default: b)")
    args = parser.parse_args(argv)

    if args.batch:
        if args.output is not None:
            parser.error("--batch expects 3 positional arguments: model shards_dir out_dir")
        try:
            summary = encode_batch(
                args.model, args.source, args.target,
                device=args.device, native_shard=args.native_shard,
                assistant=args.assistant, resume=args.resume, only=args.only,
            )
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        print(json.dumps(summary))
        return

    if args.output is None:
        parser.error("single-shard mode requires 4 positional arguments: model wav metadata output")
    if args.resume or args.only is not None:
        parser.error("--resume and --only require --batch")

    from transformers import MimiModel

    try:
        metadata = json.loads(args.target.read_text(encoding="utf-8"))
        rows = metadata["frames"]
        if (metadata["frame_hz"] != 12.5 or type(rows) is not int or rows <= 0
                or "conv" not in metadata or "first_frame" not in metadata):
            raise ValueError("expected a nonempty 12.5 Hz shard")
        audio_cpu = read_audio(args.source, rows)
        model = MimiModel.from_pretrained(args.model, local_files_only=True, use_cache=True).to(args.device)
        encode_one_shard(
            model, args.source, args.target, args.output,
            device=args.device, native_shard=args.native_shard, assistant=args.assistant,
            metadata=metadata, audio_cpu=audio_cpu,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
