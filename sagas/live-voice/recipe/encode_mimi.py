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
from tempfile import TemporaryDirectory
import wave

import torch

RATE = 24000
SAMPLES_PER_ROW = 1920
CODEBOOKS = 8
ROWS_PER_CHUNK = 64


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
            or config.audio_channels != 1 or config.codebook_size != 2048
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
    with model.downsample.register_forward_hook(capture):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local Hugging Face Mimi checkpoint directory")
    parser.add_argument("wav", type=Path)
    parser.add_argument("metadata", type=Path, help="matching shard JSON from shards.ts")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    from transformers import MimiModel

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    rows = metadata["frames"]
    if metadata["frame_hz"] != 12.5 or type(rows) is not int or rows <= 0:
        parser.error("expected a nonempty 12.5 Hz shard")
    audio = read_audio(args.wav, rows).to(args.device)
    model = MimiModel.from_pretrained(args.model, local_files_only=True, use_cache=True).to(args.device)
    codes, features = encode_rows(model, audio)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        output = Path(temp) / "rows.pt"
        torch.save({"conv": metadata["conv"], "first_frame": metadata["first_frame"],
                    "codes": codes.cpu(), "features": features.cpu()}, output)
        output.replace(args.output)


if __name__ == "__main__":
    main()
