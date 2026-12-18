# SPDX-License-Identifier: MIT
"""Align Open Yap text targets to the existing 80 ms audio shards."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

FRAME_HZ = 12.5
FRAME_SECONDS = 1 / Fraction(FRAME_HZ)
SIDES = ("a", "b")


def frame_index(seconds):
    # Keep decimal boundaries exact (2.32 * 12.5 rounds below 29 in binary).
    if isinstance(seconds, float):
        seconds = Fraction(str(seconds))
    return seconds // FRAME_SECONDS


def schedule(words, frames, encode):
    """Emit one token per row per speaker, carrying overflow forward."""
    targets = [None] * frames
    next_row = 0
    prefix = ""
    eligible = (w for w in words if w["type"] == "word" and w["end"] > w["start"])
    for word in sorted(eligible, key=lambda w: w["start"]):
        tokens = encode(prefix + word["word"])
        first = max(next_row, frame_index(word["start"]))
        stop = first + len(tokens)
        if stop > frames:
            raise ValueError(f"text targets extend past audio row {frames - 1}")
        targets[first:stop] = tokens
        next_row = stop
        prefix = " "
    return targets


def shard_targets(metadata, shards, encode):
    """Schedule each speaker on the full timeline before splitting into shards."""
    ordered = sorted(shards, key=lambda shard: shard["first_frame"])
    conv = metadata["conversation_id"]
    frames = 0
    for shard in ordered:
        if (shard["conv"] != conv or shard["frame_hz"] != FRAME_HZ
                or shard["first_frame"] != frames or shard["frames"] <= 0):
            raise ValueError(f"{conv}: expected contiguous 12.5 Hz shards starting at row 0")
        frames += shard["frames"]
    # Metadata durations can differ from the decoded audio by a fraction of a row.
    if not frames or abs(frames - frame_index(metadata["duration_seconds"])) > 1:
        raise ValueError(f"{conv}: shards do not cover the conversation")
    targets = {
        side: schedule(metadata["transcripts"][side]["words"], frames, encode)
        for side in SIDES
    }
    for shard in ordered:
        first = shard["first_frame"]
        stop = first + shard["frames"]
        yield {
            "conv": conv,
            "first_frame": first,
            "frames": shard["frames"],
            "frame_hz": FRAME_HZ,
            "text_targets": {side: targets[side][first:stop] for side in SIDES},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path, help="Open Yap conversation JSON")
    parser.add_argument("tokenizer", type=Path, help="local Hugging Face tokenizer.json")
    parser.add_argument("shards", type=Path, nargs="+", help="all audio shard JSONs for this conversation")
    args = parser.parse_args()
    try:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"), parse_float=Fraction)
        shards = [json.loads(path.read_text(encoding="utf-8")) for path in args.shards]
        for shard in shard_targets(
            metadata, shards, lambda text: tokenizer.encode(text, add_special_tokens=False).ids
        ):
            print(json.dumps(shard, separators=(",", ":")))
    except (ImportError, OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
