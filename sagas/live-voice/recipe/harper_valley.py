# SPDX-License-Identifier: MIT
"""Prepare local Harper Valley calls for encode_mimi.py --batch --native-shard --assistant b.

Wu et al., HarperValleyBank (CC BY 4.0), 8 kHz phone audio and machine word timings:
https://github.com/cricketclub/gridspace-stanford-harper-valley/tree/0bd721e877c4a85d8c13ff837e68661ea6200a98

python harper_valley.py data tokenizer.json fresh-dir --train 0002f70f7386445b --dev 00d676d7058c49bb
Encode fresh-dir/{train,dev} separately; train with fresh-dir/targets.jsonl.
"""

import argparse
import json
import re
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer

from text_targets import schedule

ROLES = {"a": "caller", "b": "agent"}


def row_time(ms):
    """Seconds that schedule() places on row ms // 80, strictly increasing in ms.

    floor((ms / 1000) * 12.5) is one row early at some exact boundaries
    (2320 ms lands on row 28 instead of 29).
    """
    row, frac = divmod(ms, 80)
    return (row + 0.25 + 0.5 * (frac / 80)) / 12.5


def split_calls(root, train, dev):
    seen = set()
    speakers = {"train": set(), "dev": set()}
    for split, calls in (("train", train), ("dev", dev)):
        for sid in calls:
            if not re.fullmatch("[0-9a-f]{16}", sid) or sid in seen:
                raise ValueError(f"invalid or repeated call: {sid}")
            seen.add(sid)
            meta = json.loads((root / "metadata" / f"{sid}.json").read_text())
            ids = {meta[role]["speaker_id"] for role in ROLES.values()}
            if meta["sid"] != sid or len(ids) != 2 or any(type(i) is not int for i in ids):
                raise ValueError(f"{sid}: expected two distinct speaker IDs")
            speakers[split].update(ids)
    if speakers["train"] & speakers["dev"]:
        raise ValueError("train and dev share speakers")


def track(path, segments):
    # start_ms is track-local; offset_ms is on the shared recording clock.
    shifts = {s["offset_ms"] - s["start_ms"] for s in segments}
    if len(shifts) != 1:
        raise ValueError(f"{path}: missing or inconsistent track offset")
    with wave.open(str(path), "rb") as wav:
        if wav.getparams()[:3] != (1, 2, 8000):
            raise ValueError(f"{path}: expected mono 8 kHz PCM16")
        x = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        if len(x) != wav.getnframes():
            raise ValueError(f"{path}: truncated audio")
    # A track may already be running when the recording clock starts.
    shift = shifts.pop() * 8
    return x[-shift:] if shift < 0 else np.pad(x, (shift, 0))


def labels(segments, frames, encode):
    words = []
    activity = np.zeros(frames * 80, dtype=bool)
    for s in segments:
        for word, offset, duration in zip(s["transcript"].split(), s["word_offsets_ms"],
                                          s["word_durations_ms"], strict=True):
            if word.startswith("["):
                continue
            start = s["offset_ms"] + offset
            end = start + duration
            if start < 0 or duration < 0:
                raise ValueError("invalid word timing")
            activity[start:end] = True
            words.append(dict(type="word", word=word, start=row_time(start), end=row_time(end)))
    vad = "".join("1" if n >= 40 else "0" for n in activity.reshape(-1, 80).sum(axis=1))
    return vad, schedule(words, frames, encode)


def convert(root, sid, dest, encode, targets):
    transcript = json.loads((root / "transcript" / f"{sid}.json").read_text())
    segments = {k: [s for s in transcript if s["speaker_role"] == role] for k, role in ROLES.items()}
    tracks = [track(root / "audio" / role / f"{sid}.wav", segments[k]) for k, role in ROLES.items()]
    frames = min(map(len, tracks)) // 640
    if not frames or abs(len(tracks[0]) - len(tracks[1])) > 640:
        raise ValueError(f"{sid}: aligned tracks empty or differ by over one row")
    # Interpolate 3:1 with a centered windowed sinc. Keep only complete 80 ms rows.
    kernel = np.sinc(np.arange(-60, 61) / 3) * np.hanning(121)
    pcm = np.empty((frames * 1920, 2), dtype="<i2")
    for i, x in enumerate(tracks):
        up = np.zeros(len(x) * 3)
        up[::3] = x
        pcm[:, i] = np.convolve(up, kernel, "same")[:len(pcm)].round().clip(-32768, 32767)
    timed = {k: labels(segments[k], frames, encode) for k in ROLES}
    for first in range(0, frames, 250):
        stop = min(first + 250, frames)
        stem = dest / f"hv_{sid}_{first:06d}"
        meta = dict(conv=f"hv_{sid}", first_frame=first, frames=stop-first, frame_hz=12.5)
        with wave.open(str(stem.with_suffix(".wav")), "wb") as wav:
            wav.setparams((2, 2, 24000, 0, "NONE", ""))
            wav.writeframes(pcm[first*1920:stop*1920].tobytes())
        vad = {k: timed[k][0][first:stop] for k in ROLES}
        stem.with_suffix(".json").write_text(json.dumps(dict(meta, rate=24000, vad=vad)))
        text = {k: timed[k][1][first:stop] for k in ROLES}
        print(json.dumps(dict(meta, text_targets=text)), file=targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--dev", nargs="+", required=True)
    args = parser.parse_args()
    split_calls(args.data, args.train, args.dev)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if args.out.exists():
        parser.error("output must be a new directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # A rejected late call must not leave a usable but incomplete training split.
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        with (Path(tmp) / "targets.jsonl").open("w") as targets:
            for split, calls in (("train", args.train), ("dev", args.dev)):
                dest = Path(tmp) / split
                dest.mkdir()
                for sid in calls:
                    convert(args.data, sid, dest, lambda s: tokenizer.encode(s, add_special_tokens=False).ids, targets)
        Path(tmp).rename(args.out)


if __name__ == "__main__":
    main()
