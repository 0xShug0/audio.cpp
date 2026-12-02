#!/usr/bin/env python3
"""Compare two fish_codes_parity_probe output directories.

    python tests/fish_audio/fish_codes_compare.py DIR_A DIR_B

Reads codes.i32, metadata.json and output.wav from each directory, reports
the first differing generate call, frame and codebook, and the sha256 of both
WAVs. Settings that differ between the two runs are listed first. Exit 0 when
the codes and the WAV are identical, 1 when either differs, 2 on a missing or
malformed input. Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

SETTINGS = ("model", "voice_ref", "reference_text", "text", "seed", "backend", "threads",
            "max_new_tokens", "text_chunk_size", "reference_frames", "sample_rate")


class InputError(Exception):
    pass


def load(directory: Path):
    try:
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        raw = (directory / "codes.i32").read_bytes()
        wav = (directory / "output.wav").read_bytes()
        if len(raw) % 4:
            raise InputError(f"{directory}: codes.i32 is not a whole number of int32 values")
        codes = struct.unpack(f"<{len(raw) // 4}i", raw)
        calls, offset = [], 0
        for call in meta["calls"]:
            frames, codebooks = int(call["frames"]), int(call["codebooks"])
            calls.append((frames, codebooks, codes[offset:offset + frames * codebooks]))
            offset += frames * codebooks
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise InputError(f"{directory}: {error}") from error
    if offset != len(codes):
        raise InputError(f"{directory}: codes.i32 holds {len(codes)} codes, metadata.json describes {offset}")
    return meta, calls, hashlib.sha256(wav).hexdigest()


def first_difference(calls_a, calls_b) -> str | None:
    for index, ((frames_a, books_a, a), (frames_b, books_b, b)) in enumerate(zip(calls_a, calls_b)):
        if books_a != books_b:
            return f"call {index}: codebooks {books_a} vs {books_b}"
        for frame in range(min(frames_a, frames_b)):
            for book in range(books_a):
                x, y = a[book * frames_a + frame], b[book * frames_b + frame]
                if x != y:
                    return f"call {index}, frame {frame}, codebook {book}: code {x} vs {y}"
        if frames_a != frames_b:
            return f"call {index}: frames {frames_a} vs {frames_b}, identical up to frame {min(frames_a, frames_b)}"
    if len(calls_a) != len(calls_b):
        return f"generate calls {len(calls_a)} vs {len(calls_b)}"
    return None


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2
    dir_a, dir_b = Path(sys.argv[1]), Path(sys.argv[2])
    try:
        meta_a, calls_a, wav_a = load(dir_a)
        meta_b, calls_b, wav_b = load(dir_b)
    except InputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for key in SETTINGS:
        if meta_a.get(key) != meta_b.get(key):
            print(f"setting {key}: {meta_a.get(key)!r} vs {meta_b.get(key)!r}")
    frames = sum(call[0] for call in calls_a)
    difference = first_difference(calls_a, calls_b)
    if difference is None:
        print(f"codes: identical ({len(calls_a)} generate calls, {frames} frames)")
    else:
        print(f"codes: DIFFERENT, first difference at {difference}")
    print(f"wav sha256 A {wav_a}")
    print(f"wav sha256 B {wav_b}")
    print(f"wav: {'identical' if wav_a == wav_b else 'DIFFERENT'}")
    return 0 if difference is None and wav_a == wav_b else 1


if __name__ == "__main__":
    sys.exit(main())
