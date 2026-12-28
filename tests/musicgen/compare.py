#!/usr/bin/env python3
"""Compare the C++ MusicGen parity probe against the Python reference.

Checks, in order of diagnostic value:
  1. first-step combined logits (cosine / max abs error) -- arithmetic parity;
  2. decoded waveform cosine -- token-stream parity made audible.

    python tests/musicgen/compare.py --ref-prefix ref --cpp-prefix cpp
"""

import argparse

import numpy as np


def cossim(a, b):
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-prefix", required=True)
    parser.add_argument("--cpp-prefix", required=True)
    parser.add_argument("--min-logit-cossim", type=float, default=0.999)
    parser.add_argument("--min-audio-cossim", type=float, default=0.9)
    args = parser.parse_args()

    ref_logits = np.fromfile(f"{args.ref_prefix}_first_logits.f32", dtype=np.float32)
    cpp_logits = np.fromfile(f"{args.cpp_prefix}_first_logits.f32", dtype=np.float32)
    if ref_logits.size != cpp_logits.size:
        raise SystemExit(
            f"first-logits size mismatch: ref {ref_logits.size} vs cpp {cpp_logits.size} "
            "(check the reference first-score shape against [n_q * card])")
    logit_cos = cossim(ref_logits, cpp_logits)
    logit_err = float(np.max(np.abs(ref_logits - cpp_logits))) if ref_logits.size else 0.0
    print(f"first_logits: cossim={logit_cos:.7f} max_abs_err={logit_err:.4g} "
          f"n={ref_logits.size}")

    ref_audio = np.fromfile(f"{args.ref_prefix}_audio.f32", dtype=np.float32)
    cpp_audio = np.fromfile(f"{args.cpp_prefix}_audio.f32", dtype=np.float32)
    n = min(ref_audio.size, cpp_audio.size)
    audio_cos = cossim(ref_audio[:n], cpp_audio[:n])
    print(f"audio: cossim={audio_cos:.7f} ref_samples={ref_audio.size} cpp_samples={cpp_audio.size}")

    ok = (logit_cos >= args.min_logit_cossim and audio_cos >= args.min_audio_cossim
          and ref_audio.size == cpp_audio.size)
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
