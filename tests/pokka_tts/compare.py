#!/usr/bin/env python3
"""Compare pokka_tts_parity_probe outputs with reference .npy dumps.

The dumps come from tests/pokka_tts/reference.py (NumPy, float32) and the
upstream runtime (rust_wav.npy). Each line reports max and mean absolute
error, the reference RMS and pass/fail against the stage tolerance.

    python -I tests/pokka_tts/compare.py --ref-dir REF --prefix OUT/cpu_f32
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Stage tolerances for an F32 package (max abs error).
TOLERANCES = {
    "tokens": 0.0,
    "eos": 2e-3,
    "hidden": 2e-4,
    "latents": 1e-3,
    "vocos_spec": 1e-3,
    "vocos_wav": 1e-4,
    "wav": 1e-3,
}


def load_raw(path: Path, dtype) -> np.ndarray | None:
    return np.fromfile(path, dtype=dtype) if path.exists() else None


def report(name: str, got: np.ndarray, want: np.ndarray, tolerance: float) -> bool:
    got = got.reshape(-1).astype(np.float64)
    want = want.reshape(-1).astype(np.float64)
    if got.size != want.size:
        print(f"{name:11s} FAIL size {got.size} != reference {want.size}")
        return False
    diff = np.abs(got - want)
    max_abs = float(diff.max()) if diff.size else 0.0
    ok = max_abs <= tolerance
    rms = float(np.sqrt(np.mean(want ** 2))) if want.size else 0.0
    print(f"{name:11s} {'PASS' if ok else 'FAIL'} max_abs={max_abs:.3e} mean_abs={float(diff.mean()):.3e} "
          f"ref_rms={rms:.3e} tol={tolerance:.0e} n={want.size}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-dir", type=Path, required=True)
    parser.add_argument("--prefix", required=True, help="probe --out-prefix")
    parser.add_argument("--scale", type=float, default=1.0, help="multiply every tolerance (F16/Q8_0 packages)")
    parser.add_argument("--wav-ref", default="ref_wav.npy", help="ref_wav.npy (reference noise) or rust_wav.npy")
    parser.add_argument("--skip", nargs="*", default=[], help="stages to leave out")
    args = parser.parse_args()
    ref = args.ref_dir
    prefix = args.prefix
    ok = True
    stages = [
        ("tokens", ".tokens.i32", np.int32, "token_ids.npy"),
        ("eos", ".eos.f32", np.float32, "ref_eos.npy"),
        ("hidden", ".hidden.f32", np.float32, "ref_hidden.npy"),
        ("latents", ".latents.f32", np.float32, "ref_latents_denorm.npy"),
        ("vocos_spec", ".vocos_spec.f32", np.float32, "ref_vocos_spec.npy"),
        ("vocos_wav", ".vocos_wav.f32", np.float32, "ref_wav.npy"),
        ("wav", ".wav.f32", np.float32, args.wav_ref),
    ]
    for name, suffix, dtype, ref_name in stages:
        if name in args.skip:
            continue
        got = load_raw(Path(prefix + suffix), dtype)
        if got is None or not (ref / ref_name).exists():
            print(f"{name:11s} skipped (missing {prefix + suffix} or {ref_name})")
            continue
        want = np.load(ref / ref_name)
        if name == "tokens":
            same = got.size == want.size and bool(np.all(got == want.reshape(-1)))
            print(f"{name:11s} {'PASS' if same else 'FAIL'} n={got.size} reference n={want.size}")
            if not same:
                first = next((i for i in range(min(got.size, want.size)) if got[i] != want.reshape(-1)[i]),
                             min(got.size, want.size))
                print(f"            first difference at {first}: got {got[first:first + 8].tolist()} "
                      f"want {want.reshape(-1)[first:first + 8].tolist()}")
            ok &= same
            continue
        ok &= report(name, got, want, TOLERANCES[name] * args.scale)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
