#!/usr/bin/env python3
"""Compare two directories of DeFormer stem WAVs (reference vs audio.cpp) stem by stem.

Prints, for each stem, the reference RMS, the SNR of the candidate against the reference in dB
and the maximum absolute sample error. Exits non-zero when a threshold is given and missed.
Dependencies: numpy, soundfile.

    python tests/deformer/compare.py --reference ref/ --candidate out/ [--max-abs 1e-4]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

STEMS = ["drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
         "wind", "pitched_perc", "keys", "sitar", "sfx", "strings"]


def compare(reference: Path, candidate: Path):
    """Returns [(stem, ref_rms, snr_db, max_abs)]; raises on a missing stem or shape mismatch."""
    rows = []
    for stem in STEMS:
        ref, ref_rate = sf.read(str(reference / f'{stem}.wav'), dtype='float64', always_2d=True)
        out, out_rate = sf.read(str(candidate / f'{stem}.wav'), dtype='float64', always_2d=True)
        if ref.shape != out.shape or ref_rate != out_rate:
            raise ValueError(f'{stem}: shape/rate mismatch {ref.shape}@{ref_rate} vs {out.shape}@{out_rate}')
        error = out - ref
        noise = float(np.sum(error ** 2))
        snr = float('inf') if noise == 0 else 10 * np.log10(max(float(np.sum(ref ** 2)), 1e-30) / noise)
        rows.append((stem, float(np.sqrt(np.mean(ref ** 2))), snr, float(np.max(np.abs(error)))))
    return rows


def print_rows(rows, label=''):
    if label:
        print(label)
    print(f'{"stem":<14}{"ref_rms":>10}{"snr_db":>10}{"max_abs":>12}')
    for stem, rms, snr, max_abs in rows:
        print(f'{stem:<14}{rms:>10.5f}{snr:>10.2f}{max_abs:>12.2e}')
    print(f'worst_snr_db={min(r[2] for r in rows):.2f} worst_max_abs={max(r[3] for r in rows):.2e}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--max-abs', type=float, default=None, help='fail above this maximum absolute error')
    args = parser.parse_args()
    rows = compare(args.reference, args.candidate)
    print_rows(rows)
    if args.max_abs is not None and max(r[3] for r in rows) > args.max_abs:
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
