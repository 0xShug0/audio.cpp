#!/usr/bin/env python3
"""End-to-end PyTorch parity check for audio.cpp's `deformer` family (CTest: deformer_pytorch_parity).

Separates one mixture with the upstream PyTorch Separator on the CPU and with `audiocpp_cli` on
each requested backend, then compares all twelve stems. The default input is a synthetic 6-second
stereo mixture (two overlapping 4-second windows, so the overlap-add path is covered); pass
--audio to use a real recording instead. Exits 77 (CTest skip) when the checkpoint, GGUF or
upstream checkout is not configured.

Dependencies: torch, torchaudio, soundfile, numpy, plus a checkout of
https://github.com/facebookresearch/DeFormer (tested at 5adac7a) and a facebook/DeFormer release
checkpoint converted with tools/gguf/deformer_convert.py.

    python tests/deformer/parity.py --cli build/bin/audiocpp_cli --checkpoint deformer_s.pt \
        --model deformer-s-f32.gguf --deformer-src DeFormer --backends cpu,metal --work-dir /tmp/deformer
"""
import argparse
import subprocess
import sys
from pathlib import Path

SKIP = 77
try:
    import numpy as np
    import soundfile as sf
except ImportError as missing:  # the test is optional: skip rather than fail without its dependencies
    print(f'SKIP: {missing}')
    sys.exit(SKIP)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import compare, print_rows  # noqa: E402

# Maximum absolute sample error per backend kind. The CPU graph computes in F32 (measured: 1.1e-6
# worst stem). GPU backends run flash attention with F16 K/V and narrow the De-Mix matmul inputs
# to F16 (measured on Metal: 1.6e-4 worst stem).
TOLERANCE = {'cpu': 1e-5}
GPU_TOLERANCE = 1e-3


def synthetic_mixture(path: Path, seconds: float = 6.0, rate: int = 44100):
    """Deterministic stereo mixture: bass line, a panned chord, a melody and noise-burst percussion."""
    rng = np.random.default_rng(1234)
    t = np.arange(int(seconds * rate)) / rate
    beat = (t * 2.0) % 1.0                                    # 120 BPM
    bass = 0.25 * np.sin(2 * np.pi * 55.0 * (1 + (np.floor(t) % 2) * 0.5) * t) * np.exp(-3 * beat)
    chord = sum(0.06 * np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.0))
    melody = 0.08 * np.sign(np.sin(2 * np.pi * (440.0 + 110.0 * (np.floor(t * 2) % 4)) * t)) * np.exp(-2 * beat)
    drums = 0.3 * rng.standard_normal(t.size) * np.exp(-40 * beat)
    left = bass + 0.8 * chord + 0.4 * melody + drums
    right = bass + 0.4 * chord + 0.8 * melody + drums
    sf.write(str(path), np.stack([left, right], axis=1).astype(np.float32), rate, subtype='FLOAT')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cli', type=Path, required=True, help='audiocpp_cli binary')
    parser.add_argument('--checkpoint', default='', help='facebook/DeFormer release .pt file')
    parser.add_argument('--model', default='', help='GGUF converted from the same checkpoint')
    parser.add_argument('--deformer-src', default='', help='checkout of facebookresearch/DeFormer')
    parser.add_argument('--backends', default='cpu', help='comma-separated audiocpp backends, e.g. cpu,metal')
    parser.add_argument('--audio', default='', help='optional input WAV (default: synthetic mixture)')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--work-dir', type=Path, required=True)
    args = parser.parse_args()
    for label, value in (('checkpoint', args.checkpoint), ('model', args.model), ('deformer-src', args.deformer_src)):
        if not value or not Path(value).exists():
            print(f'SKIP: DeFormer {label} is not configured')
            return SKIP
    try:
        import torch  # noqa: F401
        import torchaudio  # noqa: F401
    except ImportError as error:
        print(f'SKIP: {error}')
        return SKIP

    args.work_dir.mkdir(parents=True, exist_ok=True)
    audio = Path(args.audio) if args.audio else args.work_dir / 'mixture.wav'
    if not args.audio:
        synthetic_mixture(audio)
    reference = args.work_dir / 'pytorch_cpu'
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'reference.py'),
                    '--deformer-src', args.deformer_src, '--checkpoint', args.checkpoint,
                    '--audio', str(audio), '--out-dir', str(reference), '--threads', str(args.threads)], check=True)
    failed = False
    for backend in [b.strip() for b in args.backends.split(',') if b.strip()]:
        out = args.work_dir / f'audiocpp_{backend}'
        subprocess.run([str(args.cli), '--task', 'sep', '--model', args.model, '--backend', backend,
                        '--threads', str(args.threads), '--audio', str(audio), '--out-dir', str(out),
                        '--out-format', 'float32'], check=True)
        rows = compare(reference, out)
        tolerance = TOLERANCE.get(backend, GPU_TOLERANCE)
        print_rows(rows, f'== audio.cpp {backend} vs PyTorch CPU (max_abs tolerance {tolerance:g})')
        if max(r[3] for r in rows) > tolerance:
            print(f'FAIL: {backend} exceeds the tolerance')
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
