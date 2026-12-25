"""Generate independent PyTorch references or check audio.cpp's float32 WAVs."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np


def reference(args):
    import torch
    import torchaudio

    sys.path.insert(0, str(args.upstream.resolve() / "src"))
    from sidon.mtsidon.infer import separate
    from sidon.mtsidon.release import load_release

    torch.manual_seed(0)
    torch.set_num_threads(3)
    if args.device == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    model = load_release(args.model, args.device).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.audio:
        pcm, rate = torchaudio.load(path)
        if pcm.shape[1] > 120 * rate:
            raise ValueError("use one full-context window, up to 120 seconds")
        start = time.monotonic()
        with torch.inference_mode():
            tracks = separate(model, pcm, rate).detach().float().cpu().numpy()
        if tracks.ndim != 2 or not tracks.size or not np.isfinite(tracks).all():
            raise ValueError("invalid upstream output")
        dest = args.output / (path.stem + ".npz")
        with dest.open("xb") as file:
            np.savez(file, tracks=tracks, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(dest, tracks.shape, f"{time.monotonic() - start:.3f}s", flush=True)


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if not norm:
        raise ValueError("silent track")
    return float(np.dot(a, b) / norm)


def envelope(x):
    frames = x[:len(x) // 480 * 480].reshape(-1, 480)
    return np.sqrt(np.mean(frames ** 2, axis=1))


def check(args):
    from scipy.io import wavfile

    with np.load(args.reference, allow_pickle=False) as data:
        if data["sha256"].item() != hashlib.sha256(args.audio.read_bytes()).hexdigest():
            raise ValueError("reference input mismatch")
        expected = data["tracks"].astype(np.float64)
    files = list(args.native.glob("speaker_*.wav"))
    if len(files) != len(expected):
        raise ValueError(f"speaker count mismatch: {len(files)} vs {len(expected)}")
    passed = True
    for i, ref in enumerate(expected, 1):
        rate, samples = wavfile.read(args.native / f"speaker_{i}.wav")
        if rate != 24000 or samples.dtype != np.float32 or samples.shape != ref.shape or not np.isfinite(samples).all():
            raise ValueError("expected finite float32 mono WAV at 24 kHz with the reference length")
        actual = samples.astype(np.float64)
        wav = cosine(actual, ref)
        rms = cosine(envelope(actual), envelope(ref))
        print(f"speaker={i} samples={len(actual)} waveform_cosine={wav:.6f} "
              f"rms20ms_cosine={rms:.6f} rmse={np.sqrt(np.mean((actual - ref)**2)):.6f}")
        passed &= wav >= args.min_waveform and rms >= args.min_envelope
    if not passed:
        raise SystemExit("output below requested similarity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    generate = modes.add_parser("reference")
    generate.add_argument("--upstream", type=Path, required=True)
    generate.add_argument("--model", type=Path, required=True)
    generate.add_argument("--audio", type=Path, nargs="+", required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    compare = modes.add_parser("check")
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--native", type=Path, required=True)
    compare.add_argument("--audio", type=Path, required=True)
    compare.add_argument("--min-waveform", type=float, required=True)
    compare.add_argument("--min-envelope", type=float, required=True)
    args = parser.parse_args()
    (reference if args.mode == "reference" else check)(args)
