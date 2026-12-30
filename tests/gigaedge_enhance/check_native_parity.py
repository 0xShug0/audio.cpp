#!/usr/bin/env python3
"""Compare native GigaEdge Enhance CLI audio with the ONNX Runtime reference."""

from __future__ import annotations

import argparse
import math
import pathlib
import struct
import subprocess
import tempfile
import wave

import numpy as np

from run_python_reference import EnhanceReference, read_wav, synthetic_audio


def write_pcm16_wav(path: pathlib.Path, audio: np.ndarray, sample_rate: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as destination:
        destination.setnchannels(1)
        destination.setsampwidth(2)
        destination.setframerate(sample_rate)
        destination.writeframes(pcm.tobytes())


def read_wave_float32(path: pathlib.Path) -> np.ndarray:
    raw = path.read_bytes()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a RIFF/WAVE file")
    offset = 12
    fmt = None
    data = None
    while offset + 8 <= len(raw):
        chunk_id = raw[offset : offset + 4]
        size = struct.unpack("<I", raw[offset + 4 : offset + 8])[0]
        body = raw[offset + 8 : offset + 8 + size]
        offset += 8 + size + (size & 1)
        if chunk_id == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif chunk_id == b"data":
            data = body
    if fmt is None or data is None:
        raise ValueError(f"{path}: missing fmt or data chunk")
    if fmt[0] != 3 or fmt[1] != 1 or fmt[5] != 32:
        raise ValueError(f"{path}: expected mono IEEE float32 WAV, got {fmt}")
    audio = np.frombuffer(data, dtype="<f4").astype(np.float32)
    if not np.isfinite(audio).all():
        raise ValueError(f"{path}: output contains non-finite samples")
    return audio


def compare(name: str, actual: np.ndarray, expected: np.ndarray) -> float:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape {actual.shape} != {expected.shape}")
    difference = actual - expected
    maximum = float(np.max(np.abs(difference))) if difference.size else 0.0
    rmse = float(np.sqrt(np.mean(difference * difference))) if difference.size else 0.0
    actual64 = actual.astype(np.float64)
    expected64 = expected.astype(np.float64)
    correlation = (
        float(np.dot(actual64, expected64) / (np.linalg.norm(actual64) * np.linalg.norm(expected64)))
        if np.linalg.norm(actual64) > 0.0 and np.linalg.norm(expected64) > 0.0
        else 1.0
    )
    correlation = max(-1.0, min(1.0, correlation))
    print(f"{name}: samples={actual.size} max_abs={maximum:.9g} rmse={rmse:.9g} corr={correlation:.12f}")
    return maximum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=pathlib.Path, required=True, help="ONNX model.onnx path")
    parser.add_argument("--gguf", type=pathlib.Path, required=True, help="native GGUF path")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=pathlib.Path, help="mono sample-rate PCM WAV at the model rate")
    source.add_argument("--synthetic", type=int, metavar="SAMPLES", help="deterministic two-tone signal")
    parser.add_argument("--cli", type=pathlib.Path, default=pathlib.Path("build/bin/audiocpp_cli"))
    parser.add_argument("--backend", default="cpu", help="runtime backend name (default cpu)")
    parser.add_argument("--mode", choices=("offline", "streaming", "both"), default="both")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=None, help="max abs difference threshold (model/backend-specific default)")
    parser.add_argument("--session-option", action="append", default=[], metavar="KEY=VALUE",
                        help="pass a session option through to audiocpp_cli; may be repeated")
    parser.add_argument("--zero-gap-hops", type=int, default=0, metavar="HOPS",
                        help="insert this many silent hops in the middle of the synthetic signal")
    args = parser.parse_args()

    model_path = args.model.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    reference = EnhanceReference(model_path, model_path.parent)
    if args.tolerance is not None:
        tolerance = args.tolerance
    elif reference.fast8:
        tolerance = 0.02
    elif args.backend.lower() == "vulkan":
        tolerance = 2e-4
    else:
        tolerance = 1e-5
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        parser.error("--tolerance must be a positive finite number")

    with tempfile.TemporaryDirectory(prefix="gigaedge-parity-") as temporary_dir:
        scratch = pathlib.Path(temporary_dir)
        if args.synthetic is not None:
            audio_path = scratch / "input.s16le.wav"
            waveform = synthetic_audio(args.synthetic, reference.sample_rate)
            if args.zero_gap_hops:
                if args.zero_gap_hops < 0:
                    parser.error("--zero-gap-hops must be non-negative")
                start = (args.synthetic // 2) // reference.hop * reference.hop
                end = start + args.zero_gap_hops * reference.hop
                if end > args.synthetic:
                    parser.error("--zero-gap-hops does not fit in the synthetic signal")
                waveform[start:end] = 0.0
            write_pcm16_wav(audio_path, waveform, reference.sample_rate)
        else:
            if args.zero_gap_hops:
                parser.error("--zero-gap-hops requires --synthetic")
            audio_path = args.audio.expanduser().resolve()
        audio = read_wav(audio_path, reference.sample_rate)
        expected = reference.run(audio)["offline"]

        modes = ("offline", "streaming") if args.mode == "both" else (args.mode,)
        for mode in modes:
            output = scratch / f"{mode}.f32.wav"
            command = [
                str(args.cli),
                "--task", "s2s",
                "--family", "gigaedge_enhance",
                "--model", str(args.gguf),
                "--backend", args.backend,
                "--threads", str(args.threads),
                "--audio", str(audio_path),
                "--out", str(output),
                "--out-format", "float32",
            ]
            if mode == "streaming":
                command[3:3] = ["--mode", "streaming"]
            for option in args.session_option:
                command[3:3] = ["--session-option", option]
            subprocess.run(command, check=True)
            maximum = compare(mode, read_wave_float32(output), expected)
            if maximum > tolerance:
                raise AssertionError(f"{mode}: max|Δ| {maximum:.9g} exceeds tolerance {tolerance:.9g}")


if __name__ == "__main__":
    main()
