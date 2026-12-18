"""Compare native interleaved logits and CLI events with CPJKU Beat This!."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from beat_this.inference import File2Beats


class Reference(File2Beats):
    def spect2frames(self, spect):
        frames = super().spect2frames(spect)
        self.logits = torch.stack(frames, dim=1).numpy()
        return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "model", "audio", "bin"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--atol", type=float, default=0.01)
    args = parser.parse_args()
    if args.backend == "cuda":
        os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
    torch.set_num_threads(8)
    reference = Reference(checkpoint_path=str(args.checkpoint), dbn=False)
    beats, downbeats = reference(args.audio)
    expected = reference.logits
    with tempfile.TemporaryDirectory() as directory:
        logits = Path(directory) / "logits.f32"
        events = Path(directory) / "events.json"
        subprocess.run(
            [
                args.bin / "beat_this_probe",
                args.model,
                args.audio,
                args.backend,
                logits,
            ],
            check=True,
        )
        subprocess.run(
            [
                args.bin / "audiocpp_cli",
                "--task",
                "midi",
                "--family",
                "beat_this",
                "--model",
                args.model,
                "--backend",
                args.backend,
                "--threads",
                "8",
                "--audio",
                args.audio,
                "--request-option",
                "output_format=json",
                "--out",
                events,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        actual = np.fromfile(logits, dtype=np.float32).reshape(-1, 2)
        data = json.loads(events.read_text(encoding="utf-8"))
    if actual.shape != expected.shape:
        raise ValueError(f"Shape mismatch: {actual.shape} vs {expected.shape}")
    print(f"max logit difference: {np.max(np.abs(actual - expected)):.6g}")
    for key, times in (("beats", beats), ("downbeats", downbeats)):
        np.testing.assert_array_equal(data[key], times)
        print(f"{key}: {len(times)} equal")
    np.testing.assert_allclose(
        actual, expected, atol=args.atol, rtol=0, equal_nan=False
    )


if __name__ == "__main__":
    main()
