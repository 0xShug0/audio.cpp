"""Compare the native TinyASR tensors of one audio span with a reference implementation.

The reference is a directory of raw little-endian float32 files written by any independent implementation of the model
(this repository contains none): fbank.f32 [frames, 80], encoder.f32 [frames, 512], predictor.f32 [steps, 512],
joint.f32 [steps, 3104] with token logits (those of other languages are not compared), end_of_utterance.f32 [1], and
tokens.txt with the greedy token ids.
The default tolerance fits the F32 GGUF; F16 and Q4_0 need a larger --rtol. Requires numpy.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

TENSORS = ("fbank", "encoder", "predictor", "joint", "end_of_utterance")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("probe", "model", "audio", "reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--first-sample", type=int, default=0)
    parser.add_argument("--end-sample", type=int, required=True)
    parser.add_argument("--language-index", type=int, required=True, help="0 en, 1 ru, 2 uk")
    parser.add_argument("--backend", choices=("cpu", "cuda", "vulkan", "metal"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rtol", type=float, default=1e-4, help="allowed error norm relative to the reference norm")
    args = parser.parse_args()
    failed = []
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "native"
        command = [args.probe, args.model, args.audio, args.first_sample, args.end_sample, args.language_index]
        command += [args.backend, args.threads, output]
        tokens = subprocess.run(list(map(str, command)), check=True, capture_output=True, text=True).stdout.split()
        for name in TENSORS:
            actual = np.fromfile(output / f"{name}.f32", dtype="<f4")
            expected = np.fromfile(args.reference / f"{name}.f32", dtype="<f4")
            if actual.shape != expected.shape:
                failed.append(name)
                print(f"{name}: {actual.size} values, reference has {expected.size}")
                continue
            if name == "joint":
                # The probe writes -inf for the tokens it does not compute.
                computed = actual != -np.inf
                actual, expected = actual[computed], expected[computed]
            error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
            print(f"{name}: relative error {error:.3g}, largest difference {np.abs(actual - expected).max():.3g}")
            if not error <= args.rtol:
                failed.append(name)
    same = tokens == (args.reference / "tokens.txt").read_text(encoding="utf-8").split()
    print(f"tokens: {len(tokens)}, {'equal' if same else 'different'}")
    if failed or not same:
        raise SystemExit("mismatch: " + ", ".join(failed + ([] if same else ["tokens"])))


if __name__ == "__main__":
    main()
