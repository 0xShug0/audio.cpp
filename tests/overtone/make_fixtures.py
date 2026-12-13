#!/usr/bin/env python3
"""Generate parity fixtures for the Overtone C++ reference test.

The fixtures carry the model input, the reference output and the exact prior
noise the Python run drew per chunk (the C++ test injects it, so the parity
does not depend on RNG stream compatibility across frameworks).

The test signal is synthetic and deterministic; no audio file is involved.

The reference package is pinned to fakerybakery/overtone commit 61fa5b7
(https://github.com/fakerybakery/overtone).

    pip install safetensors numpy torch
    git clone https://github.com/fakerybakery/overtone.git /tmp/overtone
    python tests/overtone/make_fixtures.py \
        --model-dir models/overtone --variant base --overtone-repo /tmp/overtone \
        --output-dir /path/to/fixtures
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

SAMPLE_RATE = 48000
HOP = 512


def _step(state: int) -> int:
    return (state * 1664525 + 1013904223) & 0xFFFFFFFF


def test_signal(samples: int) -> np.ndarray:
    """The deterministic stereo signal tests/overtone/test_domain.cpp rebuilds."""
    out = np.zeros((2, samples), dtype=np.float32)
    state = 12345
    for i in range(samples):
        t = i / SAMPLE_RATE
        envelope = 0.6 + 0.4 * math.sin(2.0 * math.pi * 3.0 * t)
        state = _step(state)
        noise = state / 4294967296.0 * 2.0 - 1.0
        left = (0.3 * math.sin(2.0 * math.pi * 150.0 * t) * envelope
                + 0.15 * math.sin(2.0 * math.pi * 450.0 * t + 0.5) * envelope
                + 0.05 * math.sin(2.0 * math.pi * 3100.0 * t) + 0.08 * noise)
        state = _step(state)
        noise_r = state / 4294967296.0 * 2.0 - 1.0
        right = (0.3 * math.sin(2.0 * math.pi * 151.3 * t) * envelope
                 + 0.15 * math.sin(2.0 * math.pi * 448.7 * t + 0.5) * envelope
                 + 0.05 * math.sin(2.0 * math.pi * 3050.0 * t) + 0.08 * noise_r)
        out[0, i] = left
        out[1, i] = right
    return out


def load_model(model_dir: Path, variant: str):
    from overtone import Overtone

    weights = model_dir / f"overtone-{variant}.safetensors"
    config = model_dir / f"overtone-{variant}.json"
    return Overtone.from_local(weights, config, device="cpu", fp16=False)


def capture_case(overtone_model, wav: np.ndarray, steps: int, solver: str, seed: int):
    """Run the reference enhance while recording each chunk's prior noise."""
    import torch as _t

    drawn = []
    stages = {}
    flow = overtone_model.model
    original = type(flow).sample_prior

    def patched(self, y, seed=None):
        gen = _t.Generator(device=y.device).manual_seed(seed)
        eps = _t.randn(y.shape, generator=gen, dtype=_t.float32)
        drawn.append(eps.detach().cpu().numpy().reshape(-1))
        return y.float() + self.spec.sigma_env * eps

    type(flow).sample_prior = patched
    try:
        restored = overtone_model.enhance(wav, steps=steps, solver=solver, seed=seed)
    finally:
        type(flow).sample_prior = original

    # Stage probes for the first chunk: the encoded input and the first
    # network prediction, so a C++ port can localize a mismatch.
    flow = overtone_model.model
    spec = flow.spec
    # The first render window: the whole clip when it fits, else one window.
    chunk_frames = max(64, int(round(2.72 * 48000 / 512)))
    chunk_len = (chunk_frames - 1) * 512
    seg = wav[:, : min(wav.shape[1], chunk_len)]
    wav_t = _t.from_numpy(np.ascontiguousarray(seg)).unsqueeze(0)
    from overtone.spectral import rms_normalize

    wav_norm, _gain = rms_normalize(wav_t)
    y = spec.encode(wav_norm)
    stages["spec_y"] = y.detach().cpu().numpy().reshape(-1)
    eps = _t.from_numpy(np.concatenate(drawn[:1]).reshape(y.shape))
    x = y.float() + spec.sigma_env * eps
    with _t.no_grad():
        x1 = flow.net(x, y, _t.zeros(1)).float()
    stages["x1_t0"] = x1.detach().cpu().numpy().reshape(-1)

    noise = np.concatenate(drawn).astype(np.float32)
    return np.ascontiguousarray(restored.T.reshape(-1)), noise, stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="directory with overtone-<variant>.safetensors and .json")
    parser.add_argument("--variant", choices=("base", "small"), default="base")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overtone-repo", type=Path, default=None,
                        help="checkout of the overtone repository to import the package from")
    args = parser.parse_args()

    if args.overtone_repo is not None:
        sys.path.insert(0, str(args.overtone_repo))
    model = load_model(args.model_dir, args.variant)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    signal = test_signal(8 * SAMPLE_RATE)
    cases = {
        # One window: 2 Euler steps, seed 42.
        "single": (signal[:, : int(1.5 * SAMPLE_RATE)], dict(steps=2, solver="euler", seed=42)),
        # Several overlap-add windows with per-chunk seeds.
        "multi": (signal, dict(steps=2, solver="euler", seed=42)),
        # Midpoint solver over one window.
        "midpoint": (signal[:, : int(1.5 * SAMPLE_RATE)], dict(steps=2, solver="midpoint", seed=42)),
    }
    for name, (wav, kwargs) in cases.items():
        output, noise, stages = capture_case(model, wav, **kwargs)
        interleaved = np.ascontiguousarray(wav.T.reshape(-1)).astype(np.float32)
        save_file({
            "input": torch.from_numpy(interleaved),
            "output": torch.from_numpy(output),
            "noise": torch.from_numpy(noise),
            "spec_y": torch.from_numpy(stages["spec_y"]),
            "x1_t0": torch.from_numpy(stages["x1_t0"]),
            **{("p_" + k): torch.from_numpy(v.astype("float32")) for k, v in stages.items()
               if k not in ("spec_y", "x1_t0")},
        }, str(args.output_dir / f"{name}.safetensors"))
        print(f"wrote {name}: input={interleaved.size} output={output.size} noise={noise.size}")


if __name__ == "__main__":
    main()