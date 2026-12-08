"""Print the reference literals used by test_duration_noise.cpp.

Mirrors Irodori-TTS 18b5564: the length rules of
InferenceRuntime._prepare_request (irodori_tts/inference_runtime.py) and
draw_initial_noise on a CPU device (irodori_tts/rf.py). Needs only torch
(reference values from 2.10.0); no checkpoint. Run on an x86-64 CPU with AVX2:
torch's CPU normal_ gives different low bits without it.

    python tests/irodori_tts/generate_duration_noise_reference.py
"""

from __future__ import annotations

import math

import torch

SAMPLE_RATE = 48000
HOP_LENGTH = 1920


def predicted_length(frames, scale=1.0, min_seconds=0.5, max_seconds=30.0):
    frames = torch.tensor([frames], dtype=torch.float32).mean().item()
    min_frames = max(1, math.ceil(min_seconds * SAMPLE_RATE / HOP_LENGTH))
    max_frames = max(1, math.floor(max_seconds * SAMPLE_RATE / HOP_LENGTH))
    latent_steps = max(min_frames, min(max_frames, int(round(frames * scale))))
    return latent_steps, latent_steps * HOP_LENGTH


def manual_length(seconds, min_seconds=0.5, max_seconds=30.0):
    clamped = min(max_seconds, max(min_seconds, seconds))
    target_samples = max(1, int(clamped * SAMPLE_RATE))
    return math.ceil(target_samples / HOP_LENGTH), target_samples


def fnv1a64(data: bytes) -> int:
    value = 0xCBF29CE484222325
    for byte in data:
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def main() -> None:
    print("predicted: frames, scale, min_seconds, max_seconds -> latent_steps, target_samples")
    for case in (
        (20.5, 1.0, 0.5, 30.0),
        (21.5, 1.0, 0.5, 30.0),
        (22.5, 1.0, 0.5, 30.0),
        (41.0, 0.5, 0.5, 30.0),
        (12.5, 1.0, 0.5, 30.0),
        (750.5, 1.0, 0.5, 30.0),
        (45.0, 0.7, 0.5, 30.0),
        (95.0, 1.3, 0.5, 30.0),
        (1.0, 1.0, 0.56, 30.0),
        (100.0, 1.0, 0.5, 1.16),
    ):
        print(f"  {case} -> {predicted_length(*case)}")

    print("manual: seconds -> latent_steps, target_samples")
    for seconds in (0.53, 0.57, 0.1, 31.0):
        print(f"  {seconds} -> {manual_length(seconds)}")

    print(f"noise (torch {torch.__version__}, {torch.backends.cpu.get_cpu_capability()})")
    for seed, shape in ((0, (1, 100, 32)), (1234, (1, 100, 32)), (4294967295, (1, 100, 32)), (1234, (1, 5, 7))):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(shape, generator=generator, dtype=torch.float32).flatten()
        indices = (0, 8, 15, 16, len(noise) - 16, len(noise) - 1)
        spots = ", ".join(f"{{{i}, {noise[i].item().hex()}F}}" for i in indices)
        checksum = fnv1a64(noise.numpy().astype("<f4").tobytes())
        print(f"  seed={seed} count={len(noise)} fnv1a64=0x{checksum:016X} {spots}")


if __name__ == "__main__":
    main()
