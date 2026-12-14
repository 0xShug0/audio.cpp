"""Print the reference literals used by test_audiotools_loudness.cpp.

audiotools AudioSignal.loudness, normalize(-16) and ensure_max_of_audio on
the CPU (reference values from audiotools 0.7.2 with torch / torchaudio 2.10).
Needs audiotools (descript-audiotools) and torch.

The test signals are built from integers and powers of two, so they are exact
in float32 and the C++ test rebuilds the same samples.

    python tests/unittests/audiotools_loudness_reference.py
"""

from __future__ import annotations

import numpy as np
import torch
from audiotools import AudioSignal

TARGET_DB = -16.0


def lcg_noise(count: int, seed: int) -> np.ndarray:
    values = np.empty(count, dtype=np.float32)
    state = seed
    for i in range(count):
        state = (state * 1103515245 + 12345) % (1 << 31)
        values[i] = np.float32(((state >> 8) % 65536) - 32768) / np.float32(32768)
    return values


def triangle(count: int) -> np.ndarray:
    # Period 1024 samples, values k / 256 in [-1, 1].
    i = np.arange(count)
    return ((np.abs(i % 1024 - 512) - 256) / 256).astype(np.float32)


def signal(rate: int, count: int, seed: int, noise_exp, tri_exp, impulse=None) -> np.ndarray:
    """Segments of 0.5 s; exponent e scales a part by 2**-e, None silences it."""
    noise = lcg_noise(count, seed)
    tri = triangle(count)
    out = np.zeros(count, dtype=np.float32)
    segment = rate // 2
    for start in range(0, count, segment):
        k = (start // segment) % len(noise_exp)
        part = slice(start, min(start + segment, count))
        if noise_exp[k] is not None:
            out[part] += noise[part] * np.float32(2.0 ** -noise_exp[k])
        if tri_exp[k] is not None:
            out[part] += tri[part] * np.float32(2.0 ** -tri_exp[k])
    if impulse is not None:
        out[impulse[0]] = np.float32(impulse[1])
    return out


CASES = [
    # Loud and quiet segments and a silent one: both gates matter.
    ("gated", 48000, 192000, 1, [2, 5, None, 3, 8, 2, 4, 6], [3, 3, None, 3, 3, 4, 3, 5], None),
    # Shorter than 0.5 s: audiotools zero-pads it for the measurement.
    ("short", 48000, 14400, 2, [3], [4], None),
    # Not a whole number of gating strides: the last block is zero-padded.
    ("partial", 48000, 59040, 3, [1], [1], None),
    # Quiet with one spike: the gain pushes the spike above 1.
    ("peak", 48000, 96000, 4, [7], [None], (50000, 0.5)),
    # Other sample rates have their own filter coefficients and block sizes.
    ("gated", 44100, 176400, 5, [2, 5, None, 3, 8, 2, 4, 6], [3, 3, None, 3, 3, 4, 3, 5], None),
    ("partial", 16000, 21000, 6, [1, 4], [2, None], None),
]


def main() -> None:
    torch.set_num_threads(1)
    for name, rate, count, seed, noise_exp, tri_exp, impulse in CASES:
        x = signal(rate, count, seed, noise_exp, tri_exp, impulse)
        sig = AudioSignal(torch.from_numpy(x)[None, None], rate)
        lufs = sig.loudness().item()
        sig.normalize(TARGET_DB)
        sig.ensure_max_of_audio()
        y = sig.audio_data[0, 0].numpy()
        i = int(np.argmax(np.abs(x)))
        scale = float(y[i]) / float(x[i])
        print(f'    {{"{name}", {rate}, {lufs:.9g}, {scale:.9g}, {float(np.abs(y).max()):.9g}}},')


if __name__ == "__main__":
    main()
