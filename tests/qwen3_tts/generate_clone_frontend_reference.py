"""Print the reference values used by test_clone_frontend.cpp.

The numbers follow the Python voice-clone frontend of QwenLM/Qwen3-TTS at
022e286b98fbec7e1e916cb940cdf532cd9f488e: librosa.resample (soxr_hq) to 24 kHz,
then the speaker-encoder log-mel with sqrt(re^2 + im^2 + 1e-9).

Requires numpy, librosa and soxr. Runs on the CPU and needs no checkpoint.
"""

import librosa
import numpy as np


def noise(count: int, seed: int) -> np.ndarray:
    """Uniform noise in [-1, 1) from the LCG that the C++ test also runs."""
    state = seed
    out = np.empty(count, dtype=np.float32)
    for index in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[index] = (state >> 16) / 32768.0 - 1.0
    return out


def speaker_log_mel(wave: np.ndarray) -> np.ndarray:
    n_fft, hop = 1024, 256
    basis = librosa.filters.mel(sr=24000, n_fft=n_fft, n_mels=128, fmin=0, fmax=12000)
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)
    padded = np.pad(wave.astype(np.float64), (n_fft - hop) // 2, mode="reflect")
    frames = 1 + (len(padded) - n_fft) // hop
    spectrum = np.stack(
        [np.fft.rfft(padded[i * hop : i * hop + n_fft] * window) for i in range(frames)],
        axis=1,
    )
    magnitude = np.sqrt(spectrum.real**2 + spectrum.imag**2 + 1e-9)
    return np.log(np.clip(basis.astype(np.float64) @ magnitude, 1e-5, None))


def print_array(name: str, values: np.ndarray) -> None:
    print(f"constexpr float {name}[] = {{")
    for start in range(0, len(values), 6):
        print("    " + " ".join(f"{value:.8e}f," for value in values[start : start + 6]))
    print("};")


def main() -> None:
    # A very quiet first half, where the epsilon changes the result, and a loud second half.
    wave = noise(4096, 1)
    wave[:2048] *= np.float32(4.0e-5)
    wave[2048:] *= np.float32(0.25)
    mel = speaker_log_mel(wave)
    print(f"// mel shape: {mel.shape}")
    print_array("kQuietFrameMel", mel[::8, 3])
    print_array("kLoudFrameMel", mel[::8, 12])

    source = noise(1601, 2) * np.float32(0.5)
    resampled = librosa.resample(y=source, orig_sr=16000, target_sr=24000)
    print(f"// resampled length: {len(resampled)}")
    print_array("kResampledEvery97th", resampled[::97])
    print_array("kResampledTail", resampled[-4:])


if __name__ == "__main__":
    main()
