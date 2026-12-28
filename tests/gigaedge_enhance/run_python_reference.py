#!/usr/bin/env python3
"""ONNX Runtime reference for the GigaEdge Enhance SDK path."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import wave

import numpy as np
import onnxruntime as ort
import yaml


DISCRIMINATIVE = "denoiser_discr_web_model"
HYBRID = "denoiser_hybrid_web_model"
FAST8 = "denoiser_discr_hq_model"


def read_wav(path: Path, sample_rate: int) -> np.ndarray:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1:
            raise ValueError(f"{path}: reference input must be mono")
        if source.getframerate() != sample_rate:
            raise ValueError(f"{path}: got {source.getframerate()} Hz, expected {sample_rate} Hz")
        if source.getcomptype() != "NONE":
            raise ValueError(f"{path}: compressed WAV is not supported")
        width = source.getsampwidth()
        if width not in (1, 2, 3, 4):
            raise ValueError(f"{path}: unsupported PCM width {width}")
        raw = source.readframes(source.getnframes())

    if width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        bytes_ = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = bytes_[:, 0] | (bytes_[:, 1] << 8) | (bytes_[:, 2] << 16)
        values = np.where(values & 0x800000, values - 0x1000000, values)
        audio = values.astype(np.float32) / 8388608.0
    else:
        audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if not np.isfinite(audio).all():
        raise ValueError(f"{path}: audio contains non-finite samples")
    return audio


def synthetic_audio(length: int, sample_rate: int) -> np.ndarray:
    if length <= 0:
        raise ValueError("--synthetic length must be positive")
    t = np.arange(length, dtype=np.float64) / sample_rate
    audio = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    audio += 0.05 * np.sin(2.0 * np.pi * 3100.0 * t + 0.3)
    return audio.astype(np.float32)


def periodic_window(frame_size: int, window_type: str) -> np.ndarray:
    # The SDK builds n+1 coefficients, then uses the first n periodically.
    i = np.arange(frame_size + 1, dtype=np.float64)
    if window_type == "hanning":
        window = 0.5 * (1.0 - np.cos(2.0 * np.pi * i / frame_size))
    elif window_type == "hamming":
        window = 0.54 - 0.46 * np.cos(2.0 * np.pi * i / frame_size)
    else:
        raise ValueError(f"unsupported window_type: {window_type}")
    return window.astype(np.float32)


def stft(waveform: np.ndarray, frame_size: int, hop: int, window: np.ndarray) -> np.ndarray:
    if waveform.size < frame_size:
        return np.empty((0, frame_size // 2 + 1), dtype=np.complex64)
    count = 1 + (waveform.size - frame_size) // hop
    indices = np.arange(count)[:, None] * hop + np.arange(frame_size)[None, :]
    frames = waveform[indices] * window[None, :]
    # pocketfft uses FP32; NumPy's FFT is FP64, so round the result back to FP32.
    return np.fft.rfft(frames, n=frame_size, axis=-1).astype(np.complex64)


def istft(
    spectrum: np.ndarray,
    frame_size: int,
    hop: int,
    window_ext: np.ndarray,
) -> np.ndarray:
    """Reproduce the SDK's pairwise iFFT, windowed OLA and normalization."""
    frames = spectrum.shape[0]
    if frames < 2:
        return np.empty(0, dtype=np.float32)

    window = window_ext[:frame_size]
    window2 = window_ext * window_ext
    lookup_size = frame_size + hop
    positions = np.arange(lookup_size)
    coefficient_index = positions % (frame_size + 1)
    periodic_index = positions % frame_size
    valid = window_ext[coefficient_index] > np.float32(1.0e-5)
    addition = np.zeros(lookup_size, dtype=np.float32)
    overlap = (positions > hop) & (positions < lookup_size - hop)
    addition[overlap] = window2[(positions[overlap] - hop) % (frame_size + 1)]
    denominator = window2[periodic_index] + addition

    output = np.empty((frames - 1) * hop, dtype=np.float32)
    for frame in range(frames - 1):
        pair = spectrum[frame : frame + 2].copy()
        pair[:, 0] = pair[:, 0].real
        if frame_size % 2 == 0:
            pair[:, -1] = pair[:, -1].real
        time = np.fft.irfft(pair, n=frame_size, axis=-1).astype(np.float32)
        time *= window[None, :]

        lookup = np.zeros(lookup_size, dtype=np.float32)
        lookup[:frame_size] += time[0]
        lookup[hop : hop + frame_size] += time[1]
        lookup[valid] /= denominator[valid]
        output[frame * hop : (frame + 1) * hop] = lookup[hop : 2 * hop]
    return output


def apply_discriminative_mask(noisy: np.ndarray, compressed: np.ndarray, complex_mask: bool) -> np.ndarray:
    k = np.float32(10.0)
    limit = np.float32(9.9)

    def decompress(part: np.ndarray) -> np.ndarray:
        part = np.where(
            part >= limit,
            limit,
            np.where(part <= -limit, -limit, np.where(np.abs(part) < limit, part, np.float32(0.0))),
        )
        return -k * np.log((k - part) / (k + part))

    mask = np.empty_like(compressed)
    mask.real = decompress(compressed.real)
    mask.imag = decompress(compressed.imag)
    magnitude = np.sqrt(mask.real * mask.real + mask.imag * mask.imag)
    enhanced = np.empty_like(noisy)
    if complex_mask:
        scale = np.maximum(magnitude, np.float32(1.0))
        mask_real = mask.real / scale
        mask_imag = mask.imag / scale
        enhanced.real = noisy.real * mask_real - noisy.imag * mask_imag
        enhanced.imag = noisy.real * mask_imag + noisy.imag * mask_real
    else:
        # fast8 uses only the decompressed mask magnitude, capped at one.
        multiplier = np.minimum(magnitude, np.float32(1.0))
        enhanced.real = noisy.real * multiplier
        enhanced.imag = noisy.imag * multiplier
    return enhanced


class EnhanceReference:
    def __init__(self, model_path: Path, config_path: Path):
        if config_path.is_dir():
            config_path = config_path / "config.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(config_path)
        with config_path.open("r", encoding="utf-8") as source:
            config = yaml.safe_load(source)
        if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
            raise ValueError("config must contain a model mapping")
        features = config["feature_params"]
        inference = config.get("inference", {})

        self.sample_rate = int(features["sampling_freq"])
        self.frame_size = self._samples(features["frame_size_ms"], self.sample_rate)
        self.hop = self._samples(features["frame_stride_ms"], self.sample_rate)
        self.n_fft = self.frame_size
        self.num_bins = self.n_fft // 2 + 1
        self.window_ext = periodic_window(self.frame_size, features["window_type"])
        self.model_type = inference.get("model_type", DISCRIMINATIVE)
        if self.model_type not in (DISCRIMINATIVE, HYBRID, FAST8):
            raise ValueError(f"unsupported model_type: {self.model_type}")
        self.fast8 = self.model_type == FAST8
        self.context_length = int(config["model"].get("model_input_ctx_len", 0))
        self.skip_zeroed_chunks = bool(inference.get("skip_zeroed_chunks", False))
        threads = int(inference.get("engine_num_threads", 1))
        if self.sample_rate <= 0 or self.frame_size <= 0 or self.hop <= 0 or threads <= 0:
            raise ValueError("sample rate, frame sizes and engine threads must be positive")

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.output_names = [item.name for item in self.session.get_outputs()]
        expected = 5 if self.fast8 else (9 if self.model_type == HYBRID else 8)
        if len(self.input_names) != expected or len(self.output_names) != expected:
            raise ValueError(f"{self.model_type} requires {expected} inputs and outputs")
        first_shape = self.session.get_inputs()[0].shape
        expected_rank = 3 if self.fast8 else 4
        if len(first_shape) != expected_rank:
            raise ValueError(f"unexpected model input shape: {first_shape}")
        model_bins = int(first_shape[1] if self.fast8 or self.model_type == HYBRID else first_shape[2])
        if model_bins != self.num_bins:
            raise ValueError(f"model has {model_bins} bins, config requires {self.num_bins}")

        # fast8 has only LSTM h/c and two convolution histories, all zero-initialized.
        # The 48 kHz models additionally use the SNR sentinel/gamma initial values.
        initial_values = (0.0, 0.0, 0.0, 0.0) if self.fast8 else (0.0, -1.0, 1.0, -1.0, 1.0, 0.0, 0.0)
        self.states = [
            np.full(self._concrete_shape(item.shape), value, dtype=np.float32)
            for item, value in zip(self.session.get_inputs()[1:], initial_values)
        ]
        if self.model_type == HYBRID:
            self.states.append(
                np.zeros(self._concrete_shape(self.session.get_inputs()[8].shape), dtype=np.float32)
            )
        self.state_history = [[] for _ in self.states]
        self.mask_history = []

        self.previous_input: np.ndarray | None = None
        self.previous_spectrum: np.ndarray | None = None
        self.previous_feature_count = 0

    @staticmethod
    def _samples(milliseconds: int, sample_rate: int) -> int:
        return int(math.floor(float(milliseconds) * sample_rate / 1000.0 + 0.5))

    @staticmethod
    def _concrete_shape(shape: list[int | str]) -> tuple[int, ...]:
        result = tuple(1 if isinstance(dim, int) and dim < 0 else int(dim) for dim in shape)
        if any(dim <= 0 for dim in result):
            raise ValueError(f"invalid state shape: {shape}")
        return result

    def _infer(self, spectrum: np.ndarray) -> tuple[np.ndarray, bool]:
        frames, bins = spectrum.shape
        if bins != self.num_bins:
            raise ValueError(f"got {bins} bins, expected {self.num_bins}")
        if self.fast8 or self.model_type == DISCRIMINATIVE:
            magnitude = np.sqrt(spectrum.real * spectrum.real + spectrum.imag * spectrum.imag)
            if self.fast8:
                features = np.ascontiguousarray(magnitude.T[None, :, :], dtype=np.float32)
            else:
                features = np.ascontiguousarray(magnitude.T[None, None, :, :], dtype=np.float32)
        else:
            features = np.empty((1, bins, frames, 2), dtype=np.float32)
            features[0, :, :, 0] = spectrum.real.T
            features[0, :, :, 1] = spectrum.imag.T

        if self.previous_feature_count == self.context_length + 1:
            self.previous_feature_count -= 1
        feed = dict(zip(self.input_names, [features, *self.states]))
        outputs = self.session.run(self.output_names, feed)
        self.states = [np.asarray(value, dtype=np.float32) for value in outputs[:-1]]
        for history, value in zip(self.state_history, self.states):
            history.append(value.copy())

        ri = np.asarray(outputs[-1], dtype=np.float32)
        self.mask_history.append(ri.copy())
        if ri.size != bins * frames * 2 or ri.shape[-1] != 2 or ri.shape[-2] != frames:
            raise ValueError(f"unexpected spectrum output shape: {ri.shape}")
        ri = ri.reshape(bins, frames, 2)
        enhanced = np.empty((frames, bins), dtype=np.complex64)
        enhanced.real = ri[:, :, 0].T
        enhanced.imag = ri[:, :, 1].T
        if self.fast8 or self.model_type == DISCRIMINATIVE:
            enhanced = apply_discriminative_mask(spectrum, enhanced, complex_mask=self.model_type == DISCRIMINATIVE)

        warming_up = self.previous_feature_count < self.context_length
        self.previous_feature_count += 1
        return enhanced, warming_up

    def process(self, chunk: np.ndarray, allow_zero_shortcut: bool = True) -> np.ndarray:
        if chunk.shape != (self.hop,) or not np.isfinite(chunk).all():
            raise ValueError(f"each input chunk must contain {self.hop} finite samples")
        if self.previous_input is None:
            # SDK prepare_first_input_frame: zero, reversed hop, then skip chunk[0].
            waveform = np.concatenate((np.zeros(1, dtype=np.float32), chunk[::-1], chunk[1:]))
        else:
            waveform = np.concatenate((self.previous_input, chunk))
        self.previous_input = chunk.copy()
        if allow_zero_shortcut and self.skip_zeroed_chunks and not np.any(chunk):
            return chunk.copy()

        spectrum = stft(waveform, self.frame_size, self.hop, self.window_ext[: self.frame_size])
        if spectrum.shape[0] == 0:
            raise ValueError("input waveform produced no STFT frames")
        enhanced, warming_up = self._infer(spectrum)
        if warming_up:
            return np.zeros(self.hop, dtype=np.float32)

        if self.previous_spectrum is None:
            if spectrum.shape[0] == 1:
                self.previous_spectrum = enhanced[0].copy()
                return np.zeros(self.hop, dtype=np.float32)
            output = istft(enhanced, self.frame_size, self.hop, self.window_ext)
            self.previous_spectrum = enhanced[-1].copy()
            return output

        joined = np.concatenate((self.previous_spectrum[None, :], enhanced), axis=0)
        output = istft(joined, self.frame_size, self.hop, self.window_ext)
        self.previous_spectrum = enhanced[-1].copy()
        return output

    def run(self, audio: np.ndarray) -> dict[str, np.ndarray]:
        sample_count = audio.size
        chunks = (sample_count + self.hop - 1) // self.hop
        if chunks == 0:
            empty = np.empty(0, dtype=np.float32)
            return {
                "streaming": empty,
                "streaming_chunks": np.empty((0, self.hop), dtype=np.float32),
                "streaming_tail": empty,
                "offline": empty,
                "offline_chunked": np.empty((0, self.hop), dtype=np.float32),
            }
        padded = np.pad(audio, (0, chunks * self.hop - sample_count))
        input_outputs = [self.process(padded[offset : offset + self.hop]) for offset in range(0, padded.size, self.hop)]
        flush_outputs = [
            self.process(np.zeros(self.hop, dtype=np.float32), allow_zero_shortcut=False)
            for _ in range(self.context_length + 1)
        ]
        outputs = input_outputs + flush_outputs
        if any(output.shape != (self.hop,) for output in outputs):
            raise RuntimeError("SDK framing did not produce one hop per call for this configuration")
        if not np.all(input_outputs[0] == 0.0):
            raise RuntimeError("the SDK first input chunk must warm up with a zero hop")

        streaming_chunks = np.stack(outputs).astype(np.float32, copy=False)
        streaming = streaming_chunks.reshape(-1)
        streaming_tail = np.concatenate(flush_outputs).astype(np.float32, copy=False)
        latency_frames = self.context_length + 1
        latency = latency_frames * self.hop
        if streaming.size != (chunks + latency_frames) * self.hop:
            raise RuntimeError("unexpected streaming output length")
        offline_chunked = streaming[latency:].reshape(chunks, self.hop).copy()
        offline = offline_chunked.reshape(-1)[:sample_count].copy()

        result = {
            "streaming": streaming,
            "streaming_chunks": streaming_chunks,
            "streaming_tail": streaming_tail,
            "offline": offline,
            "offline_chunked": offline_chunked,
        }
        for name, value in result.items():
            if not np.isfinite(value).all():
                raise RuntimeError(f"{name} contains non-finite output")
        return result


def rms(value: np.ndarray) -> float:
    return float(np.sqrt(np.mean(value.astype(np.float64) ** 2))) if value.size else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="ONNX model weights")
    parser.add_argument("--config", type=Path, required=True, help="YAML file or directory containing config.yaml")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=Path, help="mono PCM WAV at the model sample rate")
    source.add_argument("--synthetic", type=int, metavar="SAMPLES", help="generate a deterministic sine signal")
    parser.add_argument("--out", type=Path, required=True, help="output NPZ")
    parser.add_argument("--mode", choices=("offline", "streaming", "both"), default="both")
    args = parser.parse_args()

    model_path = args.model.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    reference = EnhanceReference(model_path, args.config.expanduser().resolve())
    if args.synthetic is not None:
        audio = synthetic_audio(args.synthetic, reference.sample_rate)
    else:
        audio = read_wav(args.audio, reference.sample_rate)
    result = reference.run(audio)

    arrays: dict[str, np.ndarray] = {
        "input": audio,
        "sample_rate": np.asarray(reference.sample_rate, dtype=np.int64),
        "frame_size": np.asarray(reference.frame_size, dtype=np.int64),
        "hop": np.asarray(reference.hop, dtype=np.int64),
        "n_fft": np.asarray(reference.n_fft, dtype=np.int64),
        "num_bins": np.asarray(reference.num_bins, dtype=np.int64),
        "model_type": np.asarray(reference.model_type),
        "latency_frames": np.asarray(reference.context_length + 1, dtype=np.int64),
        "input_chunk_count": np.asarray(result["offline_chunked"].shape[0], dtype=np.int64),
    }
    if reference.fast8:
        arrays["predicted_mask"] = np.stack(reference.mask_history).astype(np.float32)
        for index, (name, history) in enumerate(zip(("fb_h", "fb_c", "fb_conv1_buf", "fb_conv3_buf"), reference.state_history)):
            arrays[name + "_history"] = np.stack(history).astype(np.float32)
            arrays["final_" + name] = reference.states[index].copy()
    if args.mode in ("offline", "both"):
        arrays["offline"] = result["offline"]
        arrays["offline_chunked"] = result["offline_chunked"]
    if args.mode in ("streaming", "both"):
        arrays["streaming"] = result["streaming"]
        arrays["streaming_chunks"] = result["streaming_chunks"]
        arrays["streaming_tail"] = result["streaming_tail"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as destination:
        np.savez_compressed(destination, **arrays)

    print(
        f"model={reference.model_type} rate={reference.sample_rate} frame={reference.frame_size} "
        f"hop={reference.hop} fft={reference.n_fft} bins={reference.num_bins} chunks={arrays['input_chunk_count']}"
    )
    print(f"input samples={audio.size} finite={np.isfinite(audio).all()} rms={rms(audio):.9g}")
    for name in arrays:
        if name in ("input", "sample_rate", "frame_size", "hop", "n_fft", "num_bins", "model_type", "latency_frames", "input_chunk_count"):
            continue
        value = arrays[name]
        print(f"{name} shape={value.shape} finite={np.isfinite(value).all()} rms={rms(value):.9g}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
