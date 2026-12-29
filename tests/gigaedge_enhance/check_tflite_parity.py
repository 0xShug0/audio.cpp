#!/usr/bin/env python3
"""Compare shipped 48 kHz ONNX and TFLite GigaEdge Enhance references."""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from ai_edge_litert.interpreter import Interpreter
from run_python_reference import (
    DISCRIMINATIVE, HYBRID, EnhanceReference, apply_discriminative_mask, periodic_window,
    synthetic_audio,
)


class TfliteEnhanceReference(EnhanceReference):
    def __init__(self, model_path: pathlib.Path, config_path: pathlib.Path):
        if config_path.is_dir():
            config_path = config_path / "config.yaml"
        import yaml
        with config_path.open("r", encoding="utf-8") as source:
            config = yaml.safe_load(source)
        features = config["feature_params"]
        inference = config.get("inference", {})
        self.sample_rate = int(features["sampling_freq"])
        self.frame_size = self._samples(features["frame_size_ms"], self.sample_rate)
        self.hop = self._samples(features["frame_stride_ms"], self.sample_rate)
        self.n_fft = self.frame_size
        self.num_bins = self.n_fft // 2 + 1
        self.window_ext = periodic_window(self.frame_size, features["window_type"])
        self.model_type = inference.get("model_type", DISCRIMINATIVE)
        if self.model_type not in (DISCRIMINATIVE, HYBRID):
            raise ValueError(f"unsupported TFLite model_type: {self.model_type}")
        self.context_length = int(config["model"].get("model_input_ctx_len", 0))
        self.skip_zeroed_chunks = bool(inference.get("skip_zeroed_chunks", False))
        threads = int(inference.get("engine_num_threads", 1))
        self.interpreter = Interpreter(model_path=str(model_path), num_threads=threads)
        self.interpreter.allocate_tensors()
        self.runner = self.interpreter.get_signature_runner()
        signature = self.interpreter.get_signature_list()["serving_default"]
        self.expected_outputs = list(signature["outputs"])
        details = {}
        for item in self.interpreter.get_input_details():
            name = item["name"]
            logical = name[len("serving_default_"):-2] if name.startswith("serving_default_") and name.endswith(":0") else name
            details[logical] = np.zeros(item["shape"].tolist(), np.float32)
        self.input_shapes = {key: tuple(value.shape) for key, value in details.items()}
        expected = 9 if self.model_type == HYBRID else 8
        if len(self.input_shapes) != expected or len(self.expected_outputs) != expected:
            raise ValueError("unexpected TFLite signature")

        input_name = "noisy_mag_in" if self.model_type == DISCRIMINATIVE else "noisy_ri_in"
        self.states = {
            input_name: np.zeros(self.input_shapes[input_name], np.float32),
            "prev_fb_hidden_in": np.zeros(self.input_shapes["prev_fb_hidden_in"], np.float32),
            "prev_fb_snr_noise_psd_in": np.full(self.input_shapes["prev_fb_snr_noise_psd_in"], -1.0, np.float32),
            "prev_fb_snr_noise_pg_in": np.ones(self.input_shapes["prev_fb_snr_noise_pg_in"], np.float32),
            "prev_sb_snr_noise_psd_in": np.full(self.input_shapes["prev_sb_snr_noise_psd_in"], -1.0, np.float32),
            "prev_sb_snr_noise_pg_in": np.ones(self.input_shapes["prev_sb_snr_noise_pg_in"], np.float32),
            "prev_fb_conv1_buf_in": np.zeros(self.input_shapes["prev_fb_conv1_buf_in"], np.float32),
            "prev_fb_conv3_buf_in": np.zeros(self.input_shapes["prev_fb_conv3_buf_in"], np.float32),
        }
        if self.model_type == HYBRID:
            self.states["prev_stage2_hidden_in"] = np.zeros(self.input_shapes["prev_stage2_hidden_in"], np.float32)
        self.previous_input: np.ndarray | None = None
        self.previous_spectrum: np.ndarray | None = None
        self.previous_feature_count = 0

    def _infer(self, spectrum: np.ndarray):
        frames, bins = spectrum.shape
        if bins != self.num_bins or frames != 1:
            raise ValueError(f"TFLite reference takes one frame of {self.num_bins} bins, got {(frames, bins)}")
        if self.model_type == DISCRIMINATIVE:
            magnitude = np.sqrt(spectrum.real * spectrum.real + spectrum.imag * spectrum.imag)
            self.states["noisy_mag_in"][0, :, 0] = magnitude[0].astype(np.float32)
        else:
            self.states["noisy_ri_in"][0, :, 0, 0] = spectrum[0].real.astype(np.float32)
            self.states["noisy_ri_in"][0, :, 0, 1] = spectrum[0].imag.astype(np.float32)
        outputs = self.runner(**self.states)
        state_keys = [
            ("prev_fb_hidden_in", "cur_fb_hidden_out"),
            ("prev_fb_snr_noise_psd_in", "cur_fb_snr_noise_psd_out"),
            ("prev_fb_snr_noise_pg_in", "cur_fb_snr_noise_pg_out"),
            ("prev_sb_snr_noise_psd_in", "cur_sb_snr_noise_psd_out"),
            ("prev_sb_snr_noise_pg_in", "cur_sb_snr_noise_pg_out"),
            ("prev_fb_conv1_buf_in", "cur_fb_conv1_buf_out"),
            ("prev_fb_conv3_buf_in", "cur_fb_conv3_buf_out"),
        ]
        if self.model_type == HYBRID:
            state_keys.append(("prev_stage2_hidden_in", "cur_stage2_hidden_out"))
        for target, source in state_keys:
            self.states[target] = np.asarray(outputs[source], np.float32)
        predicted = np.asarray(
            outputs["predicted_mask_out" if self.model_type == DISCRIMINATIVE else "predicted_ri_out"],
            np.float32,
        )
        if predicted.size != bins * 2:
            raise ValueError(f"unexpected spectrum output shape: {predicted.shape}")
        predicted = predicted.reshape(bins, frames, 2)
        enhanced = np.empty((frames, bins), np.complex64)
        enhanced.real = predicted[:, :, 0].T
        enhanced.imag = predicted[:, :, 1].T
        if self.model_type == DISCRIMINATIVE:
            enhanced = apply_discriminative_mask(spectrum, enhanced, complex_mask=True)
        warming_up = self.previous_feature_count < self.context_length
        self.previous_feature_count += 1
        return enhanced, warming_up


def compare(name: str, actual: np.ndarray, expected: np.ndarray, tolerance: float) -> float:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape {actual.shape} != {expected.shape}")
    difference = actual.astype(np.float64) - expected.astype(np.float64)
    maximum = float(np.max(np.abs(difference)))
    rms = float(np.sqrt(np.mean(difference * difference)))
    print(f"  {name}: max_abs={maximum:.9g} rmse={rms:.9g}")
    if maximum > tolerance:
        raise AssertionError(f"{name}: max|Δ| {maximum:.9g} exceeds tolerance {tolerance:.9g}")
    return maximum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=pathlib.Path, required=True,
                        help="local ai-sage/GigaEdge-Enhance checkout")
    parser.add_argument("--samples", type=int, default=4800, help="deterministic synthetic samples")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    if args.samples <= 0 or not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("--samples and --tolerance must be positive finite values")

    for checkpoint in ("quality48", "hybrid48"):
        onnx_dir = source / checkpoint / "onnx"
        tflite_model = source / checkpoint / "tflite/model.tflite"
        if not (onnx_dir / "model.onnx").is_file() or not tflite_model.is_file():
            raise FileNotFoundError(f"{checkpoint}: ONNX or TFLite model is missing under {source}")
        onnx_reference = EnhanceReference(onnx_dir / "model.onnx", onnx_dir / "config.yaml")
        tflite_reference = TfliteEnhanceReference(tflite_model, onnx_dir / "config.yaml")
        if onnx_reference.sample_rate != 48000 or tflite_reference.sample_rate != onnx_reference.sample_rate:
            raise ValueError(f"{checkpoint}: unexpected sample rate")
        audio = synthetic_audio(args.samples, onnx_reference.sample_rate)
        onnx_result = onnx_reference.run(audio)
        tflite_result = tflite_reference.run(audio)
        print(f"{checkpoint} ONNX vs TFLite ({args.samples} samples):")
        for key in ("offline", "offline_chunked", "streaming", "streaming_chunks", "streaming_tail"):
            compare(key, tflite_result[key], onnx_result[key], args.tolerance)


if __name__ == "__main__":
    main()
