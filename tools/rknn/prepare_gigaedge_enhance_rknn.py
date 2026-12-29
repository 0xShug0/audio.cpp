#!/usr/bin/env python3
"""Build a trimmed GigaEdge Enhance quality48 RKNN suffix engine.

The host keeps the mel/SNR/Fourier/film prefix.  This tool loads the shipped
ONNX weights into the training repository's streaming model, exports only its
``fb_model`` and ``blender`` suffix at one frame, and checks the seam against
both the full PyTorch model and the shipped ONNX graph.

Examples (paths are intentionally supplied by the caller)::

    python tools/rknn/prepare_gigaedge_enhance_rknn.py \
        --onnx /path/to/quality48/onnx/model.onnx \
        --train-src /path/to/giga-edge-enhance/train \
        --output quality48-trimmed.rknn

    python tools/rknn/prepare_gigaedge_enhance_rknn.py \
        --onnx /path/to/quality48/onnx/model.onnx \
        --train-src /path/to/giga-edge-enhance/train \
        --skip-rknn --output quality48-trimmed.onnx

The RKNN build uses the toolkit's default non-quantized FP16 mode and
``do_quantization=False`` through :func:`rknn_build.build_engine`.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
import tempfile
import types
from collections import Counter
from pathlib import Path

if sys.version_info < (3, 10):
    raise SystemExit(
        "ERROR: GigaEdge Enhance RKNN conversion requires Python >= 3.10 "
        "(the training streaming modules use PEP 604 annotations)"
    )

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - depends on the converter venv
    raise SystemExit("ERROR: numpy is required by the GigaEdge Enhance converter") from exc
try:
    import onnx
except ImportError as exc:  # pragma: no cover - depends on the converter venv
    raise SystemExit("ERROR: onnx is required by the GigaEdge Enhance converter") from exc
try:
    import torch
except ImportError as exc:  # pragma: no cover - depends on the converter venv
    raise SystemExit("ERROR: PyTorch is required to load and export the streaming model") from exc

TOOL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOL_DIR))
try:
    from rknn_build import report_engine
except ImportError as exc:  # pragma: no cover - repository layout error
    raise SystemExit(f"ERROR: cannot import tools/rknn/rknn_build.py: {exc}") from exc

FULL_INPUT_NAMES = [
    "noisy_mag_in",
    "prev_fb_hidden_in",
    "prev_fb_snr_noise_psd_in",
    "prev_fb_snr_noise_pg_in",
    "prev_sb_snr_noise_psd_in",
    "prev_sb_snr_noise_pg_in",
    "prev_fb_conv1_buf_in",
    "prev_fb_conv3_buf_in",
]
FULL_OUTPUT_NAMES = [
    "cur_fb_hidden_out",
    "cur_fb_snr_noise_psd_out",
    "cur_fb_snr_noise_pg_out",
    "cur_sb_snr_noise_psd_out",
    "cur_sb_snr_noise_pg_out",
    "cur_fb_conv1_buf_out",
    "cur_fb_conv3_buf_out",
    "predicted_mask_out",
]
TRIMMED_INPUT_NAMES = [
    "gee_mel_fb_in",
    "gee_mel_mod",
    "gee_sb_scale",
    "gee_sb_bias",
    "gee_prev_hidden",
    "gee_prev_conv1",
    "gee_prev_conv3",
]
TRIMMED_INPUT_SHAPES = [
    [1, 160, 1],
    [1, 160, 1],
    [1, 160, 1],
    [1, 160, 1],
    [2, 1, 256],
    [1, 320, 2],
    [1, 320, 2],
]
TRIMMED_OUTPUT_NAMES = [
    "gee_hidden_out",
    "gee_conv1_out",
    "gee_conv3_out",
    "gee_mask_out",
]
TRIMMED_OUTPUT_SHAPES = [
    [2, 1, 256],
    [1, 320, 2],
    [1, 320, 2],
    [1, 769, 1, 2],
]
# These are the operators excluded by the RKNN 2.3.2 contract or by this
# fixed-suffix export.  Custom domains are rejected separately below.
FORBIDDEN_OPS = {
    "Abs", "Neg", "Loop", "If", "Where", "ReduceL2", "Einsum",
    "SequenceEmpty", "SequenceInsert", "ConcatFromSequence",
    "SequenceConstruct", "SequenceAt", "SequenceErase", "SequenceLength",
    "SequenceMap", "SplitToSequence", "QLinearConv", "ConvInteger",
    "DynamicQuantizeLinear", "MatMulInteger", "RNN", "Scan", "STFT",
}


class _MelScaleStub(torch.nn.Module):
    """Small torchaudio replacement; the shipped mel matrix is loaded below."""

    def __init__(self, n_mels, sample_rate, f_min, f_max, n_stft):
        super().__init__()
        self.register_buffer("fb", torch.zeros(n_stft // 2 + 1, n_mels))

    def forward(self, x):
        if x.dim() == 4:
            return torch.matmul(self.fb.t(), x.squeeze(1)).unsqueeze(1)
        return torch.matmul(self.fb.t(), x)


def _melscale_fbanks_stub(n_freqs, f_min, f_max, n_mels, sample_rate, norm=None, mel_scale="htk"):
    # The quality48 package import also imports the hybrid module.  Its matrix
    # is not used here; all quality48 mel weights come from the ONNX file.
    return torch.eye(n_freqs, n_mels)


def _install_torchaudio_stubs() -> None:
    """Install only the two torchaudio symbols needed by the training imports."""
    torchaudio = types.ModuleType("torchaudio")
    transforms = types.ModuleType("torchaudio.transforms")
    functional = types.ModuleType("torchaudio.functional")
    transforms.MelScale = _MelScaleStub
    functional.melscale_fbanks = _melscale_fbanks_stub
    torchaudio.transforms = transforms
    torchaudio.functional = functional
    sys.modules["torchaudio"] = torchaudio
    sys.modules["torchaudio.transforms"] = transforms
    sys.modules["torchaudio.functional"] = functional


def _load_converter():
    path = TOOL_DIR.parent / "gguf" / "gigaedge_enhance_convert.py"
    if not path.is_file():
        raise SystemExit(f"ERROR: converter not found at {path}")
    spec = importlib.util.spec_from_file_location("gigaedge_enhance_convert", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"ERROR: cannot load converter module from {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        raise SystemExit(f"ERROR: converter dependencies are missing: {exc}") from exc
    return module


def _training_class(train_src: Path):
    required = [
        "conversion/streaming/torch_models/__init__.py",
        "conversion/streaming/torch_models/discriminative.py",
        "conversion/streaming/torch_models/sequence_model.py",
        "conversion/streaming/torch_models/hybrid.py",
        "conversion/streaming/torch_models/generator.py",
        "models/base.py",
        "models/discriminative/model.py",
        "models/hybrid/generator.py",
    ]
    missing = [name for name in required if not (train_src / name).is_file()]
    if missing:
        raise SystemExit(
            f"ERROR: --train-src {train_src} is missing required files: {', '.join(missing)}"
        )
    _install_torchaudio_stubs()
    sys.path.insert(0, str(train_src))
    try:
        from conversion.streaming.torch_models.discriminative import OneStepDiscriminative
    except (ImportError, ModuleNotFoundError, AttributeError) as exc:
        raise SystemExit(
            f"ERROR: cannot import OneStepDiscriminative from {train_src}; "
            f"check the training source and torch/torchaudio dependencies: {exc}"
        ) from exc
    return OneStepDiscriminative


def _load_model(onnx_path: Path, train_src: Path):
    if not onnx_path.is_file():
        raise SystemExit(f"ERROR: ONNX file does not exist: {onnx_path}")
    if not train_src.is_dir():
        raise SystemExit(f"ERROR: --train-src is not a directory: {train_src}")
    try:
        onnx_model = onnx.load(str(onnx_path))
    except Exception as exc:
        raise SystemExit(f"ERROR: cannot read ONNX model {onnx_path}: {exc}") from exc
    converter = _load_converter()
    try:
        converter.validate_topology(onnx_model, "denoiser_discr_web_model")
    except Exception as exc:
        raise SystemExit(f"ERROR: quality48 topology validation failed: {exc}") from exc

    graph_weights = converter.GraphWeights(onnx_model)
    initializer_names = {value.name for value in onnx_model.graph.initializer}
    raw = {
        name: np.array(value)
        for name, value in graph_weights.values.items()
        if name in initializer_names
    }
    gru = {}
    converter._extract_grus(graph_weights, gru, {})
    mapped = dict(raw)
    # _extract_grus returns PyTorch/ggml [reset, update, new] order.
    for key, value in gru.items():
        binding_prefix = "fb_model.gru."
        if not key.startswith(binding_prefix) or "_l" not in key[len(binding_prefix):]:
            raise SystemExit(f"ERROR: unexpected quality48 GRU binding name: {key}")
        field, layer = key[len(binding_prefix):].rsplit("_l", 1)
        # The training streaming module names its two layers gru_0/gru_1 with _l0 tensors.
        mapped[f"fb_model.gru_{layer}.{field}_l0"] = value

    OneStepDiscriminative = _training_class(train_src)
    model = OneStepDiscriminative(
        num_freqs=769,
        num_mels=160,
        fb_model_hidden_size=256,
        fb_output_activate_function="Tanh",
    ).eval()
    model.fuse_special()
    if "mel_scale.fb" not in raw:
        raise SystemExit("ERROR: shipped ONNX has no mel_scale.fb initializer")
    model.mel_scale.fb = torch.from_numpy(np.ascontiguousarray(raw["mel_scale.fb"]))

    expected = model.state_dict()
    state = {}
    missing = []
    shape_errors = []
    for key, tensor in expected.items():
        value = mapped.get(key)
        if value is None:
            missing.append(key)
            continue
        value = torch.from_numpy(np.ascontiguousarray(value))
        if tuple(value.shape) != tuple(tensor.shape):
            shape_errors.append((key, tuple(value.shape), tuple(tensor.shape)))
        else:
            state[key] = value
    if missing or shape_errors or len(state) != len(expected):
        raise SystemExit(
            f"ERROR: strict ONNX-to-streaming weight mapping failed; "
            f"missing={missing}, shape_errors={shape_errors}"
        )
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise SystemExit(f"ERROR: strict streaming state-dict load failed: {exc}") from exc
    model.eval()
    return model


def _host_prefix(model, noisy_mag, states):
    """Reproduce OneStepDiscriminative's host-side prefix through the film layers."""
    (
        _prev_hidden,
        prev_fb_noise,
        prev_fb_gamma,
        prev_sb_noise,
        prev_sb_gamma,
        _prev_b1,
        _prev_b3,
    ) = states
    mel = model.mel_scale(noisy_mag)
    mel = model.fb_norm(mel).squeeze(1)
    eps = model.snr_emb_fb.eps
    px0 = (mel[:, :, 0] ** 2).clamp_min(eps)
    prev_fb_noise = torch.where(prev_fb_noise < 0.0, px0, prev_fb_noise)
    prev_sb_noise = torch.where(prev_sb_noise < 0.0, px0, prev_sb_noise)
    ones = torch.ones(px0.shape[0], px0.shape[1], dtype=px0.dtype, device=px0.device)
    prev_fb_gamma = torch.where(prev_fb_gamma < 0.0, ones, prev_fb_gamma)
    prev_sb_gamma = torch.where(prev_sb_gamma < 0.0, ones, prev_sb_gamma)

    snr_fb, _fb_noise_new, _fb_gamma_new = model.snr_emb_fb(
        mel, prev_fb_noise, prev_fb_gamma
    )
    film_fb = model.fb_film(snr_fb)
    gamma_fb, beta_fb = torch.chunk(film_fb, 2, dim=1)
    mel_fb_in = mel * (1.0 + gamma_fb) + beta_fb

    snr_sb, _sb_noise_new, _sb_gamma_new = model.snr_emb_sb(
        mel, prev_sb_noise, prev_sb_gamma
    )
    film_sb = model.sb_film(snr_sb)
    gamma_sb = film_sb[:, 0, :, :]
    beta_sb = film_sb[:, 1, :, :]
    mel_mod = mel * (1.0 + gamma_sb) + beta_sb
    return mel_fb_in, mel_mod, 1.0 + gamma_sb, beta_sb


class TrimmedSuffix(torch.nn.Module):
    """The RKNN side of the quality48 seam: fb_model followed by blender."""

    def __init__(self, model):
        super().__init__()
        self.fb_model = model.fb_model
        self.blender = model.blender

    def forward(
        self,
        gee_mel_fb_in,
        gee_mel_mod,
        gee_sb_scale,
        gee_sb_bias,
        gee_prev_hidden,
        gee_prev_conv1,
        gee_prev_conv3,
    ):
        fb_out, hidden_out = self.fb_model(gee_mel_fb_in, gee_prev_hidden)
        fb_mod = fb_out * gee_sb_scale + gee_sb_bias
        mask_out, conv1_out, conv3_out = self.blender(
            gee_mel_mod, fb_mod, gee_prev_conv1, gee_prev_conv3
        )
        return hidden_out, conv1_out, conv3_out, mask_out


def _as_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _check_close(label, actual, expected, tolerance=1.0e-4, relative_tolerance=1.0e-6) -> None:
    actual = _as_numpy(actual)
    expected = _as_numpy(expected)
    if actual.shape != expected.shape:
        raise RuntimeError(f"{label}: shape {actual.shape} != {expected.shape}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise RuntimeError(f"{label}: non-finite output")
    difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    maximum = float(difference.max()) if difference.size else 0.0
    scale = float(np.abs(expected.astype(np.float64)).max()) if expected.size else 0.0
    allowed = tolerance + relative_tolerance * scale
    print(f"  {label}: max|delta|={maximum:.3e} allowed={allowed:.3e}")
    if maximum > allowed:
        raise RuntimeError(f"{label}: max|delta| {maximum:.3e} exceeds {allowed:.1e}")


def _ort_session(path: Path):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit("ERROR: onnxruntime is required for the export self-checks") from exc
    try:
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise SystemExit(f"ERROR: cannot create ONNX Runtime session for {path}: {exc}") from exc


def _check_full_and_wrapper(model, wrapper, onnx_path: Path):
    rng = np.random.default_rng(0)
    magnitude = torch.from_numpy(rng.random((1, 1, 769, 1), dtype=np.float32))
    states = (
        torch.zeros(2, 1, 256),
        torch.zeros(1, 160),
        torch.zeros(1, 160),
        torch.zeros(1, 160),
        torch.zeros(1, 160),
        torch.zeros(1, 320, 2),
        torch.zeros(1, 320, 2),
    )
    with torch.no_grad():
        full_outputs = model(magnitude, *states)
        features = _host_prefix(model, magnitude, states)
        wrapper_inputs = (*features, states[0], states[5], states[6])
        wrapper_outputs = wrapper(*wrapper_inputs)

    session = _ort_session(onnx_path)
    input_names = [value.name for value in session.get_inputs()]
    output_names = [value.name for value in session.get_outputs()]
    if input_names != FULL_INPUT_NAMES or output_names != FULL_OUTPUT_NAMES:
        raise RuntimeError("shipped ONNX input/output contract changed")
    feed = {
        name: _as_numpy(value)
        for name, value in zip(input_names, (magnitude, *states))
    }
    reference = session.run(output_names, feed)
    for name, actual, expected in zip(output_names, full_outputs, reference):
        _check_close(f"full PyTorch/ONNX {name}", actual, expected)

    for label, index, actual in zip(
        ("hidden", "conv1", "conv3", "mask"), (0, 5, 6, 7), wrapper_outputs
    ):
        _check_close(f"trimmed/full {label}", actual, full_outputs[index])
    return wrapper_inputs, wrapper_outputs


def _pin_and_check_io(values, names, shapes, kind: str) -> None:
    actual_names = [value.name for value in values]
    if actual_names != names:
        raise RuntimeError(f"trimmed {kind} names {actual_names} != {names}")
    for value, name, shape in zip(values, names, shapes):
        dims = value.type.tensor_type.shape.dim
        if len(dims) != len(shape):
            raise RuntimeError(f"trimmed {kind} {name} has rank {len(dims)}, expected {len(shape)}")
        for dim, expected in zip(dims, shape):
            if dim.HasField("dim_value") and dim.dim_value != expected:
                raise RuntimeError(f"trimmed {kind} {name} has unexpected shape")
            if dim.HasField("dim_param"):
                dim.ClearField("dim_param")
            dim.dim_value = expected


def _validate_trimmed_graph(path: Path) -> None:
    model = onnx.load(str(path))
    _pin_and_check_io(model.graph.input, TRIMMED_INPUT_NAMES, TRIMMED_INPUT_SHAPES, "input")
    _pin_and_check_io(model.graph.output, TRIMMED_OUTPUT_NAMES, TRIMMED_OUTPUT_SHAPES, "output")
    for node in model.graph.node:
        if node.domain not in ("",):
            raise RuntimeError(f"trimmed graph has custom-domain op {node.domain}:{node.op_type}")
        if node.op_type in FORBIDDEN_OPS:
            raise RuntimeError(f"trimmed graph contains forbidden op {node.op_type} at {node.name}")
    grus = [node for node in model.graph.node if node.op_type == "GRU"]
    if len(grus) != 2:
        raise RuntimeError(f"trimmed graph has {len(grus)} GRUs, expected two batch-1 GRUs")
    for node in grus:
        hidden = next((attribute.i for attribute in node.attribute if attribute.name == "hidden_size"), None)
        if hidden != 256:
            raise RuntimeError(f"unexpected GRU hidden size at {node.name}: {hidden}")
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    print("trimmed graph ops:", dict(Counter(node.op_type for node in model.graph.node)))
    print("  inputs:", list(zip(TRIMMED_INPUT_NAMES, TRIMMED_INPUT_SHAPES)))
    print("  outputs:", list(zip(TRIMMED_OUTPUT_NAMES, TRIMMED_OUTPUT_SHAPES)))


def _check_trimmed_ort(path: Path, inputs, expected_outputs) -> None:
    session = _ort_session(path)
    feed = {
        name: _as_numpy(value)
        for name, value in zip(TRIMMED_INPUT_NAMES, inputs)
    }
    actual_outputs = session.run(TRIMMED_OUTPUT_NAMES, feed)
    for name, actual, expected in zip(TRIMMED_OUTPUT_NAMES, actual_outputs, expected_outputs):
        _check_close(f"trimmed ONNX/PyTorch {name}", actual, expected)


def _default_output(onnx_path: Path, skip_rknn: bool) -> Path:
    model_name = onnx_path.parent.parent.name or onnx_path.stem
    return Path(f"{model_name}-trimmed.{'onnx' if skip_rknn else 'rknn'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", type=Path, required=True, help="shipped quality48 ONNX model")
    parser.add_argument("--train-src", type=Path, required=True, help="giga-edge-enhance/train directory")
    parser.add_argument("--output", type=Path, help="output .rknn, or .onnx with --skip-rknn")
    parser.add_argument(
        "--target",
        default="rk3588",
        choices=["rk3588", "rk3576", "rk3562", "rk3566", "rk3568"],
    )
    parser.add_argument("--opt-level", type=int, default=1, help="RKNN graph optimization level")
    parser.add_argument("--skip-rknn", action="store_true", help="export and validate ONNX only")
    parser.add_argument("--verbose", action="store_true", help="verbose RKNN compiler output")
    args = parser.parse_args()

    onnx_path = args.onnx.expanduser().resolve()
    train_src = args.train_src.expanduser().resolve()
    output = args.output.expanduser() if args.output else _default_output(onnx_path, args.skip_rknn)
    expected_suffix = ".onnx" if args.skip_rknn else ".rknn"
    if output.suffix != expected_suffix:
        parser.error(f"--output must end in {expected_suffix}")
    if output.resolve() == onnx_path or (output.exists() and os.path.samefile(output, onnx_path)):
        parser.error("--output must not overwrite the input --onnx checkpoint")

    model = _load_model(onnx_path, train_src)
    wrapper = TrimmedSuffix(model).eval()
    with tempfile.TemporaryDirectory(prefix="gee-quality48-") as temporary:
        trimmed_path = Path(temporary) / "quality48-trimmed.onnx"
        wrapper_inputs, wrapper_outputs = _check_full_and_wrapper(model, wrapper, onnx_path)
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                wrapper_inputs,
                str(trimmed_path),
                input_names=TRIMMED_INPUT_NAMES,
                output_names=TRIMMED_OUTPUT_NAMES,
                opset_version=17,
                do_constant_folding=False,
                dynamo=False,
            )
        _validate_trimmed_graph(trimmed_path)
        _check_trimmed_ort(trimmed_path, wrapper_inputs, wrapper_outputs)
        print("self-checks passed")

        output.parent.mkdir(parents=True, exist_ok=True)
        if args.skip_rknn:
            temporary_output = output.with_name(f".{output.name}.{os.getpid()}.tmp")
            try:
                shutil.copyfile(trimmed_path, temporary_output)
                os.replace(temporary_output, output)
            finally:
                temporary_output.unlink(missing_ok=True)
            report_engine(output)
        else:
            from rknn_build import build_engine

            build_engine(
                trimmed_path,
                output,
                args.target,
                opt_level=args.opt_level,
                verbose=args.verbose,
                gate_label=f"build {output.name}",
            )
            report_engine(output, f"target {args.target}", f"optimization_level {args.opt_level}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
