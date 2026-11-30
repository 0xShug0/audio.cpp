#!/usr/bin/env python3
"""Convert NVIDIA NeMo stt_en_conformer_ctc_small ONNX export to safetensors / GGUF.

Source files: model.onnx and tokens.txt from
huggingface.co/csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small,
revision 808a1d9d688b060b008b4fb50817e0b1cb51e572 (an ONNX export of NVIDIA stt_en_conformer_ctc_small,
weights CC-BY-4.0):
  model.onnx  sha256 441328b21c76594232602e7bb10aad195809502093b39b16ebeba06ef86e0b17
  tokens.txt  sha256 1adce7866285e6a4aac6208b120d5b8e4302b7cae5f2ae541c343097773fd988

Python dependencies: numpy, onnx, safetensors.

Expected inputs (explicit CLI paths):
  --onnx    Path to sherpa-onnx / NeMo exported model.onnx (EncDecCTCModelBPE)
  --tokens  Path to tokens.txt (<piece> <id> lines, 0..vocab_size-1)

Outputs (at least one required):
  --output           Output standalone F32 GGUF path (invokes audiocpp_gguf)
  --safetensors-dir  Output directory for model.safetensors + config.json + tokens.txt
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPEC = REPO_ROOT / "model_specs" / "nemo_conformer_ctc.json"
DEFAULT_AUDIOCPP_GGUF = REPO_ROOT / "build" / "bin" / "audiocpp_gguf"

# Maps ONNX node name patterns for anonymous MatMul/Gemm weights to canonical
# PyTorch/NeMo linear weight tensor names.
_MATMUL_NODE_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"^/pre_encode/out/(?:MatMul|Gemm)$"),
        "encoder.pre_encode.out.weight",
    ),
    (
        re.compile(r"^/layers\.(\d+)/(feed_forward[12])/(linear[12])/(?:MatMul|Gemm)$"),
        "encoder.layers.{0}.{1}.{2}.weight",
    ),
    (
        re.compile(r"^/layers\.(\d+)/self_attn/(linear_(?:q|k|v|pos|out))/(?:MatMul|Gemm)$"),
        "encoder.layers.{0}.self_attn.{1}.weight",
    ),
]


def _load_constants(graph: onnx.GraphProto) -> Dict[str, np.ndarray]:
    constants: Dict[str, np.ndarray] = {}
    for node in graph.node:
        if node.op_type != "Constant" or not node.output:
            continue
        for attr in node.attribute:
            if attr.name == "value" and attr.t is not None:
                constants[node.output[0]] = numpy_helper.to_array(attr.t)
                break
            if attr.name == "value_float":
                constants[node.output[0]] = np.array(attr.f, dtype=np.float32)
                break
            if attr.name == "value_int":
                constants[node.output[0]] = np.array(attr.i, dtype=np.int64)
                break
    return constants


def _canonicalize_initializer_name(name: str) -> str:
    # NeMo ONNX exports wrap LayerNorm and BatchNorm parameters under `.mod.`.
    return name.replace(".mod.", ".")


def _parse_tokens(tokens_path: Path) -> Tuple[List[str], int, int]:
    entries: Dict[int, str] = {}
    for raw_line in tokens_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            continue
        parts = line.rsplit(None, 1)
        if len(parts) != 2:
            raise ValueError(f"invalid tokens.txt line: {line!r}")
        piece, idx_str = parts
        idx = int(idx_str)
        if idx < 0 or idx in entries:
            raise ValueError(f"invalid or duplicate token id {idx} in {tokens_path}")
        entries[idx] = piece
    if not entries:
        raise ValueError(f"tokens file is empty: {tokens_path}")
    max_id = max(entries)
    if len(entries) != max_id + 1:
        raise ValueError(f"tokens.txt ids are not contiguous 0..{max_id}")
    tokens = [entries[i] for i in range(max_id + 1)]
    blank_id = tokens.index("<blk>") if "<blk>" in tokens else len(tokens) - 1
    unk_id = tokens.index("<unk>") if "<unk>" in tokens else -1
    return tokens, blank_id, unk_id


def _subsampled_len(length: int, kernel: int = 3, stride: int = 2, padding: int = 1) -> int:
    t1 = (length + 2 * padding - kernel) // stride + 1
    return (t1 + 2 * padding - kernel) // stride + 1


def _resolve_scalar_from_node_input(
    node: onnx.NodeProto,
    input_index: int,
    initializers: Dict[str, np.ndarray],
    constants: Dict[str, np.ndarray],
) -> Optional[float]:
    if input_index >= len(node.input):
        return None
    name = node.input[input_index]
    arr = initializers.get(name)
    if arr is None:
        arr = constants.get(name)
    if arr is None or arr.size != 1:
        return None
    return float(arr.reshape(-1)[0])


def _extract_model(
    onnx_path: Path,
    tokens_path: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    model = onnx.load(str(onnx_path))
    graph = model.graph
    metadata = {prop.key: prop.value for prop in model.metadata_props}

    initializers: Dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init) for init in graph.initializer
    }
    constants = _load_constants(graph)

    tensors: Dict[str, np.ndarray] = {}

    # 1. Copy named encoder/decoder initializers (stripping `.mod.`).
    for raw_name, arr in initializers.items():
        if not (raw_name.startswith("encoder.") or raw_name.startswith("decoder.")):
            continue
        if raw_name.endswith(".num_batches_tracked"):
            continue
        canonical = _canonicalize_initializer_name(raw_name)
        tensors[canonical] = np.ascontiguousarray(arr, dtype=np.float32)

    # 2. Resolve anonymous onnx::MatMul_* / Gemm weights by ONNX node name.
    nodes_by_name = {node.name: node for node in graph.node if node.name}
    for node in graph.node:
        if node.op_type not in ("MatMul", "Gemm") or not node.name or len(node.input) < 2:
            continue
        target_name: Optional[str] = None
        for pattern, template in _MATMUL_NODE_PATTERNS:
            match = pattern.fullmatch(node.name)
            if match:
                target_name = template.format(*match.groups())
                break
        if target_name is None:
            continue
        if target_name in tensors:
            continue
        weight_input = node.input[1]
        weight_arr = initializers.get(weight_input)
        if weight_arr is None:
            weight_arr = constants.get(weight_input)
        if weight_arr is None:
            raise ValueError(
                f"node {node.name} references non-constant weight {weight_input!r}"
            )
        if weight_arr.ndim != 2:
            raise ValueError(
                f"expected 2D linear weight for {target_name}, got shape {weight_arr.shape}"
            )
        # ONNX MatMul computes X @ W with W shaped [in_features, out_features].
        # audio.cpp LinearModule expects PyTorch layout [out_features, in_features].
        trans_b = 0
        if node.op_type == "Gemm":
            for attr in node.attribute:
                if attr.name == "transB":
                    trans_b = int(attr.i)
        if trans_b == 0:
            weight_arr = weight_arr.T
        tensors[target_name] = np.ascontiguousarray(weight_arr, dtype=np.float32)

    # 3. Inspect graph nodes/shapes to recover architecture and scalar constants.
    if "encoder.pre_encode.conv.0.weight" not in tensors:
        raise ValueError("missing encoder.pre_encode.conv.0.weight in ONNX export")
    if "encoder.pre_encode.out.weight" not in tensors:
        raise ValueError(
            "failed to resolve encoder.pre_encode.out.weight from /pre_encode/out/MatMul"
        )
    if "decoder.decoder_layers.0.weight" not in tensors:
        raise ValueError("missing decoder.decoder_layers.0.weight in ONNX export")

    conv0_shape = tensors["encoder.pre_encode.conv.0.weight"].shape
    subsampling_channels = int(conv0_shape[0])
    subsampling_kernel = int(conv0_shape[2])
    hidden_size = int(tensors["encoder.pre_encode.out.weight"].shape[0])
    vocab_size = int(tensors["decoder.decoder_layers.0.weight"].shape[0])

    # Recover n_mels from graph input `audio_signal` ([B, 80, T]) or pre_encode.out.
    n_mels = 80
    for inp in graph.input:
        if inp.name == "audio_signal":
            dims = inp.type.tensor_type.shape.dim
            if len(dims) >= 2 and dims[1].dim_value > 0:
                n_mels = int(dims[1].dim_value)
            break

    layer_indices = sorted(
        {
            int(match.group(1))
            for name in tensors
            for match in [re.match(r"^encoder\.layers\.(\d+)\.", name)]
            if match
        }
    )
    if not layer_indices or layer_indices != list(range(len(layer_indices))):
        raise ValueError(f"unexpected Conformer layer indices: {layer_indices}")
    num_layers = len(layer_indices)

    pos_u = tensors["encoder.layers.0.self_attn.pos_bias_u"]
    num_heads = int(pos_u.shape[0])
    intermediate_size = int(
        tensors["encoder.layers.0.feed_forward1.linear1.weight"].shape[0]
    )
    conv_kernel_size = int(
        tensors["encoder.layers.0.conv.depthwise_conv.weight"].shape[2]
    )

    # Read xscale from /pos_enc/Mul if available.
    xscale = math.sqrt(float(hidden_size))
    pos_mul = nodes_by_name.get("/pos_enc/Mul")
    if pos_mul is not None:
        val = _resolve_scalar_from_node_input(pos_mul, 1, initializers, constants)
        if val is None:
            val = _resolve_scalar_from_node_input(pos_mul, 0, initializers, constants)
        if val is not None and val > 0.0:
            xscale = val

    # Verify Macaron FFN half-step constant (0.5).
    ff_mul = nodes_by_name.get("/layers.0/Mul")
    if ff_mul is not None:
        ff_scale = _resolve_scalar_from_node_input(ff_mul, 1, initializers, constants)
        if ff_scale is not None and not math.isclose(ff_scale, 0.5, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(
                f"expected Macaron FFN half-step scale 0.5 at /layers.0/Mul, got {ff_scale}"
            )

    # Read LayerNorm epsilon from /layers.0/norm_feed_forward1/Add if available.
    layer_norm_eps = 1e-5
    ln_add = nodes_by_name.get("/layers.0/norm_feed_forward1/Add")
    if ln_add is not None:
        val = _resolve_scalar_from_node_input(ln_add, 1, initializers, constants)
        if val is not None and val > 0.0:
            layer_norm_eps = val

    # Read BatchNorm epsilon from /layers.0/conv/batch_norm/BatchNormalization.
    batch_norm_eps = 1e-5
    bn_node = nodes_by_name.get("/layers.0/conv/batch_norm/BatchNormalization")
    if bn_node is not None:
        for attr in bn_node.attribute:
            if attr.name == "epsilon" and attr.f > 0.0:
                batch_norm_eps = float(attr.f)

    # Read max_position_embeddings from /pos_enc/Slice sinusoidal table if present.
    max_position_embeddings = 5000
    pos_slice = nodes_by_name.get("/pos_enc/Slice")
    if pos_slice is not None and pos_slice.input:
        pe_arr = initializers.get(pos_slice.input[0])
        if pe_arr is None:
            pe_arr = constants.get(pos_slice.input[0])
        if pe_arr is not None and pe_arr.ndim == 3 and pe_arr.shape[1] > 1:
            max_position_embeddings = int((pe_arr.shape[1] + 1) // 2)

    # 4. Validate tokens.txt and complete tensor set.
    tokens, blank_id, unk_id = _parse_tokens(tokens_path)
    if len(tokens) != vocab_size:
        raise ValueError(
            f"tokens.txt has {len(tokens)} entries, but decoder output has {vocab_size} classes"
        )

    subsampled_mels = _subsampled_len(n_mels, subsampling_kernel, 2, 1)
    expected_shapes: Dict[str, Tuple[int, ...]] = {
        "encoder.pre_encode.conv.0.weight": (
            subsampling_channels,
            1,
            subsampling_kernel,
            subsampling_kernel,
        ),
        "encoder.pre_encode.conv.0.bias": (subsampling_channels,),
        "encoder.pre_encode.conv.2.weight": (
            subsampling_channels,
            subsampling_channels,
            subsampling_kernel,
            subsampling_kernel,
        ),
        "encoder.pre_encode.conv.2.bias": (subsampling_channels,),
        "encoder.pre_encode.out.weight": (
            hidden_size,
            subsampling_channels * subsampled_mels,
        ),
        "encoder.pre_encode.out.bias": (hidden_size,),
        "decoder.decoder_layers.0.bias": (vocab_size,),
    }
    head_dim = hidden_size // num_heads
    for i in range(num_layers):
        p = f"encoder.layers.{i}"
        expected_shapes.update(
            {
                f"{p}.norm_feed_forward1.weight": (hidden_size,),
                f"{p}.norm_feed_forward1.bias": (hidden_size,),
                f"{p}.feed_forward1.linear1.weight": (intermediate_size, hidden_size),
                f"{p}.feed_forward1.linear1.bias": (intermediate_size,),
                f"{p}.feed_forward1.linear2.weight": (hidden_size, intermediate_size),
                f"{p}.feed_forward1.linear2.bias": (hidden_size,),
                f"{p}.norm_self_att.weight": (hidden_size,),
                f"{p}.norm_self_att.bias": (hidden_size,),
                f"{p}.self_attn.linear_q.weight": (hidden_size, hidden_size),
                f"{p}.self_attn.linear_q.bias": (hidden_size,),
                f"{p}.self_attn.linear_k.weight": (hidden_size, hidden_size),
                f"{p}.self_attn.linear_k.bias": (hidden_size,),
                f"{p}.self_attn.linear_v.weight": (hidden_size, hidden_size),
                f"{p}.self_attn.linear_v.bias": (hidden_size,),
                f"{p}.self_attn.linear_pos.weight": (hidden_size, hidden_size),
                f"{p}.self_attn.linear_out.weight": (hidden_size, hidden_size),
                f"{p}.self_attn.linear_out.bias": (hidden_size,),
                f"{p}.self_attn.pos_bias_u": (num_heads, head_dim),
                f"{p}.self_attn.pos_bias_v": (num_heads, head_dim),
                f"{p}.norm_conv.weight": (hidden_size,),
                f"{p}.norm_conv.bias": (hidden_size,),
                f"{p}.conv.pointwise_conv1.weight": (2 * hidden_size, hidden_size, 1),
                f"{p}.conv.pointwise_conv1.bias": (2 * hidden_size,),
                f"{p}.conv.depthwise_conv.weight": (hidden_size, 1, conv_kernel_size),
                f"{p}.conv.depthwise_conv.bias": (hidden_size,),
                f"{p}.conv.batch_norm.weight": (hidden_size,),
                f"{p}.conv.batch_norm.bias": (hidden_size,),
                f"{p}.conv.batch_norm.running_mean": (hidden_size,),
                f"{p}.conv.batch_norm.running_var": (hidden_size,),
                f"{p}.conv.pointwise_conv2.weight": (hidden_size, hidden_size, 1),
                f"{p}.conv.pointwise_conv2.bias": (hidden_size,),
                f"{p}.norm_feed_forward2.weight": (hidden_size,),
                f"{p}.norm_feed_forward2.bias": (hidden_size,),
                f"{p}.feed_forward2.linear1.weight": (intermediate_size, hidden_size),
                f"{p}.feed_forward2.linear1.bias": (intermediate_size,),
                f"{p}.feed_forward2.linear2.weight": (hidden_size, intermediate_size),
                f"{p}.feed_forward2.linear2.bias": (hidden_size,),
                f"{p}.norm_out.weight": (hidden_size,),
                f"{p}.norm_out.bias": (hidden_size,),
            }
        )

    missing = [name for name in expected_shapes if name not in tensors]
    if missing:
        raise ValueError(
            f"missing {len(missing)} required tensors (first 5: {missing[:5]})"
        )
    for name, expected in expected_shapes.items():
        actual = tuple(tensors[name].shape)
        if actual != expected:
            raise ValueError(f"tensor {name} shape mismatch: expected {expected}, got {actual}")

    dec_shape = tuple(tensors["decoder.decoder_layers.0.weight"].shape)
    if dec_shape not in ((vocab_size, hidden_size, 1), (vocab_size, hidden_size)):
        raise ValueError(f"unexpected decoder.decoder_layers.0.weight shape: {dec_shape}")

    config: Dict[str, object] = {
        "audiocpp_family": "nemo_conformer_ctc",
        "model_type": metadata.get("model_type", "EncDecCTCModelBPE"),
        "sample_rate": 16000,
        "n_mels": n_mels,
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 160,
        "preemphasis": 0.97,
        "log_zero_guard": 2.0**-24,
        "subsampling_factor": int(metadata.get("subsampling_factor", "4")),
        "subsampling_channels": subsampling_channels,
        "subsampling_kernel": subsampling_kernel,
        "subsampling_stride": 2,
        "subsampling_padding": 1,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "intermediate_size": intermediate_size,
        "conv_kernel_size": conv_kernel_size,
        "vocab_size": vocab_size,
        "blank_id": blank_id,
        "unk_id": unk_id,
        "xscale": xscale,
        "layer_norm_eps": layer_norm_eps,
        "batch_norm_eps": batch_norm_eps,
        "max_position_embeddings": max_position_embeddings,
        "language": "en",
    }
    return tensors, config


def _write_staging(
    staging_dir: Path,
    tensors: Dict[str, np.ndarray],
    config: Dict[str, object],
    tokens_path: Path,
) -> None:
    staging_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        str(staging_dir / "model.safetensors"),
        metadata={"format": "pt", "audiocpp_family": "nemo_conformer_ctc"},
    )
    (staging_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copyfile(tokens_path, staging_dir / "tokens.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True, help="Input ONNX model file (model.onnx)")
    parser.add_argument("--tokens", type=Path, required=True, help="Input tokens.txt vocabulary file")
    parser.add_argument("--output", type=Path, default=None, help="Output standalone F32 GGUF path")
    parser.add_argument(
        "--safetensors-dir",
        type=Path,
        default=None,
        help="Optional directory to write model.safetensors, config.json, and tokens.txt",
    )
    parser.add_argument(
        "--audiocpp-gguf",
        type=Path,
        default=DEFAULT_AUDIOCPP_GGUF,
        help="Path to built audiocpp_gguf binary (used when --output is set)",
    )
    parser.add_argument(
        "--model-spec",
        type=Path,
        default=DEFAULT_SPEC,
        help="Path to model_specs/nemo_conformer_ctc.json",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output file")
    args = parser.parse_args()

    if args.output is None and args.safetensors_dir is None:
        parser.error("provide at least one of --output or --safetensors-dir")

    onnx_path = args.onnx.resolve()
    tokens_path = args.tokens.resolve()
    if not onnx_path.is_file():
        raise SystemExit(f"ONNX file not found: {onnx_path}")
    if not tokens_path.is_file():
        raise SystemExit(f"tokens file not found: {tokens_path}")

    tensors, config = _extract_model(onnx_path, tokens_path)

    if args.safetensors_dir is not None:
        out_dir = args.safetensors_dir.resolve()
        if (out_dir / "model.safetensors").exists() and not args.overwrite:
            raise SystemExit(
                f"safetensors output exists (pass --overwrite): {out_dir / 'model.safetensors'}"
            )
        _write_staging(out_dir, tensors, config, tokens_path)
        print(f"wrote safetensors directory {out_dir} ({len(tensors)} tensors)")

    if args.output is not None:
        output_gguf = args.output.resolve()
        if output_gguf.exists() and not args.overwrite:
            raise SystemExit(f"output GGUF exists (pass --overwrite): {output_gguf}")
        gguf_bin = args.audiocpp_gguf.resolve()
        if not gguf_bin.is_file():
            raise SystemExit(f"audiocpp_gguf binary not found: {gguf_bin}")
        spec_path = args.model_spec.resolve()
        if not spec_path.is_file():
            raise SystemExit(f"model spec not found: {spec_path}")

        output_gguf.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="audiocpp-nemo-conformer-ctc-") as tmp:
            staging = Path(tmp) / "assets"
            _write_staging(staging, tensors, config, tokens_path)
            cmd = [
                str(gguf_bin),
                "--input",
                str(staging / "model.safetensors"),
                "--output",
                str(output_gguf),
                "--type",
                "f32",
                "--family",
                "nemo_conformer_ctc",
                "--model-spec",
                str(spec_path),
                "--root",
                str(staging),
                "--log",
            ]
            if args.overwrite:
                cmd.append("--overwrite")
            subprocess.run(cmd, check=True)
        print(f"wrote {output_gguf} ({len(tensors)} tensors)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
