#!/usr/bin/env python3
"""Convert GigaEdge Enhance quality48/hybrid48/fast8 ONNX weights to GGUF inputs.

The 48 kHz ONNX export stores GRU parameters in anonymous Constant nodes.  The
exporter also permutes their gates from PyTorch/ggml order [reset, update, new]
to ONNX order [update, reset, new].  This converter evaluates that small constant
subgraph, restores the ggml order, normalizes GRU/LSTM tensor names for shared
framework bindings, and keeps the two GRU biases separate.  The
fast8 branch dequantizes its quantized convolution/LSTM/projection parameters
and retains activation Q/DQ and topology metadata.

Dependencies: numpy, onnx, safetensors.  --command-out and --dry-run stage the
same files without requiring audiocpp_gguf or the model spec to exist yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


DEFAULT_REPORT = Path(tempfile.gettempdir()) / "gigaedge_enhance_convert_report.txt"
FAST8_TYPE = "denoiser_discr_hq_model"
SUPPORTED_TYPES = {"denoiser_discr_web_model", "denoiser_hybrid_web_model", FAST8_TYPE}
EXPECTED_TOPOLOGY_SHA256 = {
    "denoiser_discr_web_model": "8460d4237feb26a015318497477ba15846d47b2d1b3ece767b347ba26125c128",
    "denoiser_hybrid_web_model": "ed363172268a77a31e88ed5925ee86c4144fa3431018c896b43bc590ad9365ad",
    "denoiser_discr_hq_model": "3cfee8b8071e35643a2e886cab010e428c8be21cf0b0006ac507bc01a4711eaa",
}


def _canonical_attribute(attribute) -> list:
    if attribute.HasField("i"):
        return ["i", attribute.i]
    if attribute.HasField("f"):
        return ["f", float(attribute.f).hex()]
    if attribute.HasField("s"):
        return ["s", attribute.s.hex()]
    if attribute.HasField("t"):
        return ["t", attribute.t.data_type, list(attribute.t.dims)]
    if attribute.HasField("g"):
        return ["g", _canonical_graph(attribute.g)]
    if attribute.HasField("sparse_tensor"):
        return ["st", attribute.sparse_tensor.data_type, list(attribute.sparse_tensor.dims)]
    if attribute.HasField("tp"):
        return ["tp", attribute.tp.SerializeToString().hex()]
    if attribute.ref_attr_name:
        return ["ref", attribute.ref_attr_name]
    if attribute.strings:
        return ["strings", [value.hex() for value in attribute.strings]]
    if attribute.ints:
        return ["ints", list(attribute.ints)]
    if attribute.floats:
        return ["floats", [float(value).hex() for value in attribute.floats]]
    if attribute.tensors:
        return ["tensors", [["t", value.data_type, list(value.dims)] for value in attribute.tensors]]
    if attribute.graphs:
        return ["graphs", [_canonical_graph(value) for value in attribute.graphs]]
    return ["type", attribute.type]


def _canonical_graph(graph) -> dict:
    return {
        "inputs": [[value.name, value.type.SerializeToString().hex()] for value in graph.input],
        "outputs": [[value.name, value.type.SerializeToString().hex()] for value in graph.output],
        "initializers": sorted(
            [[value.name, value.data_type, list(value.dims)] for value in graph.initializer],
            key=lambda item: item[0],
        ),
        "nodes": [
            {
                "name": node.name,
                "op_type": node.op_type,
                "domain": node.domain,
                "inputs": list(node.input),
                "outputs": list(node.output),
                "attributes": {
                    attribute.name: _canonical_attribute(attribute)
                    for attribute in sorted(node.attribute, key=lambda item: item.name)
                },
            }
            for node in graph.node
        ],
    }


def _topology_sha256(model) -> str:
    payload = {
        "opset_import": sorted([item.domain, item.version] for item in model.opset_import),
        "graph": _canonical_graph(model.graph),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_topology(model, model_type: str) -> None:
    expected_topology = EXPECTED_TOPOLOGY_SHA256.get(model_type)
    actual_topology = _topology_sha256(model)
    if expected_topology is None or actual_topology != expected_topology:
        raise ValueError(
            f"unsupported GigaEdge Enhance ONNX topology for {model_type}: "
            f"got digest {actual_topology}, expected {expected_topology}"
        )


def _scalar(value: str):
    value = value.strip()
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("'\"")


def _read_config(path: Path) -> dict:
    """Read the small, flat YAML subset used by the model config.yaml files."""
    result = {"model": {}, "feature_params": {}, "inference": {}}
    section = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0 and line.strip().endswith(":"):
            section = line.strip()[:-1]
            continue
        if section not in result or ":" not in line:
            continue
        key, value = line.strip().split(":", 1)
        result[section][key] = _scalar(value)
    return result


def _resolve_source(value: Path) -> tuple[Path, Path]:
    if value.is_file():
        onnx_path = value
        directory = value.parent
    elif value.is_dir():
        candidates = [value, value / "onnx"]
        directory = next((p for p in candidates if (p / "model.onnx").is_file()), value)
        onnx_path = directory / "model.onnx"
    else:
        raise ValueError(f"input does not exist: {value}")
    config_path = directory / "config.yaml"
    if not config_path.is_file():
        raise ValueError(f"missing config.yaml next to {onnx_path}")
    if not onnx_path.is_file():
        raise ValueError(f"missing model.onnx in {directory}")
    return onnx_path, config_path


def _attribute(node, name: str, default=None):
    for attribute in node.attribute:
        if attribute.name == name:
            if attribute.HasField("i"):
                return attribute.i
            if attribute.HasField("s"):
                return attribute.s
            if attribute.HasField("f"):
                return attribute.f
            if attribute.ints:
                return list(attribute.ints)
    return default


def _apply_slice(data: np.ndarray, starts, ends, axes, steps) -> np.ndarray:
    starts = [int(x) for x in np.asarray(starts).reshape(-1)]
    ends = [int(x) for x in np.asarray(ends).reshape(-1)]
    if axes is None:
        axes = list(range(len(starts)))
    else:
        axes = [int(x) for x in np.asarray(axes).reshape(-1)]
    steps = [1] * len(starts) if steps is None else [int(x) for x in np.asarray(steps).reshape(-1)]
    if not (len(starts) == len(ends) == len(axes) == len(steps)):
        raise ValueError("invalid Slice inputs in GRU weight subgraph")
    result = data
    for start, end, axis, step in zip(starts, ends, axes, steps):
        if step != 1:
            raise ValueError("only unit-step Slice is supported in GRU weight subgraphs")
        axis %= result.ndim
        size = result.shape[axis]
        if start < 0:
            start += size
        if end < 0:
            end += size
        start = min(max(start, 0), size)
        end = min(max(end, 0), size)
        index = [slice(None)] * result.ndim
        index[axis] = slice(start, end)
        result = result[tuple(index)]
    return result


class GraphWeights:
    """Indexed ONNX constants plus a small evaluator for weight-only paths."""

    def __init__(self, model):
        self.model = model
        self.graph = model.graph
        self.values = {}
        self.constant_arrays = {}
        self.initializers = []
        self.constants = []
        self._collect(self.graph, "", True)
        self.producers = {}
        self.consumers = {}
        for node in self.graph.node:
            for output in node.output:
                self.producers[output] = node
            for index, value in enumerate(node.input):
                self.consumers.setdefault(value, []).append((node, index))
        self._cache = {}

    def _collect(self, graph, path: str, main: bool) -> None:
        for initializer in graph.initializer:
            array = numpy_helper.to_array(initializer)
            self.initializers.append((path, initializer.name, array))
            if main:
                self.values[initializer.name] = array
        for node in graph.node:
            if node.op_type == "Constant":
                for attribute in node.attribute:
                    if attribute.name == "value" and attribute.HasField("t"):
                        array = numpy_helper.to_array(attribute.t)
                        self.constants.append((path, node, array))
                        if main:
                            self.values[node.output[0]] = array
                            self.constant_arrays[node.output[0]] = array
            for attribute in node.attribute:
                if attribute.HasField("g"):
                    self._collect(attribute.g, path + node.name + "/", False)
                elif attribute.type == onnx.AttributeProto.GRAPHS:
                    for index, subgraph in enumerate(attribute.graphs):
                        self._collect(subgraph, path + node.name + f"/graphs{index}/", False)

    def eval_tensor(self, name: str, stack=()):
        if name in self.values:
            return self.values[name], {name}
        if name in self._cache:
            return self._cache[name]
        if name in stack:
            raise ValueError(f"cycle in ONNX weight path at {name}")
        node = self.producers.get(name)
        if node is None:
            raise ValueError(f"cannot resolve ONNX weight tensor {name}")
        stack = (*stack, name)
        op = node.op_type
        if op in ("Identity", "Unsqueeze", "Cast", "Transpose", "Reshape", "Concat", "Slice"):
            arrays = []
            sources = set()
            for input_name in node.input:
                if not input_name:
                    continue
                array, input_sources = self.eval_tensor(input_name, stack)
                arrays.append(array)
                sources.update(input_sources)
            if op == "Identity":
                result = arrays[0]
            elif op == "Unsqueeze":
                axes = tuple(int(x) for x in np.asarray(arrays[1]).reshape(-1))
                result = np.expand_dims(arrays[0], axes)
            elif op == "Cast":
                dtype = onnx.helper.tensor_dtype_to_np_dtype(_attribute(node, "to"))
                result = arrays[0].astype(dtype)
            elif op == "Transpose":
                perm = _attribute(node, "perm")
                result = np.transpose(arrays[0], tuple(perm) if perm else None)
            elif op == "Reshape":
                shape = tuple(int(x) for x in np.asarray(arrays[1]).reshape(-1))
                result = np.reshape(arrays[0], shape)
            elif op == "Concat":
                result = np.concatenate(arrays, axis=int(_attribute(node, "axis", 0)))
            else:
                if len(arrays) < 3:
                    raise ValueError(f"invalid Slice node {node.name}")
                axes = arrays[3] if len(arrays) > 3 else None
                steps = arrays[4] if len(arrays) > 4 else None
                result = _apply_slice(arrays[0], arrays[1], arrays[2], axes, steps)
        else:
            raise ValueError(f"cannot evaluate weight path through {op} node {node.name}")
        self._cache[name] = (result, sources)
        return result, sources

    def packed_sources(self, sources) -> set[str]:
        return {
            name for name in sources
            if name in self.constant_arrays
            and self.constant_arrays[name].dtype.kind == "f"
            and self.constant_arrays[name].ndim > 0
        }

    def unwrap(self, name: str) -> str:
        while name in self.producers and self.producers[name].op_type in ("Unsqueeze", "Identity", "Cast"):
            name = self.producers[name].input[0]
        return name


def _from_onnx_gates(value: np.ndarray, hidden: int) -> np.ndarray:
    value = np.asarray(value)
    if value.ndim == 3:
        if value.shape[0] != 1:
            raise ValueError("only unidirectional GRU weights are supported")
        value = value[0]
    if value.ndim not in (1, 2) or value.shape[0] != 3 * hidden:
        raise ValueError(f"unexpected GRU gate tensor shape {value.shape}, hidden={hidden}")
    # ONNX: update, reset, new.  ggml_gru_scan: reset, update, new.
    return np.concatenate((value[hidden:2 * hidden], value[:hidden], value[2 * hidden:]), axis=0)


def _gru_binding(node, generative_index: int) -> tuple[str, int]:
    path = node.name.strip("/")
    if path.startswith("discriminative/"):
        path = path[len("discriminative/"):]
    parts = path.split("/")
    if "fb_model" in parts:
        leaf = parts[-1]
        if leaf == "GRU":
            layer = 0
        else:
            match = re.fullmatch(r"GRU_(\d+)", leaf)
            if not match:
                raise ValueError(f"unrecognized fb_model GRU node {node.name}")
            layer = int(match.group(1))
        return "fb_model.gru", layer
    if path.startswith("generative/"):
        leaf = parts[-1]
        if leaf == "GRU":
            ordinal = 0
        else:
            match = re.fullmatch(r"GRU_(\d+)", leaf)
            if not match:
                raise ValueError(f"unrecognized generative GRU node {node.name}")
            ordinal = int(match.group(1))
        if ordinal not in (0, 1) or generative_index != ordinal:
            raise ValueError(f"unexpected generative GRU order at {node.name}")
        return f"generative.blocks.{1 + 2 * ordinal}.gru", 0
    raise ValueError(f"unrecognized GRU node {node.name}")


def _add_tensor(tensors: dict, manifest: dict, name: str, value: np.ndarray,
                source: str, source_shape, transform: str) -> None:
    if name in tensors:
        raise ValueError(f"duplicate canonical tensor name {name}")
    value = np.ascontiguousarray(value, dtype=np.float32)
    if value.ndim == 0:
        value = value.reshape(1)
    tensors[name] = value
    manifest[name] = {
        "shape": list(value.shape), "source": source,
        "source_shape": list(source_shape), "transform": transform,
    }


def _extract_grus(graph: GraphWeights, tensors: dict, manifest: dict):
    nodes = [node for node in graph.graph.node if node.op_type == "GRU"]
    fb_count = 0
    generative_count = 0
    used = set()
    info = []
    for node in nodes:
        hidden = int(_attribute(node, "hidden_size", 0))
        if hidden <= 0:
            raise ValueError(f"GRU node {node.name} has no hidden_size")
        if any(attribute.name not in {"hidden_size", "linear_before_reset", "direction", "layout"}
               for attribute in node.attribute):
            raise ValueError(f"unsupported GRU attributes at {node.name}")
        if _attribute(node, "linear_before_reset", 0) != 1:
            raise ValueError(f"GRU node {node.name} must use linear_before_reset=1")
        direction = _attribute(node, "direction", b"forward")
        if direction not in (b"forward", "forward"):
            raise ValueError(f"only forward GRU nodes are supported: {node.name}")
        if _attribute(node, "layout", 0) != 0:
            raise ValueError(f"only layout=0 GRU nodes are supported: {node.name}")

        weight_ih, sources_ih = graph.eval_tensor(node.input[1])
        weight_hh, sources_hh = graph.eval_tensor(node.input[2])
        weight_ih = _from_onnx_gates(weight_ih, hidden)
        weight_hh = _from_onnx_gates(weight_hh, hidden)
        if weight_hh.shape != (3 * hidden, hidden):
            raise ValueError(f"unexpected recurrent weight shape {weight_hh.shape} at {node.name}")

        # The ONNX B input is [B_ih; B_hh], with each half in ONNX gate order.
        combined_name = graph.unwrap(node.input[3])
        combined_node = graph.producers.get(combined_name)
        sources_b = set()
        if combined_node is not None and combined_node.op_type == "Concat" and len(combined_node.input) == 2:
            bias_ih, bias_ih_sources = graph.eval_tensor(combined_node.input[0])
            bias_hh, bias_hh_sources = graph.eval_tensor(combined_node.input[1])
            sources_b.update(bias_ih_sources)
            sources_b.update(bias_hh_sources)
        else:
            combined, sources_b = graph.eval_tensor(node.input[3])
            if combined.ndim == 2 and combined.shape[0] == 1:
                combined = combined[0]
            if combined.ndim != 1 or combined.shape[0] != 6 * hidden:
                raise ValueError(f"unexpected combined GRU bias shape {combined.shape} at {node.name}")
            bias_ih, bias_hh = np.split(combined, 2)
            bias_ih_sources = bias_hh_sources = sources_b
        bias_ih = _from_onnx_gates(bias_ih, hidden)
        bias_hh = _from_onnx_gates(bias_hh, hidden)
        if bias_ih.shape != (3 * hidden,) or bias_hh.shape != (3 * hidden,):
            raise ValueError(f"unexpected GRU bias shape at {node.name}")

        if "fb_model" in node.name:
            fb_count += 1
            generative_index = -1
        else:
            generative_index = generative_count
            generative_count += 1
        prefix, layer = _gru_binding(node, generative_index)
        suffix = f"_l{layer}"
        sources = graph.packed_sources(sources_ih | sources_hh | sources_b)
        used.update(sources)
        fields = (
            ("weight_ih", weight_ih, sources_ih),
            ("weight_hh", weight_hh, sources_hh),
            ("bias_ih", bias_ih, bias_ih_sources),
            ("bias_hh", bias_hh, bias_hh_sources),
        )
        for field, value, field_sources in fields:
            packed = graph.packed_sources(field_sources)
            source_names = ",".join(sorted(packed)) or "ONNX GRU input"
            source_shape = graph.constant_arrays[sorted(packed)[0]].shape if packed else value.shape
            _add_tensor(
                tensors, manifest, f"{prefix}.{field}{suffix}", value, source_names, source_shape,
                "onnx[z,r,n] -> ggml[r,z,n]; framework binding name; separate GRU biases",
            )
        info.append({"prefix": prefix, "layer": layer, "hidden": hidden,
                     "input_size": weight_ih.shape[1], "node": node.name, "sources": sorted(sources)})
    if fb_count != 2:
        raise ValueError(f"expected two fb_model GRUs, found {fb_count}")
    if generative_count not in (0, 2):
        raise ValueError(f"expected zero or two generative GRUs, found {generative_count}")
    return info, used


def _canonical_initializer(name: str, array: np.ndarray, num_freqs: int, num_mels: int):
    canonical = name.removeprefix("discriminative.")
    value = np.asarray(array, dtype=np.float32)
    transform = "unchanged"
    if canonical in ("mel_scale.fb", "generative.mel_analysis"):
        if value.shape != (num_freqs, num_mels):
            raise ValueError(f"unexpected mel projection shape {value.shape} for {name}")
        value = value.T
        transform = "transpose [num_freqs,num_mels] -> [num_mels,num_freqs]"
    elif canonical.endswith(".weight") and "depthwise" not in canonical:
        while value.ndim > 2 and value.shape[-1] == 1:
            value = value[..., 0]
            transform = "squeeze trailing singleton dimensions"
    if value.ndim == 0:
        value = value.reshape(1)
    return canonical, np.ascontiguousarray(value), transform


def _architecture(graph: GraphWeights, tensors: dict, original: dict, gru_info: list,
                  model_type: str, feature: dict) -> dict:
    fb_info = [item for item in gru_info if item["prefix"].startswith("fb_model.")]
    gen_info = [item for item in gru_info if item["prefix"].startswith("generative.")]
    num_freqs = tensors["mel_scale.fb"].shape[1]
    num_mels = tensors["mel_scale.fb"].shape[0]
    sampling_freq = int(feature["sampling_freq"])
    block_indices = sorted({
        int(match.group(1)) for name in original
        if (match := re.match(r"blender\.blocks\.(\d+)\.", name))
    })

    def constant_bool(suffix: str, default: bool) -> bool:
        for name, value in graph.values.items():
            if name.endswith(suffix):
                return bool(np.asarray(value).item())
        return default

    final_groups = 1
    for node in graph.graph.node:
        if any(value.endswith("blender.final.weight") for value in node.input):
            final_groups = int(_attribute(node, "group", 1))
            break
    architecture = {
        "n_fft": 2 * (num_freqs - 1),
        "win_length": int(sampling_freq * int(feature["frame_size_ms"]) / 1000),
        "hop_length": int(sampling_freq * int(feature["frame_stride_ms"]) / 1000),
        "fb_model_hidden_size": fb_info[0]["hidden"],
        "fb_model_num_layers": len(fb_info),
        "fb_model_input_size": tensors["fb_model.layer_norm1.weight"].shape[0],
        "fb_model_output_size": tensors["fb_model.fc_output_layer.weight"].shape[0],
        "gru_gate_order": "reset_update_new",
        "gru_linear_before_reset": True,
        "snr_emb_fb_fourier_dim": original["snr_emb_fb.fourier_B"].shape[0],
        "snr_emb_fb_embed_dim": tensors["snr_emb_fb.proj.2.bias"].shape[0],
        "snr_emb_fb_reduce_over_freq": constant_bool("snr_emb_fb.reduce_over_freq.3", True),
        "snr_emb_sb_fourier_dim": original["snr_emb_sb.fourier_B"].shape[0],
        "snr_emb_sb_embed_dim": tensors["snr_emb_sb.proj.2.bias"].shape[0],
        "snr_emb_sb_reduce_over_freq": constant_bool("snr_emb_sb.reduce_over_freq.3", False),
        "blender_num_blocks": len(block_indices),
        "blender_depthwise1_kernels": [original[f"blender.blocks.{i}.depthwise1.weight"].shape[-1]
                                       for i in block_indices],
        "blender_depthwise2_kernels": [original[f"blender.blocks.{i}.depthwise2.weight"].shape[-1]
                                       for i in block_indices],
        "blender_final_groups": final_groups,
        "model_output": "complex_spectrum" if model_type == "denoiser_hybrid_web_model" else "compressed_cirm",
    }
    if gen_info:
        gen_blocks = sorted({
            int(match.group(1)) for name in original
            if (match := re.match(r"generative\.blocks\.(\d+)\.", name))
        })
        architecture.update({
            "generative_feature_channels": tensors["generative.input_projection.weight"].shape[0],
            "generative_input_features": tensors["generative.input_projection.weight"].shape[1],
            "generative_temporal_hidden_size": gen_info[0]["hidden"],
            "generative_frequency_inner_channels": tensors["generative.blocks.0.pointwise.0.bias"].shape[0],
            "generative_frequency_kernel_size": original["generative.blocks.0.depthwise.weight"].shape[-1],
            "generative_num_blocks": len(gen_blocks),
            "generative_gru_blocks": [int(re.search(r"blocks\.(\d+)\.", item["prefix"]).group(1))
                                      for item in gen_info],
            "generative_output_features": tensors["generative.output_projection.weight"].shape[0],
        })
    return architecture


def _fast8_dequantize(value, scale, zero_point, axis: int) -> np.ndarray:
    value = np.asarray(value)
    scale = np.asarray(scale)
    zero_point = np.asarray(zero_point)
    if axis == 0 and scale.ndim == 1 and value.ndim > 1 and scale.shape[0] == value.shape[0]:
        shape = (scale.shape[0],) + (1,) * (value.ndim - 1)
        scale = scale.reshape(shape)
        zero_point = zero_point.reshape(shape)
    return (value.astype(np.float32) - zero_point.astype(np.float32)) * scale.astype(np.float32)


def _fast8_gate_order(value: np.ndarray, hidden: int) -> np.ndarray:
    """Convert ONNX LSTM [i,o,f,c] rows to ggml [i,f,candidate,o] rows."""
    value = np.asarray(value, dtype=np.float32)
    if value.shape[0] != 4 * hidden:
        raise ValueError(f"unexpected LSTM gate tensor shape {value.shape}, hidden={hidden}")
    return value.reshape((4, hidden) + value.shape[1:])[(0, 2, 3, 1), :].reshape(value.shape)


def _fast8_json(value):
    array = np.asarray(value)
    return array.item() if array.ndim == 0 else array.tolist()


def convert_fast8(model, model_type: str, feature: dict, model_cfg: dict | None, inference: dict):
    if model_type != FAST8_TYPE:
        raise ValueError(f"fast8 converter requires {FAST8_TYPE}, got {model_type}")
    graph = GraphWeights(model)
    values = graph.values
    nodes = graph.graph.node
    supported_ops = {
        "Add", "Concat", "DequantizeLinear", "DynamicQuantizeLSTM", "FusedConv", "Gather",
        "LayerNormalization", "MatMulIntegerToFloat", "Pad", "QLinearConv", "QuantizeLinear",
        "Reshape", "Shape", "Slice", "Squeeze", "Transpose", "Unsqueeze",
    }
    unknown = sorted({node.op_type for node in nodes} - supported_ops)
    if unknown:
        raise ValueError(f"unsupported fast8 ONNX operators: {unknown}")

    expected_concats = (
        ("/Concat_output_0", ("/Reshape_output_0", "/sigmoid/Sigmoid_output_0"), 2),
        ("/Concat_1_output_0", ("/Reshape_1_output_0", "/Transpose_1_output_0"), 2),
        ("/Concat_2_output_0", ("/Concat_1_output_0", "/DequantizeLinear_1_output_0"), -2),
    )
    for output_name, inputs, axis in expected_concats:
        node = graph.producers.get(output_name)
        if (node is None or node.op_type != "Concat" or tuple(node.input) != inputs or
                int(_attribute(node, "axis", 0)) != axis):
            raise ValueError(f"unsupported fast8 concat topology: {output_name}")

    expected_history_links = (
        ("/Slice_output_0", "Slice", "prev_fb_conv1_buf_in"),
        ("/Slice_1_output_0", "Slice", "prev_fb_conv3_buf_in"),
        ("/Reshape_output_0", "Reshape", "/Slice_output_0"),
        ("/Reshape_1_output_0", "Reshape", "/Slice_1_output_0"),
        ("/Slice_2_output_0", "Slice", "/Concat_output_0"),
        ("/Reshape_3_output_0", "Reshape", "/Slice_2_output_0"),
        ("/Slice_4_output_0", "Slice", "/Concat_1_output_0"),
        ("/Reshape_6_output_0", "Reshape", "/Slice_4_output_0"),
        ("cur_fb_conv1_buf_out", "Pad", "/Reshape_3_output_0"),
        ("cur_fb_conv3_buf_out", "Pad", "/Reshape_6_output_0"),
    )
    for output_name, op_type, input_name in expected_history_links:
        node = graph.producers.get(output_name)
        if node is None or node.op_type != op_type or not node.input or node.input[0] != input_name:
            raise ValueError(f"unsupported fast8 history topology: {output_name}")

    input_values = {value.name: value for value in graph.graph.input}
    required_inputs = (
        "noisy_mag_in", "prev_fb_h_in", "prev_fb_c_in",
        "prev_fb_conv1_buf_in", "prev_fb_conv3_buf_in",
    )
    if any(name not in input_values for name in required_inputs):
        raise ValueError("fast8 graph is missing one or more required inputs")
    noisy_shape = input_values["noisy_mag_in"].type.tensor_type.shape.dim
    if len(noisy_shape) != 3 or noisy_shape[0].dim_value != 1 or noisy_shape[1].dim_value <= 0:
        raise ValueError("fast8 noisy_mag_in must have shape [1,num_freqs,T]")
    num_freqs = int(noisy_shape[1].dim_value)
    sampling_freq = int(feature["sampling_freq"])
    frame_size = int(sampling_freq * int(feature["frame_size_ms"]) / 1000)
    hop_length = int(sampling_freq * int(feature["frame_stride_ms"]) / 1000)
    if sampling_freq != 8000 or frame_size != 2 * (num_freqs - 1):
        raise ValueError("fast8 config and noisy_mag_in frequency dimensions disagree")

    tensors = {}
    manifest = {}
    used = set()

    def use(*names):
        used.update(name for name in names if name in values)

    def require_matching_dequant(node, scale_name: str, zero_name: str, label: str):
        if node is None or node.op_type != "DequantizeLinear" or len(node.input) != 3:
            raise ValueError(f"missing fast8 {label} DequantizeLinear")
        scale = values.get(node.input[1])
        zero = values.get(node.input[2])
        expected_scale = values.get(scale_name)
        expected_zero = values.get(zero_name)
        if (scale is None or zero is None or expected_scale is None or expected_zero is None or
                not np.array_equal(scale, expected_scale) or not np.array_equal(zero, expected_zero)):
            raise ValueError(f"fast8 {label} DequantizeLinear parameters do not match QuantizeLinear")

    def add(name: str, value, source: str, transform: str, source_shape=None):
        _add_tensor(
            tensors, manifest, name, value, f"initializer:{source}",
            values[source].shape if source_shape is None else source_shape, transform,
        )
        used.add(source)

    fused = [node for node in nodes if node.op_type == "FusedConv"]
    if len(fused) != 1:
        raise ValueError(f"expected one fast8 FusedConv aligner, found {len(fused)}")
    aligner = fused[0]
    if _attribute(aligner, "activation", b"") != b"Sigmoid":
        raise ValueError("fast8 aligner must use Sigmoid activation")
    if _attribute(aligner, "group", 1) != 1:
        raise ValueError("fast8 aligner group must be 1")
    aligner_w_name, aligner_b_name = aligner.input[1:3]
    aligner_w = values[aligner_w_name]
    if aligner_w.dtype.kind != "f" or aligner_w.ndim != 3 or aligner_w.shape[-1] != 1:
        raise ValueError(f"unexpected fast8 aligner weight shape {aligner_w.shape}")
    feature_channels = int(aligner_w.shape[0])
    add("aligner.weight", aligner_w[..., 0], aligner_w_name,
        "F32 [out,in,1] -> [out,in]")
    add("aligner.bias", values[aligner_b_name], aligner_b_name, "unchanged F32 bias")

    for layer in (1, 2):
        for field in ("weight", "bias"):
            name = f"fb_model.layer_norm{layer}.{field}"
            if name not in values or values[name].shape != (feature_channels,):
                raise ValueError(f"missing or invalid fast8 tensor {name}")
            add(name, values[name], name, "unchanged F32 LayerNormalization parameter")

    convolutions = []
    conv_nodes = {}
    for node in nodes:
        if node.op_type != "QLinearConv":
            continue
        if len(node.input) != 9:
            raise ValueError(f"fast8 QLinearConv {node.name} must have an int32 bias")
        if _attribute(node, "group", 1) not in (1, 2, 8):
            raise ValueError(f"unsupported fast8 convolution group at {node.name}")
        if list(_attribute(node, "strides", [1])) != [1] or list(_attribute(node, "dilations", [1])) != [1]:
            raise ValueError(f"fast8 convolution must have unit stride/dilation at {node.name}")
        if list(_attribute(node, "pads", [0, 0])) != [0, 0]:
            raise ValueError(f"fast8 convolution must have zero padding at {node.name}")
        x_name, xs_name, xz_name, w_name, ws_name, wz_name, ys_name, yz_name, b_name = node.input
        q = values[w_name]
        if q.dtype.kind not in "iu" or q.ndim != 3:
            raise ValueError(f"invalid quantized convolution weight at {node.name}")
        w_scale = values[ws_name]
        w_zero = values[wz_name]
        if w_scale.shape not in ((), (q.shape[0],)) or w_zero.shape != w_scale.shape:
            raise ValueError(f"unsupported convolution quantization shapes at {node.name}")
        weight = _fast8_dequantize(q, w_scale, w_zero, axis=0)
        x_scale = values[xs_name]
        bias_q = values[b_name]
        if bias_q.shape != (q.shape[0],) or bias_q.dtype.kind not in "iu":
            raise ValueError(f"invalid quantized convolution bias at {node.name}")
        bias = _fast8_dequantize(bias_q, x_scale * w_scale, np.zeros_like(bias_q), axis=0)
        prefix = node.name.strip("/").split("/")[0]
        if prefix in {"aligner", "fb_model", "sequence_model"} or prefix in conv_nodes:
            raise ValueError(f"unexpected fast8 convolution name {node.name}")
        conv_nodes[prefix] = node
        add(f"{prefix}.weight", weight[..., 0] if weight.shape[-1] == 1 else weight,
            w_name, "dequantize int8 per-output-channel weight; squeeze kernel=1 when present")
        add(f"{prefix}.bias", bias, b_name,
            "dequantize int32 bias with x_scale*w_scale")
        use(xs_name, xz_name, w_name, ws_name, wz_name, ys_name, yz_name, b_name)
        convolutions.append({
            "name": prefix,
            "source_node": node.name,
            "group": int(_attribute(node, "group", 1)),
            "kernel_size": int(q.shape[-1]),
            "input_channels": int(q.shape[1] * _attribute(node, "group", 1)),
            "output_channels": int(q.shape[0]),
            "input_scale": _fast8_json(x_scale),
            "input_zero_point": _fast8_json(values[xz_name]),
            "output_scale": _fast8_json(values[ys_name]),
            "output_zero_point": _fast8_json(values[yz_name]),
        })
    expected_conv_names = {
        "conv1", "conv2", "conv1_1", "conv2_1", "conv1_2", "conv2_2",
        "conv1_3", "conv2_3", "conv1_4", "conv2_4", "conv1_5", "conv2_5", "final",
    }
    if len(convolutions) != 13 or set(conv_nodes) != expected_conv_names:
        raise ValueError(f"expected 13 fast8 QLinearConv nodes, found {len(convolutions)}")
    for prefix, conv_node in conv_nodes.items():
        for consumer, _ in graph.consumers.get(conv_node.output[0], []):
            if consumer.op_type == "DequantizeLinear":
                require_matching_dequant(consumer, conv_node.input[6], conv_node.input[7], f"{prefix} output")
    require_matching_dequant(graph.producers.get("predicted_mask_out"),
        conv_nodes["final"].input[6], conv_nodes["final"].input[7], "final graph output")

    matmuls = [node for node in nodes if node.op_type == "MatMulIntegerToFloat"]
    if len(matmuls) != 1 or len(matmuls[0].input) != 6:
        raise ValueError("expected one six-input fast8 MatMulIntegerToFloat projection")
    projection = matmuls[0]
    a_name, b_name, a_scale_name, b_scale_name, a_zp_name, b_zp_name = projection.input
    projection_weight = _fast8_dequantize(values[b_name], values[b_scale_name], values[b_zp_name], axis=-1)
    if projection_weight.ndim != 2:
        raise ValueError(f"unexpected fast8 projection weight shape {projection_weight.shape}")
    projection_weight = projection_weight.T
    add("fb_model.fc_output_layer.weight", projection_weight, b_name,
        "dequantize int8 [input,output] with per-output scale; transpose to [output,input]")

    add_nodes = [node for node in nodes if node.op_type == "Add" and projection.output[0] in node.input]
    if len(add_nodes) != 1:
        raise ValueError("cannot identify fast8 projection bias Add")
    add_node = add_nodes[0]
    bias_name = next(name for name in add_node.input if name != projection.output[0])
    bias_dq = graph.producers.get(bias_name)
    if bias_dq is None or bias_dq.op_type != "DequantizeLinear" or len(bias_dq.input) != 3:
        raise ValueError("fast8 projection bias must be an int32 DequantizeLinear input")
    bias_q_name, bias_scale_name, bias_zp_name = bias_dq.input
    bias = _fast8_dequantize(values[bias_q_name], values[bias_scale_name], values[bias_zp_name], axis=0)
    add("fb_model.fc_output_layer.bias", bias, bias_q_name,
        "dequantize int32 projection bias with its F32 scale/zero point")
    use(a_scale_name, b_name, b_scale_name, a_zp_name, b_zp_name,
        bias_q_name, bias_scale_name, bias_zp_name)

    output_q = [node for node in nodes if node.op_type == "QuantizeLinear" and node.input[0] == add_node.output[0]]
    if len(output_q) != 1:
        raise ValueError("cannot identify fast8 projection output QuantizeLinear")
    output_q = output_q[0]
    output_dq = [node for node in nodes if node.op_type == "DequantizeLinear" and node.input[0] == output_q.output[0]]
    if len(output_dq) != 1:
        raise ValueError("cannot identify fast8 projection output DequantizeLinear")
    output_dq = output_dq[0]
    require_matching_dequant(output_dq, output_q.input[1], output_q.input[2], "projection output")
    use(output_q.input[1], output_q.input[2], output_dq.input[1], output_dq.input[2])
    projection_metadata = {
        "input_scale": _fast8_json(values[a_scale_name]),
        "input_zero_point": _fast8_json(values[a_zp_name]),
        "output_scale": _fast8_json(values[output_q.input[1]]),
        "output_zero_point": _fast8_json(values[output_q.input[2]]),
        "weight_layout": "F32 [output,input] after dequantization and transpose",
    }

    lstm_nodes = [node for node in nodes if node.op_type == "DynamicQuantizeLSTM"]
    if len(lstm_nodes) != 2:
        raise ValueError(f"expected two fast8 DynamicQuantizeLSTM nodes, found {len(lstm_nodes)}")
    lstm_info = []
    for index, node in enumerate(lstm_nodes):
        hidden = int(_attribute(node, "hidden_size", 0))
        if hidden <= 0 or _attribute(node, "direction", b"forward") != b"forward":
            raise ValueError(f"unsupported fast8 LSTM at {node.name}")
        if any(attribute.name not in {"hidden_size", "direction", "input_forget"}
               for attribute in node.attribute):
            raise ValueError(f"unsupported fast8 LSTM attributes at {node.name}")
        if _attribute(node, "input_forget", 0) != 0 or node.input[7]:
            raise ValueError(f"fast8 LSTM input_forget/peepholes are unsupported at {node.name}")
        if len(node.input) != 12:
            raise ValueError(f"unexpected DynamicQuantizeLSTM inputs at {node.name}")
        w_q_name, r_q_name, b_name = node.input[1], node.input[2], node.input[3]
        w_scale_name, w_zp_name, r_scale_name, r_zp_name = node.input[8:12]
        w = _fast8_dequantize(values[w_q_name], values[w_scale_name], values[w_zp_name], axis=-1)
        r = _fast8_dequantize(values[r_q_name], values[r_scale_name], values[r_zp_name], axis=-1)
        if w.shape[0] != 1 or r.shape[0] != 1 or w.shape[2] != 4 * hidden or r.shape[2] != 4 * hidden:
            raise ValueError(f"unexpected fast8 LSTM weight shapes at {node.name}: {w.shape}, {r.shape}")
        if values[w_zp_name].shape != values[w_scale_name].shape or values[r_zp_name].shape != values[r_scale_name].shape:
            raise ValueError(f"LSTM scale/zero-point shape mismatch at {node.name}")
        if np.any(values[w_zp_name]) or np.any(values[r_zp_name]):
            raise ValueError(f"signed fast8 LSTM weights must have zero zero-points at {node.name}")
        prefix = "fb_model.lstm"
        suffix = f"_l{index}"
        weight_ih = _fast8_gate_order(w[0].T, hidden)
        weight_hh = _fast8_gate_order(r[0].T, hidden)
        combined_bias = values[b_name]
        if combined_bias.shape != (1, 8 * hidden):
            raise ValueError(f"unexpected fast8 LSTM bias shape at {node.name}")
        bias_ih = _fast8_gate_order(combined_bias[0, :4 * hidden], hidden)
        bias_hh = _fast8_gate_order(combined_bias[0, 4 * hidden:], hidden)
        add(f"{prefix}.weight_ih{suffix}", weight_ih, w_q_name,
            "dequantize [direction,input,4H], transpose, reorder [i,o,f,c] -> [i,f,c,o]; framework binding name")
        add(f"{prefix}.weight_hh{suffix}", weight_hh, r_q_name,
            "dequantize [direction,hidden,4H], transpose, reorder [i,o,f,c] -> [i,f,c,o]; framework binding name")
        add(f"{prefix}.bias_ih{suffix}", bias_ih, b_name,
            "split W bias; reorder [i,o,f,c] -> [i,f,c,o]")
        add(f"{prefix}.bias_hh{suffix}", bias_hh, b_name,
            "split R bias; reorder [i,o,f,c] -> [i,f,c,o]")
        use(w_q_name, r_q_name, b_name, w_scale_name, w_zp_name, r_scale_name, r_zp_name)
        lstm_info.append({
            "name": f"{prefix}_l{index}",
            "source_node": node.name,
            "input_size": int(w.shape[1]),
            "hidden_size": hidden,
            "weight_shape": list(weight_ih.shape),
            "recurrent_shape": list(weight_hh.shape),
        })
    if [item["input_size"] for item in lstm_info] != [feature_channels, lstm_info[0]["hidden_size"]]:
        raise ValueError("fast8 LSTM input dimensions do not match the aligner/projection topology")
    hidden = lstm_info[0]["hidden_size"]

    unused_float = sorted(
        name for name, array in values.items()
        if array.dtype.kind == "f" and name not in used
    )
    if unused_float:
        raise ValueError(f"unmapped fast8 floating initializers: {unused_float}")

    def state_shape(name: str) -> list[int]:
        return [int(dim.dim_value) for dim in input_values[name].type.tensor_type.shape.dim]

    config = {
        "model_type": model_type,
        "sampling_freq": sampling_freq,
        "frame_size_ms": int(feature["frame_size_ms"]),
        "frame_stride_ms": int(feature["frame_stride_ms"]),
        "window_type": str(feature["window_type"]),
        "num_freqs": num_freqs,
        "num_mels": feature_channels,
        "model_input_ctx_len": int((model_cfg or {}).get("model_input_ctx_len", 0)),
        "future_context_len": 0,
        "skip_zeroed_chunks": bool(inference.get("skip_zeroed_chunks", False)),
        "architecture": {
            "n_fft": 2 * (num_freqs - 1),
            "win_length": frame_size,
            "hop_length": hop_length,
            "feature_channels": feature_channels,
            "fb_model_hidden_size": hidden,
            "fb_model_num_layers": len(lstm_info),
            "fb_model_input_size": lstm_info[0]["input_size"],
            "fb_model_output_size": feature_channels,
            "lstm_hidden_size": hidden,
            "lstm_num_layers": len(lstm_info),
            "lstm_input_sizes": [item["input_size"] for item in lstm_info],
            "lstm_gate_order": "input_forget_cell_output",
            "lstm_source_gate_order": "input_output_forget_cell",
            "lstm_direction": "forward",
            "lstm_input_forget": False,
            "lstm_layout": "sequence,batch,features",
            "aligner_activation": "sigmoid",
            "layer_norm_epsilon": 1.0e-5,
            "convolutions": convolutions,
            "lstm": lstm_info,
            "topology": {
                "input": "[1,num_freqs,T] magnitude -> aligner Conv1d(k=1) + Sigmoid -> [1,128,T]",
                "recurrent": "Transpose[0,2,1] -> LN1 -> Transpose[1,0,2] -> LSTM0 -> LSTM1 -> projection input Q/DQ -> FC -> projection output Q/DQ -> LN2 -> Transpose[0,2,1]",
                "conv_branches": [
                    {"input": "reshape(prev_fb_conv3_buf[:256]) + LSTM1 output", "operations": []},
                    {"input": "reshape(prev_fb_conv1_buf[:256]) + aligner", "operations": ["conv1", "conv2"]},
                ],
                "join": "concat [LSTM1/norm2 branch with fb_conv3_buf history, conv1/conv2 aligner branch] on channel axis -> 256 channels",
                "chain": [entry["name"] for entry in convolutions[2:]],
                "output": "final -> reshape [1,129,2,T] -> transpose [0,1,3,2] -> [1,129,T,2]",
                "state_updates": "last four frames of each pre-convolution branch; reshape [1,256,2]; append 16 zero channel rows",
            },
            "states": [
                {"name": "fb_h", "input": "prev_fb_h_in", "output": "cur_fb_h_out",
                 "shape": state_shape("prev_fb_h_in"), "semantics": "final hidden, layer 0 then layer 1"},
                {"name": "fb_c", "input": "prev_fb_c_in", "output": "cur_fb_c_out",
                 "shape": state_shape("prev_fb_c_in"), "semantics": "final cell, layer 0 then layer 1"},
                {"name": "fb_conv1_buf", "input": "prev_fb_conv1_buf_in", "output": "cur_fb_conv1_buf_out",
                 "shape": state_shape("prev_fb_conv1_buf_in"),
                 "semantics": "first 256 rows -> [1,128,4] history; update last 4 frames -> [1,256,2], pad 16 rows"},
                {"name": "fb_conv3_buf", "input": "prev_fb_conv3_buf_in", "output": "cur_fb_conv3_buf_out",
                 "shape": state_shape("prev_fb_conv3_buf_in"),
                 "semantics": "first 256 rows -> [1,128,4] history; update last 4 frames -> [1,256,2], pad 16 rows"},
            ],
            "output": {
                "type": "compressed_cirm",
                "layout": "[1,num_freqs,T,2]",
                "decompress": "-10*log((10-x)/(10+x))",
                "limit": 9.9,
                "mask_mode": "magnitude_cap_1",
            },
            "quantization": {
                "weights": "dequantized_float32",
                "activations": "uint8_q_dq_metadata",
                "convolutions": "input/output scale and zero point are in convolutions[]",
                "projection": projection_metadata,
                "dynamic_lstm_activation_quantization": True,
                "dynamic_lstm_scale": "include zero in min/max; scale=1 if max==min else (max-min)/255; zero_point=clamp(round(-min/scale),0,255)",
                "rounding": "round half to even",
                "lstm_activation_dtype": "uint8",
                "lstm_activation_range": [0, 255],
                "note": "Dequantized weights alone are not output-equivalent; runtime emulates Q/DQ and dynamic uint8 LSTM activations with full integer-equivalent accumulation. ONNX Runtime AVX2 U8xS8 QGEMM saturates adjacent products to int16 before int32 accumulation, so its output can differ slightly on that host.",
            },
            "blender_num_blocks": 0,
            "model_output": "compressed_cirm",
        },
    }
    return tensors, manifest, config, []


def convert(model, model_type: str, feature: dict, model_cfg: dict | None = None):
    graph = GraphWeights(model)
    initializer_by_name = {name: array for _, name, array in graph.initializers}
    mel_name = "discriminative.mel_scale.fb" if "discriminative.mel_scale.fb" in initializer_by_name else "mel_scale.fb"
    if mel_name not in initializer_by_name or initializer_by_name[mel_name].ndim != 2:
        raise ValueError("cannot determine num_freqs/num_mels from mel_scale.fb")
    num_freqs, num_mels = initializer_by_name[mel_name].shape
    if initializer_by_name.get("fb_model.layer_norm1.weight", initializer_by_name.get("discriminative.fb_model.layer_norm1.weight")).shape != (num_mels,):
        raise ValueError("mel and fb_model dimensions disagree")

    tensors = {}
    manifest = {}
    original = {}
    mapped_initializers = set()
    for _, name, array in graph.initializers:
        if array.dtype.kind != "f":
            continue
        canonical, value, transform = _canonical_initializer(name, array, num_freqs, num_mels)
        _add_tensor(tensors, manifest, canonical, value, f"initializer:{name}", array.shape, transform)
        original[canonical] = array
        mapped_initializers.add(name)
    float_initializers = {name for _, name, array in graph.initializers if array.dtype.kind == "f"}
    if mapped_initializers != float_initializers:
        raise ValueError("not all floating initializers were mapped")

    gru_info, used = _extract_grus(graph, tensors, manifest)
    all_packed = {
        node.output[0] for _, node, array in graph.constants
        if node.output[0].startswith("onnx::Slice_") and array.dtype.kind == "f" and array.ndim > 0
    }
    missing = all_packed - used
    if missing:
        raise ValueError(f"unmapped packed GRU constants: {sorted(missing)}")

    # Other non-scalar float constants in these exports are activation defaults
    # or small numerical hyperparameters, not learnable tensors.  Fail closed on
    # anything else rather than silently dropping a weight.
    ignored = []
    for path, node, array in graph.constants:
        name = node.output[0]
        if array.dtype.kind != "f" or name in used or array.ndim == 0:
            continue
        if name.startswith("onnx::Slice_"):
            raise ValueError(f"unmapped floating Constant {name} in {path}")
        is_default = bool(np.all(np.isfinite(array)) and np.all((array == 0) | (array == 1)))
        if array.size <= 4 or is_default:
            ignored.append((path, name, array.shape))
            continue
        raise ValueError(f"unmapped non-scalar floating Constant {name} in {path}, shape={array.shape}")

    config = {
        "model_type": model_type,
        "sampling_freq": int(feature["sampling_freq"]),
        "frame_size_ms": int(feature["frame_size_ms"]),
        "frame_stride_ms": int(feature["frame_stride_ms"]),
        "window_type": str(feature["window_type"]),
        "num_freqs": int(num_freqs),
        "num_mels": int(num_mels),
        "model_input_ctx_len": int((model_cfg or {}).get("model_input_ctx_len", 0)),
        "future_context_len": 0,
        "architecture": _architecture(graph, tensors, original, gru_info, model_type, feature),
    }
    return tensors, manifest, config, ignored


def _write_report(path: Path, source: Path, model_type: str, tensors: dict,
                  manifest: dict, config: dict, ignored: list, command: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as report:
        report.write(f"===== {source} ({model_type}) =====\n")
        report.write("config=" + json.dumps(config, sort_keys=True) + "\n")
        report.write(f"tensor_count={len(tensors)} ignored_float_constants={len(ignored)}\n")
        for name in sorted(tensors):
            entry = manifest[name]
            report.write(
                f"{name}\tshape={json.dumps(entry['shape'])}\tdtype=float32"
                f"\tsource={entry['source']}\tsource_shape={json.dumps(entry['source_shape'])}"
                f"\ttransform={entry['transform']}\n"
            )
        for path_name, name, shape in ignored:
            report.write(f"IGNORED\t{path_name}{name}\tshape={list(shape)}\treason=activation-or-hyperparameter\n")
        report.write("command=" + json.dumps(command) + "\n\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="model directory or model.onnx")
    parser.add_argument("output_positional", nargs="?", type=Path)
    parser.add_argument("--input", dest="input_path", type=Path)
    parser.add_argument("--output", dest="output_path", type=Path)
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--converter", type=Path, default=Path("build/debug/bin/audiocpp_gguf"))
    parser.add_argument("--spec", type=Path, default=Path("model_specs/gigaedge_enhance.json"))
    parser.add_argument("--command-out", type=Path, help="write the audiocpp_gguf command, one argument per line")
    parser.add_argument("--dry-run", action="store_true", help="stage weights but do not invoke audiocpp_gguf")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    source = args.input_path or args.source
    output = args.output_path or args.output_positional
    if source is None or output is None:
        parser.error("provide input/output positionally or with --input/--output")

    try:
        onnx_path, config_path = _resolve_source(source)
        source_config = _read_config(config_path)
        feature = source_config["feature_params"]
        inference = source_config["inference"]
        model_type = inference.get("model_type")
        if model_type not in SUPPORTED_TYPES:
            raise ValueError(f"unsupported GigaEdge Enhance model_type: {model_type}")
        model = onnx.load(str(onnx_path), load_external_data=True)
        validate_topology(model, model_type)
        op_types = {node.op_type for node in model.graph.node}
        if model_type == FAST8_TYPE:
            tensors, manifest, config, ignored = convert_fast8(
                model, model_type, feature, source_config.get("model", {}), inference,
            )
        else:
            if int(feature.get("sampling_freq", 0)) == 8000:
                raise ValueError("8 kHz input requires denoiser_discr_hq_model")
            if op_types & {"QLinearConv", "DynamicQuantizeLSTM", "MatMulIntegerToFloat"}:
                raise ValueError("quantized ops are unsupported for this GigaEdge Enhance model_type")
            tensors, manifest, config, ignored = convert(model, model_type, feature, source_config.get("model", {}))

        from safetensors.numpy import save_file
        staging = args.staging_dir or Path(tempfile.gettempdir()) / "gigaedge_enhance_staging"
        staging.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(staging / "model.safetensors"))
        staged_config = staging / "config.json"
        staged_config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        command = [
            str(args.converter.resolve()),
            "--input", f"weights={staging / 'model.safetensors'}",
            "--output", str(output), "--type", "orig",
            "--family", "gigaedge_enhance", "--model-spec", str(args.spec),
            "--root", str(staging), "--sidecar", f"{staged_config.resolve()}=config.json",
        ]
        if args.overwrite:
            command.append("--overwrite")
        _write_report(args.report, onnx_path, model_type, tensors, manifest, config, ignored, command)
        if args.command_out:
            args.command_out.parent.mkdir(parents=True, exist_ok=True)
            args.command_out.write_text("\n".join(command) + "\n", encoding="utf-8")
        if args.dry_run:
            print(shlex.join(command))
        elif args.command_out:
            print(f"Staged {len(tensors)} tensors; command in {args.command_out}")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(command, check=True)
        print(f"Staged {model_type}: {len(tensors)} tensors; manifest={args.report}")
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
