#!/usr/bin/env python3
"""Convert an official Piper ONNX voice to audio.cpp safetensors assets.

Supports single-speaker English voices (low/medium/high) from
rhasspy/piper-voices. Piper exports differ in how they materialize a few
tensors (constant-folded vs runtime ``Exp`` for the duration affine scale,
named vs stripped node names for flow wavenet convs), so naming and the
affine scale are recovered from graph structure, and the voice architecture
is inferred from tensor shapes and graph attributes at conversion time.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import save_file

SEMANTIC_PREFIXES = ("enc_p.", "dp.", "flow.", "dec.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def validate_voice_config(config: dict, graph: onnx.GraphProto) -> None:
    if config.get("num_speakers", 1) != 1:
        raise RuntimeError(
            "only single-speaker Piper voices are supported "
            f"(num_speakers={config.get('num_speakers')!r})"
        )
    phoneme_type = config.get("phoneme_type")
    if phoneme_type is not None and phoneme_type != "espeak":
        raise RuntimeError(
            f"only eSpeak-phonemized Piper voices are supported (phoneme_type={phoneme_type!r})"
        )
    if "sid" in {value.name for value in graph.input}:
        raise RuntimeError("only single-speaker Piper voices are supported (graph takes a sid input)")
    language = config.get("language") or {}
    espeak_voice = str((config.get("espeak") or {}).get("voice", ""))
    english = (
        language.get("family") == "en"
        or espeak_voice == "en"
        or espeak_voice.startswith(("en-", "en_"))
    )
    if not english:
        raise RuntimeError(
            "only English Piper voices are supported "
            f"(language={language.get('code')!r}, espeak voice={espeak_voice!r})"
        )
    for symbol, ids in (config.get("phoneme_id_map") or {}).items():
        if len(ids) != 1:
            raise RuntimeError(f"Piper TTS requires one ID per phoneme symbol, got {ids!r} for {symbol!r}")
    if int(config.get("num_symbols", 0)) <= 0:
        raise RuntimeError("Piper config requires a positive num_symbols")
    if int((config.get("audio") or {}).get("sample_rate", 0)) <= 0:
        raise RuntimeError("Piper config requires a positive audio.sample_rate")


def conv_weight_names(graph: onnx.GraphProto) -> dict[str, str]:
    """Map anonymous ``onnx::Conv_*`` weight initializers to semantic names."""
    names: dict[str, str] = {}
    for node in graph.node:
        if node.op_type != "Conv" or len(node.input) < 2:
            continue
        weight = node.input[1]
        if not weight.startswith("onnx::Conv_"):
            continue
        semantic = None
        if len(node.input) > 2 and node.input[2].endswith(".bias"):
            semantic = node.input[2].removesuffix(".bias") + ".weight"
        elif node.name.startswith("/") and node.name.endswith("/Conv"):
            semantic = node.name.removeprefix("/").removesuffix("/Conv").replace("/", ".") + ".weight"
        if semantic is None:
            raise RuntimeError(
                f"cannot name anonymous initializer {weight}: "
                f"consumer Conv node {node.name!r} has no named bias or module path"
            )
        names[weight] = semantic
    return names


def semantic_name(name: str, conv_names: dict[str, str]) -> str | None:
    """Semantic tensor name for an initializer, or None to skip it."""
    if name == "sid":
        return "enc_p.emb.weight"
    if name.startswith("onnx::Conv_"):
        if name not in conv_names:
            raise RuntimeError(f"cannot name anonymous initializer {name}: no consuming Conv node found")
        return conv_names[name]
    if name.startswith(("/", "onnx::")):
        return None
    if name.startswith(SEMANTIC_PREFIXES):
        return name
    return None


def affine_scale(graph: onnx.GraphProto, arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Materialize ``exp(-logs)`` of ``dp.flows.0`` (the reverse affine scale)."""
    producers = {output: node for node in graph.node for output in node.output}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for value in node.input:
            consumers.setdefault(value, []).append(node)
    subs = [node for node in graph.node if node.op_type == "Sub" and "dp.flows.0.m" in node.input]
    if len(subs) != 1:
        raise RuntimeError(f"expected exactly one Sub consuming dp.flows.0.m, found {len(subs)}")
    sub = subs[0]
    for mul in consumers.get(sub.output[0], []):
        if mul.op_type != "Mul":
            continue
        for other in mul.input:
            if other == sub.output[0]:
                continue
            if other in arrays:
                value = arrays[other]
            else:
                producer = producers.get(other)
                if producer is None or producer.op_type != "Exp" or not producer.input:
                    continue
                source = producer.input[0]
                if source not in arrays:
                    continue
                value = np.exp(arrays[source])
            value = np.ascontiguousarray(value.astype(np.float32, copy=False))
            if list(value.shape) != [2, 1]:
                raise RuntimeError(f"duration affine scale must have shape [2, 1], got {list(value.shape)}")
            return value
    raise RuntimeError("cannot materialize the dp.flows.0 affine scale (exp(-logs)) from this graph")


def _indices(shapes: dict[str, tuple[int, ...]], pattern: str) -> list[int]:
    found = set()
    for name in shapes:
        match = re.search(pattern, name)
        if match:
            found.add(int(match.group(1)))
    return sorted(found)


def _attr_ints(node: onnx.NodeProto, name: str) -> list[int] | None:
    for attribute in node.attribute:
        if attribute.name == name:
            return list(attribute.ints)
    return None


def _fallback_resblock_dilations(kind: str, kernels: list[int]) -> list[list[int]]:
    if kind == "single" and kernels == [3, 5, 7]:
        return [[1, 2], [2, 6], [3, 12]]
    if kind == "paired" and kernels == [3, 7, 11]:
        return [[1, 3, 5]] * 3
    raise RuntimeError(f"cannot derive resblock dilations for kind={kind!r} kernels={kernels!r}")


def infer_architecture(graph: onnx.GraphProto, shapes: dict[str, tuple[int, ...]]) -> dict:
    conv_nodes = {}
    for node in graph.node:
        if node.op_type in ("Conv", "ConvTranspose") and len(node.input) >= 2:
            conv_nodes.setdefault(node.input[1], node)

    def shape(name: str) -> tuple[int, ...]:
        if name not in shapes:
            raise RuntimeError(f"missing tensor required to infer the Piper architecture: {name}")
        return shapes[name]

    def node_attr(weight: str, attribute: str) -> list[int] | None:
        node = conv_nodes.get(weight)
        return _attr_ints(node, attribute) if node is not None else None

    emb = shape("enc_p.emb.weight")
    if len(emb) != 2:
        raise RuntimeError(f"unexpected enc_p.emb.weight shape {emb}")
    vocab_size, hidden = emb
    proj = shape("enc_p.proj.weight")
    if len(proj) != 3 or proj[0] % 2 or proj[1] != hidden or proj[2] != 1:
        raise RuntimeError(f"unexpected enc_p.proj.weight shape {proj}")
    inter = proj[0] // 2
    filter_channels = shape("enc_p.encoder.ffn_layers.0.conv_1.weight")[0]
    if shape("enc_p.encoder.ffn_layers.0.conv_1.weight") != (filter_channels, hidden, 3):
        raise RuntimeError("unexpected enc_p ffn conv_1 shape (encoder kernel must be 3)")
    if shape("enc_p.encoder.ffn_layers.0.conv_2.weight") != (hidden, filter_channels, 3):
        raise RuntimeError("unexpected enc_p ffn conv_2 shape (encoder kernel must be 3)")
    encoder_layers = _indices(shapes, r"enc_p\.encoder\.attn_layers\.(\d+)\.")
    if not encoder_layers or encoder_layers != list(range(len(encoder_layers))):
        raise RuntimeError(f"unexpected encoder layer indices {encoder_layers}")
    if _indices(shapes, r"enc_p\.encoder\.ffn_layers\.(\d+)\.") != encoder_layers:
        raise RuntimeError("encoder attn/ffn layer counts differ")
    rel_k = shape("enc_p.encoder.attn_layers.0.emb_rel_k")
    if len(rel_k) != 3 or rel_k[0] != 1 or rel_k[1] < 1 or rel_k[1] % 2 == 0 or rel_k[2] <= 0 or hidden % rel_k[2]:
        raise RuntimeError(f"unexpected emb_rel_k shape {rel_k}")
    attention_heads = hidden // rel_k[2]

    upsample_initial = shape("dec.conv_pre.weight")[0]
    if shape("dec.conv_pre.weight") != (upsample_initial, inter, 7):
        raise RuntimeError("dec.conv_pre.weight must have shape [upsample_initial, inter, 7]")
    ups = _indices(shapes, r"dec\.ups\.(\d+)\.weight$")
    if not ups or ups != list(range(len(ups))):
        raise RuntimeError(f"unexpected upsample stage indices {ups}")
    upsample_rates: list[int] = []
    upsample_kernels: list[int] = []
    channels = upsample_initial
    for stage in ups:
        weight = shape(f"dec.ups.{stage}.weight")
        if len(weight) != 3 or weight[0] != channels or weight[1] * 2 != channels:
            raise RuntimeError(f"unexpected dec.ups.{stage}.weight shape {weight}")
        strides = node_attr(f"dec.ups.{stage}.weight", "strides") or [weight[2] // 2]
        if len(strides) != 1 or strides[0] <= 0:
            raise RuntimeError(f"unexpected upsample strides {strides}")
        upsample_rates.append(strides[0])
        upsample_kernels.append(weight[2])
        channels = weight[1]
    if shape("dec.conv_post.weight") != (1, channels, 7):
        raise RuntimeError("dec.conv_post.weight shape does not match the final upsample stage")

    if "dec.resblocks.0.convs1.0.weight" in shapes:
        kind = "paired"
        conv_name = lambda block, layer: f"dec.resblocks.{block}.convs1.{layer}.weight"  # noqa: E731
        layer_pattern = r"dec\.resblocks\.0\.convs1\.(\d+)\.weight$"
    elif "dec.resblocks.0.convs.0.weight" in shapes:
        kind = "single"
        conv_name = lambda block, layer: f"dec.resblocks.{block}.convs.{layer}.weight"  # noqa: E731
        layer_pattern = r"dec\.resblocks\.0\.convs\.(\d+)\.weight$"
    else:
        raise RuntimeError("cannot determine the resblock kind from dec.resblocks.0 tensors")
    # Each block applies one kernel size over several convs (its dilation row);
    # the kernel varies per block position within a stage, not per conv.
    conv_layers = _indices(shapes, layer_pattern)
    if not conv_layers or conv_layers != list(range(len(conv_layers))):
        raise RuntimeError(f"unexpected resblock conv indices {conv_layers}")
    resblocks = _indices(shapes, r"dec\.resblocks\.(\d+)\.")
    if not resblocks or len(resblocks) % len(ups):
        raise RuntimeError(f"resblock count {len(resblocks)} is not a multiple of the {len(ups)} stages")
    blocks_per_stage = len(resblocks) // len(ups)
    for block in resblocks:
        shape(conv_name(block, 0))
    resblock_kernels = [shape(conv_name(block, 0))[2] for block in range(blocks_per_stage)]
    resblock_dilations: list[list[int]] = []
    for block in range(blocks_per_stage):
        row: list[int] = []
        for layer in conv_layers:
            dilations = node_attr(conv_name(block, layer), "dilations")
            row.append(dilations[0] if dilations else 0)
        resblock_dilations.append(row)
    if any(value <= 0 for row in resblock_dilations for value in row):
        resblock_dilations = _fallback_resblock_dilations(kind, resblock_kernels)

    flow_indices = _indices(shapes, r"dp\.flows\.(\d+)\.")
    inverse_flows = sorted((index for index in flow_indices if index > 0), reverse=True)
    if not inverse_flows or 0 not in flow_indices:
        raise RuntimeError(f"unexpected dp.flows indices {flow_indices}")
    spline_out = shape(f"dp.flows.{inverse_flows[0]}.proj.weight")[0]
    if (spline_out + 1) % 3:
        raise RuntimeError(f"unexpected duration flow proj output channels {spline_out}")
    spline_bins = (spline_out + 1) // 3
    sep_layers = _indices(shapes, rf"dp\.flows\.{inverse_flows[0]}\.convs\.convs_sep\.(\d+)\.")
    dds_dilations: list[int] = []
    for layer in sep_layers:
        dilations = node_attr(
            f"dp.flows.{inverse_flows[0]}.convs.convs_sep.{layer}.weight", "dilations"
        )
        dds_dilations.append(dilations[0] if dilations else 0)
    if not dds_dilations or any(value <= 0 for value in dds_dilations):
        if sep_layers != [0, 1, 2]:
            raise RuntimeError(f"unexpected DDS conv layers {sep_layers}")
        dds_dilations = [1, 3, 9]
    # The runtime builds every DDS block with duration kernel 3.
    for prefix in ("dp.convs", *(f"dp.flows.{index}.convs" for index in inverse_flows)):
        if shape(f"{prefix}.convs_sep.0.weight") != (hidden, 1, 3):
            raise RuntimeError(f"{prefix}.convs_sep.0.weight must have shape [{hidden}, 1, 3]")

    posterior = _indices(shapes, r"flow\.flows\.(\d+)\.pre\.weight$")
    if not posterior:
        raise RuntimeError("no posterior flow (flow.flows.*.pre) tensors found")
    flow_layers = _indices(shapes, rf"flow\.flows\.{posterior[0]}\.enc\.in_layers\.(\d+)\.")
    if not flow_layers:
        raise RuntimeError("no posterior flow wavenet layers found")
    # The runtime builds every posterior wavenet with flow kernel 5.
    for index in posterior:
        if shape(f"flow.flows.{index}.enc.in_layers.0.weight") != (2 * hidden, hidden, 5):
            raise RuntimeError(f"flow.flows.{index}.enc.in_layers.0.weight must have shape [{2 * hidden}, {hidden}, 5]")

    return {
        "vocab_size": vocab_size,
        "hidden_channels": hidden,
        "inter_channels": inter,
        "filter_channels": filter_channels,
        "attention_heads": attention_heads,
        "encoder_layers": len(encoder_layers),
        "upsample_initial_channels": upsample_initial,
        "upsample_rates": upsample_rates,
        "upsample_kernel_sizes": upsample_kernels,
        "resblock_kind": kind,
        "resblock_kernel_sizes": resblock_kernels,
        "resblock_dilation_sizes": resblock_dilations,
        "flow_count": len(posterior),
        "flow_layers": len(flow_layers),
        "stochastic_duration": {
            "inverse_flows": inverse_flows,
            "dilations": dds_dilations,
            "spline_bins": spline_bins,
        },
    }


def expected_shapes(architecture: dict) -> dict[str, tuple[int, ...]]:
    """Tensor shapes the runtime requires, mirroring its inventory validation."""
    hidden = architecture["hidden_channels"]
    inter = architecture["inter_channels"]
    half = inter // 2
    filt = architecture["filter_channels"]
    out: dict[str, tuple[int, ...]] = {}

    def conv(prefix: str, weight: tuple[int, ...], bias_len: int | None = None) -> None:
        out[prefix + ".weight"] = weight
        out[prefix + ".bias"] = (weight[0] if bias_len is None else bias_len,)

    def norm(prefix: str) -> None:
        out[prefix + ".gamma"] = (hidden,)
        out[prefix + ".beta"] = (hidden,)

    def dds(prefix: str) -> None:
        for layer in range(len(architecture["stochastic_duration"]["dilations"])):
            conv(f"{prefix}.convs_sep.{layer}", (hidden, 1, 3))
            norm(f"{prefix}.norms_1.{layer}")
            conv(f"{prefix}.convs_1x1.{layer}", (hidden, hidden, 1))
            norm(f"{prefix}.norms_2.{layer}")

    out["enc_p.emb.weight"] = (architecture["vocab_size"], hidden)
    for layer in range(architecture["encoder_layers"]):
        for projection in ("conv_q", "conv_k", "conv_v", "conv_o"):
            conv(f"enc_p.encoder.attn_layers.{layer}.{projection}", (hidden, hidden, 1))
        norm(f"enc_p.encoder.norm_layers_1.{layer}")
        norm(f"enc_p.encoder.norm_layers_2.{layer}")
        conv(f"enc_p.encoder.ffn_layers.{layer}.conv_1", (filt, hidden, 3))
        conv(f"enc_p.encoder.ffn_layers.{layer}.conv_2", (hidden, filt, 3))
    conv("enc_p.proj", (2 * inter, hidden, 1))

    conv("dp.pre", (hidden, hidden, 1))
    dds("dp.convs")
    conv("dp.proj", (hidden, hidden, 1))
    out["dp.flows.0.m"] = (2, 1)
    spline = 3 * architecture["stochastic_duration"]["spline_bins"] - 1
    for flow in architecture["stochastic_duration"]["inverse_flows"]:
        conv(f"dp.flows.{flow}.pre", (hidden, 1, 1))
        dds(f"dp.flows.{flow}.convs")
        conv(f"dp.flows.{flow}.proj", (spline, hidden, 1))

    for flow in range(architecture["flow_count"]):
        prefix = f"flow.flows.{flow * 2}"
        conv(f"{prefix}.pre", (hidden, half, 1))
        for layer in range(architecture["flow_layers"]):
            conv(f"{prefix}.enc.in_layers.{layer}", (2 * hidden, hidden, 5))
            skip_out = 2 * hidden if layer + 1 < architecture["flow_layers"] else hidden
            conv(f"{prefix}.enc.res_skip_layers.{layer}", (skip_out, hidden, 1))
        conv(f"{prefix}.post", (half, hidden, 1))

    initial = architecture["upsample_initial_channels"]
    conv("dec.conv_pre", (initial, inter, 7))
    channels = initial
    stage_channels = []
    for stage, kernel in enumerate(architecture["upsample_kernel_sizes"]):
        stage_channels.append(channels // 2)
        conv(f"dec.ups.{stage}", (channels, channels // 2, kernel), bias_len=channels // 2)
        channels //= 2
    block = 0
    for stage_channel in stage_channels:
        for kernel_index, kernel in enumerate(architecture["resblock_kernel_sizes"]):
            for layer in range(len(architecture["resblock_dilation_sizes"][kernel_index])):
                if architecture["resblock_kind"] == "paired":
                    conv(f"dec.resblocks.{block}.convs1.{layer}", (stage_channel, stage_channel, kernel))
                    conv(f"dec.resblocks.{block}.convs2.{layer}", (stage_channel, stage_channel, kernel))
                else:
                    conv(f"dec.resblocks.{block}.convs.{layer}", (stage_channel, stage_channel, kernel))
            block += 1
    out["dec.conv_post.weight"] = (1, channels, 7)
    return out


def validate_and_filter_tensors(
    tensors: dict[str, np.ndarray], architecture: dict
) -> dict[str, np.ndarray]:
    """Require every runtime tensor, and drop anything the runtime would reject."""
    expected = expected_shapes(architecture)
    for name, shape in expected.items():
        if name not in tensors:
            raise RuntimeError(f"missing tensor required by the runtime: {name}")
        if tuple(tensors[name].shape) != shape:
            raise RuntimeError(
                f"tensor {name} has shape {tuple(tensors[name].shape)}, expected {shape}"
            )
    allowed = set(expected) | {"dp.flows.0.affine_scale"}
    head_dim = architecture["hidden_channels"] // architecture["attention_heads"]
    for layer in range(architecture["encoder_layers"]):
        tables = []
        for table in ("emb_rel_k", "emb_rel_v"):
            name = f"enc_p.encoder.attn_layers.{layer}.{table}"
            if name not in tensors:
                raise RuntimeError(f"missing tensor required by the runtime: {name}")
            shape = tuple(tensors[name].shape)
            if len(shape) != 3 or shape[0] != 1 or shape[1] < 1 or shape[1] % 2 == 0 or shape[2] != head_dim:
                raise RuntimeError(f"tensor {name} has unexpected shape {shape}")
            tables.append(shape)
            allowed.add(name)
        if tables[0] != tables[1]:
            raise RuntimeError(f"relative attention tables differ in layer {layer}")
    return {name: value for name, value in tensors.items() if name in allowed}


def convert(graph: onnx.GraphProto, config: dict) -> tuple[dict[str, np.ndarray], dict]:
    validate_voice_config(config, graph)
    arrays: dict[str, np.ndarray] = {}
    for initializer in graph.initializer:
        value = numpy_helper.to_array(initializer)
        if np.issubdtype(value.dtype, np.floating):
            arrays[initializer.name] = value.astype(np.float32, copy=False)

    conv_names = conv_weight_names(graph)
    tensors: dict[str, np.ndarray] = {}
    converted: set[str] = set()
    for name, value in arrays.items():
        semantic = semantic_name(name, conv_names)
        if semantic is None:
            continue
        if semantic in tensors:
            raise RuntimeError(f"duplicate tensor after renaming: {semantic} (from {name})")
        tensors[semantic] = np.ascontiguousarray(value)
        converted.add(name)
    unaccounted = [name for name in conv_names if name in arrays and name not in converted]
    if unaccounted:
        raise RuntimeError(f"anonymous conv initializers were not converted: {unaccounted[:5]}")
    if "dp.flows.0.m" not in tensors:
        raise RuntimeError("missing tensor dp.flows.0.m")
    tensors["dp.flows.0.affine_scale"] = affine_scale(graph, arrays)

    shapes = {name: tuple(value.shape) for name, value in tensors.items()}
    architecture = infer_architecture(graph, shapes)
    tensors = validate_and_filter_tensors(tensors, architecture)
    if architecture["vocab_size"] != int(config["num_symbols"]):
        raise RuntimeError(
            "embedding rows do not match config num_symbols: "
            f"{architecture['vocab_size']} != {config['num_symbols']}"
        )
    return tensors, architecture


def main() -> None:
    args = parse_args()
    model = onnx.load(args.onnx, load_external_data=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    tensors, architecture = convert(model.graph, config)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.output_dir / "model.safetensors")
    config["format"] = "piper_tts_inference_config_v1"
    config["architecture"] = architecture
    (args.output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(tensors)} tensors to {args.output_dir}")


if __name__ == "__main__":
    main()
