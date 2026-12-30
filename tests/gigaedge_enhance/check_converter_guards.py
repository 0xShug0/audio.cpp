#!/usr/bin/env python3
"""Mutation checks for the GigaEdge Enhance converter topology guards."""

from __future__ import annotations

import argparse
import importlib.util
import pathlib

import onnx
from onnx import helper, numpy_helper


def load_converter(root: pathlib.Path):
    path = root / "tools/gguf/gigaedge_enhance_convert.py"
    spec = importlib.util.spec_from_file_location("gigaedge_enhance_convert", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_model(root: pathlib.Path, checkpoint: str):
    path = root / checkpoint / "onnx/model.onnx"
    if not path.is_file():
        raise FileNotFoundError(path)
    return onnx.load(str(path), load_external_data=True)


def find_node(model, name: str):
    for node in model.graph.node:
        if node.name == name:
            return node
    raise KeyError(name)


def replace_initializer(model, name: str, offset: int) -> None:
    for initializer in model.graph.initializer:
        if initializer.name == name:
            value = numpy_helper.to_array(initializer) + offset
            initializer.CopyFrom(numpy_helper.from_array(value, initializer.name))
            return
    raise KeyError(name)


def expect_rejected(label: str, operation) -> None:
    try:
        operation()
    except ValueError as error:
        print(f"rejected {label}: {error}")
        return
    raise AssertionError(f"{label} mutation was accepted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path, help="local ai-sage/GigaEdge-Enhance checkout")
    args = parser.parse_args()
    root = args.source.expanduser().resolve()
    module = load_converter(pathlib.Path(__file__).resolve().parents[2])

    canonical = {
        "denoiser_discr_web_model": "quality48",
        "denoiser_hybrid_web_model": "hybrid48",
        "denoiser_discr_hq_model": "fast8",
    }
    for model_type, checkpoint in canonical.items():
        module.validate_topology(load_model(root, checkpoint), model_type)
        print(f"accepted canonical {checkpoint} topology")

    model = load_model(root, "fast8")
    find_node(model, "/Concat_2").input[0], find_node(model, "/Concat_2").input[1] = (
        find_node(model, "/Concat_2").input[1], find_node(model, "/Concat_2").input[0])
    expect_rejected("fast8 concat order", lambda: module.validate_topology(model, module.FAST8_TYPE))

    model = load_model(root, "fast8")
    find_node(model, "/Slice").input[0] = "prev_fb_conv3_buf_in"
    find_node(model, "/Slice_1").input[0] = "prev_fb_conv1_buf_in"
    expect_rejected("fast8 history buffers", lambda: module.validate_topology(model, module.FAST8_TYPE))

    model = load_model(root, "fast8")
    find_node(model, "/final/Conv").input[0] = "/conv1_5/QuantizeLinear_output_0"
    expect_rejected("fast8 final convolution", lambda: module.validate_topology(model, module.FAST8_TYPE))

    model = load_model(root, "fast8")
    find_node(model, "/sequence_model/LSTM_quant").attribute.append(helper.make_attribute("clip", 1.0))
    expect_rejected("fast8 LSTM clip", lambda: module.validate_topology(model, module.FAST8_TYPE))

    model = load_model(root, "quality48")
    find_node(model, "/blender/final/Conv").input[0] = "/blender/3/PRelu_1_output_0"
    expect_rejected("quality48 final convolution",
        lambda: module.validate_topology(model, "denoiser_discr_web_model"))

    model = load_model(root, "quality48")
    find_node(model, "/fb_model/GRU").attribute.append(helper.make_attribute("clip", 1.0))
    expect_rejected("quality48 GRU clip", lambda: module.validate_topology(model, "denoiser_discr_web_model"))

    for label, initializer_name in (
        ("projection output Q/DQ", "/Constant_3_output_0"),
        ("final output Q/DQ", "/Constant_17_output_0"),
    ):
        model = load_model(root, "fast8")
        replace_initializer(model, initializer_name, 1)
        config_path = root / "fast8" / "onnx/config.yaml"
        config = module._read_config(config_path)
        expect_rejected(label, lambda model=model, config=config: module.convert_fast8(
            model, module.FAST8_TYPE, config["feature_params"], config.get("model", {}), config["inference"]))


if __name__ == "__main__":
    main()
