#!/usr/bin/env python3
"""Make a mesm-tts export deterministic for parity fixtures.

The export draws its vocoder noise with an in-graph RandomUniformLike node. This
replaces that node with a plain graph input (`nz_u`, one float per noise sample)
so onnxruntime reference runs can feed the identical noise a native run uses.

Usage: prepare_reference_onnx.py --input v2f_noint8.onnx --output vn.onnx
"""
import argparse
from pathlib import Path

import onnx
from onnx import helper, TensorProto


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    model = onnx.load(str(args.input))
    replaced = []
    kept = []
    for node in model.graph.node:
        if node.op_type == "RandomUniformLike":
            replaced.extend(node.output)
            continue
        kept.append(node)
    if not replaced:
        raise SystemExit("no RandomUniformLike node found; nothing to patch")
    del model.graph.node[:]
    model.graph.node.extend(kept)
    existing = {i.name for i in model.graph.input}
    for name in replaced:
        if name not in existing:
            model.graph.input.append(helper.ValueInfoProto(
                name=name,
                type=helper.TypeProto(tensor_type=helper.TypeProto.Tensor(
                    elem_type=TensorProto.FLOAT,
                    shape=helper.TensorShapeProto(
                        dim=[helper.TensorShapeProto.Dimension(dim_param="B")])))))
    onnx.save(model, str(args.output))
    print("replaced noise sources with inputs:", ", ".join(replaced))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())