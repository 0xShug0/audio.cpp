#!/usr/bin/env python3
"""Make a mesm-tts export deterministic for parity fixtures.

The Heart exports draw their noise with in-graph RandomUniformLike nodes; the
Phonon voices use four RandomNormalLike nodes instead (content-branch noise and
per-band vocoder noise, Gaussian). This replaces those nodes with plain graph
inputs so onnxruntime reference runs can feed the identical noise a native run
uses.

Noise input shapes: RandomUniformLike outputs are consumed element-wise, so a
flat rank-1 input is exact. For the Phonon RandomNormalLike outputs the shape
matters -- several consumers Gather along axis 0 and a wrong-rank feed would
silently broadcast through the Mul/Expand chains instead of failing. When the
node's Like operand resolves to an Expand with an initializer target, the
input keeps the target's extent->1 dims dynamic (ORT's Expand is lenient: an
extent-1 target keeps the operand's extent, which is how these graphs derive
their frame counts). Anything else falls back to flat rank-1, which is exact
for element-wise consumption (verified bit-identical for the Phonon
per-sample noise) but the caller must feed the true element count.

Usage: prepare_reference_onnx.py --input v2f_noint8.onnx --output vn.onnx
"""
import argparse
from pathlib import Path

import onnx
from onnx import helper, numpy_helper, TensorProto

NOISE_OPS = ("RandomUniformLike", "RandomNormalLike")


def dynamic_dims(model, node):
    """Input dims for a noise output: the Like operand's Expand target when it
    has one (extent-1 target dims become dynamic), else flat rank-1."""
    prod = {o: n for n in model.graph.node for o in n.output}
    inits = {i.name: i for i in model.graph.initializer}
    n = prod.get(node.input[0]) if node.input else None
    if n is not None and n.op_type == "Expand" and len(n.input) > 1 and n.input[1] in inits:
        target = numpy_helper.to_array(inits[n.input[1]])
        # Expand target extents of 1 are placeholders the operand fills in
        # (ORT keeps the operand's extent); keep the rest as constants.
        return [helper.TensorShapeProto.Dimension(
            dim_param="d" if int(d) == 1 else None, dim_value=None if int(d) == 1 else int(d))
            for d in target]
    return [helper.TensorShapeProto.Dimension(dim_param="B")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    model = onnx.load(str(args.input))
    replaced = []
    shapes = {}
    kept = []
    for node in model.graph.node:
        if node.op_type in NOISE_OPS:
            for o in node.output:
                replaced.append(o)
                shapes[o] = dynamic_dims(model, node)
            continue
        kept.append(node)
    if not replaced:
        raise SystemExit("no noise source found; nothing to patch")
    del model.graph.node[:]
    model.graph.node.extend(kept)
    existing = {i.name for i in model.graph.input}
    for name in replaced:
        if name not in existing:
            model.graph.input.append(helper.ValueInfoProto(
                name=name,
                type=helper.TypeProto(tensor_type=helper.TypeProto.Tensor(
                    elem_type=TensorProto.FLOAT,
                    shape=helper.TensorShapeProto(dim=shapes[name])))))
    onnx.save(model, str(args.output))
    dims = lambda ds: "[" + ",".join(
        (d.dim_param or str(d.dim_value)) for d in ds) + "]"
    print("replaced noise sources with inputs: "
          + ", ".join(f"{name}{dims(shapes[name])}" for name in replaced))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())