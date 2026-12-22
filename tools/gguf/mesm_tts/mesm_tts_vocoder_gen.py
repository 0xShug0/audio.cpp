#!/usr/bin/env python3
"""Emit the mesm-tts vocoder dataflow program as a C++ header.

The vocoder region of the export (head_out -> waveform) is a fixed dataflow
graph: 278 nodes over {sr, q5, nz_u, rm} plus initializers. This tool extracts
that cone from a pinned export, folds the quantization chains, and writes the
node/constant tables the C++ runtime in src/community_models/mesm_tts/vocoder.cpp
interprets. Matrices and vectors live in the GGUF under their semantic names;
small structural scalars and index vectors are emitted inline.

usage: mesm_tts_vocoder_gen.py --input v2f_noint8.onnx --output vocoder_program.h
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mesm_tts_unpack import unpack_model  # noqa: E402
from mesm_tts_convert import NAME_MAP, KEEP_PREFIXES  # noqa: E402

LEAVES = {"sr", "q5", "nz_u", "rm"}

# Structural index/pad vectors the export keeps as initializers but the port
# hard-codes (the converter drops anything below the meaningful-tensor bar).
HARD_VECTOR_INITS = {"6": [0, 0, 150, 0, 0, 150], "4": [0, 0, 1, 0, 0, 0], "G": [0, 0, 0, 0, 0, 1]}


def patch_noise(model):
    """Replace RandomUniformLike with the nz_u graph input (see prepare_reference_onnx.py)."""
    from onnx import helper, TensorProto
    replaced, kept = [], []
    for node in model.graph.node:
        if node.op_type == "RandomUniformLike":
            replaced.extend(node.output)
            continue
        kept.append(node)
    if not replaced:
        raise SystemExit("no RandomUniformLike node found")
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
    return model


def build_cone(model):
    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    inits = {i.name for i in g.initializer}
    seen, order = set(), []
    stack = ["waveform"]
    while stack:
        name = stack.pop()
        if name in LEAVES or name in inits:
            continue
        n = prod.get(name)
        if n is None or id(n) in seen:
            continue
        seen.add(id(n))
        order.append(n)
        stack.extend(n.input)
    index = {id(n): i for i, n in enumerate(g.node)}
    order.sort(key=lambda n: index[id(n)])
    return order


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    model = onnx.load(str(args.input))
    model = patch_noise(model)
    model, _, skipped = unpack_model(model)
    if skipped:
        raise SystemExit(f"unfoldable constant chains: {skipped}")
    order = build_cone(model)
    inits = {i.name: nh.to_array(i) for i in model.graph.initializer}

    # Assign ids to every tensor the cone touches.
    ids = {}

    def vid(name):
        if name not in ids:
            ids[name] = len(ids)
        return ids[name]

    for leaf in sorted(LEAVES):
        vid(leaf)

    # Constants: matrices/vectors go to the GGUF, small ones inline.
    const_kind = {}  # name -> ("gguf", semantic) | ("inline", dtype, values, shape)
    used = {}
    for n in order:
        for i in n.input:
            if i and i in inits and i not in used:
                used[i] = inits[i]
    for name, arr in sorted(used.items()):
        sem = NAME_MAP.get(name, name)
        if sem != name or name.startswith(KEEP_PREFIXES):
            if arr.size >= 24 or arr.ndim >= 2:
                const_kind[name] = ("gguf", sem)
                continue
        if name in HARD_VECTOR_INITS:
            if [int(x) for x in arr.ravel().tolist()] != HARD_VECTOR_INITS[name]:
                raise SystemExit(f"hard-coded vector {name!r} disagrees with the export")
            const_kind[name] = ("inline", "i64", HARD_VECTOR_INITS[name], list(arr.shape))
            continue
        if arr.size <= 8 and arr.ndim <= 1:
            dt = {"float32": "f32", "float64": "f64", "int64": "i64",
                  "int32": "i32"}.get(str(arr.dtype), None)
            if dt is None:
                raise SystemExit(f"unsupported constant dtype {arr.dtype} for {name}")
            const_kind[name] = ("inline", dt, [float(x) for x in arr.ravel().tolist()]
                                if dt in ("f32", "f64") else [int(x) for x in arr.ravel().tolist()],
                                list(arr.shape))
            continue
        raise SystemExit(f"constant {name} ({arr.dtype} {arr.shape}) has no home")

    for name in const_kind:
        vid(name)

    # Serialize nodes.
    lines = []
    lines.append("// Generated by tools/gguf/mesm_tts/mesm_tts_vocoder_gen.py -- do not edit.")
    lines.append("#pragma once")
    lines.append("")
    lines.append("namespace engine::community_models::mesm_tts {")
    lines.append("")
    lines.append("enum class VocOp : uint8_t {")
    ops = sorted({n.op_type for n in order})
    for op in ops:
        lines.append(f"    {op},")
    lines.append("};")
    lines.append("")
    lines.append("enum VocDType : uint8_t { kVocF32 = 0, kVocF64 = 1, kVocI64 = 2, kVocI32 = 3, kVocBool = 4 };")
    lines.append("")
    lines.append("struct VocNodeAttrs { uint8_t kind; uint8_t n; int32_t v[4]; float f[4]; };")
    lines.append("struct VocNode { VocOp op; uint16_t n_in; uint16_t _pad; uint32_t inputs[6]; uint32_t output; VocNodeAttrs attrs; };")
    lines.append("")

    # Inline constants as static arrays.
    inline_names = [n for n, k in const_kind.items() if k[0] == "inline"]
    for name in inline_names:
        kind, dt, values = const_kind[name][0], const_kind[name][1], const_kind[name][2]
        cid = vid(name)
        if dt == "f32":
            arr = ", ".join(repr(float(v)) + "f" for v in values)
            lines.append(f"static constexpr float kVocC{cid}[] = {{{arr}}};")
        elif dt == "f64":
            arr = ", ".join(repr(float(v)) for v in values)
            lines.append(f"static constexpr double kVocC{cid}[] = {{{arr}}};")
        elif dt == "i64":
            arr = ", ".join(f"{int(v)}ll" for v in values)
            lines.append(f"static constexpr int64_t kVocC{cid}[] = {{{arr}}};")
        else:
            arr = ", ".join(f"{int(v)}" for v in values)
            lines.append(f"static constexpr int32_t kVocC{cid}[] = {{{arr}}};")
    lines.append("")

    # Constant registry: gguf-backed by semantic name, inline by static array.
    lines.append("struct VocConstTable { int id; const char * gguf; VocDType type; int count; const void * inline_data; uint8_t rank; int64_t dims[4]; };")
    lines.append("static constexpr VocConstTable kVocConsts[] = {")
    for name in sorted(const_kind):
        entry = const_kind[name]
        kind = entry[0]
        cid = vid(name)
        if kind == "gguf":
            sem = entry[1]
            lines.append(f'    {{{cid}, "{sem}", kVocF32, 0, nullptr, 0, {{0, 0, 0, 0}}}},  // {name}')
        else:
            dt, values, shape = entry[1], entry[2], entry[3]
            if len(shape) > 4:
                raise SystemExit(f"constant {name} rank too high")
            dims = list(shape) + [0] * (4 - len(shape))
            type_name = {"f32": "kVocF32", "f64": "kVocF64", "i64": "kVocI64", "i32": "kVocI32"}[dt]
            lines.append(f'    {{{cid}, nullptr, {type_name}, {len(values)}, kVocC{cid}, {len(shape)}, '
                         f'{{{", ".join(str(int(d)) for d in dims)}}}}},  // {name}')
    lines.append("};")
    lines.append("")

    # Node table.
    kind_map = {"perm": 1, "axis": 2, "mode": 3, "to": 4, "value_f32": 5, "value_i64": 6,
                "keepdims": 7}
    mode_map = {b"constant": 0, b"reflect": 1, b"edge": 2}
    lines.append("static constexpr VocNode kVocNodes[] = {")
    for n in order:
        attrs = []
        for a in n.attribute:
            if a.name == "perm":
                attrs.append((1, list(a.ints)))
            elif a.name == "axis":
                attrs.append((2, [a.i]))
            elif a.name == "keepdims":
                attrs.append((7, [a.i]))
            elif a.name in ("noop_with_empty_axes", "exclusive", "reverse", "start", "allowzero"):
                continue  # defaults are all we rely on
            elif a.name == "mode":
                attrs.append((3, [mode_map[a.s]]))
            elif a.name == "to":
                attrs.append((4, [a.i]))
            elif a.name == "value":
                t = a.t
                if t.data_type == 7:
                    v = int(np.frombuffer(t.raw_data, dtype=np.int64)[0]) if t.raw_data else int(t.int64_data[0])
                    attrs.append((6, [v]))
                else:
                    v = float(np.frombuffer(t.raw_data, dtype=np.float32)[0]) if t.raw_data else (
                        float(t.float_data[0]) if t.float_data else float(t.f))
                    attrs.append((5, [v]))
            else:
                raise SystemExit(f"unsupported attribute {a.name} on {n.op_type}")
        if len(attrs) > 1:
            raise SystemExit(f"multiple attributes on {n.op_type} {n.name}")
        kind, vals = attrs[0] if attrs else (0, [])
        vals = list(vals) + [0] * (4 - len(vals))
        iv = [int(v) for v in vals]
        fv = [float(v) for v in vals]
        # Empty (optional) inputs get a sentinel the runtime reads as absent.
        ins = [vid(i) if i else 65535 for i in n.input]
        if len(ins) > 6:
            raise SystemExit("too many inputs")
        ins += [0] * (6 - len(ins))
        ins_str = "{" + ", ".join(str(x) for x in ins) + "}"
        iv_str = "{" + ", ".join(str(v) for v in iv) + "}"
        fv_str = "{" + ", ".join(repr(v) + "f" for v in fv) + "}"
        n_attrs = len(attrs[0][1]) if attrs else 0
        attrs_str = "{" + f"{kind}, {n_attrs}, " + iv_str + ", " + fv_str + "}"
        lines.append("    {VocOp::" + n.op_type + ", " + str(len(n.input)) + ", 0, " + ins_str + ", " +
                     str(vid(n.output[0])) + ", " + attrs_str + "},")
    lines.append("};")
    lines.append("")
    lines.append(f"constexpr int kVocNodeCount = {len(order)};")
    lines.append(f"constexpr int kVocConstCount = {len(const_kind)};")
    lines.append(f"constexpr int kVocTensorCount = {len(ids)};")
    lines.append(f"constexpr int kVocOut_waveform = {vid('waveform')};")
    lines.append("")
    lines.append("// Input tensor ids.")
    for leaf in ["sr", "q5", "nz_u", "rm"]:
        lines.append(f"constexpr int kVocIn_{leaf} = {vid(leaf)};")
    lines.append("")
    lines.append("}  // namespace engine::community_models::mesm_tts")
    args.output.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.output}: {len(order)} nodes, {len(const_kind)} constants, {len(ids)} tensor ids")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())