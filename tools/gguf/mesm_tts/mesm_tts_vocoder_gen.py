#!/usr/bin/env python3
"""Emit the mesm-tts vocoder dataflow program(s) as a C++ header.

The vocoder region of the export (head_out -> waveform) is a fixed dataflow
graph over four boundary tensors plus initializers: 278 nodes for v2f
({sr, q5, nz_u, rm}) and 287 nodes for v2g ({u4, s2, nz_u, sZ}). This tool
extracts that cone from the pinned exports, folds the quantization chains,
rewrites `Constant` nodes as inline constants, and writes the node/constant
tables the C++ runtime in src/community_models/mesm_tts/vocoder.cpp
interprets. Matrices and vectors live in the GGUF under their semantic names;
small structural scalars and index vectors are emitted inline.

One run over both exports emits both programs (namespaced) plus the shared
interpreter types and a VocProgram descriptor per variant.

usage: mesm_tts_vocoder_gen.py --input v2f_noint8.onnx --input v2g_noint8.onnx \
           --output vocoder_program.h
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
from mesm_tts_v2g_map import NAME_MAP_V2G  # noqa: E402
from mesm_tts_phonon_map import NAME_MAP_PHONON  # noqa: E402

# Noise sources are replaced by graph inputs (see patch_noise); the op set that
# marks them. Heart exports draw one uniform stream, Phonon draws four Gaussian
# ones (content branch + per-band), so the carve stops at each as a leaf.
NOISE_OPS = ("RandomUniformLike", "RandomNormalLike")

# Per-variant carve configuration. The boundary tensors differ per export: the
# v2g anonymized names are unrelated to v2f's (see the handoff plan §3), so
# each variant carves the head_out -> waveform cone at its own leaf set. The
# leaves dict maps a stable input name (what vocoder.cpp binds by) to the
# export's raw anonymized tensor name.
#   v2f/v2g: head = reshaped head_out {1, 4*frames, 321}; f0 = 100x scalar1
#     projection {1, 2*frames}; noise = the patched RandomUniformLike input;
#     len = output length 600*frames+150.
#   phonon: the vocoder consumes decoder conditioning, not just head+f0. head =
#     head_out {1, 2*frames, 962}; head_scalar = head.scalar_proj {1, 2*frames,
#     96} (content-noise modulation source); energy = the gated log-energy
#     {1, 2*frames}; trunk = trunk_out {1, 128, 2*frames}, consumed only via
#     Shape for the frame count; plus four Gaussian noise leaves. The eight
#     160x4 voices share one raw-name layout (carved from trevor); edwin's cone
#     is structurally identical (verified) and reuses the same program.
VARIANTS = {
    "v2f": {
        "leaves": {"head": "sr", "f0": "q5", "noise": "nz_u", "len": "rm"},
        "name_map": NAME_MAP,
        # Structural index/pad vectors the export keeps as initializers but the
        # port hard-codes (the converter drops anything below the meaningful-
        # tensor bar). Keyed by v2f raw names; v2g's differ and need no entry
        # (every v2g structural vector is small enough to inline anyway).
        "hard_vectors": {"6": [0, 0, 150, 0, 0, 150], "4": [0, 0, 1, 0, 0, 0],
                         "G": [0, 0, 0, 0, 0, 1]},
    },
    "v2g": {
        "leaves": {"head": "u4", "f0": "s2", "noise": "nz_u", "len": "sZ"},
        "name_map": NAME_MAP_V2G,
        "hard_vectors": {},
    },
    "phonon": {
        "leaves": {"head": "Fc", "head_scalar": "Cn", "energy": "xw", "trunk": "Be",
                   "noise_content": "CD", "noise_sample": "Es",
                   "noise_band76": "G7", "noise_band75": "GL"},
        "name_map": NAME_MAP_PHONON,
        "hard_vectors": {},
    },
}


def detect_variant(path: Path, model) -> str:
    # Phonon is the variant whose export draws Gaussian noise in-graph; the
    # file name alone can't tell it from v2f (the carved voice is trevor.onnx).
    if any(n.op_type == "RandomNormalLike" for n in model.graph.node):
        return "phonon"
    return "v2g" if "v2g" in path.name else "v2f"


def patch_noise(model):
    """Replace the in-graph noise draws with plain graph inputs (see
    prepare_reference_onnx.py). The carve stops at these as leaves regardless;
    dropping the nodes keeps unpack_model from seeing non-deterministic ops."""
    from onnx import helper, TensorProto
    replaced, kept = [], []
    for node in model.graph.node:
        if node.op_type in NOISE_OPS:
            replaced.extend(node.output)
            continue
        kept.append(node)
    if not replaced:
        raise SystemExit("no in-graph noise source found")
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


def build_cone(model, leaves):
    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    inits = {i.name for i in g.initializer}
    seen, order = set(), []
    stack = ["waveform"]
    while stack:
        name = stack.pop()
        if name in leaves or name in inits:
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


def fold_constants(order, model, protected):
    """Rewrite Constant nodes as synthetic initializers (the inline-constant
    machinery then homes them like any other small structural constant).
    `protected` names (boundary leaves + the waveform output) must not be
    shadowed by a folded constant."""
    inits = {i.name for i in model.graph.initializer}
    kept, folded = [], 0
    for n in order:
        if n.op_type != "Constant":
            kept.append(n)
            continue
        if len(n.attribute) != 1 or n.attribute[0].name != "value":
            raise SystemExit(f"unsupported Constant node {n.name}")
        arr = nh.to_array(n.attribute[0].t)
        name = n.output[0]  # the Constant node is dropped; its output name is now free
        if name in inits or name in protected:
            raise SystemExit(f"constant name collision {name}")
        model.graph.initializer.append(nh.from_array(arr, name))
        inits.add(name)
        folded += 1
    return kept, folded


def load_variant(path: Path):
    model = onnx.load(str(path))
    variant = detect_variant(path, model)
    config = VARIANTS[variant]
    model = patch_noise(model)
    model, _, skipped = unpack_model(model)
    if skipped:
        raise SystemExit(f"unfoldable constant chains: {skipped}")
    order = build_cone(model, set(config["leaves"].values()))
    order, folded = fold_constants(order, model,
                                   set(config["leaves"].values()) | {"waveform"})
    inits = {i.name: nh.to_array(i) for i in model.graph.initializer}
    return variant, config, order, inits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, action="append", required=True,
                    help="pinned *_noint8 export (one per variant; variant inferred from the file name)")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    variants = {}
    for path in args.input:
        variant, config, order, inits = load_variant(path)
        if variant in variants:
            raise SystemExit(f"duplicate variant {variant} in inputs")
        variants[variant] = (config, order, inits)
    if "waveform" not in {o for _, order, _ in variants.values() for n in order for o in n.output}:
        raise SystemExit("no waveform output found")

    ops = sorted({n.op_type for _, order, _ in variants.values() for n in order})

    lines = []
    lines.append("// Generated by tools/gguf/mesm_tts/mesm_tts_vocoder_gen.py -- do not edit.")
    lines.append("#pragma once")
    lines.append("")
    lines.append("namespace engine::community_models::mesm_tts {")
    lines.append("")
    lines.append("enum class VocOp : uint8_t {")
    for op in ops:
        lines.append(f"    {op},")
    lines.append("};")
    lines.append("")
    lines.append("enum VocDType : uint8_t { kVocF32 = 0, kVocF64 = 1, kVocI64 = 2, kVocI32 = 3, kVocBool = 4 };")
    lines.append("")
    lines.append("struct VocNodeAttrs { uint8_t kind; uint8_t n; int32_t v[4]; float f[4]; };")
    lines.append("struct VocNode { VocOp op; uint16_t n_in; uint16_t _pad; uint32_t inputs[6]; uint32_t output; VocNodeAttrs attrs; };")
    lines.append("")
    lines.append("struct VocConstTable { int id; const char * gguf; VocDType type; int count; const void * inline_data; uint8_t rank; int64_t dims[4]; };")
    lines.append("")
    lines.append("// One carved dataflow program; vocoder.cpp picks the variant's table set.")
    lines.append("struct VocProgram {")
    lines.append("    const VocNode * nodes;")
    lines.append("    const VocConstTable * consts;")
    lines.append("    int node_count, const_count, tensor_count, out_waveform;")
    lines.append("    const int * input_ids;            // boundary tensor ids, in input_names order")
    lines.append("    const char * const * input_names; // stable names vocoder.cpp binds by")
    lines.append("    int input_count;")
    lines.append("};")
    lines.append("")

    for variant in sorted(variants):
        config, order, inits = variants[variant]
        leaves = config["leaves"]
        name_map = config["name_map"]

        # Assign ids to every tensor the cone touches.
        ids = {}

        def vid(name):
            if name not in ids:
                ids[name] = len(ids)
            return ids[name]

        for leaf in sorted(leaves.values()):
            vid(leaf)

        # Constants: matrices/vectors go to the GGUF, small ones inline.
        const_kind = {}  # name -> ("gguf", semantic) | ("inline", dtype, values, shape)
        used = {}
        for n in order:
            for i in n.input:
                if i and i in inits and i not in used:
                    used[i] = inits[i]
        for name, arr in sorted(used.items()):
            sem = name_map.get(name, name)
            if sem != name or name.startswith(KEEP_PREFIXES):
                if arr.size >= 24 or arr.ndim >= 2:
                    const_kind[name] = ("gguf", sem)
                    continue
            if name in config["hard_vectors"]:
                if [int(x) for x in arr.ravel().tolist()] != config["hard_vectors"][name]:
                    raise SystemExit(f"hard-coded vector {name!r} disagrees with the export")
                const_kind[name] = ("inline", "i64", config["hard_vectors"][name], list(arr.shape))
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

        lines.append(f"namespace prog_{variant} {{")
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
        lines.append("// Input tensor ids (boundary tensors), in input_names order.")
        for iname in leaves:
            lines.append(f"constexpr int kVocIn_{iname} = {vid(leaves[iname])};")
        lines.append("")
        lines.append("static constexpr const char * kVocInputNames[] = {"
                     + ", ".join(f'"{n}"' for n in leaves) + "};")
        lines.append("static constexpr int kVocInputIds[] = {"
                     + ", ".join(f"kVocIn_{n}" for n in leaves) + "};")
        lines.append("")
        lines.append("constexpr VocProgram kProgram = {")
        lines.append("    kVocNodes, kVocConsts,")
        lines.append("    kVocNodeCount, kVocConstCount, kVocTensorCount, kVocOut_waveform,")
        lines.append("    kVocInputIds, kVocInputNames,")
        lines.append(f"    {len(leaves)},")
        lines.append("};")
        lines.append("")
        lines.append(f"}}  // namespace prog_{variant}")
        lines.append("")
        print(f"{variant}: {len(order)} nodes, {len(const_kind)} constants, {len(ids)} tensor ids")

    lines.append("}  // namespace engine::community_models::mesm_tts")
    args.output.write_text("\n".join(lines) + "\n")
    print("wrote", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())