#!/usr/bin/env python3
"""Generate onnxruntime vocoder fixtures for the Phonon voices.

The Phonon vocoder consumes decoder conditioning, not just head+f0: head_out,
the head.scalar_proj output, the gated log-energy and trunk_out (read only via
Shape for the frame count), plus four Gaussian noise streams. This runs the
noise-patched export (the four RandomNormalLike nodes replaced by graph inputs,
see prepare_reference_onnx.py) with a seeded Gaussian feed so the waveform is
deterministic, and dumps the boundary tensors, the noise, and the waveform.

The native vocoder test replays the identical boundary + noise, so the only
difference is the interpreter's fp arithmetic.

Edwin anonymizes its boundary tensors differently (its head diverges from node
507 on); pass --boundary-map to remap. The noise streams are identified by
their Like-operand Expand target shape, so they need no per-voice naming.

Usage: voice_voc_reference.py --onnx trevor.onnx --text-fixtures DIR --out DIR
       [--boundary-map '{"head":"H4","head_scalar":"Ef","energy":"yU","trunk":"CC"}']
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper as nh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/gguf"))
from mesm_tts_unpack import unpack_model  # noqa: E402

NOISE_OPS = ("RandomUniformLike", "RandomNormalLike")
# Logical noise stream -> the fixed dims that identify it among the patched
# graph inputs (the frame-count dim is dynamic in every one of them).
DEFAULT_BOUNDARY = {"head": "Fc", "head_scalar": "Cn", "energy": "xw", "trunk": "Be"}


def patch_noise(model):
    """Replace the in-graph noise draws with plain graph inputs; return the
    model plus {input name: declared dims} for the noise streams."""
    shapes = {}
    prod = {o: n for n in model.graph.node for o in n.output}
    inits = {i.name: i for i in model.graph.initializer}

    def like_dims(node):
        n = prod.get(node.input[0]) if node.input else None
        if n is not None and n.op_type == "Expand" and len(n.input) > 1 and n.input[1] in inits:
            target = nh.to_array(inits[n.input[1]])
            return [None if int(d) == 1 else int(d) for d in target]  # None = dynamic
        return [None]  # flat rank-1, dynamic extent

    replaced, kept = [], []
    for node in model.graph.node:
        if node.op_type in NOISE_OPS:
            for o in node.output:
                replaced.append(o)
                shapes[o] = like_dims(node)
            continue
        kept.append(node)
    if not replaced:
        raise SystemExit("no in-graph noise source found")
    del model.graph.node[:]
    model.graph.node.extend(kept)
    existing = {i.name for i in model.graph.input}
    for name in replaced:
        if name in existing:
            continue
        dims = helper.TensorShapeProto()
        for d in shapes[name]:
            dim = dims.dim.add()
            if d is None:
                dim.dim_param = "d"
            else:
                dim.dim_value = d
        model.graph.input.append(helper.ValueInfoProto(
            name=name, type=helper.TypeProto(tensor_type=helper.TypeProto.Tensor(
                elem_type=onnx.TensorProto.FLOAT, shape=dims))))
    return model, shapes


def classify_noise(shapes):
    """Map the patched graph inputs to logical stream names by their fixed dims."""
    out = {}
    for name, dims in shapes.items():
        if len(dims) == 1:
            out["noise_sample"] = name
        elif len(dims) == 4 and dims[:3] == [2, 2, 38]:
            out["noise_content"] = name
        elif len(dims) == 3 and dims[1] == 76:
            out["noise_band76"] = name
        elif len(dims) == 3 and dims[1] == 75:
            out["noise_band75"] = name
        else:
            raise SystemExit(f"cannot identify noise input {name} with dims {dims}")
    missing = {"noise_content", "noise_sample", "noise_band76", "noise_band75"} - set(out)
    if missing:
        raise SystemExit(f"noise streams not found: {sorted(missing)}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--text-fixtures", type=Path, required=True,
                    help="voice_reference.py output (supplies per-case ids and frame counts)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boundary-map", type=Path, default=None,
                    help="optional JSON {head,head_scalar,energy,trunk: variant tensor names}")
    args = ap.parse_args()

    boundary = dict(DEFAULT_BOUNDARY)
    if args.boundary_map is not None:
        boundary.update(json.loads(args.boundary_map.read_text(encoding="utf-8")))

    cases = json.loads((args.text_fixtures / "cases.json").read_text())["cases"]
    model, noise_shapes = patch_noise(unpack_model(onnx.load(str(args.onnx)))[0])
    noise_of = classify_noise(noise_shapes)

    # Expose the boundary tensors and the waveform as graph outputs.
    boundary_outputs = {logical: model_out for logical, model_out in boundary.items()}
    model.graph.output.clear()
    model.graph.output.append(helper.ValueInfoProto(name="waveform"))
    for logical, name in boundary_outputs.items():
        model.graph.output.append(helper.ValueInfoProto(name=name))

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), so,
                                   providers=["CPUExecutionProvider"])
    out_names = [o.name for o in session.get_outputs()]

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261223)
    out_cases = []
    for case in cases:
        frames = int(case["frames"])
        ids = np.asarray(case["ids"], dtype=np.int64)
        stft = 4 * frames + 1
        # Seeded Gaussian draws matching the export's RandomNormalLike(0, 1).
        noise = {
            "noise_content": rng.standard_normal((2, 2, 38, 8 * frames + 1)).astype(np.float32),
            "noise_sample": rng.standard_normal(600 * frames).astype(np.float32),
            "noise_band76": rng.standard_normal((2, 76, stft)).astype(np.float32),
            "noise_band75": rng.standard_normal((2, 75, stft)).astype(np.float32),
        }
        feed = {"input_ids": ids[None], "speed": np.array([1.0], np.float32)}
        for logical, arr in noise.items():
            feed[noise_of[logical]] = arr
        got = dict(zip(out_names, session.run(None, feed)))
        out_case = {"id": case["id"], "frames": frames, "tensors": {}}
        # Boundary tensors: head/head_scalar/energy/trunk, flat row-major.
        for logical in ("head", "head_scalar", "energy", "trunk"):
            values = np.ascontiguousarray(np.ravel(got[boundary[logical]])).astype(np.float32)
            file = f"{case['id']}_voc_{logical}.f32"
            values.tofile(args.out / file)
            out_case["tensors"][logical] = {"file": file, "count": int(values.size)}
        # Noise, flat row-major (the native test reshapes by frame count).
        for logical in ("noise_content", "noise_sample", "noise_band76", "noise_band75"):
            values = np.ascontiguousarray(np.ravel(noise[logical])).astype(np.float32)
            file = f"{case['id']}_voc_{logical}.f32"
            values.tofile(args.out / file)
            out_case["tensors"][logical] = {"file": file, "count": int(values.size)}
        waveform = np.ascontiguousarray(np.ravel(got["waveform"])).astype(np.float32)
        file = f"{case['id']}_voc_waveform.f32"
        waveform.tofile(args.out / file)
        out_case["tensors"]["waveform"] = {"file": file, "count": int(waveform.size)}
        out_cases.append(out_case)
        print(f"{case['id']}: frames={frames} waveform={waveform.size}")
    (args.out / "cases.json").write_text(json.dumps({"cases": out_cases}, indent=1))
    print("wrote", args.out / "cases.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(0 if main() == 0 else 1)