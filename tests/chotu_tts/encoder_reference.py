#!/usr/bin/env python3
"""Export native encoder fixtures from the actual ONNX subgraph; compare GGML outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

REVISION = "1af3810a58e16ab40b0585a3601f8b1fe97d27fd"
SOURCE_SHA = "6b58e02fed437fca06aa0d98881608af10d6367e9b412aac77c6e65ff6009f4f"
OUTPUTS = {"embedding": "/Add_output_0"}
for layer in range(4):
    prefix = f"loop{layer}_"
    suffix = f"_{layer}" if layer else ""
    OUTPUTS.update({
        prefix + "norm1": f"/norm1{suffix}/LayerNormalization_output_0",
        prefix + "qkv": f"/qkv{suffix}/Add_output_0",
        prefix + "q_rot": f"/Concat_{(6, 19, 28, 37)[layer]}_output_0",
        prefix + "k_rot": f"/Concat_{(7, 20, 29, 38)[layer]}_output_0",
        prefix + "v": f"/Transpose_{2 + 5 * layer}_output_0",
        prefix + "attention": f"/Sub_{4 + 3 * layer}_output_0",
        prefix + "output" if layer < 3 else "output": f"/Add_{10 + 6 * layer}_output_0",
    })
OUTPUTS.update({"duration_logits": "/dur_head/dur_head.2/Add_output_0", "new_kv": "new_enc_kv"})
INTEGER_OUTPUTS = ["/Cast_22_output_0", "/Gather_38_output_0"]


def load_source(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("unsupported ONNX checkpoint SHA256")
    return onnx.load_model_from_string(raw)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export(args):
    model = onnx.shape_inference.infer_shapes(load_source(args.onnx))
    extracted = onnx.utils.Extractor(model).extract_model(
        ["phoneme_chunk", "voice_vec", "commit_len", "enc_kv", "enc_pos"], list(OUTPUTS.values()) + INTEGER_OUTPUTS)
    args.output.mkdir(parents=True, exist_ok=False)
    onnx.save(extracted, args.output / "encoder.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(extracted.SerializeToString(), options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20261216)
    cases = []
    seen = set()

    def run(name, ids, voice_name="af_heart", pos=0, commit=None, kv=None, continuation=False, reset=False):
        if not re.fullmatch(r"[a-z0-9_]+", name) or name in seen:
            raise ValueError("unsafe or duplicate case ID")
        seen.add(name)
        ids = np.asarray(ids, dtype=np.int64)
        commit = len(ids) if commit is None else commit
        voice = np.fromfile(args.voices / (voice_name + ".bin"), dtype="<f4").reshape(1, 224)
        state = np.zeros((4, 2, 1, 4, 60, 24), np.float32)
        if kv is not None:
            state[:] = kv.reshape(4, 2, 1, 4, 60, 24)
        feeds = {"phoneme_chunk": ids[None], "voice_vec": voice,
                 "commit_len": np.array([commit], np.int64), "enc_kv": state,
                 "enc_pos": np.array([pos], np.int64)}
        outputs = session.run(None, feeds)
        voice.tofile(args.output / (name + ".voice.f32"))
        state.tofile(args.output / (name + ".kv.f32"))
        outputs[-2].tofile(args.output / (name + ".durations.i64"))
        shapes = {}
        for key, value in zip(OUTPUTS, outputs):
            if value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"invalid reference tensor {name}/{key}")
            value.tofile(args.output / (name + "." + key + ".f32"))
            shapes[key] = list(value.shape)
        cases.append({"id": name, "ids": ids.tolist(), "voice": voice_name, "position": pos,
                      "commit": commit, "continuation": continuation, "reset_graph": reset,
                      "committed_frames": int(outputs[-1]), "shapes": shapes})
        return outputs[len(OUTPUTS) - 1]

    # Same-shaped different inputs, replay after B, and explicit graph reset.
    a = rng.integers(0, 179, 16)
    b = rng.integers(0, 179, 16)
    run("reuse_a", a)
    run("reuse_b", b, "bf_emma")
    run("reuse_a_again", a)
    run("rebuild_a", a, reset=True)
    for voice in ("af_heart", "af_bella", "af_nicole", "am_adam", "am_fenrir", "am_michael", "bf_emma", "bm_lewis"):
        run("voice_" + voice, a, voice)
    # Sliding-window boundaries, nonzero histories, large positions and commit > window.
    for index, (length, pos, commit) in enumerate(((1, 0, 1), (8, 7, 8), (9, 59, 8), (16, 60, 8),
                                                (16, 61, 8), (16, 512, 16), (16, 100000, 8),
                                                (65, 65, 65), (9, 0, 1), (64, 64, 60))):
        kv = rng.normal(0, 0.1, (4, 2, 1, 4, 60, 24)).astype(np.float32)
        run(f"boundary_{index}", rng.integers(0, 179, length), pos=pos, commit=commit, kv=kv)
    texts = json.loads(args.cases.read_text(encoding="utf-8"))
    for item in texts["cases"]:
        ids = item["ids"]
        kv = None
        for offset in range(0, len(ids), 8):
            kv = run(f"stream_{item['id']}_{offset}", ids[offset:offset + 16], pos=offset,
                     commit=min(8, len(ids) - offset), kv=kv, continuation=offset != 0)
    write_json(args.output / "cases.json", {"checkpoint_sha256": SOURCE_SHA, "revision": REVISION,
                                           "onnxruntime": ort.__version__, "cases": cases})
    print(f"Exported {len(cases)} ONNX encoder cases ({len(extracted.graph.node)} nodes)")


def verify_archive(source, native_directory):
    # Verify all 232 initializers, not only the encoder parameters. The
    # inverse layout check compares native GGUF bytes with the original ONNX.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "gguf"))
    from chotu_tts_convert import MATRICES, RENAMES
    inventory = json.loads((native_directory / "inventory.json").read_text(encoding="utf-8"))
    native_tensors = {v["name"]: v for v in inventory}
    if len(native_tensors) != len(inventory) or len(inventory) != len(source.graph.initializer):
        raise ValueError("GGUF tensor inventory mismatch")
    for item in source.graph.initializer:
        value = numpy_helper.to_array(item)
        if item.name in MATRICES:
            value = value.T.copy()
        name = MATRICES.get(item.name, RENAMES.get(item.name, item.name))
        actual = native_tensors[name]
        # Native converter retains original source dimensions, including scalars.
        dtype = {np.dtype("float32"): "f32", np.dtype("int32"): "i32", np.dtype("int64"): "i64"}[value.dtype]
        if (actual["shape"] != list(value.shape) or actual["dtype"] != dtype or
                actual["sha256"] != hashlib.sha256(value.tobytes()).hexdigest()):
            raise ValueError(f"GGUF roundtrip differs for {name}: {actual['shape']} vs {list(value.shape)}")
    return inventory


def compare(args):
    args.output.unlink(missing_ok=True) # Never leave a stale success report after a failed rerun.
    source = load_source(args.onnx)
    fixture = json.loads((args.reference / "cases.json").read_text(encoding="utf-8"))
    native = json.loads((args.native / "native.json").read_text(encoding="utf-8"))
    if fixture["checkpoint_sha256"] != SOURCE_SHA or not fixture["cases"]:
        raise ValueError("wrong checkpoint or empty fixtures")
    if [v["id"] for v in fixture["cases"]] != [v["id"] for v in native["cases"]]:
        raise ValueError("native/reference case IDs differ")
    ids = [v["id"] for v in fixture["cases"]]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[a-z0-9_]+", name) for name in ids):
        raise ValueError("unsafe or duplicate case IDs")
    if native["rejected_inputs"] != 9:
        raise ValueError("missing native input rejection checks")
    inventory = verify_archive(source, args.native)
    checks, passed = [], True
    atol, rtol = 1e-5, 1e-5
    for reference_case, native_case in zip(fixture["cases"], native["cases"]):
        name = reference_case["id"]
        if native_case["position"] != reference_case["position"] + reference_case["commit"]:
            raise ValueError(f"wrong next position: {name}")
        if native_case["committed_frames"] != reference_case["committed_frames"]:
            raise ValueError(f"wrong committed frame count: {name}")
        duration_paths = [root / (name + ".durations.i64") for root in (args.reference, args.native)]
        if any(path.stat().st_size != len(reference_case["ids"]) * 8 for path in duration_paths):
            raise ValueError(f"invalid duration tensor size: {name}")
        if duration_paths[0].read_bytes() != duration_paths[1].read_bytes():
            raise ValueError(f"integer durations differ: {name}")
        for key in OUTPUTS:
            filename = name + "." + key + ".f32"
            count = int(np.prod(reference_case["shapes"][key]))
            paths = [root / filename for root in (args.reference, args.native)]
            if any(path.stat().st_size != count * 4 for path in paths):
                raise ValueError(f"truncated or wrong-shaped tensor: {filename}")
            expected, actual = [np.fromfile(path, dtype="<f4") for path in paths]
            if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise ValueError(f"nonfinite tensor: {filename}")
            error = actual.astype(np.float64) - expected
            ok = bool(np.all(np.abs(error) <= atol + rtol * np.abs(expected)))
            checks.append({"case": name, "tensor": key, "passed": ok,
                           "max_abs": float(np.max(np.abs(error))), "rms": float(np.sqrt(np.mean(error**2)))})
            passed &= ok
    # Equal-sized A -> B -> A and reset/reprepare must not retain old inputs.
    for suffix in [key + ".f32" for key in OUTPUTS] + ["durations.i64"]:
        baseline = (args.native / ("reuse_a." + suffix)).read_bytes()
        for name in ("reuse_a_again", "rebuild_a"):
            if (args.native / (name + "." + suffix)).read_bytes() != baseline:
                raise ValueError(f"graph lifecycle changed {suffix}")
    builds = [item["graph_builds"] for item in native["cases"][:4]]
    if builds != [1, 1, 1, 2]:
        raise ValueError(f"incorrect graph reuse/rebuild sequence: {builds}")
    report = {"passed": passed, "cases": len(fixture["cases"]), "gguf_tensors_exact": len(inventory),
              "checkpoint_sha256": SOURCE_SHA, "checkpoint_revision": REVISION,
              "onnxruntime": fixture["onnxruntime"], "native_input_rejections": native["rejected_inputs"],
              "integer_duration_cases_exact": len(fixture["cases"]),
              "atol": atol, "rtol": rtol, "checks": checks}
    write_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}))
    if not passed:
        print(json.dumps([v for v in checks if not v["passed"]][:12], indent=2))
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export")
    exp.add_argument("--onnx", type=Path, required=True)
    exp.add_argument("--voices", type=Path, required=True)
    exp.add_argument("--cases", type=Path, required=True)
    exp.add_argument("--output", type=Path, required=True)
    comp = sub.add_parser("compare")
    comp.add_argument("--onnx", type=Path, required=True)
    comp.add_argument("--reference", type=Path, required=True)
    comp.add_argument("--native", type=Path, required=True)
    comp.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (export if args.command == "export" else compare)(args)


if __name__ == "__main__":
    main()
