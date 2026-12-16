#!/usr/bin/env python3
"""Independent ONNX references for Chotu duration expansion, decoder and chained predictor."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import onnx
import onnxruntime as ort
from encoder_reference import load_source, verify_archive, write_json, REVISION, SOURCE_SHA

OUTPUTS = {
    "expanded": "/Concat_48_output_0",
    "speaker": "/dec_spk_proj/Gemm_output_0",
    "film": "/dec_film/dec_film.2/Gemm_output_0",
    "projection": "/Add_31_output_0",
}
for layer in range(4):
    prefix = f"loop{layer}_"
    OUTPUTS.update({
        prefix + "norm1": f"/norm1_{layer + 4}/LayerNormalization_output_0",
        prefix + "conditioned": f"/Add_{38 + 8 * layer}_output_0",
        prefix + "qkv": f"/qkv_{layer + 4}/Add_output_0",
        prefix + "q_rot": f"/Concat_{(55, 68, 77, 86)[layer]}_output_0",
        prefix + "k_rot": f"/Concat_{(56, 69, 78, 87)[layer]}_output_0",
        prefix + "v": f"/Transpose_{22 + 5 * layer}_output_0",
        prefix + "attention": f"/Sub_{23 + 3 * layer}_output_0",
        prefix + "output": f"/Add_{43 + 8 * layer}_output_0",
    })
OUTPUTS.update({"output": "/out_head/Add_output_0", "new_kv": "new_dec_kv"})
CHAIN_OUTPUTS = {"encoder_output": "/Add_28_output_0", "encoder_kv": "new_enc_kv"}


def export(args):
    model = onnx.shape_inference.infer_shapes(load_source(args.onnx))
    decoder = onnx.utils.Extractor(model).extract_model(
        ["/Add_28_output_0", "/Cast_22_output_0", "voice_vec", "commit_len", "dec_kv", "dec_pos"],
        list(OUTPUTS.values()) + ["/Gather_38_output_0", "new_dec_pos"])
    predictor = onnx.utils.Extractor(model).extract_model(
        ["phoneme_chunk", "voice_vec", "commit_len", "enc_kv", "enc_pos", "dec_kv", "dec_pos"],
        list(OUTPUTS.values()) + list(CHAIN_OUTPUTS.values()) + ["/Cast_22_output_0", "/Gather_38_output_0", "new_dec_pos"])
    args.output.mkdir(parents=True, exist_ok=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    sessions = {}
    for label, graph in (("decoder", decoder), ("predictor", predictor)):
        onnx.checker.check_model(graph)
        onnx.save(graph, args.output / (label + ".onnx"))
        sessions[label] = ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20261216)
    cases, seen = [], set()

    def run(name, durations=None, hidden=None, voice_name="af_heart", pos=0, commit=None, kv=None,
            ids=None, encoder_pos=0, encoder_kv=None, continuation=False, reset=False):
        if not re.fullmatch(r"[a-z0-9_]+", name) or name in seen:
            raise ValueError("unsafe or duplicate case ID")
        seen.add(name)
        chain = ids is not None
        count = len(ids) if chain else len(durations)
        commit = count if commit is None else commit
        voice = np.fromfile(args.voices / (voice_name + ".bin"), dtype="<f4").reshape(1, 224)
        state = np.zeros((4, 2, 1, 4, 122, 40), np.float32) if kv is None else kv
        feeds = {"voice_vec": voice, "commit_len": np.array([commit], np.int64),
                 "dec_kv": state, "dec_pos": np.array([pos], np.int64)}
        names = dict(OUTPUTS)
        if chain:
            enc_state = np.zeros((4, 2, 1, 4, 60, 24), np.float32) if encoder_kv is None else encoder_kv
            feeds.update({"phoneme_chunk": np.array([ids], np.int64), "enc_kv": enc_state,
                          "enc_pos": np.array([encoder_pos], np.int64)})
            values = sessions["predictor"].run(None, feeds)
            names.update(CHAIN_OUTPUTS)
            durations = values[-3]
            hidden = values[len(OUTPUTS)]
            enc_state.tofile(args.output / (name + ".encoder_input_kv.f32"))
        else:
            hidden = np.asarray(hidden, np.float32).reshape(1, count, 96)
            durations = np.asarray(durations, np.int64)
            feeds.update({"/Add_28_output_0": hidden, "/Cast_22_output_0": durations})
            values = sessions["decoder"].run(None, feeds)
        voice.tofile(args.output / (name + ".voice.f32"))
        hidden.tofile(args.output / (name + ".hidden.f32"))
        state.tofile(args.output / (name + ".kv.f32"))
        durations.tofile(args.output / (name + ".durations.i64"))
        shapes = {}
        for key, value in zip(names, values):
            if value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"invalid reference tensor {name}/{key}")
            value.tofile(args.output / (name + "." + key + ".f32"))
            shapes[key] = list(value.shape)
        cases.append({"id": name, "chain": chain, "ids": ids if chain else [],
                      "durations": durations.tolist(), "voice": voice_name, "position": pos,
                      "encoder_position": encoder_pos, "commit": commit,
                      "frames": int(durations.sum()), "committed_frames": int(values[-2]),
                      "next_position": int(values[-1].item()), "continuation": continuation,
                      "reset_graph": reset, "shapes": shapes})
        output = dict(zip(names, values))
        return output["new_kv"], output.get("encoder_kv"), int(values[-1].item())

    a = rng.normal(0, 0.3, (4, 96)).astype(np.float32)
    b = rng.normal(0, 0.3, (4, 96)).astype(np.float32)
    durations = [1, 2, 11, 3]
    run("reuse_a", durations, a)
    run("reuse_b", [2, 1, 7, 7], b, "bf_emma")
    run("reuse_a_again", durations, a)
    run("rebuild_a", durations, a, reset=True)
    for voice in ("af_heart", "af_bella", "af_nicole", "am_adam", "am_fenrir", "am_michael", "bf_emma", "bm_lewis"):
        run("voice_" + voice, durations, a, voice)
    boundary = [([1], 0, 1), ([90, 31, 2], 121, 2), ([61, 61, 1], 122, 2),
                ([61, 62, 1], 123, 2), ([90, 90], 512, 2), ([1, 2, 10, 11], 100000, 1),
                ([2, 2], 0, 1), ([90], 0, 1), ([1, 1, 1, 1, 1], 4, 1), ([1, 90, 1], 122, 2)]
    for index, (ds, pos, commit) in enumerate(boundary):
        hidden = rng.normal(0, 0.3, (len(ds), 96)).astype(np.float32)
        kv = rng.normal(0, 0.1, (4, 2, 1, 4, 122, 40)).astype(np.float32)
        run(f"boundary_{index}", ds, hidden, pos=pos, commit=commit, kv=kv)
    texts = json.loads(args.cases.read_text(encoding="utf-8"))
    for item in texts["cases"]:
        ids = item["ids"]
        kv = enc_kv = None
        pos = 0
        for offset in range(0, len(ids), 8):
            kv, enc_kv, pos = run(f"stream_{item['id']}_{offset}", ids=ids[offset:offset + 16],
                pos=pos, commit=min(8, len(ids) - offset), kv=kv, encoder_kv=enc_kv,
                encoder_pos=offset, continuation=offset != 0)
    write_json(args.output / "cases.json", {"checkpoint_sha256": SOURCE_SHA, "revision": REVISION,
        "onnxruntime": ort.__version__, "cases": cases,
        "decoder_nodes": len(decoder.graph.node), "predictor_nodes": len(predictor.graph.node)})
    print(f"Exported {len(cases)} decoder/predictor cases")


def compare(args):
    args.output.unlink(missing_ok=True)
    source = load_source(args.onnx)
    reference = json.loads((args.reference / "cases.json").read_text(encoding="utf-8"))
    native = json.loads((args.native / "native.json").read_text(encoding="utf-8"))
    cases = reference["cases"]
    if not cases or reference["checkpoint_sha256"] != SOURCE_SHA or native["rejected_inputs"] != 11:
        raise ValueError("invalid or empty validation manifest")
    ids = [v["id"] for v in cases]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[a-z0-9_]+", s) for s in ids):
        raise ValueError("unsafe or duplicate case ID")
    if ids != [v["id"] for v in native["cases"]]:
        raise ValueError("native/reference case IDs differ")
    inventory = verify_archive(source, args.native)
    checks, passed = [], True
    atol = rtol = 1e-5
    for expected, actual in zip(cases, native["cases"]):
        name = expected["id"]
        for key in ("frames", "committed_frames"):
            if actual[key] != expected[key]:
                raise ValueError(f"wrong {key}: {name}")
        if actual["position"] != expected["next_position"]:
            raise ValueError(f"wrong position: {name}")
        duration_paths = [root / (name + ".durations.i64") for root in (args.reference, args.native)]
        if any(path.stat().st_size != len(expected["durations"]) * 8 for path in duration_paths):
            raise ValueError(f"wrong duration size: {name}")
        if duration_paths[0].read_bytes() != duration_paths[1].read_bytes():
            raise ValueError(f"integer durations differ: {name}")
        names = set(OUTPUTS) | (set(CHAIN_OUTPUTS) if expected["chain"] else set())
        if set(expected["shapes"]) != names:
            raise ValueError("missing or extra tensor schema")
        for key in sorted(names):
            count = int(np.prod(expected["shapes"][key]))
            paths = [root / (name + "." + key + ".f32") for root in (args.reference, args.native)]
            if count <= 0 or any(path.stat().st_size != count * 4 for path in paths):
                raise ValueError(f"truncated or invalid tensor: {name}/{key}")
            ref, value = [np.fromfile(path, dtype="<f4") for path in paths]
            if not np.isfinite(ref).all() or not np.isfinite(value).all():
                raise ValueError(f"nonfinite tensor: {name}/{key}")
            error = value.astype(np.float64) - ref
            # The dense 160 -> 88 output projection accumulates upstream F32
            # differences. Its own same-input GGML/ORT error can exceed 1e-5;
            # keep intermediate/state bounds tighter and also bound relative L2.
            tensor_atol = 1e-4 if key == "output" else atol
            relative_l2 = float(np.linalg.norm(error) / max(float(np.linalg.norm(ref.astype(np.float64))), 1e-20))
            ok = bool(np.all(np.abs(error) <= tensor_atol + rtol * np.abs(ref)) and
                      (key != "output" or relative_l2 <= 1e-5))
            passed &= ok
            checks.append({"case": name, "tensor": key, "passed": ok, "max_abs": float(np.max(np.abs(error))),
                           "rms": float(np.sqrt(np.mean(error**2))), "relative_l2": relative_l2,
                           "atol": tensor_atol})
    for suffix in [key + ".f32" for key in OUTPUTS] + ["durations.i64"]:
        baseline = (args.native / ("reuse_a." + suffix)).read_bytes()
        for name in ("reuse_a_again", "rebuild_a"):
            if (args.native / (name + "." + suffix)).read_bytes() != baseline:
                raise ValueError(f"graph lifecycle changed {suffix}")
    if [v["graph_builds"] for v in native["cases"][:4]] != [1, 1, 1, 2]:
        raise ValueError("same-frame-count graph reuse failed")
    report = {"passed": passed, "cases": len(cases), "chained_cases": sum(c["chain"] for c in cases),
        "gguf_tensors_exact": len(inventory), "native_input_rejections": 11, "atol": atol, "rtol": rtol,
        "output_atol": 1e-4, "output_relative_l2_limit": 1e-5,
        "checkpoint_sha256": SOURCE_SHA, "checkpoint_revision": REVISION, "checks": checks}
    write_json(args.output, report)
    print(json.dumps({k:v for k,v in report.items() if k != "checks"}))
    if not passed:
        print(json.dumps([c for c in checks if not c["passed"]][:12], indent=2))
        raise SystemExit(1)


def diagnose_head(args):
    """Separate final-projection arithmetic from propagated hidden-state error."""
    model = onnx.shape_inference.infer_shapes(load_source(args.onnx))
    head = onnx.utils.Extractor(model).extract_model(["/Add_67_output_0"], ["/out_head/Add_output_0"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(head.SerializeToString(), options, providers=["CPUExecutionProvider"])
    cases = json.loads((args.reference / "cases.json").read_text(encoding="utf-8"))["cases"]
    if not cases:
        raise ValueError("empty diagnostic cases")
    rows = []
    for case in cases:
        name = case["id"]
        if not re.fullmatch(r"[a-z0-9_]+", name):
            raise ValueError("unsafe diagnostic case ID")
        hidden = np.fromfile(args.native / (name + ".loop3_output.f32"), dtype="<f4").reshape(1, -1, 160)
        same_input = session.run(None, {"/Add_67_output_0": hidden})[0].ravel()
        actual = np.fromfile(args.native / (name + ".output.f32"), dtype="<f4")
        expected = np.fromfile(args.reference / (name + ".output.f32"), dtype="<f4")
        if not all(np.isfinite(v).all() for v in (hidden, same_input, actual, expected)):
            raise ValueError("nonfinite diagnostic data")
        rows.append({"case": name, "same_input_head_error": float(np.max(np.abs(actual - same_input))),
                     "propagated_error": float(np.max(np.abs(same_input - expected)))})
    report = {"max_same_input_head_error": max(r["same_input_head_error"] for r in rows),
              "max_propagated_error": max(r["propagated_error"] for r in rows), "cases": rows}
    write_json(args.output, report)
    print(json.dumps({k:v for k,v in report.items() if k != "cases"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export")
    for name in ("onnx", "voices", "cases", "output"):
        exp.add_argument("--" + name, type=Path, required=True)
    for command in ("compare", "diagnose-head"):
        comp = sub.add_parser(command)
        for name in ("onnx", "reference", "native", "output"):
            comp.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    {"export": export, "compare": compare, "diagnose-head": diagnose_head}[args.command](args)


if __name__ == "__main__":
    main()
