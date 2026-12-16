#!/usr/bin/env python3
"""Check failure detection using copies of real encoder parity artifacts."""
import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("onnx", "reference", "native", "converter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--decoder", action="store_true", help="validate decoder_reference.py reports")
    stage.add_argument("--vocoder", action="store_true", help="validate vocoder_reference.py reports")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    scratch = args.output / "native"
    shutil.copytree(args.native, scratch)
    compare = Path(__file__).with_name("vocoder_reference.py" if args.vocoder else
        "decoder_reference.py" if args.decoder else "encoder_reference.py")
    cases = json.loads((scratch / "native.json").read_text(encoding="utf-8"))["cases"]
    first = cases[0]["id"]
    report = args.output / "comparison.json"
    command = [sys.executable, "-O", str(compare), "compare", "--onnx", str(args.onnx),
               "--reference", str(args.reference), "--native", str(scratch), "--output", str(report)]
    results = []

    def run(name, expected, cmd=command):
        result = subprocess.run(cmd, capture_output=True, text=True)
        (args.output / (name + ".log")).write_text(result.stdout + result.stderr, encoding="utf-8")
        ok = (result.returncode == 0) == expected
        if not expected and cmd[:2] == command[:2] and str(report) in cmd and report.exists():
            ok &= json.loads(report.read_text(encoding="utf-8"))["passed"] is False
        results.append({"name": name, "passed": ok, "returncode": result.returncode})

    run("positive", True)
    mutations = [
        ("wrong_audio_features", first + ".output.f32", lambda b: struct.pack("<f", 100.0) + b[4:]),
        ("nonfinite", first + ".loop0_attention.f32", lambda b: struct.pack("<f", float("nan")) + b[4:]),
        ("wrong_duration", first + ".durations.i64", lambda b: struct.pack("<q", 999) + b[8:]),
        ("truncated", first + ".new_kv.f32", lambda b: b[:-1]),
        ("missing_state", first + ".new_kv.f32", lambda b: None),
        ("empty_cases", "native.json", lambda b: json.dumps({"cases": [], "rejected_inputs": 9}).encode()),
    ]
    if args.vocoder:
        chain = next(c["id"] for c in cases if c["encoder_position"] > 0)
        mutations = [
            ("wrong_audio", first + ".audio.f32", lambda b: struct.pack("<f", 100.0) + b[4:]),
            ("nonfinite", first + ".new_phase.f32", lambda b: struct.pack("<f", float("nan")) + b[4:]),
            ("wrong_duration", chain + ".durations.i64", lambda b: struct.pack("<q", 999) + b[8:]),
            ("truncated", first + ".new_conv.f32", lambda b: b[:-1]),
            ("missing_state", first + ".new_tail.f32", lambda b: None),
            ("empty_cases", "native.json", lambda b: json.dumps({"cases": [], "rejected_inputs": 12}).encode()),
        ]
    for name, filename, mutate in mutations:
        path = scratch / filename
        original = path.read_bytes()
        try:
            replacement = mutate(original)
            if replacement is None:
                path.unlink()
            else:
                path.write_bytes(replacement)
            report.write_text('{"passed": true}', encoding="utf-8")
            run(name, False)
        finally:
            path.write_bytes(original)
    for name, filename, field, value in (("wrong_position", "native.json", "noise_position" if args.vocoder else "position", -1),
                                         ("wrong_dtype", "inventory.json", "dtype", "i8"),
                                         ("wrong_weight_hash", "inventory.json", "sha256", "0" * 64)):
        path = scratch / filename
        original = path.read_bytes()
        try:
            content = json.loads(original)
            rows = content["cases"] if isinstance(content, dict) else content
            rows[0][field] = value
            path.write_text(json.dumps(content), encoding="utf-8")
            report.write_text('{"passed": true}', encoding="utf-8")
            run(name, False)
        finally:
            path.write_bytes(original)
    if args.vocoder:
        diagnostic = command.copy()
        diagnostic[diagnostic.index("compare")] = "diagnose"
        run("diagnostic_positive", True, diagnostic)
        path = scratch / (first + ".audio.f32")
        original = path.read_bytes()
        try:
            path.write_bytes(struct.pack("<f", 100.0) + original[4:])
            report.write_text('{"passed": true}', encoding="utf-8")
            run("diagnostic_wrong_audio", False, diagnostic)
        finally:
            path.write_bytes(original)
    # Converter must reject another checkpoint and preserve an existing artifact.
    convert = Path(__file__).resolve().parents[2] / "tools/gguf/chotu_tts_convert.py"
    bad_source = args.output / "wrong.onnx"
    bad_source.write_bytes(b"not the pinned checkpoint")
    protected = args.output / "protected.gguf"
    protected.write_bytes(b"previous result")
    prefix = [sys.executable, "-O", str(convert), "--output", str(protected), "--converter", str(args.converter)]
    run("wrong_checkpoint", False, prefix + ["--onnx", str(bad_source), "--overwrite"])
    run("overwrite_guard", False, prefix + ["--onnx", str(args.onnx)])
    if protected.read_bytes() != b"previous result":
        raise RuntimeError("failed conversion altered the previous artifact")
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    if not all(item["passed"] for item in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
