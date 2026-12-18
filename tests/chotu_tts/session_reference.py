#!/usr/bin/env python3
"""Prepare registered-session requests and compare against native component PCM."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from encoder_reference import write_json


def prepare(args):
    from misaki.espeak import EspeakFallback
    original = json.loads(args.phoneme_cases.read_text(encoding="utf-8"))["cases"]
    symbols = {v:k for k,v in json.loads(args.vocab.read_text(encoding="utf-8")).items()}
    for item in original:
        if item["ids"][0] != 0 or item["ids"][-1] != 0: raise ValueError("missing BOS/EOS")
        item["phonemes"] = "".join(symbols[v] for v in item["ids"][1:-1])
    cases = []
    def add(name,text,voice="af_heart",input_type="phonemes",**extra):
        case = {"id":name,"text":text,"options":{"voice_id":voice},**extra}
        if input_type == "phonemes": case["option_arrays"] = {"phonemes":[text]}
        cases.append(case)
    first = original[0]
    add("reuse_a",first["phonemes"],reference="stream_" + first["id"])
    add("reuse_b",first["phonemes"],"bf_emma",reference="stream_bf_emma")
    add("reuse_a_again",first["phonemes"],same_as_first=True,reference="stream_" + first["id"])
    for item in original: add("parity_" + item["id"],item["phonemes"],reference="stream_" + item["id"])
    for voice in ("af_bella","af_nicole","am_adam","am_fenrir","am_michael","bf_emma","bm_lewis"):
        add("voice_" + voice,first["phonemes"],voice,reference="stream_" + voice)
    # Independent Python Misaki fallback references, not this model's C++ mapping.
    for voice in ("af_heart","bf_emma"):
        frontend = EspeakFallback(british=voice.startswith("b"))
        for i,text in enumerate(("Hello! This is a clear example of English speech.",
                                 "The water in the bottle is better than before.",
                                 "At 10:30, I bought twelve tickets for the train.")):
            expected,_ = frontend(SimpleNamespace(text=text))
            add(f"frontend_{voice}_{i}",text,voice,"text",expected_phonemes=" ".join(expected.split()))
    shared = json.loads(args.longform_cases.read_text(encoding="utf-8"))
    # The canonical English harbor text is shared by the official long-form cases.
    entry = next(c for c in shared["cases"] if c["id"] == "voxtral_tts_longform")
    longform = next(r["text"] for r in entry["requests"] if r["id"] == "longform")
    add("shared_longform",longform,input_type="text")
    for index in range(12): add(f"steady_{index}",first["phonemes"],same_as_first=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,{"longform_source":str(args.longform_cases),
        "longform_sha256":hashlib.sha256(longform.encode()).hexdigest(),"cases":cases})
    print(f"Prepared {len(cases)} session requests")


def compare(args):
    args.output.unlink(missing_ok=True)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    report = json.loads((args.native / "report.json").read_text(encoding="utf-8"))
    if not cases or [c["id"] for c in cases] != [c["id"] for c in report["cases"]]: raise ValueError("session case mismatch")
    if report["invalid_requests_rejected"] != 13 or not report["sink_recovery"] or not report["phoneme_contract"]: raise ValueError("missing lifecycle checks")
    fixture = json.loads((args.component_reference / "cases.json").read_text(encoding="utf-8"))["cases"]
    checks = []
    for item in cases:
        if "reference" not in item: continue
        prefix = item["reference"] + "_"
        chunks = [c["id"] for c in fixture if c["chain"] and c["id"].rsplit("_",1)[0] + "_" == prefix]
        if not chunks: raise ValueError("missing component reference")
        expected = np.concatenate([np.fromfile(args.component_native / (c + ".audio.f32"),dtype="<f4") for c in chunks])
        actual = np.fromfile(args.native / (item["id"] + ".f32"),dtype="<f4")
        if actual.shape != expected.shape or not np.isfinite(actual).all(): raise ValueError("wrong session output shape/data")
        error = float(np.max(np.abs(actual.astype(np.float64) - expected)))
        checks.append({"case":item["id"],"max_abs":error,"byte_identical":bool(np.array_equal(actual,expected)),"passed":error <= 1e-6})
    rows = report["cases"]
    steady = [c for c in rows if c["id"].startswith("steady_")]
    private = [c["memory_after_release"].get("private_bytes") for c in steady]
    memory_growth = None if any(v is None for v in private) else max(private) - min(private)
    longform = next(c for c in rows if c["id"] == "shared_longform")
    passed = all(c["passed"] for c in checks) and all(0 < c["rtf"] < 1 for c in rows) and longform["text_chunks"] > 1
    # Small allocator fluctuations are allowed after long-form warmup; reject sustained MB-scale growth.
    if memory_growth is not None: passed &= memory_growth <= 4 * 1024 * 1024
    result = {"passed":bool(passed),"requests":len(rows),"max_rtf":max(c["rtf"] for c in rows),
        "shared_longform":longform,"steady_private_bytes_range":memory_growth,"checks":checks}
    write_json(args.output,result)
    print(json.dumps(result,indent=2))
    if not passed: raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest="command",required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--phoneme-cases",type=Path,required=True)
    prep.add_argument("--vocab",type=Path,required=True)
    prep.add_argument("--longform-cases",type=Path,required=True)
    comp = sub.add_parser("compare")
    for key in ("cases","native","component-reference","component-native"):
        comp.add_argument("--" + key,type=Path,required=True)
    for command in (prep,comp): command.add_argument("--output",type=Path,required=True)
    args = p.parse_args(); {"prepare":prepare,"compare":compare}[args.command](args)


if __name__ == "__main__": main()
