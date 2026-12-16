#!/usr/bin/env python3
"""Pinned ONNX vocoder and full streaming pipeline reference, never a native dependency."""
import argparse
import json
from pathlib import Path
import re
import shutil
import wave

import numpy as np
import onnx
import onnxruntime as ort
from encoder_reference import load_source, verify_archive, write_json, REVISION, SOURCE_SHA

OUTPUTS = {
    "lf0": "/Slice_71_output_0", "mcep": "/Slice_73_output_0",
    "features": "/Concat_98_output_0", "film": "/voc_film/voc_film.2/Gemm_output_0",
    "stem": "/stem.1/Add_1", "normalized": "/out_norm/Add_1",
    "head_hidden": "/Mul_135_output_0", "head": "/head2/Add_output_0",
    "tilt": "/tilt_head/Add_output_0", "creak": "/creak_head/Add_output_0",
    "spectral": "/MatMul_31_output_0", "bap": "/MatMul_32_output_0",
    "excitation": "/Mul_160_output_0", "phase": "/Sub_36_output_0",
    "spectrum_re": "/Add_111_output_0", "spectrum_im": "/Add_113_output_0",
    "windowed": "/Mul_194_output_0", "audio": "audio_chunk",
    "new_stem": "new_stem_buf", "new_conv": "new_conv_buf",
    "new_tail": "new_ola_tail", "new_phase": "new_phase_state",
}
for i in range(4):
    OUTPUTS["dw" + str(i)] = "/dwconv" + ("_" + str(i) if i else "") + "/Conv_output_0"
    OUTPUTS["block" + str(i)] = f"/Add_{78 + i * 5}"
    OUTPUTS["history" + str(i)] = f"/Slice_{84 + i * 2}_output_0"
CHAIN = {"raw": "/out_head/Add_output_0", "encoder_kv": "new_enc_kv", "decoder_kv": "new_dec_kv"}
STATE = {"stem": "stem_buf", "conv": "conv_buf", "tail": "ola_tail", "phase": "phase_state"}
SHAPES = {"stem": (1,88,3), "conv": (1,120,90), "tail": (1,212), "phase": (1,)}


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def export(args):
    model = onnx.shape_inference.infer_shapes(load_source(args.onnx))
    extractor = onnx.utils.Extractor(model)
    voc = extractor.extract_model(["/out_head/Add_output_0", "/Gather_38_output_0", "/Slice_1_output_0",
        *STATE.values(), "noise_pos"], [*OUTPUTS.values(), "new_noise_pos"])
    full = extractor.extract_model([x.name for x in model.graph.input],
        [*OUTPUTS.values(), *CHAIN.values(), "new_noise_pos", "new_enc_pos", "new_dec_pos", "/Cast_22_output_0"])
    args.output.mkdir(parents=True, exist_ok=False)
    for label, graph in (("vocoder", voc), ("full", full)):
        onnx.checker.check_model(graph)
        onnx.save(graph, args.output / (label + ".onnx"))
    voc_session, full_session = session(voc), session(full)
    source = json.loads((args.predictor_reference / "cases.json").read_text(encoding="utf-8"))
    if source["checkpoint_sha256"] != SOURCE_SHA or not source["cases"]:
        raise ValueError("invalid predictor fixtures")
    rng = np.random.default_rng(20261216)
    cases, previous, seen = [], None, set()
    inputs = list(source["cases"])
    # Complete real speech in all eight voices, in addition to isolated voice probes.
    conversation = [c for c in inputs if c["id"].startswith("stream_conversation_")]
    for voice in ("af_bella","af_nicole","am_adam","am_fenrir","am_michael","bf_emma","bm_lewis"):
        for c in conversation:
            inputs.append({**c,"source_id":c["id"],"id":c["id"].replace("conversation",voice),"voice_override":voice})
    for original in inputs:
        item = dict(original)
        name, chain = item["id"], item["chain"]
        if not re.fullmatch(r"[a-z0-9_]+", name) or name in seen:
            raise ValueError("unsafe/duplicate case ID")
        seen.add(name)
        def read(suffix, shape):
            source_id = item.get("source_id",name)
            if suffix == "voice.f32" and "voice_override" in item: source_id = "voice_" + item["voice_override"]
            path = args.predictor_reference / (source_id + "." + suffix)
            shutil.copyfile(path, args.output / (name + "." + suffix))
            return np.fromfile(path, dtype="<f4").reshape(shape)
        voice = read("voice.f32", (1,224))
        state = {k:np.zeros(s, np.float32) for k,s in SHAPES.items()}
        noise = 0
        if item["continuation"]:
            state = {k:previous[OUTPUTS["new_" + k]] for k in STATE}
            noise = int(previous["new_noise_pos"].item())
        elif name.startswith("boundary_"):
            state = {k:rng.normal(0,.01,s).astype(np.float32) for k,s in SHAPES.items()}
            state["phase"][:] = np.float32(6.2)
            noise = 63
        item["noise_position"] = noise
        for key, value in state.items(): value.tofile(args.output / (name + ".input_" + key + ".f32"))
        feeds = {STATE[k]:v for k,v in state.items()}
        feeds["noise_pos"] = np.array([noise],np.int64)
        if chain:
            feeds.update({"phoneme_chunk": np.array([item["ids"]],np.int64), "voice_vec":voice,
                "commit_len":np.array([item["commit"]],np.int64),
                "enc_pos":np.array([item["encoder_position"]],np.int64), "dec_pos":np.array([item["position"]],np.int64),
                "enc_kv":read("encoder_input_kv.f32",(4,2,1,4,60,24)), "dec_kv":read("kv.f32",(4,2,1,4,122,40))})
            if item["continuation"]:
                feeds["enc_kv"] = previous["new_enc_kv"]; feeds["dec_kv"] = previous["new_dec_kv"]
                feeds["dec_pos"] = previous["new_dec_pos"]
                item["position"] = int(feeds["dec_pos"].item())
            sess = full_session
        else:
            raw = np.fromfile(args.predictor_reference / (name + ".output.f32"),dtype="<f4").reshape(1,-1,88)
            raw.tofile(args.output / (name + ".raw.f32"))
            feeds.update({"/out_head/Add_output_0":raw, "/Gather_38_output_0":np.array(item["committed_frames"],np.int64),
                "/Slice_1_output_0":voice[:,96:]})
            sess = voc_session
        previous = dict(zip([x.name for x in sess.get_outputs()],sess.run(None,feeds)))
        names = {**OUTPUTS, **(CHAIN if chain else {})}
        item["shapes"] = {}
        for key, tensor in names.items():
            value = previous[tensor]
            if key.startswith(("dw", "history")): value = value.transpose(0,2,1)
            if value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"invalid reference tensor {name}/{key}")
            value.tofile(args.output / (name + "." + key + ".f32"))
            item["shapes"][key] = list(value.shape)
        item["next_noise_position"] = int(previous["new_noise_pos"].item())
        if chain:
            item["frames"] = previous["/out_head/Add_output_0"].shape[1]
            item["committed_frames"] = previous["audio_chunk"].size // 300
            item["next_encoder_position"] = int(previous["new_enc_pos"].item())
            item["next_decoder_position"] = int(previous["new_dec_pos"].item())
            previous["/Cast_22_output_0"].tofile(args.output / (name + ".durations.i64"))
        cases.append(item)
    write_json(args.output / "cases.json", {"checkpoint_sha256":SOURCE_SHA,"revision":REVISION,
        "onnxruntime":ort.__version__, "cases":cases, "vocoder_nodes":len(voc.graph.node), "full_nodes":len(full.graph.node)})
    print(f"Exported {len(cases)} vocoder/full pipeline cases")


def compare(args):
    args.output.unlink(missing_ok=True)
    reference = json.loads((args.reference / "cases.json").read_text(encoding="utf-8"))
    native = json.loads((args.native / "native.json").read_text(encoding="utf-8"))
    cases = reference["cases"]
    if not cases or reference["checkpoint_sha256"] != SOURCE_SHA or native["rejected_inputs"] != 12:
        raise ValueError("invalid validation manifest")
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[a-z0-9_]+", x) for x in ids):
        raise ValueError("unsafe/duplicate case ID")
    if ids != [c["id"] for c in native["cases"]]: raise ValueError("case IDs differ")
    inventory = verify_archive(load_source(args.onnx),args.native)
    checks, passed = [], True
    for case, actual in zip(cases,native["cases"]):
        name = case["id"]
        for key in ("frames", "committed_frames"):
            if case[key] != actual[key]: raise ValueError(f"wrong {key}: {name}")
        if case["next_noise_position"] != actual["noise_position"]: raise ValueError("wrong noise position")
        if case["chain"]:
            for kind in ("encoder", "decoder"):
                if case["next_" + kind + "_position"] != actual[kind + "_position"]: raise ValueError("wrong predictor position")
            a,b = [root / (name + ".durations.i64") for root in (args.reference,args.native)]
            if a.stat().st_size != len(case["ids"]) * 8 or a.read_bytes() != b.read_bytes(): raise ValueError("duration mismatch")
        names = set(OUTPUTS) | (set(CHAIN) if case["chain"] else set())
        if names != set(case["shapes"]): raise ValueError("tensor schema differs")
        for key in sorted(names):
            count = int(np.prod(case["shapes"][key]))
            paths = [root / (name + "." + key + ".f32") for root in (args.reference,args.native)]
            if count <= 0 or any(p.stat().st_size != count * 4 for p in paths): raise ValueError(f"wrong tensor size: {name}/{key}")
            ref,value = [np.fromfile(p,dtype="<f4").astype(np.float64) for p in paths]
            if not np.isfinite(ref).all() or not np.isfinite(value).all(): raise ValueError("nonfinite tensor")
            error = value - ref
            relative = float(np.sqrt(np.sum(error**2) / max(np.sum(ref**2),1e-40)))
            # Acoustic networks and cached activations have strict F32 bounds.
            # Periodic excitation amplifies tiny pitch/phase rounding differences;
            # its diagnostic bounds are distinct from the final PCM criteria.
            atol,rtol,relative_limit,rms_limit = 3e-4,1e-5,1e-5,None
            if key in ("phase","new_phase"):
                atol,rtol,relative_limit = .002,0,None
            elif key in ("audio","windowed","new_tail"):
                atol,rtol,relative_limit,rms_limit = .01,0,.01,.001
            elif key == "excitation":
                atol,rtol,relative_limit,rms_limit = .5,0,.05,.03
            elif key in ("spectrum_re","spectrum_im"):
                atol,rtol,relative_limit,rms_limit = .25,0,.015,.015
            rms = float(np.sqrt(np.mean(error**2)))
            ok = bool(np.all(np.abs(error) <= atol + rtol * np.abs(ref)) and
                (relative_limit is None or relative <= relative_limit) and (rms_limit is None or rms <= rms_limit))
            passed &= ok
            checks.append({"case":name,"tensor":key,"passed":ok,"max_abs":float(np.max(np.abs(error))),
                "rms":rms,"relative_l2":relative,"atol":atol,"rtol":rtol,
                "relative_limit":relative_limit,"rms_limit":rms_limit})
    for key in OUTPUTS:
        baseline = (args.native / ("reuse_a." + key + ".f32")).read_bytes()
        for name in ("reuse_a_again","rebuild_a"):
            if (args.native / (name + "." + key + ".f32")).read_bytes() != baseline: raise ValueError("graph lifecycle mismatch")
    if [v["graph_builds"] for v in native["cases"][:4]] != [1,1,1,2]: raise ValueError("graph reuse mismatch")
    groups = {}
    for case in cases:
        if case["chain"]: groups.setdefault(case["id"].rsplit("_",1)[0],[]).append(case["id"])
    utterances = []
    for group,names in groups.items():
        ref,value = [np.concatenate([np.fromfile(root / (name + ".audio.f32"),dtype="<f4") for name in names]).astype(np.float64)
                     for root in (args.reference,args.native)]
        error = value - ref
        relative = float(np.sqrt(np.sum(error**2) / max(np.sum(ref**2),1e-40)))
        utterances.append({"id":group,"samples":len(ref),"seconds":len(ref) / 24000,
            "max_abs":float(np.max(np.abs(error))),"rms":float(np.sqrt(np.mean(error**2))),
            "relative_l2":relative,"snr_db":float(-20 * np.log10(max(relative,1e-20)))})
    report = {"passed":passed,"cases":len(cases),"chained_cases":sum(c["chain"] for c in cases),"utterances":utterances,
        "gguf_tensors_exact":len(inventory),"native_input_rejections":12,"checkpoint_sha256":SOURCE_SHA,"checks":checks}
    write_json(args.output,report)
    print(json.dumps({k:v for k,v in report.items() if k != "checks"}))
    if not passed:
        print(json.dumps([c for c in checks if not c["passed"]][:15],indent=2)); raise SystemExit(1)
    # WAVs preserve complete requests, concatenating committed chunks without appending an unrequested tail.
    for root in (args.reference,args.native):
        for group,names in groups.items():
            pcm = np.concatenate([np.fromfile(root / (name + ".audio.f32"),dtype="<f4") for name in names])
            with wave.open(str(root / (group + ".wav")),"wb") as f:
                f.setnchannels(1); f.setsampwidth(2); f.setframerate(24000)
                f.writeframes((np.clip(pcm,-1,1) * 32767).astype("<i2").tobytes())


def diagnose(args):
    """Hold native inputs fixed to separate propagated predictor/phase error from vocoder/DSP arithmetic."""
    args.output.unlink(missing_ok=True)
    model = onnx.shape_inference.infer_shapes(load_source(args.onnx))
    names = ["audio_chunk", "new_phase_state", "/Mul_160_output_0", "/Add_111_output_0", "/Add_113_output_0"]
    dsp_inputs = ["/Slice_71_output_0", "/Slice_73_output_0", "/Unsqueeze_173_output_0",
        "/head2/Add_output_0", "/tilt_head/Add_output_0", "/creak_head/Add_output_0",
        "/MatMul_31_output_0", "/MatMul_32_output_0", "phase_state", "ola_tail", "noise_pos"]
    dsp = onnx.utils.Extractor(model).extract_model(dsp_inputs,names)
    fixed_excitation = onnx.utils.Extractor(model).extract_model(dsp_inputs + ["/Mul_160_output_0"],names)
    voc = onnx.load(args.reference / "vocoder.onnx")
    dsp_session, voc_session = session(dsp), session(voc)
    fixed_session = session(fixed_excitation)
    manifest = json.loads((args.reference / "cases.json").read_text(encoding="utf-8"))
    cases = manifest["cases"]
    ids = [c["id"] for c in cases]
    actual = json.loads((args.native / "native.json").read_text(encoding="utf-8"))
    if (not cases or manifest["checkpoint_sha256"] != SOURCE_SHA or len(set(ids)) != len(ids) or
            any(not re.fullmatch(r"[a-z0-9_]+", x) for x in ids) or ids != [c["id"] for c in actual["cases"]]):
        raise ValueError("invalid diagnostic manifest")
    previous = propagated = None
    rows = []
    for case in cases:
        name, n = case["id"], case["committed_frames"]
        def native(key,shape): return np.fromfile(args.native / (name + "." + key + ".f32"),dtype="<f4").reshape(shape)
        state = {}
        for key,shape in SHAPES.items():
            path = (args.native / (previous + ".new_" + key + ".f32")) if case["continuation"] else (args.reference / (name + ".input_" + key + ".f32"))
            state[STATE[key]] = np.fromfile(path,dtype="<f4").reshape(shape)
        state["noise_pos"] = np.array([case["noise_position"]],np.int64)
        raw_root = args.native if case["chain"] else args.reference
        raw = np.fromfile(raw_root / (name + ".raw.f32"),dtype="<f4").reshape(1,-1,88)
        voice = np.fromfile(args.reference / (name + ".voice.f32"),dtype="<f4").reshape(1,224)
        voc_feeds = {**state, "/out_head/Add_output_0":raw, "/Gather_38_output_0":np.array(n,np.int64), "/Slice_1_output_0":voice[:,96:]}
        dsp_feeds = {k:state[k] for k in ("phase_state","ola_tail","noise_pos")}
        for key,shape,node in [("lf0",(1,n),dsp_inputs[0]),("mcep",(1,n,48),dsp_inputs[1]),
            ("head",(1,n,771),dsp_inputs[3]),("tilt",(1,n,1),dsp_inputs[4]),("creak",(1,n,1),dsp_inputs[5]),
            ("spectral",(1,n,514),dsp_inputs[6]),("bap",(1,n,257),dsp_inputs[7])]:
            dsp_feeds[node] = native(key,shape)
        dsp_feeds[dsp_inputs[2]] = native("features",(1,n,88))[:,:,1:2].copy()
        propagated_feeds = dict(voc_feeds)
        if case["continuation"]:
            for key,node in STATE.items(): propagated_feeds[node] = propagated[OUTPUTS["new_" + key]]
        propagated = dict(zip([x.name for x in voc_session.get_outputs()],voc_session.run(None,propagated_feeds)))
        controls = {"vocoder_same_input":voc_session.run(names,voc_feeds), "dsp_same_input":dsp_session.run(names,dsp_feeds),
            "dsp_same_excitation":fixed_session.run(names,{**dsp_feeds,"/Mul_160_output_0":native("excitation",(1,n,512))})}
        for mode,values in controls.items():
            for key,ref in zip(("audio","new_phase","excitation","spectrum_re","spectrum_im"),values):
                value = native(key,ref.shape).astype(np.float64); ref = ref.astype(np.float64)
                error = value - ref
                rows.append({"case":name,"control":mode,"tensor":key,"max_abs":float(np.max(np.abs(error))),
                    "rms":float(np.sqrt(np.mean(error**2))),"relative_l2":float(np.sqrt(np.sum(error**2) / max(np.sum(ref**2),1e-40)))})
        ref = np.fromfile(args.reference / (name + ".audio.f32"),dtype="<f4").astype(np.float64)
        value = propagated["audio_chunk"].ravel().astype(np.float64)
        error = value - ref
        rows.append({"case":name,"control":"native_predictor_through_ort","tensor":"audio","max_abs":float(np.max(np.abs(error))),
            "rms":float(np.sqrt(np.mean(error**2))),"relative_l2":float(np.sqrt(np.sum(error**2) / max(np.sum(ref**2),1e-40)))})
        previous = name
    # These independent controls keep broad chained-phase bounds from hiding a
    # vocoder/DSP defect. They feed native tensors and state into the ONNX graph.
    passed = True
    for row in rows:
        if row["control"] == "native_predictor_through_ort": continue
        if row["tensor"] == "audio":
            fixed = row["control"] == "dsp_same_excitation"
            row["passed"] = row["max_abs"] <= (1e-6 if fixed else .001) and row["relative_l2"] <= (1e-5 if fixed else .001)
            passed &= row["passed"]
        elif row["tensor"] == "new_phase":
            row["passed"] = row["max_abs"] <= 1e-4
            passed &= row["passed"]
    write_json(args.output,{"passed":passed,"checkpoint_sha256":SOURCE_SHA,"checks":rows})
    for mode in controls:
        for key in ("audio","new_phase","excitation","spectrum_re","spectrum_im"):
            selected = [r for r in rows if r["control"] == mode and r["tensor"] == key]
            print(mode,key,{m:max(r[m] for r in selected) for m in ("max_abs","rms","relative_l2")})
    if not passed:
        print(json.dumps([r for r in rows if r.get("passed") is False],indent=2)); raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    export_parser = sub.add_parser("export")
    export_parser.add_argument("--predictor-reference",type=Path,required=True)
    compare_parser = sub.add_parser("compare")
    compare_parser.add_argument("--reference",type=Path,required=True)
    compare_parser.add_argument("--native",type=Path,required=True)
    diagnose_parser = sub.add_parser("diagnose")
    diagnose_parser.add_argument("--reference",type=Path,required=True)
    diagnose_parser.add_argument("--native",type=Path,required=True)
    for p in (export_parser,compare_parser,diagnose_parser):
        p.add_argument("--onnx",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    {"export":export,"compare":compare,"diagnose":diagnose}[args.command](args)


if __name__ == "__main__": main()
