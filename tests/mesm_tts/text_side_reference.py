#!/usr/bin/env python3
"""Generate onnxruntime text-side fixtures for tests/mesm_tts/text_side_parity.cpp.

Runs the dynamic FP32 export (vn.onnx: the noint8 graph with the in-graph noise
source replaced by the `nz_u` input) and dumps every text-side intermediate the
native TextSide traces, plus durations and frame counts.

Usage: text_side_reference.py --onnx vn.onnx --tokenizer tokenizer.json --out DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto

# Text-side intermediates (export-internal names) mapped to native trace names.
TRACES = {
    "ly": "emb_ln",        # [1,T,128]
    "lA": "in_proj",       # [1,T,256]
    "m3": "layer1_attn",   # [1,T,256]
    "me": "layer1_out",    # [1,T,256]
    "mJ": "layer2_attn",   # [1,T,256]
    "mU": "layer2_out",    # [1,T,256]
    "np": "layer3_attn",   # [1,T,256]
    "nA": "layer3_out",    # [1,T,256]
    "nB": "mlp_ln",        # [1,T,256]
    "nL": "mlp_out",       # [1,512,T] -> transposed to [T,512]
    "nV": "proj_out",      # [1,192,T] -> transposed to [T,192]
    "o8": "wnet1_out",     # [1,192,T] -> transposed
    "om": "wnet2_out",     # [1,192,T] -> transposed
    "oA": "wnet3_out",     # [1,192,T] -> transposed
    "oP": "wnet4_out",     # [1,192,T] -> transposed
    "oB": "lstm_norm",     # [1,T,192]
    "oT": "dur_sums",      # [T]
    "pa": "features",      # [1,512,F] -> transposed to [F,512]
    "ps": "hidden",        # [F,2,1,96] -> reshaped to [F,192]
    # Decoder trunk and ConvNeXt head.
    "pF": "front",         # [1,192,F] channel-first
    "pY": "up",            # [1,96,2F] channel-first
    "q2": "scalar0",       # [1,1,F]
    "q7": "scalar1",       # [1,1,F]
    "ql": "init",          # [1,128,F] channel-first
    "qz": "block0",        # [1,128,F] channel-first
    "qN": "block1",        # [1,128,F] channel-first
    "r1": "block2",        # [1,128,F] channel-first
    "rh": "up64",          # [1,64,2F] channel-first
    "rp": "head_in",       # [1,2F,160] token-first
    "rE": "head0",         # [1,2F,160] token-first
    "rT": "head1",         # [1,2F,160] token-first
    "s8": "head2",         # [1,2F,160] token-first
    "sn": "head3",         # [1,2F,160] token-first
    "sq": "head_out",      # [1,2F,642] token-first
}

TEXTS = [
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "In 1990, the city spent $5 million on 21st-century, well-known projects.",
    "Dr. Smith said: \"I can't go - it's 1,250 miles away.\"",
    "Hello.",
]


def prune(model, outputs):
    """Keep only nodes whose results feed the requested values (drops trunk + vocoder)."""
    keep_names = set(outputs)
    produced = {}
    for i, node in enumerate(model.graph.node):
        for out in node.output:
            produced[out] = i
    keep = set()
    seen = set()
    stack = list(keep_names)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        if name not in produced:
            continue
        keep.add(produced[name])
        stack.extend(model.graph.node[produced[name]].input)
    kept = [model.graph.node[i] for i in sorted(keep)]
    bare = helper.make_model(
        helper.make_graph(kept, model.graph.name, list(model.graph.input), [],
                          list(model.graph.initializer), []),
        opset_imports=model.opset_import, ir_version=model.ir_version)
    onnx.helper.strip_doc_string(bare)
    inferred = onnx.shape_inference.infer_shapes(bare, strict_mode=False)
    known = {v.name: v for v in inferred.graph.value_info}
    missing = [name for name in outputs if name not in known]
    if missing:
        raise RuntimeError("cannot resolve types for: " + ", ".join(missing))
    inferred.graph.output.extend(known[name] for name in outputs)
    return inferred


def make_session(path: Path, outputs):
    model = onnx.load(str(path))
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = 1
    return ort.InferenceSession(prune(model, outputs).SerializeToString(), so,
                                providers=["CPUExecutionProvider"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trace-map", type=Path, default=None,
                    help="optional JSON {reference anchor: variant anchor} for exports whose "
                         "anonymized node names differ (derived by node-index correspondence)")
    args = ap.parse_args()

    from misaki import en, espeak
    g2p = en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False), unk="")

    vocab = json.loads(args.tokenizer.read_text())["model"]["vocab"]
    strip = __import__("re").compile(r"[^" + "".join(sorted(set("".join(vocab)))) + r"]")

    def ids_for(text: str):
        ps = g2p(text)[0]
        ps = strip.sub("", ps)
        ids = [0] + [vocab[c] for c in ps if c in vocab] + [0]
        return np.array(ids[:512], dtype=np.int64)

    # Exports anonymize intermediate node names independently, so a variant's
    # names can differ from the reference's. The optional trace map (derived by
    # node-index correspondence between the two exports) translates them.
    anchor_map = {}
    if args.trace_map is not None:
        anchor_map = json.loads(args.trace_map.read_text(encoding="utf-8"))

    def anchor(name):
        return anchor_map.get(name, name)

    traces = {anchor(a): name for a, name in TRACES.items()}

    # The text-only session probes the frame count without touching the noise
    # ladder; the full session then reruns with the exact seeded noise stream.
    probe_session = make_session(args.onnx, list(traces) + [anchor("oZ")])
    full_session = make_session(args.onnx, list(traces) + [anchor("oZ"), anchor("sr"), anchor("q5"), "waveform"])

    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    for i, text in enumerate(TEXTS):
        ids = ids_for(text)
        t = ids.shape[0]
        feed = {"input_ids": ids[None], "speed": np.array([1.0], np.float32),
                "nz_u": np.zeros(1, np.float32)}
        out = probe_session.run(None, feed)
        names = [o.name for o in probe_session.get_outputs()]
        got = dict(zip(names, out))
        frames = int(np.ravel(got[anchor("oZ")])[-1])
        noise_count = 2 * 75 * (4 * frames + 1)
        rng = np.random.default_rng(42)
        noise = rng.random(noise_count).astype(np.float32)
        feed["nz_u"] = noise
        out = full_session.run(None, feed)
        names = [o.name for o in full_session.get_outputs()]
        got = dict(zip(names, out))
        case = {"id": f"case{i}", "ids": ids.tolist(), "frames": frames,
                "durations": np.diff(np.concatenate([[0], np.ravel(got[anchor("oZ")])])).tolist(), "traces": {},
                "vocoder": {}}
        for native, key in (("sr", anchor("sr")), ("q5", anchor("q5"))):
            values = np.ascontiguousarray(np.asarray(got[key]).reshape(-1)).astype(np.float32)
            file = f"{case['id']}_voc_{native}.f32"
            values.tofile(args.out / file)
            case["vocoder"][native] = {"file": file, "count": int(values.size)}
        file = f"{case['id']}_voc_noise.f32"
        noise.tofile(args.out / file)
        case["vocoder"]["noise"] = {"file": file, "count": int(noise.size)}
        waveform = np.ascontiguousarray(np.asarray(got["waveform"]).reshape(-1)).astype(np.float32)
        file = f"{case['id']}_voc_waveform.f32"
        waveform.tofile(args.out / file)
        case["vocoder"]["waveform"] = {"file": file, "count": int(waveform.size)}
        for name, trace in traces.items():
            values = got[name]
            if trace in {"mlp_out", "proj_out", "features", "front", "up", "init",
                         "block0", "block1", "block2", "up64"}:
                # Channel-first exports; everything else is already time-major.
                # [1, C, T] channel-first exports: present as row-major [T, C].
                values = np.ascontiguousarray(np.transpose(values[0], (1, 0)))
            elif trace == "hidden":
                values = np.ascontiguousarray(values.reshape(values.shape[0], -1))
            values = np.ascontiguousarray(np.asarray(values).reshape(-1)).astype(np.float32)
            file = f"{case['id']}_{trace}.f32"
            values.tofile(args.out / file)
            case["traces"][trace] = {"file": file, "count": int(values.size)}
        (args.out / f"{case['id']}.json").write_text(json.dumps(case, indent=1))
        cases.append(case)
        print(f"{case['id']}: tokens={t} frames={frames}")
    (args.out / "cases.json").write_text(json.dumps({"cases": cases}, indent=1))
    print("wrote", args.out / "cases.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())