#!/usr/bin/env python3
"""Generate onnxruntime text-side fixtures for the Phonon voices.

Phonon analog of text_side_reference.py. Runs the clean graph (the unpacker's
output; clean-vs-packed is bit-identical under onnxruntime) pruned to the text
side and dumps every text-side intermediate the native TextSide will trace,
plus durations and frame counts. The text side is noise-independent (the four
RandomNormalLike nodes feed only the trunk and the vocoder), so a single
session suffices -- no probe run is needed.

Anchor names are the clean graph's anonymized intermediate names (trevor and
the seven structurally identical voices share them). Edwin differs from node
507 on; its text-side anchors (all < 250) coincide with trevor's, but pass
--trace-map to be safe if that ever changes.

Usage: voice_reference.py --onnx trevor.onnx --tokenizer tokenizer.json --out DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/gguf"))
from mesm_tts_unpack import unpack_model  # noqa: E402

# Text-side intermediates (export-internal names, trevor and the seven
# structurally identical voices) mapped to native trace names. Layouts are
# normalized by the fixture writer to row-major [time, channels].
TRACES = {
    "t7": "emb_ln",       # [1,T,128]
    "t9": "in_proj",      # [1,T,256]
    "tC": "layer1_attn",  # [1,T,256]
    "tN": "layer1_out",   # [1,T,256]
    "ui": "layer2_attn",  # [1,T,256]
    "ut": "layer2_out",   # [1,T,256]
    "uY": "layer3_attn",  # [1,T,256]
    "v9": "layer3_out",   # [1,T,256]
    "va": "proj_ln",      # [1,T,256]; the content path's token-level source
    "vc": "proj_out",     # [1,T,192] -> transposed to [T,192]
    "vq": "wnet1_out",    # [1,192,T] channel-first -> transposed
    "vE": "wnet2_out",    # [1,192,T] channel-first -> transposed
    "vS": "wnet3_out",    # [1,192,T] channel-first -> transposed
    "we": "wnet4_out",    # [1,192,T] channel-first -> transposed
    "vT": "lstm_norm",    # [1,192,T] channel-first -> transposed
    "wf": "dur_proj",     # [1,T,1] -> [T]; native applies exp(proj+bias)/speed/round/clip.
                          # Durations are HALF-frames: F = floor((sum(d)+1)/2), and a
                          # pair may straddle a token boundary (the export forms
                          # global pair indices before gathering).
    "x4": "hidden",       # frame-level BiLSTM#1 output after InstanceNorm+LeakyReLU
    "x2": "hidden_pre",   # the same BiLSTM output BEFORE that norm (the front residual)
    "durations": None,    # int64 graph output; cross-checked against dur_proj
    # Decoder front (noise-free; the same pruned session serves it).
    "xR": "front_scalars",   # [1,3,2F]: mask(xw>10), gated log, mean/8
    "xU": "front_folded",    # [1,6,F]: front_scalars space-to-depth folded (c,p)
    "yi": "pos_enc",         # [1,2,F]: sin/cos of the linear frame phase
    "yz": "timing",          # [1,3,F]: (f-prefix+0.5)/width, width/10, 1/width
    "yL": "content_proj",    # [1,128,F]: token features projected 256->128, gathered
    "yM": "content_concat",  # [1,139,F]: [content | timing | pos | scalars]
    "z0": "content_lstm",    # [1,F,192]: BiLSTM#2 output (the wnet residual source)
    "zV": "dec_wnet",        # [1,F,192]: decoder WaveNet stack output (post final LN)
    # Trunk and head (noise-free; same session).
    "Be": "trunk_out",       # [1,128,2F]: trunk output at 2x rate
    "Fc": "head_out",        # [2F,962]: ConvNeXt head output (head.out)
    "Cn": "head_scalar",     # [2F,96]: head.scalar_proj (the content-noise modulation)
    "xw": "energy",          # [1,2F]: the post-gain energy scalar the vocoder consumes
}

# Channel-first exports to transpose to row-major [time, channels].
CHANNEL_FIRST = {"proj_out", "wnet1_out", "wnet2_out", "wnet3_out", "wnet4_out",
                 "lstm_norm", "hidden", "hidden_pre", "front_scalars", "front_folded", "pos_enc",
                 "timing", "content_proj", "content_concat", "trunk_out", "energy"}

TEXTS = [
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "In 1990, the city spent $5 million on 21st-century, well-known projects.",
    "Dr. Smith said: \"I can't go - it's 1,250 miles away.\"",
    "Hello.",
]


def prune(model, outputs):
    """Keep only nodes whose results feed the requested values."""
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trace-map", type=Path, default=None,
                    help="optional JSON {reference anchor: variant anchor}")
    ap.add_argument("--anchor-model", type=Path, default=None,
                    help="reference export whose intermediate names the anchors use; "
                         "the map is derived positionally (node i of the reference "
                         "corresponds to node i of the variant, ops validated equal). "
                         "Edwin needs this from node 0 on; the eight 160x4 voices "
                         "share trevor's names and need neither option.")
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

    anchor_map = {}
    if args.trace_map is not None:
        anchor_map = json.loads(args.trace_map.read_text(encoding="utf-8"))

    def anchor(name):
        return anchor_map.get(name, name)

    graph_outputs = [anchor(name) for name in TRACES]
    model = unpack_model(onnx.load(str(args.onnx)))[0]
    if args.anchor_model is not None:
        reference = unpack_model(onnx.load(str(args.anchor_model)))[0].graph
        variant = model.graph
        # Positional correspondence holds up to the first structural divergence
        # (edwin's wider head); anchors must all fall inside the shared prefix.
        for rn, vn in zip(reference.node, variant.node):
            if rn.op_type != vn.op_type or len(rn.output) != len(vn.output):
                break
            for ro, vo in zip(rn.output, vn.output):
                anchor_map[ro] = vo
        # Re-derive the (now mapped) output list after the anchor map grew.
        graph_outputs = [anchor(name) for name in TRACES]

    # The duration head's bias: the Add that consumes the dur_proj MatMul output.
    from onnx import numpy_helper as nh
    init_values = {i.name: nh.to_array(i) for i in model.graph.initializer}
    bias = None
    for node in model.graph.node:
        if anchor("wf") in node.input:
            for inp in node.input:
                if inp and inp != anchor("wf") and inp in init_values:
                    bias = float(np.ravel(init_values[inp])[0])
    if bias is None:
        raise RuntimeError("cannot locate the duration head bias")
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = 1
    session = ort.InferenceSession(prune(model, graph_outputs).SerializeToString(), so,
                                   providers=["CPUExecutionProvider"])

    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    for i, text in enumerate(TEXTS):
        ids = ids_for(text)
        feed = {"input_ids": ids[None], "speed": np.array([1.0], np.float32)}
        out = session.run(None, feed)
        got = dict(zip([o.name for o in session.get_outputs()], out))
        durations = np.ravel(got[anchor("durations")]).astype(np.int64)
        # Durations are half-frames; the export forms global pair indices and
        # gathers every second one, so F = floor((sum(d)+1)/2).
        frames = int((durations.sum() + 1) // 2)
        # The decoder gathers the content projection with the per-frame token
        # index: the first token whose pair boundary wx_t = (cum_t+1)//2 exceeds f.
        boundary = (np.cumsum(durations) + 1) // 2
        frame_index = np.searchsorted(boundary, np.arange(frames), side="right")
        frame_index = np.clip(frame_index, 0, len(durations) - 1)
        # Cross-check: the native path computes durations from dur_proj itself.
        dur_proj = np.ravel(got[anchor("wf")]).astype(np.float32)
        expected = np.maximum(np.rint(np.exp(dur_proj + bias)).astype(np.int64), 1)
        if not np.array_equal(expected, durations):
            raise RuntimeError(f"case{i}: dur_proj/round/clip mismatch vs graph durations")
        case = {"id": f"case{i}", "ids": ids.tolist(), "frames": frames,
                "durations": durations.tolist(), "frame_index": frame_index.tolist(), "traces": {}}
        for name, trace in TRACES.items():
            if trace is None:
                continue
            values = np.asarray(got[anchor(name)])
            if name == "wf":
                values = values.reshape(-1)
            elif trace in CHANNEL_FIRST:
                # Channel-first exports: drop size-1 axes, then orient to
                # row-major [time, channels].
                if trace == "front_scalars" or trace in ("trunk_out", "head_out", "head_scalar",
                                                         "energy"):
                    time = 2 * frames
                elif trace in ("emb_ln", "in_proj", "layer1_attn", "layer1_out", "layer2_attn",
                               "layer2_out", "layer3_attn", "layer3_out", "proj_ln", "proj_out",
                               "wnet1_out", "wnet2_out", "wnet3_out", "wnet4_out", "lstm_norm"):
                    time = ids.shape[0]
                else:
                    time = frames
                values = values.reshape(-1, values.shape[-1])
                if values.shape[0] == time:
                    pass
                elif values.shape[1] == time:
                    values = np.ascontiguousarray(values.T)
                else:
                    raise RuntimeError(
                        f"case{i}: cannot orient {trace} {values.shape} to time={time}")
            values = np.ascontiguousarray(values.reshape(-1)).astype(np.float32)
            file = f"{case['id']}_{trace}.f32"
            values.tofile(args.out / file)
            case["traces"][trace] = {"file": file, "count": int(values.size)}
        (args.out / f"{case['id']}.json").write_text(json.dumps(case, indent=1))
        cases.append(case)
        print(f"{case['id']}: tokens={ids.shape[0]} frames={frames}")
    (args.out / "cases.json").write_text(json.dumps({"cases": cases}, indent=1))
    print("wrote", args.out / "cases.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())