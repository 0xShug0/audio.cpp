#!/usr/bin/env python3
"""Generate onnxruntime text-side fixtures for the Heart v2g variant.

Companion to text_side_reference.py (which targets v2f/v2f_lite). v2g differs
enough that a separate generator is clearer than another branch:

  * The anonymized intermediate names are its own (ANCHORS below, derived by
    tracing v2g_clean.onnx under onnxruntime -- see mesm-plan.md "v2g").
  * Every text-side intermediate is time-major [1, T, C] (the v2f export keeps
    proj_out / mlp_out channel-first), so the fixtures ravel directly with no
    per-trace transpose.
  * v2g has no length-regulator BiLSTM: the native TextSide hands the decoder
    the *token-level* MLP features and the last WaveNet block's pre-conv norm.
    So "features" is the mlp_out tensor (oj) and "hidden" is the lstm_norm
    tensor (pa), both [T, C] over tokens, not frames.

Usage: text_side_reference_v2g.py --onnx v2g_vn.onnx --tokenizer tokenizer.json --out DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_side_reference import TEXTS, prune  # noqa: E402

# Native trace name -> v2g anonymized intermediate. emb_ln..mlp_ln and the wnet /
# proj / lstm_norm tensors are [1, T, C]; mlp_out (oj) is [1, T, 512]; dur_sums
# (ps) and the cumsum (pz) are [1, T].
ANCHORS = {
    "emb_ln": "m7",
    "in_proj": "m9",
    "layer1_attn": "mC",
    "layer1_out": "mN",
    "layer2_attn": "ni",
    "layer2_out": "nt",
    "layer3_attn": "nY",
    "layer3_out": "o9",
    "mlp_ln": "oa",
    "mlp_out": "oj",
    "proj_out": "ot",
    "wnet1_out": "oH",
    "wnet2_out": "oV",
    "wnet3_out": "p9",
    "wnet4_out": "po",
    "lstm_norm": "pa",
    "dur_sums": "ps",
}
CUMSUM = "pz"  # exclusive scan of the per-token durations; pz[-1] is the frame total

# Vocoder boundary tensors (v2g carve, see the vocoder-gen tool): u4 is the
# reshaped head {1, 4*frames, 321} (the native VocoderInput.head), s2 the F0
# curve {1, 2*frames}, waveform the 600*frames-sample output.
VOCoder_ANCHORS = {"sr": "u4", "q5": "s2"}

# Decoder trunk + ConvNeXt head traces (v2g anonymized intermediates). The
# gup/t/trunk tensors (front, up, init, block*, up64) are [1, C, T]
# channel-first; the scalar heads are [1, 1, T]; the head tensors are
# [1, 2T, C] token-first. head_in is the pre-norm LayerNorm output that the
# ConvNeXt blocks residual from, matching the v2f "front"-style trace point.
DECODER_ANCHORS = {
    "front": "qo",
    "up": "rV",
    "scalar0": "rZ",
    "scalar1": "s4",
    "init": "se",
    "block0": "so",
    "block1": "sy",
    "block2": "sI",
    "up64": "sU",
    "head_in": "t2",
    "head0": "th",
    "head1": "tw",
    "head2": "tL",
    "head3": "u0",
    "head_out": "u3",
}
# Channel-first decoder traces, transposed to time-major to match the native.
CHANNEL_FIRST = {"front", "up", "init", "block0", "block1", "block2", "up64"}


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

    outputs = list(ANCHORS.values()) + list(DECODER_ANCHORS.values()) + [CUMSUM]
    session = make_session(args.onnx, outputs)
    # The vocoder fixtures need the graph past the head: the second session
    # keeps the vocoder cone and consumes the exact seeded noise stream.
    vocoder_session = make_session(args.onnx, list(VOCoder_ANCHORS.values()) + ["waveform"])

    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    for i, text in enumerate(TEXTS):
        ids = ids_for(text)
        t = ids.shape[0]
        feed = {"input_ids": ids[None], "speed": np.array([1.0], np.float32),
                "nz_u": np.zeros(1, np.float32)}
        got = dict(zip([o.name for o in session.get_outputs()], session.run(None, feed)))

        cumsum = np.ravel(got[CUMSUM])
        frames = int(cumsum[-1])
        durations = np.diff(np.concatenate([[0], cumsum])).astype(np.int64)
        case = {"id": f"case{i}", "ids": ids.tolist(), "frames": frames,
                "durations": durations.tolist(), "traces": {}}
        for trace, anchor in {**ANCHORS, **DECODER_ANCHORS}.items():
            values = np.asarray(got[anchor])
            if trace in CHANNEL_FIRST:
                # [1, C, T] channel-first -> [T, C] time-major.
                values = np.transpose(values[0], (1, 0))
            values = np.ascontiguousarray(values.reshape(-1)).astype(np.float32)
            file = f"{case['id']}_{trace}.f32"
            values.tofile(args.out / file)
            case["traces"][trace] = {"file": file, "count": int(values.size)}
        # v2g has no BiLSTM: the native "features"/"hidden" are the token-level
        # mlp_out / lstm_norm tensors the decoder gathers itself.
        for trace, source in (("features", "mlp_out"), ("hidden", "lstm_norm")):
            case["traces"][trace] = dict(case["traces"][source])
        # Vocoder traces: rerun with the reference seeded noise stream and dump
        # the boundary tensors plus the expected waveform (keys match the v2f
        # fixtures so vocoder_parity.cpp is variant-agnostic).
        noise_count = 2 * 75 * (4 * frames + 1)
        noise = np.random.default_rng(42).random(noise_count).astype(np.float32)
        voc_feed = {"input_ids": ids[None], "speed": np.array([1.0], np.float32), "nz_u": noise}
        voc_out = vocoder_session.run(None, voc_feed)
        voc_got = dict(zip([o.name for o in vocoder_session.get_outputs()], voc_out))
        case["vocoder"] = {}
        for native, anchor in VOCoder_ANCHORS.items():
            values = np.ascontiguousarray(np.asarray(voc_got[anchor]).reshape(-1)).astype(np.float32)
            file = f"{case['id']}_voc_{native}.f32"
            values.tofile(args.out / file)
            case["vocoder"][native] = {"file": file, "count": int(values.size)}
        file = f"{case['id']}_voc_noise.f32"
        noise.tofile(args.out / file)
        case["vocoder"]["noise"] = {"file": file, "count": int(noise.size)}
        waveform = np.ascontiguousarray(np.asarray(voc_got["waveform"]).reshape(-1)).astype(np.float32)
        file = f"{case['id']}_voc_waveform.f32"
        waveform.tofile(args.out / file)
        case["vocoder"]["waveform"] = {"file": file, "count": int(waveform.size)}
        (args.out / f"{case['id']}.json").write_text(json.dumps(case, indent=1))
        cases.append(case)
        print(f"{case['id']}: tokens={t} frames={frames}")
    (args.out / "cases.json").write_text(json.dumps({"cases": cases}, indent=1))
    print("wrote", args.out / "cases.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())