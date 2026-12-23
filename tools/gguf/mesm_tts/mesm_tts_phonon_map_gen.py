#!/usr/bin/env python3
"""Regenerate NAME_MAP_PHONON_EDWIN in mesm_tts_phonon_map.py.

Edwin (256x6 head) anonymizes its initializers independently of the eight
160x4 voices. Its graph is the same through node 506 (head.in_conv), then a
256-wide six-block ConvNeXt head, then the identical content-noise + vocoder
tail. This tool derives edwin's map by:

  1. positional (node, slot) correspondence for the shared prefix (nodes 0..506),
     validated by shape equality;
  2. explicit structural naming of edwin's head (the block pattern is simple
     and was traced by hand 2026-12-23; difflib anchors inserted blocks
     ambiguously inside the repeating pattern, so it cannot name them);
  3. op-sequence alignment + shape validation for the tail (edwin 603+ vs
     trevor 573+ -- the content-noise and vocoder regions, identical
     structure).

usage: mesm_tts_phonon_map_gen.py --trevor trevor.onnx --edwin edwin.onnx \
           --map-file mesm_tts_phonon_map.py
"""
import argparse
import difflib
import sys
from pathlib import Path

import onnx
from onnx import numpy_helper as nh

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mesm_tts_unpack import unpack_model  # noqa: E402
from mesm_tts_phonon_map import NAME_MAP_PHONON  # noqa: E402

PREFIX_END = 507       # head.in_conv is node 507 in both graphs
TAIL_TREVOR = 573      # scalar-proj Reshape; tail structures are identical after it
TAIL_EDWIN = 603

# Edwin's head, traced by hand from the node dump (256-wide throughout).
HEAD = {
    "np": "head.in_conv.weight", "nq": "head.in_conv.bias",
    "nr": "head.blocks.0.norm1.weight", "ns": "head.blocks.0.norm1.bias",
    "nu": "head.blocks.0.dw.weight", "nv": "head.blocks.0.dw.bias",
    "nw": "head.blocks.0.norm2.weight", "nx": "head.blocks.0.norm2.bias",
    "qZ": "head.blocks.0.pw1.weight", "ny": "head.blocks.0.pw1.bias",
    "rc": "head.blocks.0.pw2.weight", "nz": "head.blocks.0.pw2.bias",
    "nt": "head.blocks.0.gamma",
    "nB": "head.blocks.1.dw.weight", "nC": "head.blocks.1.dw.bias",
    "nD": "head.blocks.1.norm.weight", "nE": "head.blocks.1.norm.bias",
    "rp": "head.blocks.1.pw1.weight", "nF": "head.blocks.1.pw1.bias",
    "rC": "head.blocks.1.pw2.weight", "nG": "head.blocks.1.pw2.bias",
    "nA": "head.blocks.1.gamma",
    "nI": "head.blocks.2.dw.weight", "nJ": "head.blocks.2.dw.bias",
    "nK": "head.blocks.2.norm.weight", "nL": "head.blocks.2.norm.bias",
    "rP": "head.blocks.2.pw1.weight", "nM": "head.blocks.2.pw1.bias",
    "s2": "head.blocks.2.pw2.weight", "nN": "head.blocks.2.pw2.bias",
    "nH": "head.blocks.2.gamma",
    "nP": "head.blocks.3.dw.weight", "nQ": "head.blocks.3.dw.bias",
    "nR": "head.blocks.3.norm.weight", "nS": "head.blocks.3.norm.bias",
    "sf": "head.blocks.3.pw1.weight", "nT": "head.blocks.3.pw1.bias",
    "ss": "head.blocks.3.pw2.weight", "nU": "head.blocks.3.pw2.bias",
    "nO": "head.blocks.3.gamma",
    "nW": "head.blocks.4.dw.weight", "nX": "head.blocks.4.dw.bias",
    "nY": "head.blocks.4.norm.weight", "nZ": "head.blocks.4.norm.bias",
    "sF": "head.blocks.4.pw1.weight", "o0": "head.blocks.4.pw1.bias",
    "sS": "head.blocks.4.pw2.weight", "o1": "head.blocks.4.pw2.bias",
    "nV": "head.blocks.4.gamma",
    "o3": "head.blocks.5.dw.weight", "o4": "head.blocks.5.dw.bias",
    "o5": "head.blocks.5.norm.weight", "o6": "head.blocks.5.norm.bias",
    "t5": "head.blocks.5.pw1.weight", "o7": "head.blocks.5.pw1.bias",
    "ti": "head.blocks.5.pw2.weight", "o8": "head.blocks.5.pw2.bias",
    "o2": "head.blocks.5.gamma",
    "o9": "head.norm.weight", "oa": "head.norm.bias",
    "tu": "head.scalar_proj.weight", "nd": "head.scalar_proj.bias",
    "to": "head.out.weight", "ob": "head.out.bias",
}
# Head shapes are edwin-specific (256-wide); spot-check the role assignment.
HEAD_SHAPES = {"np": (256, 128, 7), "nu": (256, 1, 7), "qZ": (256, 768),
               "rc": (768, 256), "tu": (256, 96), "to": (256, 962)}


def load_graph(path: Path):
    clean, _, skipped = unpack_model(onnx.load(str(path)))
    if skipped:
        raise SystemExit(f"unfoldable constant chains: {skipped}")
    return clean.graph


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trevor", type=Path, required=True)
    ap.add_argument("--edwin", type=Path, required=True)
    ap.add_argument("--map-file", type=Path, required=True)
    args = ap.parse_args()

    t, e = load_graph(args.trevor), load_graph(args.edwin)
    tinits = {i.name: nh.to_array(i) for i in t.initializer}
    einits = {i.name: nh.to_array(i) for i in e.initializer}
    t_set, e_set = set(tinits), set(einits)

    edwin_map, problems = {}, []

    def pair(tn, en, ctx):
        sem = NAME_MAP_PHONON.get(tn)
        if sem is None or tn not in tinits or en not in einits:
            return
        if en in edwin_map:
            return  # already named (edwin's head); its width differs by design
        if tinits[tn].shape != einits[en].shape:
            problems.append((ctx, tn, tuple(tinits[tn].shape), en, tuple(einits[en].shape)))
            return
        if edwin_map.setdefault(en, sem) != sem:
            problems.append((ctx + " conflict", en, sem))

    def slots(tn, en):
        for slot in range(max(len(tn.input), len(en.input))):
            yield (tn.input[slot] if slot < len(tn.input) else None,
                   en.input[slot] if slot < len(en.input) else None)

    # 1) shared prefix
    for i in range(PREFIX_END):
        if t.node[i].op_type != e.node[i].op_type:
            raise SystemExit(f"prefix op mismatch at node {i}: "
                             f"{t.node[i].op_type} vs {e.node[i].op_type}")
        for a, b in slots(t.node[i], e.node[i]):
            if a in t_set and b in e_set:
                pair(a, b, f"prefix@{i}")

    # 2) edwin head
    for k, v in HEAD.items():
        if k not in e_set:
            problems.append(("head name not in graph", k))
            continue
        edwin_map.setdefault(k, v)
    for k, want in HEAD_SHAPES.items():
        if k in einits and tuple(einits[k].shape) != want:
            problems.append(("head shape", k, tuple(einits[k].shape), "want", want))

    # 3) tail
    tops = [n.op_type for n in t.node[TAIL_TREVOR:]]
    eops = [n.op_type for n in e.node[TAIL_EDWIN:]]
    ops = difflib.SequenceMatcher(a=tops, b=eops, autojunk=False).get_opcodes()
    non_equal = [(tag, i1, i2, j1, j2) for tag, i1, i2, j1, j2 in ops if tag != "equal"]
    if non_equal:
        # head.out (to/ob) is named above and differs in width; its slot pair is
        # the only legitimate non-equal region. Anything else is a derivation bug.
        unexpected = [x for x in non_equal if not (x[1] == 746 - TAIL_TREVOR)]
        if unexpected:
            raise SystemExit(f"tail op-sequence misalignment: {non_equal}")
    for tag, i1, i2, j1, j2 in ops:
        if tag != "equal":
            continue
        for k in range(i2 - i1):
            for a, b in slots(t.node[TAIL_TREVOR + i1 + k], e.node[TAIL_EDWIN + j1 + k]):
                if a in t_set and b in e_set:
                    pair(a, b, f"tail@{TAIL_TREVOR + i1 + k}")

    # 4) coverage: every meaningful edwin tensor must have a name
    missing = [n for n, a in einits.items()
               if (a.size >= 24 or a.ndim >= 2) and n not in edwin_map
               and not n.startswith(("nz_", "i8_"))]
    if missing:
        raise SystemExit(f"unmapped meaningful edwin tensors: {missing}")
    dupes = {}
    for k, v in edwin_map.items():
        dupes.setdefault(v, []).append(k)
    dupes = {v: k for v, k in dupes.items() if len(k) > 1}
    if dupes:
        raise SystemExit(f"duplicate semantic targets: {dupes}")
    if problems:
        raise SystemExit(f"derivation problems: {problems}")

    # 5) rewrite the placeholder in the map file
    text = args.map_file.read_text()
    lines = ["NAME_MAP_PHONON_EDWIN = {"]
    lines += [f'    "{k}": "{v}",' for k, v in sorted(edwin_map.items())]
    lines.append("}")
    import re
    new_text, count = re.subn(r"NAME_MAP_PHONON_EDWIN = \{[^}]*\}",
                              "\n".join(lines), text, flags=re.S)
    if count != 1:
        raise SystemExit("could not locate NAME_MAP_PHONON_EDWIN placeholder")
    args.map_file.write_text(new_text)
    print(f"wrote NAME_MAP_PHONON_EDWIN ({len(edwin_map)} entries) to {args.map_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())