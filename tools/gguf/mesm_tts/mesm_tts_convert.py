#!/usr/bin/env python3
"""Convert a mesm-tts (paradee-pack) ONNX export into an audio.cpp GGUF archive.

Pipeline: unpack the packed weights (tools/gguf/mesm_tts_unpack.py), rename every
weight tensor to its semantic name (NAME_MAP below; the anonymized source names are
recorded in the conversion manifest), write safetensors, and run the native converter.

The source must be one of the pinned *_noint8 exports: those carry the same weights as
plain fp32 without the in-graph int8 quantization, which is the math this port
implements (see docs/models/mesm_tts.md).

Usage:
  python3 tools/gguf/mesm_tts/mesm_tts_convert.py \
      --source /path/to/v2f_noint8.onnx --tokenizer /path/to/tokenizer.json \
      --output models/mesm-tts-GGUF/mesm-tts-v2f-f32.gguf \
      --converter build/debug/bin/audiocpp_gguf [--overwrite] [--type orig|f16|q8_0]

--tokenizer is required: its vocabulary is embedded as the mesm_runtime.json
sidecar the session needs to run the package.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mesm_tts_unpack import unpack_model  # noqa: E402
from mesm_tts_variant_maps import LITE_TO_V2F  # noqa: E402
from mesm_tts_v2g_map import NAME_MAP_V2G  # noqa: E402
from mesm_tts_phonon_map import NAME_MAP_PHONON, NAME_MAP_PHONON_EDWIN  # noqa: E402

# Pinned upstream revision of https://huggingface.co/mesmertech/mesm-tts (2026-12-22).
REVISION = "40a3b2aa25ac9f1eea64b7ecb1da39891590820e"
# This script lives one directory deeper than the tools/gguf/*.py converters,
# so the repository root is parents[3].
MODEL_SPEC = Path(__file__).resolve().parents[3] / "model_specs" / "mesm_tts.json"
SOURCES = {
    # name: (file in the repo, sha256)
    "v2f_noint8": ("onnx/heart/v2f_noint8.onnx",
                   "cebb3091a8e03042be56896be56c74f5f1731a5cb17f66b3092ed408ae6b0225"),
    "v2f_lite_noint8": ("onnx/heart/v2f_lite_noint8.onnx",
                        "1a80197348702930b95aa2cab8f38f5a4d43cea0449a766e58d5b59017ebe825"),
    "v2g_noint8": ("onnx/heart/v2g_noint8.onnx",
                   "067ba764ad9a35e05c6f11e70fca793d58edce221776a8a61dc18a3fd0723006"),
    # Phonon voices (per-voice distillations of gradium/phonon-31m-en). Unlike the
    # Heart exports there are no *_noint8 twins; the packed export is the reference
    # (the unpacker's clean graph is bit-for-bit identical to it under onnxruntime,
    # verified for all 9 voices, mesm-phonon-port-plan.md I0).
    "bryony": ("onnx/voices/bryony.onnx",
               "80c0f9e939e64220806622bf9c86d35330fde1dd72bbdb8e535094d94f57d1ab"),
    "edwin": ("onnx/voices/edwin.onnx",
              "4a6953592d78f0b23dda16c96a7f343d919bfc6cf84baa1cccf661b9bf25e234"),
    "everly": ("onnx/voices/everly.onnx",
               "5f3240766efd56333f4be0c3a52bddc8e9c3438d37707abf96ed5c8e770875ca"),
    "hadley": ("onnx/voices/hadley.onnx",
               "045069a58980ad74e141f6f61eb2a0611841dbba5a45a1fa7aac8eed17a4b2dc"),
    "hugh": ("onnx/voices/hugh.onnx",
             "36db3b18dcdfe1e5bf7e0bd4828a0d2e7cd80556e2b8cdd03ca3026434457232"),
    "maeve": ("onnx/voices/maeve.onnx",
              "c690e522715d142f37f99bec07e1dbe8b7a2f2197b15a55514ee66910f2eeeb1"),
    "miles": ("onnx/voices/miles.onnx",
              "ef9d59b43885b8806b100773fae52c086abc2d5afb59c4fcf3e93644856f22b6"),
    "trevor": ("onnx/voices/trevor.onnx",
               "ff8f8fba5fc1f2436e37d54c3cc7fe40499d35c5e3373dfe55e25168573cba1f"),
    "wren": ("onnx/voices/wren.onnx",
             "3b9485e8d546b437ede4c1b31d04879d0378e2167585647775e146ebf0522e93"),
}

# v2g is structurally distinct from v2f (different frame-expansion/upsample stage, no
# text-side LSTM, no trunk InstanceNorm), so it carries its own semantic name map rather
# than a name translation. Every other pinned export uses NAME_MAP above.
VARIANT_NAME_MAPS = {"v2g_noint8": NAME_MAP_V2G}
# The Phonon voices are yet another model (different duration head, content path,
# second WaveNet stack, 256/322 trunk, Gaussian-noise vocoder). The eight 160x4-head
# voices are byte-structurally identical and share NAME_MAP_PHONON; edwin (256x6
# head) anonymizes independently and carries its own derived map.
VARIANT_NAME_MAPS.update({name: NAME_MAP_PHONON
                          for name in SOURCES if name != "edwin" and name in
                          ("bryony", "everly", "hadley", "hugh", "maeve", "miles", "trevor", "wren")})
VARIANT_NAME_MAPS["edwin"] = NAME_MAP_PHONON_EDWIN

# Exports whose clean graph is structurally parallel to v2f (same node sequence,
# only widths differ). Their anonymized initializer names are translated to the
# v2f names NAME_MAP knows before mapping; see mesm_tts_variant_maps.py.
DERIVED_VARIANTS = {"v2f_lite_noint8": LITE_TO_V2F}

# Per-voice output post-processing from the upstream voices.json: gain_db applied
# before the soft-knee level rule, and the inter-sentence join coefficients. The
# join rule ships for completeness but the session defers it (no flow.mjs
# reference for the silence threshold); gain_db + level rule are applied.
PHONON_META = {
    "bryony": {"gain_db": 0.1, "gap_scale": 0.75, "lead_keep_s": 0.02},
    "edwin": {"gain_db": -1.8, "gap_scale": 0.92, "lead_keep_s": 0.02},
    "everly": {"gain_db": 1.7, "gap_scale": 0.741, "lead_keep_s": 0.02},
    "hadley": {"gain_db": 2.2, "gap_scale": 0.496, "lead_keep_s": 0.02},
    "hugh": {"gain_db": -1.8, "gap_scale": 0.898, "lead_keep_s": 0.02},
    "maeve": {"gain_db": 1.4, "gap_scale": 0.756, "lead_keep_s": 0.02},
    "miles": {"gain_db": 2.8, "gap_scale": 0.597, "lead_keep_s": 0.02},
    "trevor": {"gain_db": 1.2, "gap_scale": 0.905, "lead_keep_s": 0.02},
    "wren": {"gain_db": 1.4, "gap_scale": 0.787, "lead_keep_s": 0.02},
}

# Semantic names for every meaningful tensor of the Heart v2f_noint8 clean graph.
# Order within a segment follows graph order. Source names are per-export and are not
# stable across model files; the manifest records them.
NAME_MAP = {
    # ---- text side ------------------------------------------------------------------
    "9x": "ts.emb.weight",
    "9Q": "ts.pos_emb.weight",
    "9R": "ts.emb_norm.weight",
    "9S": "ts.emb_norm.bias",
    "gv": "ts.in_proj.weight",
    "9T": "ts.in_proj.bias",
    # shared across the 3 loop layers
    "gP": "ts.loop.qkv.weight",
    "9U": "ts.loop.qkv.bias",
    "9W": "ts.loop.attn_norm.weight",
    "9X": "ts.loop.attn_norm.bias",
    "h9": "ts.loop.attn_out.weight",
    "9V": "ts.loop.attn_out.bias",
    "a0": "ts.loop.ffn_norm.weight",
    "a1": "ts.loop.ffn_norm.bias",
    "ht": "ts.loop.ffn_up.weight",
    "9Y": "ts.loop.ffn_up.bias",
    "hN": "ts.loop.ffn_down.weight",
    "9Z": "ts.loop.ffn_down.bias",
    "iR": "ts.mlp.up.weight",
    "at": "ts.mlp.up.bias",
    "iX": "ts.mlp.down.weight",
    "au": "ts.mlp.down.bias",
    "hT": "ts.proj.weight",
    "a2": "ts.proj.bias",
    # WaveNet-ish duration stack (dilations 1, 2, 4, 1)
    "a3": "ts.wnet.0.dw.weight", "a4": "ts.wnet.0.dw.bias",
    "a5": "ts.wnet.0.norm.weight", "a6": "ts.wnet.0.norm.bias",
    "hZ": "ts.wnet.0.ffn_up.weight", "a7": "ts.wnet.0.ffn_up.bias",
    "i5": "ts.wnet.0.ffn_down.weight", "a8": "ts.wnet.0.ffn_down.bias",
    "a9": "ts.wnet.1.dw.weight", "aa": "ts.wnet.1.dw.bias",
    "ab": "ts.wnet.1.norm.weight", "ac": "ts.wnet.1.norm.bias",
    "ib": "ts.wnet.1.ffn_up.weight", "ad": "ts.wnet.1.ffn_up.bias",
    "ih": "ts.wnet.1.ffn_down.weight", "ae": "ts.wnet.1.ffn_down.bias",
    "af": "ts.wnet.2.dw.weight", "ag": "ts.wnet.2.dw.bias",
    "ah": "ts.wnet.2.norm.weight", "ai": "ts.wnet.2.norm.bias",
    "in": "ts.wnet.2.ffn_up.weight", "aj": "ts.wnet.2.ffn_up.bias",
    "it": "ts.wnet.2.ffn_down.weight", "ak": "ts.wnet.2.ffn_down.bias",
    "an": "ts.wnet.3.dw.weight", "ao": "ts.wnet.3.dw.bias",
    "al": "ts.wnet.3.norm.weight", "am": "ts.wnet.3.norm.bias",
    "iz": "ts.wnet.3.ffn_up.weight", "ar": "ts.wnet.3.ffn_up.bias",
    "iF": "ts.wnet.3.ffn_down.weight", "as": "ts.wnet.3.ffn_down.bias",
    "ap": "ts.wnet.out_norm.weight", "aq": "ts.wnet.out_norm.bias",
    "iL": "ts.dur.weight", "1": "ts.dur.bias",
    # ---- decoder: frame sources and 192ch trunk -------------------------------------
    "fr": "dec.src_conv.weight", "ff": "dec.src_conv.bias",
    "j3": "dec.lstm.w", "j8": "dec.lstm.r", "iY": "dec.lstm.b",
    "av": "dec.trunk.norm.weight", "aw": "dec.trunk.norm.bias",
    "aB": "dec.trunk.conv1.weight", "aC": "dec.trunk.conv1.bias",
    "aD": "dec.trunk.norm2.weight", "aE": "dec.trunk.norm2.bias",
    "aJ": "dec.trunk.conv2.weight", "aK": "dec.trunk.conv2.bias",
    # ---- decoder: 96ch upsample stage ------------------------------------------------
    "b5": "dec.up.skip.weight",
    "aL": "dec.up.pre_norm.weight", "aM": "dec.up.pre_norm.bias",
    "b6": "dec.up.deconv.weight", "b7": "dec.up.deconv.bias",
    "aR": "dec.up.conv_in.weight", "aS": "dec.up.conv_in.bias",
    "aT": "dec.up.res0.norm1.weight", "aU": "dec.up.res0.norm1.bias",
    "aZ": "dec.up.res0.conv1.weight", "b0": "dec.up.res0.conv1.bias",
    "b8": "dec.up.res0.norm2.weight", "b9": "dec.up.res0.norm2.bias",
    "be": "dec.up.res0.conv2.weight", "bf": "dec.up.res0.conv2.bias",
    "bg": "dec.up.res0.norm3.weight", "bh": "dec.up.res0.norm3.bias",
    "bm": "dec.up.res0.conv3.weight", "bn": "dec.up.res0.conv3.bias",
    # ---- decoder: scalar (F0-ish) heads off the 96ch stream ---------------------------
    "bp": "dec.scalar0.proj.weight", "3": "dec.scalar0.proj.bias",
    "fe": "dec.scalar0.down.weight", "d": "dec.scalar0.down.bias",
    "bo": "dec.scalar1.proj.weight", "2": "dec.scalar1.proj.bias",
    "fd": "dec.scalar1.down.weight", "c": "dec.scalar1.down.bias",
    # ---- decoder: main synthesis trunk -------------------------------------------------
    "bS": "dec.in_norm.weight", "bT": "dec.in_norm.bias",
    "ea": "dec.in_affine.scale", "kX": "dec.in_affine.bias",
    "ca": "dec.init.pw.weight",
    "bV": "dec.init.norm.weight", "bW": "dec.init.norm.bias",
    "eX": "dec.init_affine.scale", "bX": "dec.init_affine.bias",
    "bE": "dec.init.conv1.weight", "br": "dec.init.conv1.bias",
    "bR": "dec.init.conv2.weight", "bF": "dec.init.conv2.bias",
    # residual blocks 0..2: concat(194) -> pw 194->128, conv3 194->128, conv3 128->128
    "cT": "dec.blocks.0.pw.weight",
    "cC": "dec.blocks.0.norm.weight", "cD": "dec.blocks.0.norm.bias",
    "bU": "dec.blocks.0.affine.scale", "do": "dec.blocks.0.affine.bias",
    "co": "dec.blocks.0.conv1.weight", "cb": "dec.blocks.0.conv1.bias",
    "cF": "dec.blocks.0.norm2.weight", "cG": "dec.blocks.0.norm2.bias",
    "eS": "dec.blocks.0.affine2.scale", "eT": "dec.blocks.0.affine2.bias",
    "cB": "dec.blocks.0.conv2.weight", "cp": "dec.blocks.0.conv2.bias",
    "dD": "dec.blocks.1.pw.weight",
    "dl": "dec.blocks.1.norm.weight", "dm": "dec.blocks.1.norm.bias",
    "dn": "dec.blocks.1.affine.scale", "kW": "dec.blocks.1.affine.bias",
    "d7": "dec.blocks.1.conv1.weight", "cU": "dec.blocks.1.conv1.bias",
    "dp": "dec.blocks.1.norm2.weight", "dq": "dec.blocks.1.norm2.bias",
    "eb": "dec.blocks.1.affine2.scale", "kY": "dec.blocks.1.affine2.bias",
    "dk": "dec.blocks.1.conv2.weight", "d8": "dec.blocks.1.conv2.bias",
    "eo": "dec.blocks.2.pw.weight",
    "e5": "dec.blocks.2.norm.weight", "e6": "dec.blocks.2.norm.bias",
    "kZ": "dec.blocks.2.affine.scale", "eW": "dec.blocks.2.affine.bias",
    "dR": "dec.blocks.2.conv1.weight", "dE": "dec.blocks.2.conv1.bias",
    "e8": "dec.blocks.2.norm2.weight", "e9": "dec.blocks.2.norm2.bias",
    "bq": "dec.blocks.2.affine2.scale", "e7": "dec.blocks.2.affine2.bias",
    "e4": "dec.blocks.2.conv2.weight", "dS": "dec.blocks.2.conv2.bias",
    # 64ch narrowing + second upsample
    "fa": "dec.blocks.3.pw.weight",
    "eQ": "dec.blocks.3.norm.weight", "eR": "dec.blocks.3.norm.bias",
    "l0": "dec.blocks.3.affine.scale", "cE": "dec.blocks.3.affine.bias",
    "fc": "dec.blocks.3.deconv.weight", "fb": "dec.blocks.3.deconv.bias",
    "eC": "dec.blocks.3.conv1.weight", "ep": "dec.blocks.3.conv1.bias",
    "eU": "dec.blocks.3.norm2.weight", "eV": "dec.blocks.3.norm2.bias",
    "l1": "dec.blocks.3.affine2.scale", "kV": "dec.blocks.3.affine2.bias",
    "eP": "dec.blocks.3.conv2.weight", "eD": "dec.blocks.3.conv2.bias",
    # ---- source-filter head: ConvNeXt blocks at dim 160 --------------------------------
    "fD": "head.in_conv.weight", "fE": "head.in_conv.bias",
    "fF": "head.blocks.0.norm1.weight", "fG": "head.blocks.0.norm1.bias",
    "fI": "head.blocks.0.dw.weight", "fJ": "head.blocks.0.dw.bias",
    "fK": "head.blocks.0.norm2.weight", "fL": "head.blocks.0.norm2.bias",
    "jl": "head.blocks.0.pw1.weight", "fM": "head.blocks.0.pw1.bias",
    "jy": "head.blocks.0.pw2.weight", "fN": "head.blocks.0.pw2.bias",
    "fH": "head.blocks.0.gamma",
    "fP": "head.blocks.1.dw.weight", "fQ": "head.blocks.1.dw.bias",
    "fR": "head.blocks.1.norm1.weight", "fS": "head.blocks.1.norm1.bias",
    "jL": "head.blocks.1.pw1.weight", "fT": "head.blocks.1.pw1.bias",
    "jY": "head.blocks.1.pw2.weight", "fU": "head.blocks.1.pw2.bias",
    "fO": "head.blocks.1.gamma",
    "fW": "head.blocks.2.dw.weight", "fX": "head.blocks.2.dw.bias",
    "fY": "head.blocks.2.norm1.weight", "fZ": "head.blocks.2.norm1.bias",
    "kb": "head.blocks.2.pw1.weight", "g0": "head.blocks.2.pw1.bias",
    "ko": "head.blocks.2.pw2.weight", "g1": "head.blocks.2.pw2.bias",
    "fV": "head.blocks.2.gamma",
    "g3": "head.blocks.3.dw.weight", "g4": "head.blocks.3.dw.bias",
    "g5": "head.blocks.3.norm1.weight", "g6": "head.blocks.3.norm1.bias",
    "kB": "head.blocks.3.pw1.weight", "g7": "head.blocks.3.pw1.bias",
    "kO": "head.blocks.3.pw2.weight", "g8": "head.blocks.3.pw2.bias",
    "g2": "head.blocks.3.gamma",
    "g9": "head.norm.weight", "ga": "head.norm.bias",
    "kU": "head.out.weight", "gb": "head.out.bias",
    # ---- vocoder: band maps, analysis/synthesis DFT rows, windows, noise ---------------
    "lb": "voc.band76.weight", "ll": "voc.band75.weight",
    "8d": "voc.dft_re76_0.weight", "8m": "voc.dft_re76_1.weight",
    "8E": "voc.idft_re76_0.weight", "8v": "voc.idft_re76_1.weight",
    "8N": "voc.dft_im75_0.weight", "8W": "voc.dft_im75_1.weight",
    "9e": "voc.idft_im75_0.weight", "95": "voc.idft_im75_1.weight",
    "e": "voc.window0", "g": "voc.window1",
    "f": "voc.window2", "h": "voc.window3",
    "i": "voc.bin76_0", "j": "voc.bin76_1", "k": "voc.bin76_2", "lc": "voc.bin76_3",
    "l": "voc.bin75_0", "l2": "voc.bin75_1", "lm": "voc.bin75_2",
    "lq": "voc.harmonic_mask",
    "nz_rows_gen_": "voc.noise_table",
}
# Tensors kept under their (already meaningful) source names: the in-graph noise
# ladder constants and structural constants (shapes, pad/slice indices, GELU and
# clip scalars). The C++ port hard-codes the structural ones.
KEEP_PREFIXES = ("nz_", "i8_")

# Weight types the converter offers beyond the fp32 reference. All of them store
# the weights the session dequantizes back to f32 at load, so the session math
# (and its parity against the noint8 graphs) is unchanged; only storage differs.
WEIGHT_TYPES = ("orig", "f16", "q8_0")

# The voc.bin* band-bin tensors carry the sine-bank angular frequencies in
# rad/s: up to ~75400, past f16's finite maximum (65504). Converting them to
# f16 yields infinities that saturate the waveform, so every f16 package keeps
# the out-of-range ones f32 (measured per family: Heart needs two, Phonon's
# different band split puts four over the line).
F16_KEEP_F32 = ("voc.bin75_0", "voc.bin76_2")
PHONON_F16_KEEP_F32 = F16_KEEP_F32 + ("voc.bin76_0", "voc.bin75_4", "voc.bin75_8", "voc.bin75_9")
F16_MAX_ABS = 65504.0


def convert(source: Path, output: Path, converter: Path, overwrite: bool, tokenizer: Path | None = None,
            weight_type: str = "orig") -> None:
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    known = {name: sha for name, (_, sha) in SOURCES.items()}
    match = next((n for n, sha in known.items() if sha == digest), None)
    if match is None:
        raise ValueError(f"unsupported source {source}; expected one of the pinned exports: {known}")
    model = onnx.load_from_string(raw)
    clean, folded, skipped = unpack_model(model)
    if skipped:
        raise ValueError(f'unfoldable constant chains: {skipped}')
    tensors, entries = {}, []
    mapped = set()
    name_map = VARIANT_NAME_MAPS.get(match, NAME_MAP)
    translation = DERIVED_VARIANTS.get(match, {})
    for initializer in clean.graph.initializer:
        original = numpy_helper.to_array(initializer)
        raw_name = initializer.name
        name = translation.get(raw_name, raw_name)
        if name in name_map:
            target = name_map[name]
            mapped.add(name)
        elif name.startswith(KEEP_PREFIXES):
            target = name
        elif original.size >= 24 or original.ndim >= 2:
            raise ValueError(f"unmapped meaningful tensor: {name} {original.dtype} {tuple(original.shape)}")
        else:
            continue  # structural scalar/index constants are hard-coded in the port
        value = np.ascontiguousarray(original)
        if target in tensors:
            raise ValueError(f"duplicate target name: {target}")
        if not np.isfinite(value.astype(np.float64)).all():
            raise ValueError(f"non-finite tensor: {target}")
        tensors[target] = value
        entries.append({"source": raw_name, "name": target, "dtype": str(value.dtype),
                        "shape": list(value.shape),
                        "sha256": hashlib.sha256(value.tobytes()).hexdigest()})
    unused = set(name_map) - mapped
    if unused:
        raise ValueError(f"name map entries not present in the graph: {sorted(unused)}")
    if weight_type == "f16":
        # The f16 storage must stay finite; see F16_KEEP_F32 above. Check up
        # front so the failure names the tensors instead of shipping saturated
        # audio.
        f16_keep = PHONON_F16_KEEP_F32 if match in PHONON_META else F16_KEEP_F32
        for name, value in tensors.items():
            if name in f16_keep:
                continue
            extent = float(np.abs(value).max()) if value.size else 0.0
            if extent > F16_MAX_ABS:
                raise ValueError(
                    f"tensor {name} exceeds the f16 finite range ({extent} > {F16_MAX_ABS}); "
                    "add it to F16_KEEP_F32 or convert with --type q8_0/orig")
    manifest = {"format": "mesm-tts-onnx-archive-v1", "variant": match,
                "upstream_revision": REVISION, "source_sha256": digest, "tensors": entries}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mesm-", dir=output.parent) as temp:
        root = Path(temp)
        save_file(tensors, root / "model.safetensors")
        (root / "mesm_conversion.json").write_text(json.dumps(manifest, indent=2) + "\n")
        extra = ["--model-spec", str(MODEL_SPEC)]
        if tokenizer is not None:
            tok = json.loads(tokenizer.read_text(encoding="utf-8"))
            vocab = tok["model"]["vocab"]
            runtime = {"sample_rate": 24000, "max_ids": 512, "vocab": vocab}
            if match in PHONON_META:
                meta = PHONON_META[match]
                runtime["family"] = "phonon"
                runtime["gain_db"] = meta["gain_db"]
                runtime["join"] = {"gap_scale": meta["gap_scale"],
                                   "lead_keep_s": meta["lead_keep_s"]}
            (root / "mesm_runtime.json").write_text(json.dumps(runtime, ensure_ascii=False) + "\n", encoding="utf-8")
            extra += ["--sidecar", f"{root / 'mesm_runtime.json'}=mesm_runtime.json"]
        subprocess.run([str(converter.resolve()), "--input", str(root / "model.safetensors"),
                        "--root", str(root), "--family", "mesm_tts", "--type", weight_type,
                        *(arg for name in (PHONON_F16_KEEP_F32 if match in PHONON_META else F16_KEEP_F32)
                          if weight_type == "f16" for arg in ("--keep-type", f"{name}=f32")),
                        *extra, "--output", str(output),
                        "--sidecar", f"{root / 'mesm_conversion.json'}=mesm_conversion.json",
                        "--overwrite"], check=True)
    print(f"wrote {output} ({output.stat().st_size} bytes, {len(tensors)} tensors, {weight_type})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True,
                        help="the export's tokenizer.json; embedded as the runtime sidecar (vocabulary) "
                             "without which the runtime cannot load the package")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--converter", type=Path, required=True)
    parser.add_argument("--type", choices=WEIGHT_TYPES, default="orig",
                        help="weight storage type; orig is the fp32 reference, the others "
                             "dequantize back to f32 at load (session math unchanged)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    convert(args.source, args.output, args.converter, args.overwrite, args.tokenizer, args.type)


if __name__ == "__main__":
    main()