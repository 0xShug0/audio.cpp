#!/usr/bin/env python3
"""Package the official GroovaMusic Producer checkpoint as a standalone audio.cpp GGUF."""

import argparse
import json
import subprocess
import tempfile
import re

import torch
from safetensors.torch import load_file, save_file
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--type", required=True, choices=("f16", "q8_0", "q4_k"))
    parser.add_argument("--audiocpp-gguf", type=Path, default=ROOT / "build/debug/bin/audiocpp_gguf")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()
    root = args.source.resolve()
    spec = ROOT / "model_specs/groovamusic.json"
    config = json.loads((root / "config.json").read_text())
    if config["model_type"] != "groovamusic":
        raise ValueError("Expected a GroovaMusic Producer checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(args.audiocpp_gguf), "--family", "groovamusic",
           "--model-spec", str(spec), "--type", args.type, "--output", str(args.output)]
    state = load_file(root / config["groova"]["weights"])
    # Fuse the projections along rows before quantization. The decoder and
    # gated feed-forward modules consume opposite gate/up orders.
    for key in list(state):
        if ".self_attn.q_proj." in key:
            parts = [state.pop(key.replace("q_proj", p)) for p in ("q_proj", "k_proj", "v_proj")]
            state[key.replace("q_proj", "qkv_proj")] = torch.cat(parts)
        elif key.endswith(".mlp.gate_proj.weight"):
            gate = state.pop(key)
            up = state.pop(key.replace("gate_proj", "up_proj"))
            pair = (up, gate) if key.startswith(("feat_encoder.", "feat_decoder.")) else (gate, up)
            state[key.replace("gate_proj", "gate_up_proj")] = torch.cat(pair)
    for resource in json.loads(spec.read_text())["sources"][0]["files"].values():
        path = resource.removeprefix("model:")
        cmd.extend(["--sidecar", f"{root / path}={path}"])
    # Upstream runs waveform synthesis in float32 independently of the LM dtype.
    cmd.extend(["--keep-type", "msvae/*=f32"])
    if args.log:
        cmd.append("--log")
    if args.overwrite:
        cmd.append("--overwrite")
    # Match the framework stereo BigVGAN binding. Fold PyTorch weight
    # normalization once during export rather than on every session load.
    decoder = {}
    for key, tensor in load_file(root / config["msvae"]["weights"]).items():
        name = re.sub(r"^decoder\.ups\.(\d+)\.0\.", r"decoder.ups.\1.", key)
        name = name.replace("decoder.activation_post.", "decoder.act_post.")
        decoder[name] = tensor.bfloat16().float()
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        # Use a stable GGUF name and exclude unrelated files from automatic sidecar discovery.
        stage = Path(tmp) / "GroovaMusic"
        stage.mkdir()
        cmd.extend(["--root", str(stage)])
        model = stage / "producer.safetensors"
        save_file(state, model)
        del state
        cmd.extend(["--input", f"groova={model}"])
        vae = stage / "decoder.safetensors"
        save_file(decoder, vae)
        cmd.extend(["--input", f"msvae={vae}", "--fold-weight-norm", "msvae/*"])
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
