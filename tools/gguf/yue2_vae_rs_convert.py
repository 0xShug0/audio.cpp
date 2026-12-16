#!/usr/bin/env python3
"""Convert YuE2-VAE-RS x3 or U1 + D256 into an audio.cpp F32 VAE package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[2]


def tensor_name(name: str) -> str:
    if name.startswith("encoder."):
        return name
    parts = name.split(".")
    if parts[0] in {"conv1", "snake1", "conv2"}:
        prefix = {"conv1": "decoder.layers.0", "snake1": "decoder.layers.7", "conv2": "decoder.layers.8"}[parts[0]]
        rest = parts[1:]
    elif parts[0] == "pre":
        prefix = f"decoder.pre.{parts[1]}.layers"
        rest = parts[2:]
    elif parts[0] == "blocks":
        prefix = f"decoder.layers.{int(parts[1]) + 1}.layers"
        if parts[2] == "units":
            prefix += f".{int(parts[3]) + 2}.layers"
            rest = parts[4:]
        else:
            rest = [str({"snake1": 0, "conv_t1": 1}[parts[2]]), *parts[3:]]
    else:
        raise ValueError(f"Unsupported YuE2-VAE-RS tensor: {name}")
    if parts[0] == "pre" or (parts[0] == "blocks" and parts[2] == "units"):
        rest[0] = str({"snake1": 0, "conv1": 1, "snake2": 2, "conv2": 3}[rest[0]])
    return (prefix + "." + ".".join(rest)).replace(
        ".parametrizations.weight.original0", ".weight_g").replace(
        ".parametrizations.weight.original1", ".weight_v")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Upstream x3 *-full.safetensors, including the Standard encoder.")
    parser.add_argument("--u1", type=Path, help="U1 upscaler for the 256 chain.")
    parser.add_argument("--d256", type=Path, help="D256 decoder for the 256 chain.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--audiocpp-gguf", type=Path, default=REPO_ROOT / "build/debug/bin/audiocpp_gguf")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if bool(args.u1) != bool(args.d256):
        parser.error("--u1 and --d256 must be supplied together")
    output = args.output.resolve()
    sidecar = output.parent / "sidecars/yue2-vae-config.json"
    if not args.overwrite:
        for path in (output, sidecar):
            if path.exists():
                raise FileExistsError(f"{path} already exists; use a separate output directory or --overwrite")

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(args.input, framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
        if metadata.get("variant") != "x3":
            raise ValueError("Expected YuE2-VAE-RS x3 or U1 + D256")
        if not any(name.startswith("encoder.") for name in source.keys()):
            raise ValueError("Use the *-full.safetensors checkpoint: audio.cpp also requires the Standard encoder")
    tensors = {}
    for path in [args.input, args.u1, args.d256]:
        if path is None:
            continue
        with safe_open(path, framework="pt", device="cpu") as source:
            for name in source.keys():
                if args.u1 and path == args.input and not name.startswith("encoder."):
                    continue
                key = "upscaler." + name if path == args.u1 else tensor_name(name)
                if key in tensors:
                    raise ValueError(f"YuE2-VAE-RS tensor name collision: {key}")
                tensor = source.get_tensor(name)
                if tensor.dtype != torch.float32:
                    raise ValueError(f"YuE2-VAE-RS requires F32 weights: {name} is {tensor.dtype}")
                tensors[key] = tensor

    config = {"sample_rate": 48000, "audio_channels": 2, "latent_dim": 64,
              "downsampling_ratio": 1920, "decode_core_frames": 750, "decode_halo_frames": 60,
              "decoder_pre_units": 3, "decoder_extra_units": 3,
              "decoder_output_padding": [0, 0, 0, 0, 1, 0], "decode_output_offset": 0}
    if args.u1:
        if tensors["upscaler.inp.weight"].shape != (384, 64, 3) or tensors["decoder.layers.0.weight_v"].shape != (2048, 128, 13):
            raise ValueError("Expected the U1 and D256 checkpoints")
        config.update(decoder_upscaler="u1", decode_halo_frames=64)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="yue2-vae-rs-") as temporary:
        root = Path(temporary)
        weights = root / "model.safetensors"
        save_file(tensors, weights, metadata=metadata)
        command = [str(args.audiocpp_gguf.resolve()), "--input", f"vae_weights={weights}",
                   "--output", str(output), "--root", str(root), "--family", "yue2",
                   "--model-spec", str(REPO_ROOT / "model_specs/yue2.json"),
                   "--type", "orig", "--fold-weight-norm", "vae_weights/*",
                   "--no-sidecars", "--allow-missing-model-spec", "--log"]
        if args.overwrite:
            command.append("--overwrite")
        subprocess.run(command, check=True)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
