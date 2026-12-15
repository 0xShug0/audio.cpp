#!/usr/bin/env python3
"""Package one Overtone checkpoint as a self-contained GGUF.

The released safetensors carry their architecture in a sibling JSON config
(overtone-base.json / overtone-small.json); the GGUF embeds it as config.json
beside the model spec.
"""

import argparse
import json
import logging
from pathlib import Path
import subprocess
import tempfile

SHAPE_KEYS = ("stem.weight", "down_low.weight", "down2.weight", "blocks.0.attn_f.qkv.weight")


def arch_of(config: dict) -> str:
    arch = config.get("arch", "base")
    if arch not in ("base", "small"):
        raise ValueError(f"Unsupported arch {arch!r}")
    return arch


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="overtone-base.safetensors or overtone-small.safetensors")
    parser.add_argument("--config", type=Path, required=True, help="the sibling overtone-base.json / overtone-small.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--type", choices=("f32", "f16"), default="f32")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--audiocpp-gguf", type=Path, default=root / "build/debug/bin/audiocpp_gguf")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    config = json.loads(args.config.read_text())
    arch = arch_of(config)
    if "base" in args.source.name and arch != "base":
        raise ValueError(f"{args.source.name} does not match the {arch} config")
    if "small" in args.source.name and arch != "small":
        raise ValueError(f"{args.source.name} does not match the {arch} config")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        (Path(scratch) / "config.json").write_text(json.dumps(config))
        command = [str(args.audiocpp_gguf.resolve()), "--input", f"weights={args.source.resolve()}",
                   "--output", str(args.output.resolve()), "--type", args.type, "--family", "overtone",
                   "--model-spec", str(root / "model_specs/overtone.json"), "--root", scratch]
        if args.overwrite:
            command.append("--overwrite")
        logging.info("command=%s", command)
        subprocess.run(command, check=True)
    logging.info("wrote %s from %s (%s)", args.output, args.source.name, arch)


if __name__ == "__main__":
    main()