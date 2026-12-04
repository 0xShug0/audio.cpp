#!/usr/bin/env python3
"""Package the complete Qwen-Audio-3.1-Jev-Tiny checkpoint as a single GGUF.

The default ``orig`` type retains the checkpoint's native BF16 compute weights.
The model spec embeds configuration and tokenizer files; no AR output head is
added. The upstream model weights are CC BY-NC-SA 4.0.
"""

import argparse
import json
from pathlib import Path
import subprocess


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--type", choices=("orig", "bf16", "f16", "q8_0"), default="orig")
    parser.add_argument("--converter", type=Path, default=repo / "build/debug/bin/audiocpp_gguf")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") != "qwen_audio_jev" or config.get("variant") != "tiny":
        parser.error("expected the complete Qwen-Audio-Jev Tiny HF checkpoint")
    weights = source / "model.safetensors.index.json"
    if not weights.is_file():
        weights = source / "model.safetensors"
    if not weights.is_file():
        parser.error("source has no safetensors checkpoint or shard index")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(args.converter.resolve()), "--input", str(weights), "--root", str(source),
               "--family", "qwen_audio_jev", "--model-spec", str(repo / "model_specs/qwen_audio_jev.json"),
               "--type", args.type, "--output", str(args.output.resolve()), "--log"]
    if args.overwrite:
        command.append("--overwrite")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
