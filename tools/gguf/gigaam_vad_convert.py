#!/usr/bin/env python3
"""Convert GigaAM's long-form VAD (vad.safetensors and vad_config.json from an ai-sage/GigaAM-v4 or
GigaAM-Multilingual-v2 snapshot) to a gigaam_vad GGUF. Tensors are stored as they are (F32)."""

import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local Hugging Face snapshot with vad.safetensors and vad_config.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--staging-dir", required=True, type=Path)
    parser.add_argument("--converter", type=Path, default=Path("build/debug/bin/audiocpp_gguf"))
    parser.add_argument("--spec", type=Path, default=Path("model_specs/gigaam_vad.json"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    from safetensors.numpy import load_file, save_file

    config = json.loads((args.source / "vad_config.json").read_text())
    if config.get("model_name") != "vad":
        raise ValueError("Expected GigaAM's vad_config.json (model_name vad)")
    tensors = load_file(str(args.source / "vad.safetensors"))
    args.staging_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.staging_dir / "model.safetensors"))
    (args.staging_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.converter.resolve()),
        "--input", str(args.staging_dir / "model.safetensors"),
        "--output", str(args.output), "--type", "orig",
        "--family", "gigaam_vad", "--model-spec", str(args.spec),
        "--root", str(args.staging_dir),
        "--sidecar", f"{args.staging_dir / 'config.json'}=config.json",
    ]
    if args.overwrite:
        command += ["--overwrite"]
    subprocess.run(command, check=True)
    print(f"Converted GigaAM VAD: {len(tensors)} tensors")


if __name__ == "__main__":
    main()
