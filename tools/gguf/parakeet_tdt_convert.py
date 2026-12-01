#!/usr/bin/env python3
"""Package stock Parakeet-TDT v3 with opt-in config-driven subsampling scaling.

Download nvidia/parakeet-tdt-0.6b-v3 at SOURCE_REVISION, then run:

    python tools/gguf/parakeet_tdt_convert.py \
        --source models/parakeet-tdt-0.6b-v3 \
        --converter build/debug/bin/audiocpp_gguf \
        --output models/Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-q8_0.gguf \
        --type q8_0

Only the embedded config is marked. The source and projection values are not
modified. The native converter handles quantization, package specs and sidecars.
Requires a loader supporting encoder_config.subsampling_scale_mode; older builds
ignore the marker and retain legacy scaling. This is not a fine-tune converter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

SOURCE_REVISION = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
SOURCE_SHA256 = "3a2026366188c8c68598edbbff92f8d11590a08e0ae2e6775544e7b07d6a5e11"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="unmodified stock Hugging Face snapshot")
    parser.add_argument("--converter", type=Path, required=True, help="audiocpp_gguf executable")
    parser.add_argument("--output", type=Path, required=True, help="GGUF destination; must not already exist")
    parser.add_argument("--type", choices=("f16", "q8_0"), default="q8_0")
    parser.add_argument("--model-spec", type=Path,
                        default=Path(__file__).resolve().parents[2] / "model_specs/parakeet_tdt.json")
    args = parser.parse_args()
    source = args.source.resolve()
    weights = source / "model.safetensors"
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    encoder = config["encoder_config"]
    if config.get("model_type") != "parakeet_tdt" or encoder.get("scale_input") is not False:
        raise ValueError("expected stock Parakeet-TDT v3 config with scale_input=false")
    # Prepared derivatives can have the same upstream config, but transformed
    # weights. Mark only the pinned, unmodified stock checkpoint.
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SOURCE_SHA256:
        raise ValueError(f"checkpoint is not stock Parakeet v3 at {SOURCE_REVISION}; do not mark prepared variants")
    encoder["subsampling_scale_mode"] = "config"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="parakeet-tdt-config-") as temporary:
        marked = Path(temporary) / "config.json"
        marked.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        subprocess.run([
            str(args.converter.resolve()), "--input", str(weights), "--root", str(source),
            "--sidecar", f"{marked}=config.json", "--family", "parakeet_tdt",
            "--model-spec", str(args.model_spec.resolve()), "--output", str(args.output.resolve()),
            "--type", args.type, "--log",
        ], check=True)


if __name__ == "__main__":
    main()
