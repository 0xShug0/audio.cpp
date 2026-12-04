#!/usr/bin/env python3
"""Package Libra-TTS revision a29b9e64155bffd08966f180502ca412cb358c92 as GGUF.

Requires Python 3 and a built audiocpp_gguf.
"""

import argparse
import json
from pathlib import Path
import subprocess


MODEL_SPEC = Path(__file__).resolve().parents[2] / "model_specs" / "libra_tts.json"
Q8_BLOCK_SIZE = 32


def q8_overrides(model: Path) -> list[str]:
    # Read just the header. The native converter streams the tensor payloads.
    with model.open("rb") as source:
        size = int.from_bytes(source.read(8), "little")
        if not 0 < size <= min(100_000_000, model.stat().st_size - 8):
            raise ValueError(f"{model} has an invalid Safetensors header. Fetch Git LFS weights if needed.")
        tensors = json.loads(source.read(size))

    rules = []
    for name, info in tensors.items():
        if name in {"__metadata__", "codec_emb.W"} or not name.endswith((".W", ".U", ".V")):
            continue
        shape = info["shape"]
        if len(shape) == 2 and shape[-1] % Q8_BLOCK_SIZE == 0:
            rules.extend(("--keep-type", f"model/{name}=q8_0"))
    return rules


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Libra-TTS checkpoint directory")
    parser.add_argument("--converter", type=Path, required=True, help="Path to audiocpp_gguf")
    parser.add_argument("--output", type=Path, required=True, help="Output GGUF file")
    parser.add_argument("--type", choices=("q8_0", "f16", "bf16"), default="q8_0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    converter = args.converter.resolve()
    if not converter.is_file():
        parser.error(f"converter not found: {converter}")
    model = checkpoint / "model.safetensors"
    codec = checkpoint / "codec.safetensors"
    for required in (model, codec, checkpoint / "config.json", checkpoint / "tokenizer.json"):
        if not required.is_file():
            parser.error(f"missing checkpoint file: {required}")

    command = [
        str(converter), "--model-spec", str(MODEL_SPEC), "--root", str(checkpoint),
        "--input", f"model={model}", "--input", f"codec={codec}",
        "--type", args.type, "--output", str(args.output),
        # The upstream codec uses F32 for the head and F16 for the body.
        "--keep-type", "codec/*=native",
    ]
    if args.type == "q8_0":
        command.extend(q8_overrides(model))
    if args.overwrite:
        command.append("--overwrite")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
