"""Convert an official CPJKU Beat This! checkpoint to a standalone F32 GGUF."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[2]
CHECKPOINTS = {
    "6074be2c4d490c5f6101fcc374a1ec72ae93456e23bb6019783b849f5dc7d47b": "small0",
    "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331": "final0",
}


def convert(state):
    tensors = {
        key.removeprefix("model.").replace("_orig_mod.", ""): value.float().contiguous()
        for key, value in state.items()
        if not key.endswith(("num_batches_tracked", "rotary_embed.freqs"))
    }
    for prefix in ["frontend.stem.bn1d", "frontend.stem.bn2d"] + [
        f"frontend.blocks.{i}.norm" for i in range(3)
    ]:
        scale = tensors.pop(prefix + ".weight") / torch.sqrt(
            tensors.pop(prefix + ".running_var") + 1e-5
        )
        tensors[prefix + ".scale"] = scale
        tensors[prefix + ".bias"] -= scale * tensors.pop(prefix + ".running_mean")
    return tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--converter", type=Path, default=REPO / "build/bin/audiocpp_gguf"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest not in CHECKPOINTS:
        parser.error(
            f"expected official small0 or final0 checkpoint, got SHA-256 {digest}"
        )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = {"checkpoint": CHECKPOINTS[digest], "sha256": digest}
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
        weights = root / "model.safetensors"
        save_file(convert(checkpoint["state_dict"]), weights)
        command = [
            args.converter,
            "--input",
            weights,
            "--root",
            root,
            "--model-spec",
            REPO / "model_specs/beat_this.json",
            "--family",
            "beat_this",
            "--type",
            "native",
            "--output",
            args.output,
        ]
        if args.overwrite:
            command.append("--overwrite")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
