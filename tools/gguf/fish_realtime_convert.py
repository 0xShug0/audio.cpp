#!/usr/bin/env python3
"""Package Fish Realtime1-Mini ATD or Thinker with audio.cpp's CPU converter."""

import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


def thinker_weights(source, index, destination):
    """Split the fused SwiGLU projections into the banks used by the Fish backbone."""
    tensors = {}
    plan = []
    offset = 0
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"invalid shard name: {shard}")
        path = source / shard
        with path.open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            if size > min(100_000_000, path.stat().st_size - 8):
                raise ValueError(f"invalid header: {path}")
            header = json.loads(stream.read(size))
        for name, entry in header.items():
            if name == "__metadata__" or name.startswith("mtp."):
                continue
            if index.get(name) != shard:
                raise ValueError(f"incorrect shard for {name}")
            start, end = entry["data_offsets"]
            if not 0 <= start < end <= path.stat().st_size - size - 8:
                raise ValueError(f"invalid tensor range: {name}")
            shape = entry["shape"]
            names = [name]
            if name.endswith(".experts.gate_up_proj"):
                if shape != [256, 1024, 2048] or entry["dtype"] != "BF16":
                    raise ValueError(f"unexpected expert layout for {name}")
                shape = [256, 512, 2048]
                names = [name.removesuffix("gate_up_proj") + part + "_proj.weight" for part in ("gate", "up")]
            elif name.endswith(".experts.down_proj"):
                if shape != [256, 2048, 512] or entry["dtype"] != "BF16":
                    raise ValueError(f"unexpected expert layout for {name}")
                names = [name + ".weight"]
            if ".experts." in name and end - start != len(names) * 256 * 512 * 2048 * 2:
                raise ValueError(f"invalid expert tensor size for {name}")
            plan.append((path, 8 + size + start, end - start, len(names)))
            for key in names:
                if key in tensors:
                    raise ValueError(f"duplicate tensor: {key}")
                next_offset = offset + (end - start) // len(names)
                tensors[key] = dict(dtype=entry["dtype"], shape=shape, data_offsets=[offset, next_offset])
                offset = next_offset

    if len(plan) != sum(not key.startswith("mtp.") for key in index):
        raise ValueError("missing Thinker tensors")
    packed = json.dumps(tensors, separators=(",", ":")).encode()
    packed += b" " * (-len(packed) % 8)
    with destination.open("xb") as output:
        output.write(struct.pack("<Q", len(packed)))
        output.write(packed)
        for path, start, length, parts in plan:
            with path.open("rb") as stream:
                stream.seek(start)
                if parts == 2:
                    # The two halves alternate per expert, not per layer.
                    bank = stream.read(length)
                    if len(bank) != length:
                        raise ValueError(f"incomplete expert bank in {path}")
                    stride = length // 512
                    for part in range(2):
                        for expert in range(256):
                            begin = (2 * expert + part) * stride
                            output.write(memoryview(bank)[begin:begin + stride])
                    del bank
                else:
                    while length:
                        block = stream.read(min(length, 8 * 1024 * 1024))
                        if not block:
                            raise ValueError(f"incomplete tensor in {path}")
                        output.write(block)
                        length -= len(block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--converter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--type", choices=["orig", "q8_0"], default="q8_0")
    parser.add_argument("--expert-type", choices=["orig", "q8_0", "q4_k"])
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    converter = args.converter.resolve(strict=True)
    output = args.output.resolve()
    if output.suffix != ".gguf" or output.exists():
        parser.error("choose a new .gguf output path")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    atd = config["model_type"] == "fish_atd"
    if not atd and (config["model_type"] != "fish_omni" or config.get("audio_decoder_config") is not None):
        parser.error("expected a Realtime1-Mini ATD or Thinker checkpoint")
    if atd and args.expert_type:
        parser.error("ATD has no routed experts")
    family = "fish_atd" if atd else "fish_realtime"
    spec = Path(__file__).resolve().parents[2] / "model_specs" / (family + ".json")
    index = source / "model.safetensors.index.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fish-realtime-", dir=output.parent) as temp:
        sidecars = Path(temp) / "resources"
        sidecars.mkdir()
        extra = [] if atd else ["tokenizer.json", "tokenizer_config.json"]
        for name in ["config.json", "LICENSE", *extra]:
            shutil.copyfile(source / name, sidecars / name)
        notice = source / "NOTICE"
        attribution = (notice.read_text(encoding="utf-8") if notice.exists() else
                       "These Fish Audio Materials are licensed under the Fish Audio Community License, "
                       "Version 1.1. Copyright © 39 AI, INC. All Rights Reserved.")
        changes = f"Converted to audio.cpp GGUF with {args.type} backbone storage and FP16 convolutions and embeddings."
        if not atd:
            changes += f" Split the expert projections ({args.expert_type or args.type}) and omitted the MTP head."
        (sidecars / "NOTICE").write_text(f"{attribution}\n\n{changes}\n", encoding="utf-8")
        prefix = "" if atd else "model_weights/"
        command = [str(converter), "--family", family, "--model-spec", str(spec), "--root", str(sidecars),
                   "--output", str(output), "--type", args.type,
                   "--keep-type", prefix + "audio_encoder.conv2d*=f16",
                   "--keep-type", prefix + "audio_encoder.*=orig",
                   "--keep-type", prefix + "model.language_model.embed_tokens.weight=f16"]
        if atd:
            command.extend(["--input", str(index)])
        else:
            weights = Path(temp) / "thinker.safetensors"
            thinker_weights(source, json.loads(index.read_text(encoding="utf-8"))["weight_map"], weights)
            command.extend(["--input", f"model_weights={weights}"])
            for i in range(config["text_config"]["num_hidden_layers"]):
                mlp = f"model_weights/model.language_model.layers.{i}.mlp."
                command.extend(["--keep-type", mlp + "gate.weight=orig",
                                "--keep-type", mlp + "shared_expert_gate.weight=orig",
                                "--keep-type", mlp + "experts.*=" + (args.expert_type or args.type)])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
