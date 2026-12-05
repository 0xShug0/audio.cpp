#!/usr/bin/env python3
"""Build an audio.cpp Haru package using the native CPU GGUF converter."""

import argparse
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile


DENSE_MATRIX = re.compile(
    r"lm\.layers\.\d+\.(?:mlp\.(?:gate_proj|up_proj|down_proj)|"
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj))\.weight\Z"
)
SIDE_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")


def header(path):
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        if header_size > min(path.stat().st_size - 8, 100_000_000):
            raise ValueError(f"invalid Safetensors header length in {path.name}")
        return json.loads(stream.read(header_size)), 8 + header_size


def dense_plan(source, config, sidecars, profile):
    weights = source / "model.safetensors"
    tensors, base = header(weights)
    embedding = tensors["lm.embed_tokens.weight"]
    tokens, width = embedding["shape"]
    ids = [config["pad_token_id"], config["eop_token_id"]]
    if embedding["dtype"] != "BF16" or min(ids) < 0 or max(ids) >= tokens or ids[0] == ids[1]:
        raise ValueError("expected official Haru-4B BF16 embeddings and distinct PAD/EOP rows")
    if config["lm"]["tie_word_embeddings"] is not True or tokens != config["lm"]["vocab_size"]:
        raise ValueError("Haru-4B tied output or vocabulary mismatch")

    # Haru computes PAD/EOP logits from unquantized rows even with a quantized head.
    silent = bytearray()
    with weights.open("rb") as stream:
        for token in ids:
            stream.seek(base + embedding["data_offsets"][0] + token * width * 2)
            raw = stream.read(width * 2)
            if len(raw) != width * 2:
                raise ValueError("incomplete BF16 embedding row")
            for (bits,) in struct.iter_unpack("<H", raw):
                silent.extend(struct.pack("<I", bits << 16))
    selected = {
        key: profile for key, entry in tensors.items()
        if key != "__metadata__" and DENSE_MATRIX.fullmatch(key) and len(entry["shape"]) == 2
    }
    if not selected:
        raise ValueError("no Haru dense backbone matrices matched")
    selected["lm.embed_tokens.weight"] = "q8_0"
    outputs = {"output_silent": {"dtype": "F32", "shape": [len(ids), width],
                                 "data_offsets": [0, len(silent)]}}
    packed = json.dumps(outputs, separators=(",", ":")).encode()
    packed += b" " * (-len(packed) % 8)
    silent_path = sidecars / "output_silent.safetensors"
    with silent_path.open("xb") as stream:
        stream.write(struct.pack("<Q", len(packed)))
        stream.write(packed)
        stream.write(silent)
    options = []
    for key, quant in sorted(selected.items()):
        options.extend(("--keep-type", f"{key}={quant}"))
    return [weights, silent_path], options, {"backbone_layout": "hf-haru", "quantized_tensors": selected,
                                             "silent_logit_token_ids": ids}


def iq_plan(source, config, sidecars):
    from gguf import GGUFReader

    if config["lm"]["model_type"] != "qwen3_5_moe_text":
        raise ValueError("expected the official Haru-122B GGUF configuration")
    if config["router_bias"]["applies_to"] != "expert selection only":
        raise ValueError("unsupported Haru router bias contract")
    tag = "IQ2_S-IQ4_XS"
    directory = source / tag
    stem = f"Haru-122B-A10B-Preview-{tag}"
    shards = [directory / f"{stem}-{index:05d}-of-00002.gguf" for index in (1, 2)]
    readers = [GGUFReader(path) for path in shards]
    for index, reader in enumerate(readers):
        architecture = reader.get_field("general.architecture")
        if ((index == 0 and architecture is None) or
                (architecture is not None and architecture.contents() != "qwen35moe")):
            raise ValueError("expected a qwen35moe language model shard")
        if int(reader.get_field("split.no").contents()) != index:
            raise ValueError("GGUF split order mismatch")
        if int(reader.get_field("split.count").contents()) != len(readers):
            raise ValueError("GGUF split count mismatch")
    tensors = [tensor for reader in readers for tensor in reader.tensors]
    names = [tensor.name for tensor in tensors]
    count = int(readers[0].get_field("split.tensors.count").contents())
    if (len(names) != count or len(names) != len(set(names)) or
            not any(name.endswith(".exp_probs_b.bias") for name in names)):
        raise ValueError("duplicate backbone tensors or missing expert selection biases")
    fields = readers[0].fields
    metadata = {key: field.contents() for key, field in fields.items() if key.startswith("qwen35moe.")}
    (sidecars / "backbone-gguf.json").write_text(
        json.dumps(metadata, indent=2, default=lambda value: value.tolist()), encoding="utf-8")
    # An external GGUF can declare trailing GGML dimensions of one. The
    # native reader collapses those axes, so retain the declared shape for
    # the adapter that binds the original backbone.
    source_shapes = {
        tensor.name: [int(dim) for dim in reversed(tensor.shape)]
        for tensor in tensors if len(tensor.shape) > 1 and int(tensor.shape[-1]) == 1
    }
    return [*shards, directory / f"{stem}-audio.safetensors", source / "codec.safetensors"], [], {
        "backbone_layout": "llama.cpp-qwen35moe", "backbone_prefix": "backbone",
        "source_shapes_with_singleton_axes": source_shapes,
        "preserve_original_tensor_storage": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--converter", type=Path, required=True)
    parser.add_argument("--model-spec", type=Path,
                        default=Path(__file__).resolve().parents[3] / "model_specs" / "haru.json")
    parser.add_argument("--profile", choices=("q8_0", "q4_k", "qat-iq"), required=True)
    parser.add_argument("--source-revision", help="source commit if revision.txt is not staged")
    parser.add_argument("--haru-license", type=Path, help="Haru Apache-2.0 license if absent from the snapshot")
    parser.add_argument("--codec-license", type=Path, help="VibeVoice MIT license if absent from the snapshot")
    parser.add_argument("--notices", type=Path, help="Haru third-party notices if supplied separately")
    options = parser.parse_args()
    source = options.source.resolve()
    output = options.output.resolve()
    if output.suffix != ".gguf" or output.exists():
        parser.error("choose a new .gguf output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    spec = options.model_spec.resolve(strict=True)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if (config["model_type"], config["sample_rate"], config["frame_samples"], config["head"]["num_steps"]) != (
        "haru", 24000, 3200, 1
    ):
        raise ValueError("unsupported Haru frame or head configuration")
    dense = options.profile in ("q8_0", "q4_k")
    revision = options.source_revision or (source / "revision.txt").read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("provide the full source checkpoint commit")
    with tempfile.TemporaryDirectory(prefix="haru-sidecars-", dir=output.parent) as work:
        sidecars = Path(work) / ("Haru-4B" if dense else "Haru-122B-A10B-Preview")
        sidecars.mkdir()
        for name in SIDE_FILES:
            shutil.copyfile(source / name, sidecars / name)
        for name, override in (("LICENSE", options.haru_license), ("LICENSE-MIT", options.codec_license)):
            license_path = override or source / name
            if not license_path.is_file():
                parser.error(f"missing {name}; see the Haru package guide for the upstream license")
            shutil.copyfile(license_path, sidecars / name)
        notices = options.notices or source / "THIRD_PARTY_NOTICES.md"
        if notices.is_file():
            shutil.copyfile(notices, sidecars / "THIRD_PARTY_NOTICES.md")
        elif options.notices:
            parser.error(f"notices file does not exist: {notices}")
        if dense:
            inputs, overrides, layout = dense_plan(source, config, sidecars, options.profile)
        else:
            inputs, overrides, layout = iq_plan(source, config, sidecars)
        layout.update(layout_version=1, model_family="haru", profile=options.profile, source_revision=revision)
        (sidecars / "haru-package.json").write_text(json.dumps(layout, indent=2), encoding="utf-8")
        # The component files can share a namespace. Assemble them first,
        # then apply the regular v1 package contract to the single archive.
        archive = Path(work) / "assembled.gguf"
        converter = str(options.converter.resolve())
        command = [converter, "--output", str(archive), "--type", "orig",
                   "--root", str(sidecars), "--family", "haru", "--allow-missing-model-spec"]
        for index, path in enumerate(inputs):
            # Both backbone files share a namespace, keyed by globally unique tensor names.
            name = f"backbone={path}" if not dense and index < 2 else str(path)
            command.extend(("--input", name))
        subprocess.run(command + overrides, check=True)
        subprocess.run([converter, "--input", str(archive), "--output", str(output), "--type", "orig",
                        "--family", "haru", "--model-spec", str(spec)], check=True)


if __name__ == "__main__":
    main()
