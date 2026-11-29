#!/usr/bin/env python3
"""Convert FluidVoice Labs' Fluid Speech Pro for the fluid_speech family.

Fluid Speech Pro is NVIDIA Parakeet-TDT 0.6B v3 plus one residual block
(``encoder.fv_insert``, upstream class ``FrameCleaner``) between the encoder's
subsampling and its first Conformer layer:

    x + up(gelu(depthwise_conv1d(down(layer_norm(x)))))

The publisher's Transformers ``model.safetensors`` leaves that block out, so
this script reads the reference ``fluid-speech-pro.nemo`` and stages an
HF-layout package for the shared Parakeet loader:

    model.safetensors       encoder/decoder/joint tensors plus encoder.frame_cleaner.*
    config.json             the publisher's config.json, plus encoder_config
                            frame_cleaner_dim and frame_cleaner_kernel
    processor_config.json   copied from the publisher's snapshot
    tokenizer.json          copied, after checking it against the .nemo vocabulary
    provenance.json         source revision, hash, license and mode

The checkpoint is trained with ``xscaling: false``, while the Parakeet loader
always folds a sqrt(d_model) input scale into the subsampling projection. The
staged projection is divided by sqrt(d_model) (32, exact in floating point) to
cancel that fold, as the Phonon-2 conversion does, so the frame cleaner sees
NeMo's unscaled pre_encode output.

``--clean-mode`` folds the publisher's clean-mode adapter (edited text without
repeated or filler words) into the weights exactly as ``fluid_speech.load(...,
clean_mode=True)`` does: scale * B @ A added to every adapted encoder weight,
and the two adapter vectors added to the biases they meet.

This script never downloads anything. Point it at a local snapshot of the
pinned revision (the .nemo plus config.json, processor_config.json and
tokenizer.json):

    uv run --python 3.12 --with torch --with pyyaml --with safetensors --with numpy \\
      tools/gguf/fluid_speech_convert.py \\
        --checkpoint models/fluid-speech-pro-src/fluid-speech-pro.nemo \\
        --source-dir models/fluid-speech-pro-src \\
        --converter build/<preset>/bin/audiocpp_gguf \\
        --gguf-output models/Fluid-Speech-Pro-GGUF/fluid-speech-pro-q8_0.gguf \\
        --type q8_0
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any

SOURCE_REPO = "FluidVoice-Labs/fluid-speech-pro"
SOURCE_REVISION = "46027a3bffc5817ce8f9b29add0a062610134a90"
SOURCE_FILE = "fluid-speech-pro.nemo"
SOURCE_SHA256 = "f3e377b792ae5a52a3c071adb7eba5504306f2f4bdcf933ae9da2cbcab6f0449"
SOURCE_LICENSE = "CC-BY-4.0"
SOURCE_LICENSE_URL = "https://huggingface.co/FluidVoice-Labs/fluid-speech-pro/blob/main/LICENSE"
ATTRIBUTION_URL = "https://huggingface.co/FluidVoice-Labs/fluid-speech-pro/blob/main/NOTICE"

EXPECTED_LAYERS = 24
EXPECTED_HIDDEN = 1024
EXPECTED_VOCAB = 8192
CLEAN_MODE_PREFIX = "clean_mode."
BLOCK_PREFIX = "encoder.fv_insert."
BLOCK_TARGET = "encoder.frame_cleaner."
BLOCK_TENSORS = ("ln.weight", "ln.bias", "down.weight", "down.bias",
                 "mix.weight", "mix.bias", "up.weight", "up.bias")
ATTENTION_NAMES = [("linear_q", "q_proj"), ("linear_k", "k_proj"), ("linear_v", "v_proj"),
                   ("linear_out", "o_proj"), ("linear_pos", "relative_k_proj"),
                   ("pos_bias_u", "bias_u"), ("pos_bias_v", "bias_v")]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_nemo(checkpoint: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the NeMo YAML config and state dict of a .nemo archive."""
    import torch
    import yaml

    def member(archive: tarfile.TarFile, name: str) -> bytes:
        # NeMo writes these at the archive root; refuse an ambiguous archive
        # rather than read whichever copy comes first.
        matches = [m for m in archive.getmembers()
                   if m.isfile() and Path(m.name).name == name]
        if len(matches) != 1:
            raise SystemExit(f"{checkpoint} must contain exactly one {name}, found {len(matches)}")
        handle = archive.extractfile(matches[0])
        if handle is None:
            raise SystemExit(f"{checkpoint} has no readable {name}")
        return handle.read()

    with tarfile.open(checkpoint, mode="r:*") as archive:
        config = yaml.safe_load(member(archive, "model_config.yaml").decode("utf-8"))
        state = torch.load(io.BytesIO(member(archive, "model_weights.ckpt")),
                           map_location="cpu", weights_only=True)
    return config, state


def check_architecture(config: dict[str, Any]) -> dict[str, Any]:
    encoder = config["encoder"]
    spec = config.get("fluid_speech")
    problems = []
    if encoder.get("n_layers") != EXPECTED_LAYERS or encoder.get("d_model") != EXPECTED_HIDDEN:
        problems.append("not the 24-layer, 1024-wide Parakeet-TDT 0.6B encoder")
    if encoder.get("self_attention_model") != "rel_pos" or encoder.get("use_bias"):
        problems.append("encoder does not match the Parakeet FastConformer contract")
    if encoder.get("subsampling") != "dw_striding" or encoder.get("subsampling_factor") != 8:
        problems.append("unsupported subsampling")
    if encoder.get("xscaling", True):
        problems.append("expects xscaling: false (the block runs on the unscaled pre_encode output)")
    if not isinstance(spec, dict) or spec.get("insert") != "pre":
        problems.append("missing fluid_speech.insert=pre (the block between subsampling and layer 0)")
    pre = config["preprocessor"]
    if pre.get("normalize") != "per_feature" or pre.get("sample_rate") != 16000 or pre.get("features") != 128:
        problems.append("unsupported preprocessor")
    if problems:
        raise ValueError("; ".join(problems))
    return spec


def cancel_loader_input_scale(tensors: dict[str, Any], hidden: int) -> None:
    """Divide the subsampling projection by sqrt(hidden); the loader multiplies it back."""
    scale = math.sqrt(hidden)
    for suffix in ("weight", "bias"):
        key = f"encoder.subsampling.linear.{suffix}"
        tensors[key] = tensors[key] / scale


def fold_clean_mode(state: dict[str, Any], adapter: dict[str, Any], scale: float) -> None:
    """Fold the clean-mode adapter into the NeMo state dict, as fluid_speech.py does."""
    decoder_input = adapter.pop("decoder_input")
    joint_hidden = adapter.pop("joint_hidden")
    lstm = "decoder.prediction.dec_rnn.lstm"
    state[f"{lstm}.bias_ih_l0"] = state[f"{lstm}.bias_ih_l0"] + state[f"{lstm}.weight_ih_l0"] @ decoder_input
    state["joint.pred.bias"] = state["joint.pred.bias"] + joint_hidden
    names = sorted({key.rsplit(".", 1)[0] for key in adapter})
    if not names:
        raise ValueError("checkpoint has no clean-mode adapter")
    for name in names:
        key = f"encoder.{name}.weight"
        if key not in state:
            raise KeyError(f"clean mode adapts {key}, which the model does not have")
        delta = scale * (adapter[f"{name}.B"] @ adapter[f"{name}.A"])
        state[key] = state[key] + delta.view_as(state[key]).to(state[key].dtype)


def target_name(name: str) -> str | None:
    """NeMo state-dict name to the audio.cpp Parakeet name; None for tensors not used at inference."""
    if name.startswith("preprocessor.") or name.endswith(".num_batches_tracked"):
        return None
    if name.startswith(BLOCK_PREFIX):
        return BLOCK_TARGET + name[len(BLOCK_PREFIX):]
    if name.startswith("encoder.pre_encode.conv."):
        return name.replace("encoder.pre_encode.conv.", "encoder.subsampling.layers.")
    if name.startswith("encoder.pre_encode.out."):
        return name.replace("encoder.pre_encode.out.", "encoder.subsampling.linear.")
    if name.startswith("encoder.layers."):
        target = name
        for old, new in ATTENTION_NAMES:
            target = target.replace(".self_attn." + old, ".self_attn." + new)
        return target.replace(".conv.batch_norm.", ".conv.norm.")
    if name == "decoder.prediction.embed.weight":
        return "decoder.embedding.weight"
    if name.startswith("decoder.prediction.dec_rnn.lstm."):
        return name.replace("decoder.prediction.dec_rnn.lstm.", "decoder.lstm.")
    if name.startswith("joint.pred."):
        return name.replace("joint.pred.", "decoder.decoder_projector.")
    if name.startswith("joint.enc."):
        return name.replace("joint.enc.", "encoder_projector.")
    if name.startswith("joint.joint_net.2."):
        return name.replace("joint.joint_net.2.", "joint.head.")
    raise ValueError("unmapped inference tensor: " + name)


def check_tokenizer(config: dict[str, Any], tokenizer_json: Path) -> None:
    vocabulary = config["joint"]["vocabulary"]
    vocab = json.loads(tokenizer_json.read_text(encoding="utf-8"))["model"]["vocab"]
    ordered = [token for token, _ in sorted(vocab.items(), key=lambda item: item[1])]
    if len(vocabulary) != EXPECTED_VOCAB or ordered != [str(token) for token in vocabulary]:
        raise ValueError(f"{tokenizer_json} does not match the .nemo vocabulary")


def stage(checkpoint: Path, source_dir: Path, output: Path, clean_mode: bool, source_hash: str) -> None:
    import torch
    from safetensors.torch import save_file

    for name in ("config.json", "processor_config.json", "tokenizer.json"):
        if not (source_dir / name).exists():
            raise SystemExit(f"source snapshot is missing {name}: {source_dir}")
    if (output / "model.safetensors").exists():
        raise FileExistsError(f"staging already contains model.safetensors: {output}")

    config, state = read_nemo(checkpoint)
    spec = check_architecture(config)
    check_tokenizer(config, source_dir / "tokenizer.json")
    adapter = {key[len(CLEAN_MODE_PREFIX):]: state.pop(key)
               for key in [key for key in state if key.startswith(CLEAN_MODE_PREFIX)]}
    adapter_count = len(adapter)
    if clean_mode:
        clean = spec["clean_mode"]
        fold_clean_mode(state, adapter, float(clean["alpha"]) / int(clean["rank"]))

    dim, kernel = int(spec["insert_dim"]), int(spec["insert_kernel"])
    expected_block = {"ln.weight": [EXPECTED_HIDDEN], "ln.bias": [EXPECTED_HIDDEN],
                      "down.weight": [dim, EXPECTED_HIDDEN], "down.bias": [dim],
                      "mix.weight": [dim, 1, kernel], "mix.bias": [dim],
                      "up.weight": [EXPECTED_HIDDEN, dim], "up.bias": [EXPECTED_HIDDEN]}
    for suffix in BLOCK_TENSORS:
        tensor = state.get(BLOCK_PREFIX + suffix)
        if tensor is None or list(tensor.shape) != expected_block[suffix]:
            raise ValueError(f"{BLOCK_PREFIX}{suffix} missing or not shaped {expected_block[suffix]}")

    tensors: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        target = target_name(name)
        if target is None:
            continue
        if target in tensors:
            raise ValueError("duplicate mapped tensor: " + target)
        tensors[target] = tensor.detach().to(torch.float32).contiguous()
    if "joint.head.weight" not in tensors:
        raise KeyError("missing joint.joint_net.2 (joint head)")
    cancel_loader_input_scale(tensors, EXPECTED_HIDDEN)

    hf_config = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    if hf_config.get("model_type") != "parakeet_tdt" or hf_config.get("vocab_size") != EXPECTED_VOCAB + 1:
        raise ValueError("source config.json is not the Parakeet-TDT 8192+blank layout")
    encoder = hf_config["encoder_config"]
    encoder["frame_cleaner_dim"] = dim
    encoder["frame_cleaner_kernel"] = kernel
    hf_config["variant"] = "fluid_speech_pro_clean" if clean_mode else "fluid_speech_pro"

    # Claim the pinned revision only for the pinned file (--skip-hash-check).
    verified = source_hash == SOURCE_SHA256
    revision = SOURCE_REVISION if verified else None
    output.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output / "model.safetensors"), metadata={
        "format": "fluid-speech-pro-audiocpp-staging",
        "source_repo": SOURCE_REPO,
        "source_revision": revision or "unverified",
        "clean_mode": str(clean_mode).lower(),
    })
    (output / "config.json").write_text(json.dumps(hf_config, indent=2) + "\n", encoding="utf-8")
    for name in ("processor_config.json", "tokenizer.json"):
        shutil.copyfile(source_dir / name, output / name)
    (output / "provenance.json").write_text(json.dumps({
        "source_repo": SOURCE_REPO,
        "source_revision": revision,
        "source_revision_verified": verified,
        "source_file": SOURCE_FILE,
        "source_sha256": source_hash,
        "source_license": SOURCE_LICENSE,
        "source_license_url": SOURCE_LICENSE_URL,
        "attribution": ATTRIBUTION_URL,
        "clean_mode": clean_mode,
        "frame_cleaner": {"dim": dim, "kernel": kernel},
        "subsampling_projection_divided_by": math.sqrt(EXPECTED_HIDDEN),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"source tensors: {len(state) + adapter_count}  clean-mode adapter tensors: {adapter_count}"
          f"{' (folded)' if clean_mode else ' (dropped)'}")
    print(f"emitted tensors: {len(tensors)}")
    print(f"wrote staging package: {output}")


def package(args: argparse.Namespace, staging: Path) -> None:
    if args.converter is None:
        return
    converter = args.converter.resolve()
    if not converter.exists():
        raise SystemExit(f"audiocpp_gguf not found: {converter}")
    spec = Path(__file__).resolve().parents[2] / "model_specs" / "fluid_speech.json"
    output = args.gguf_output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(converter), "--input", str(staging / "model.safetensors"), "--root", str(staging),
               "--family", "fluid_speech", "--model-spec", str(spec), "--type", args.type,
               "--output", str(output), "--overwrite"]
    print("+", " ".join(command))
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="fluid-speech-pro.nemo")
    parser.add_argument("--source-dir", type=Path, default=None,
                        help="snapshot with config.json, processor_config.json and tokenizer.json "
                             "(default: the checkpoint's directory)")
    parser.add_argument("--clean-mode", action="store_true",
                        help="fold the clean-mode adapter (edited, non-verbatim text)")
    parser.add_argument("--output-dir", type=Path, default=None, help="keep the staging package here")
    parser.add_argument("--converter", type=Path, default=None, help="audiocpp_gguf executable")
    parser.add_argument("--gguf-output", type=Path, default=None, help="GGUF path (requires --converter)")
    parser.add_argument("--type", default="q8_0", choices=["orig", "f32", "f16", "bf16", "q8_0"])
    parser.add_argument("--skip-hash-check", action="store_true",
                        help="allow a checkpoint whose SHA-256 is not the pinned revision")
    args = parser.parse_args()

    if (args.gguf_output is None) != (args.converter is None):
        raise SystemExit("--converter and --gguf-output must be given together")
    if args.output_dir is None and args.converter is None:
        raise SystemExit("nothing to keep: give --output-dir, or --converter with --gguf-output")
    checkpoint = args.checkpoint.resolve()
    source_dir = (args.source_dir or checkpoint.parent).resolve()
    source_hash = sha256(checkpoint)
    if not args.skip_hash_check and source_hash != SOURCE_SHA256:
        raise SystemExit(f"checkpoint SHA-256 {source_hash} is not the pinned {SOURCE_SHA256}; "
                         "pass --skip-hash-check to override")

    if args.output_dir is not None:
        staging = args.output_dir.resolve()
        stage(checkpoint, source_dir, staging, args.clean_mode, source_hash)
        package(args, staging)
        return 0
    with tempfile.TemporaryDirectory(prefix="fluid-speech-convert-") as tmp:
        staging = Path(tmp) / "staging"
        stage(checkpoint, source_dir, staging, args.clean_mode, source_hash)
        package(args, staging)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
