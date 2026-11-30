#!/usr/bin/env python3
"""Convert an official GigaAM v3, Multilingual, v4 or Multilingual-v2 ASR snapshot to GGUF."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path


VARIANTS = (
    "v3_ctc", "v3_rnnt", "v3_e2e_ctc", "v3_e2e_rnnt",
    "multilingual_ctc", "multilingual_large_ctc",
)


ZAPFORMER_STACK_KEYS = (
    "encoder_dim", "num_encoder_layers", "num_heads", "query_head_dim", "value_head_dim",
    "feedforward_multiple", "conv_params",
)


def zapformer_values(encoder, key, count=None):
    """The checkpoint's _zap_tuple: "a,b,c", a scalar or a list; a single value repeats `count` times."""
    if key not in encoder:
        raise ValueError(f"Zapformer encoder config has no {key}")
    value = encoder[key]
    if isinstance(value, str):
        values = [int(item) for item in value.split(",")]
    elif isinstance(value, int):
        values = [value]
    else:
        values = [int(item) for item in value]
    if count is not None and len(values) == 1:
        values *= count
    if count is not None and len(values) != count:
        raise ValueError(f"Zapformer encoder option {key} has {len(values)} values, expected {count}")
    return values


def normalize_zapformer_encoder(encoder):
    """Rewrite the per-stack encoder settings as integer arrays with one value per stack."""
    stacks = zapformer_values(encoder, "downsampling_factor")
    out = {
        "downsampling_factor": stacks,
        "frontend_channels": zapformer_values(encoder, "frontend_channels", 3),
    }
    for key in ZAPFORMER_STACK_KEYS:
        if key != "query_head_dim" or encoder.get(key) is not None:
            out[key] = zapformer_values(encoder, key, len(stacks))
    if "query_head_dim" not in out:
        out["query_head_dim"] = [d // h for d, h in zip(out["encoder_dim"], out["num_heads"])]
    encoder.update(out)


def convert_zapformer(args, cfg):
    """Convert dual-head RNN-T snapshots for GigaAM-v4 and Multilingual-v2.

    Stages tensors without running model code: drops the "model." prefix and the RoPE tables, stores scalars as [1],
    adds "<stack>.proj.weight_t" (the transposed OrthogonalLinear used by the stack bypass) and embeds the config, with
    the per-stack encoder settings as integer arrays, and both SentencePiece tokenizers.
    """
    import numpy as np
    from safetensors.numpy import load_file, save_file

    if not cfg.get("encoder", {}).get("_target_", "").endswith("ZapformerEncoder") or "heads" not in cfg:
        raise ValueError("Expected a GigaAM dual-head Zapformer ASR snapshot")
    for name, head in cfg["heads"].items():
        if not head["_target_"].endswith("RNNTHead"):
            raise ValueError(f"Only RNN-T heads are supported for now, got {head['_target_']} for {name}")
    normalize_zapformer_encoder(cfg["encoder"])

    state = load_file(str(args.source / "model.safetensors"))
    tensors = {}
    for name, value in state.items():
        name = name.removeprefix("model.")
        if ".rope_bank." in name:
            continue
        if value.ndim == 0:
            value = value.reshape(1)
        tensors[name] = np.ascontiguousarray(value)
    for name in list(tensors):
        if name.endswith(".proj.weight") and name.startswith("encoder.encoder.encoders."):
            tensors[name + "_t"] = np.ascontiguousarray(tensors[name].T)
    if args.type == "f32":
        tensors = {k: v.astype(np.float32) for k, v in tensors.items()}

    args.staging_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.staging_dir / "model.safetensors"))
    tokenizers = []
    for name, decoding in cfg["decodings"].items():
        file = Path(decoding["model_path"]).name
        decoding["model_path"] = file
        tokenizers.append(file)
        shutil.copyfile(args.source / file, args.staging_dir / file)
    (args.staging_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.converter.resolve()),
        "--input", str(args.staging_dir / "model.safetensors"),
        "--output", str(args.output), "--type", "orig" if args.type == "f32" else args.type,
        "--family", "gigaam_asr", "--model-spec", str(args.spec),
        "--root", str(args.staging_dir),
        "--sidecar", f"{args.staging_dir / 'config.json'}=config.json",
    ]
    if args.type in ("f16", "q8_0"):
        command += ["--keep-type", "preprocessor.*=f32", "--keep-type", "language_embedding.*=f32",
                    "--keep-type", "language_fusion.*=f32"]
        for name, tensor in tensors.items():
            if tensor.ndim == 1:
                command += ["--keep-type", f"{name}*=f32"]
    if args.type == "q8_0":
        # Quantize only the encoder matrices; the frontend convolutions, depthwise kernels and heads stay as stored.
        command += ["--keep-type", "encoder.encoder_embed.conv*=orig", "--keep-type", "*depthwise_conv*=orig",
                    "--keep-type", "heads.*=orig"]
    for file in tokenizers:
        command += ["--sidecar", f"{args.staging_dir / file}={file}"]
    if args.overwrite:
        command += ["--overwrite"]
    if args.command_out:
        args.command_out.write_text("\n".join(command) + "\n")
        print(f"Staged Zapformer {cfg.get('model_name')}: {len(tensors)} tensors; command in {args.command_out}")
        return
    subprocess.run(command, check=True)
    print(f"Converted Zapformer {cfg.get('model_name')}: {len(tensors)} tensors, storage={args.type}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local Hugging Face model snapshot")
    parser.add_argument("output", type=Path)
    parser.add_argument("--staging-dir", required=True, type=Path)
    parser.add_argument("--converter", type=Path, default=Path("build/debug/bin/audiocpp_gguf"))
    parser.add_argument("--spec", type=Path, default=Path("model_specs/gigaam_asr.json"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--type", choices=["orig", "f16", "f32", "q8_0"], default="orig",
                        help="Original precision, F16 weights with F32 frontend and normalization, "
                             "F32 or Q8_0 encoder matrices (Zapformer only)")
    parser.add_argument("--command-out", type=Path,
                        help="Zapformer only: stage, then write the audiocpp_gguf command (one argument per line) here")
    args = parser.parse_args()

    raw_config = json.loads((args.source / "config.json").read_text())["cfg"]
    if raw_config.get("encoder", {}).get("_target_", "").endswith("ZapformerEncoder"):
        convert_zapformer(args, raw_config)
        return
    if args.type not in ("orig", "f16"):
        raise ValueError("--type f32 and q8_0 require Zapformer checkpoints")
    config = raw_config["model"]["cfg"]
    variant = config["model_name"]
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported ASR variant: {variant}")
    import torch
    from safetensors.torch import save_file

    original = torch.load(args.source / "pytorch_model.bin", map_location="cpu", weights_only=True)
    state = {name.removeprefix("model."): value for name, value in original.items()}
    if not any(name.startswith("head.") for name in state):
        raise ValueError("Expected a fine-tuned ASR checkpoint, not an SSL encoder")
    uses_sentencepiece = bool(config["decoding"].get("model_path"))
    args.staging_dir.mkdir(parents=True, exist_ok=True)
    tensors = {name: value.detach().cpu().contiguous().clone() for name, value in state.items()}
    save_file(tensors, args.staging_dir / "model.safetensors")
    config["decoding"]["model_path"] = "tokenizer.model" if uses_sentencepiece else None
    (args.staging_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if uses_sentencepiece:
        shutil.copyfile(args.source / "tokenizer.model", args.staging_dir / "tokenizer.model")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.converter.resolve()),
        "--input", str(args.staging_dir / "model.safetensors"),
        "--output", str(args.output), "--type", args.type,
        "--family", "gigaam_asr", "--model-spec", str(args.spec),
        "--root", str(args.staging_dir),
        "--sidecar", f"{args.staging_dir / 'config.json'}=config.json",
    ]
    if args.type == "f16":
        command += ["--keep-type", "preprocessor.*=f32"]
        for name, tensor in tensors.items():
            if tensor.ndim == 1:
                command += ["--keep-type", f"{name}*=f32"]
    if uses_sentencepiece:
        command += ["--sidecar", f"{args.staging_dir / 'tokenizer.model'}=tokenizer.model"]
    if args.overwrite:
        command += ["--overwrite"]
    subprocess.run(command, check=True)
    print(f"Converted {variant}: {len(tensors)} tensors, storage={args.type}")


if __name__ == "__main__":
    main()
