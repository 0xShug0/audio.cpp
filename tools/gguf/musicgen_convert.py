#!/usr/bin/env python3
"""Pack facebook/musicgen-small (LM + T5 encoder + EnCodec decoder) into one
self-contained spec-v1 GGUF for the `musicgen` family.

The Hugging Face checkpoint is a single safetensors file holding the MusicGen
language model (`decoder.*`, `enc_to_dec_proj.*`), the T5-base text encoder
(`text_encoder.*`) and the EnCodec 32 kHz codec (`audio_encoder.*`). This script
renames those tensors into the family's logical layout, packs self-attention
Q/K/V and cross-attention K/V, fuses EnCodec weight norm, keeps only the codec
decoder plus its RVQ codebooks, and lets `audiocpp_gguf` perform storage
conversion and embed the model spec.

Quantization recipes:
  f16    reference precision (codec stays F32)
  q8_0   LM and text-encoder matrices at Q8_0 (codec stays F32)
  q4_k   matrices at Q4_K, except codebook embeddings, output heads, packed
         cross-attention K/V and FFN down-projections at Q6_K, and text-encoder
         matrices at Q8_0 (the mixed recipe proven for MusicGen small)
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]


class ConversionError(ValueError):
    pass


def fuse_weight_norm(g, v):
    """PyTorch weight_norm(dim=0): g * v / ||v|| over all but the first axis."""
    if v.ndim < 2 or g.shape[0] != v.shape[0]:
        raise ConversionError("invalid weight_norm shapes")
    norms = torch.sqrt(torch.sum(v.double() * v.double(), dim=tuple(range(1, v.ndim)), keepdim=True))
    if bool(torch.any(norms == 0)):
        raise ConversionError("cannot fuse a zero-norm weight_v slice")
    return (g.double() * v.double() / norms).float().contiguous()


class Source:
    """Lazy safetensors reader that tracks consumed keys for strict checking."""

    def __init__(self, path):
        self.path = path
        self.handle = safe_open(str(path), framework="pt", device="cpu")
        self.keys = set(self.handle.keys())
        self.consumed = set()

    def get(self, name):
        if name not in self.keys:
            raise ConversionError(f"missing tensor: {name}")
        self.consumed.add(name)
        return self.handle.get_tensor(name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.handle.__exit__(*exc)
        return False


def conv_parts(source, prefix):
    """Fused (weight, bias) for a weight-normed HF EnCodec conv module."""
    weight = fuse_weight_norm(source.get(prefix + ".weight_g"), source.get(prefix + ".weight_v"))
    return weight, source.get(prefix + ".bias")


def build_staging(source_dir, staging):
    config = json.loads((source_dir / "config.json").read_text())
    decoder_cfg = config["decoder"]
    audio_cfg = config["audio_encoder"]
    if decoder_cfg.get("activation_function") != "gelu":
        raise ConversionError("unsupported decoder activation (expected gelu)")
    if audio_cfg.get("pad_mode") != "reflect" or audio_cfg.get("norm_type") != "weight_norm":
        raise ConversionError("unsupported EnCodec padding/norm (expected reflect + weight_norm)")
    if audio_cfg.get("use_causal_conv") or audio_cfg.get("use_conv_shortcut") or audio_cfg.get("normalize"):
        raise ConversionError("unsupported EnCodec variant (causal/shortcut/normalize)")
    layers = int(decoder_cfg["num_hidden_layers"])
    n_q = int(decoder_cfg["num_codebooks"])
    ratios = [int(r) for r in audio_cfg["upsampling_ratios"]]
    lstm_layers = int(audio_cfg["num_lstm_layers"])

    lm, text, codec = {}, {}, {}
    with Source(source_dir / "model.safetensors") as src:
        def put(store, name, hf_name):
            store[name] = src.get(hf_name).contiguous()

        for q in range(n_q):
            put(lm, f"emb.{q}.weight", f"decoder.model.decoder.embed_tokens.{q}.weight")
            put(lm, f"head.{q}.weight", f"decoder.lm_heads.{q}.weight")
        put(lm, "cond_proj.weight", "enc_to_dec_proj.weight")
        put(lm, "cond_proj.bias", "enc_to_dec_proj.bias")
        put(lm, "out_norm.weight", "decoder.model.decoder.layer_norm.weight")
        put(lm, "out_norm.bias", "decoder.model.decoder.layer_norm.bias")
        for i in range(layers):
            p = f"decoder.model.decoder.layers.{i}"
            d = f"layers.{i}"
            put(lm, f"{d}.norm1.weight", f"{p}.self_attn_layer_norm.weight")
            put(lm, f"{d}.norm1.bias", f"{p}.self_attn_layer_norm.bias")
            lm[f"{d}.self_qkv.weight"] = torch.cat([
                src.get(f"{p}.self_attn.q_proj.weight"),
                src.get(f"{p}.self_attn.k_proj.weight"),
                src.get(f"{p}.self_attn.v_proj.weight")]).contiguous()
            put(lm, f"{d}.self_out.weight", f"{p}.self_attn.out_proj.weight")
            put(lm, f"{d}.norm_cross.weight", f"{p}.encoder_attn_layer_norm.weight")
            put(lm, f"{d}.norm_cross.bias", f"{p}.encoder_attn_layer_norm.bias")
            put(lm, f"{d}.cross_q.weight", f"{p}.encoder_attn.q_proj.weight")
            lm[f"{d}.cross_kv.weight"] = torch.cat([
                src.get(f"{p}.encoder_attn.k_proj.weight"),
                src.get(f"{p}.encoder_attn.v_proj.weight")]).contiguous()
            put(lm, f"{d}.cross_out.weight", f"{p}.encoder_attn.out_proj.weight")
            put(lm, f"{d}.norm_ffn.weight", f"{p}.final_layer_norm.weight")
            put(lm, f"{d}.norm_ffn.bias", f"{p}.final_layer_norm.bias")
            put(lm, f"{d}.fc1.weight", f"{p}.fc1.weight")
            put(lm, f"{d}.fc2.weight", f"{p}.fc2.weight")

        for key in sorted(src.keys):
            if key.startswith("text_encoder.shared.weight") or key.startswith("text_encoder.encoder."):
                put(text, key[len("text_encoder."):], key)

        dec = "audio_encoder.decoder"
        weight, bias = conv_parts(src, f"{dec}.layers.0.conv")
        codec["in.weight"], codec["in.bias"] = weight, bias
        for layer in range(lstm_layers):
            p = f"{dec}.layers.1.lstm"
            put(codec, f"lstm.{layer}.weight_ih", f"{p}.weight_ih_l{layer}")
            put(codec, f"lstm.{layer}.weight_hh", f"{p}.weight_hh_l{layer}")
            put(codec, f"lstm.{layer}.bias_ih", f"{p}.bias_ih_l{layer}")
            put(codec, f"lstm.{layer}.bias_hh", f"{p}.bias_hh_l{layer}")
        # Decoder module walk: conv(0), LSTM(1), then per ratio (ELU, ConvTranspose1d,
        # residual block), ELU, output conv. Activations occupy a module slot without
        # owning parameters, so the indices step over them: 3/4, 6/7, 9/10, 12/13, out 15.
        if int(audio_cfg.get("num_residual_layers", 1)) != 1:
            raise ConversionError("unsupported EnCodec residual layer count (expected 1)")
        index = 1  # LSTM slot
        for stage, _ratio in enumerate(ratios):
            index += 1  # activation slot
            index += 1  # ConvTranspose1d upsample
            weight, bias = conv_parts(src, f"{dec}.layers.{index}.conv")
            codec[f"stage.{stage}.up.weight"], codec[f"stage.{stage}.up.bias"] = weight, bias
            index += 1  # residual block
            weight, bias = conv_parts(src, f"{dec}.layers.{index}.block.1.conv")
            codec[f"stage.{stage}.res.conv1.weight"], codec[f"stage.{stage}.res.conv1.bias"] = weight, bias
            weight, bias = conv_parts(src, f"{dec}.layers.{index}.block.3.conv")
            codec[f"stage.{stage}.res.conv2.weight"], codec[f"stage.{stage}.res.conv2.bias"] = weight, bias
        index += 2  # final activation slot, then the output conv
        weight, bias = conv_parts(src, f"{dec}.layers.{index}.conv")
        codec["out.weight"], codec["out.bias"] = weight, bias

        for q in range(n_q):
            put(codec, f"rvq.{q}.embed", f"audio_encoder.quantizer.layers.{q}.codebook.embed")

        # Strictness: everything under the used prefixes must be accounted for.
        # The EnCodec encoder half and the sinusoidal buffer are intentionally
        # dropped; RVQ EMA bookkeeping is training state, not weights.
        allowed_dropped = ("audio_encoder.encoder.", "decoder.model.decoder.embed_positions.weights")
        ema_tail = ("cluster_size", "embed_avg", "inited")
        unexpected = []
        for key in sorted(src.keys):
            if key in src.consumed or key.startswith(allowed_dropped):
                continue
            if key.startswith("audio_encoder.quantizer.") and key.rsplit(".", 1)[-1] in ema_tail:
                continue
            unexpected.append(key)
        if unexpected:
            raise ConversionError("unrecognized tensor(s): " + ", ".join(unexpected[:8]))

    paths = {}
    for namespace, store in (("lm", lm), ("text_encoder", text), ("codec", codec)):
        path = staging / f"{namespace}.safetensors"
        save_file(store, str(path))
        paths[namespace] = path
    shutil.copyfile(source_dir / "config.json", staging / "config.json")
    shutil.copyfile(source_dir / "spiece.model", staging / "spiece.model")
    return paths, {"lm": lm, "text_encoder": text, "codec": codec}


def keep_type_rules(args_type, stores):
    """Per-tensor storage overrides for audiocpp_gguf (exact logical names)."""
    rules = []
    for namespace, store in stores.items():
        for name in store:
            logical = f"{namespace}/{name}"
            if (namespace == "codec" or "norm" in name or "relative_attention_bias" in name
                    or name.endswith(".bias")):
                rules.append(f"{logical}=orig")
            elif args_type == "q4_k":
                sensitive = (
                    name.startswith("emb.") or name.startswith("head.")
                    or name.endswith(".cross_kv.weight") or name.endswith(".fc2.weight"))
                if namespace == "lm" and sensitive:
                    rules.append(f"{logical}=q6_k")
                elif namespace == "text_encoder" and name.endswith(".weight"):
                    rules.append(f"{logical}=q8_0")
    return rules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="facebook/musicgen-small snapshot directory "
                             "(model.safetensors, config.json, spiece.model)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--type", choices=["f16", "q8_0", "q4_k"], default="f16")
    parser.add_argument("--converter", type=Path, default=ROOT / "build/debug/bin/audiocpp_gguf")
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source_dir = args.source.resolve()
    for name in ("model.safetensors", "config.json", "spiece.model"):
        if not (source_dir / name).is_file():
            parser.error(f"source is missing {name}: {source_dir}")
    converter = args.converter.resolve()
    if not converter.exists() and Path(str(converter) + ".exe").exists():
        converter = Path(str(converter) + ".exe")

    try:
        with tempfile.TemporaryDirectory(prefix="musicgen-") as staging_name:
            staging = Path(staging_name)
            paths, stores = build_staging(source_dir, staging)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            command = [str(converter), "--root", str(staging), "--family", "musicgen",
                       "--model-spec", str(ROOT / "model_specs/musicgen.json"),
                       "--type", args.type,
                       "--input", f"lm={paths['lm']}",
                       "--input", f"text_encoder={paths['text_encoder']}",
                       "--input", f"codec={paths['codec']}"]
            for rule in keep_type_rules(args.type, stores):
                command += ["--keep-type", rule]
            command += ["--output", str(args.output.resolve())]
            if args.overwrite:
                command.append("--overwrite")
            if args.log:
                args.log.parent.mkdir(parents=True, exist_ok=True)
                with args.log.open("w") as log:
                    log.write("command=" + repr(command) + "\n")
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            else:
                subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        suffix = " (see --log)" if args.log else ""
        print(f"error: audiocpp_gguf exited with status {exc.returncode}{suffix}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: cannot run converter {converter}: {exc}", file=sys.stderr)
        return 1
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {args.output} ({args.type})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
