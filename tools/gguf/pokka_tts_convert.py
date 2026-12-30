#!/usr/bin/env python3
"""Pack a Pokka TTS checkpoint (bgub/pokka) into one self-contained spec-v1
GGUF for the `pokka_tts` family.

Inputs are the upstream PyTorch release files, not the MLX-style Q8 bundles:
  --checkpoint  pokka-mini-pytorch/model.safetensors (or pokka-pytorch/)
  --vocos       pokka-vocos/ (pokka-vocos.safetensors + config.json)
  --frontend    a bundle directory with tokenizer-v5.json, frontend-pin.json,
                assets/*.json.gz and voices/ (pokka-mini-q8/ or pokka-q8/)

The script renames tensors into the family's logical layout, keeps only the
flow LM and the Vocos vocoder (the Mimi decoder is unused at inference and the
Mimi encoder is only needed for voice cloning, which this package does not
cover), stores the English built-in voices as tensors, decompresses the English
lexicons, and lets `audiocpp_gguf` perform storage conversion and embed the
model spec.

Storage recipes:
  f32    every tensor at its stored F32 precision (parity reference)
  f16    matmul weights at F16
  q8_0   backbone and flow-head matmul weights at Q8_0, Vocos linears at F16

In every recipe norms, biases, small vectors, voices and Vocos convolutions
stay F32, and the token embedding is F16, which is how upstream loads it.
"""

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[2]
ENGLISH_VOICE_PREFIX = "en-"


class ConversionError(ValueError):
    pass


class Source:
    """Lazy safetensors reader that tracks consumed keys for strict checking."""

    def __init__(self, path):
        self.path = path
        self.handle = safe_open(str(path), framework="np")
        self.keys = set(self.handle.keys())
        self.consumed = set()

    def get(self, name):
        if name not in self.keys:
            raise ConversionError(f"missing tensor: {name}")
        self.consumed.add(name)
        return np.ascontiguousarray(self.handle.get_tensor(name).astype(np.float32))

    def unconsumed(self, allowed_prefixes=()):
        return sorted(k for k in self.keys if k not in self.consumed and not k.startswith(allowed_prefixes))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def infer_arch(src):
    """Read the transformer shape from tensor shapes; reject variants this runtime does not implement."""
    embed = src.handle.get_slice("flow_lm.conditioner.embed.weight").get_shape()
    d_model = embed[1]
    layers = 0
    while f"flow_lm.transformer.layers.{layers}.norm1.weight" in src.keys:
        layers += 1
    head_dim = src.handle.get_slice("flow_lm.transformer.layers.0.self_attn.q_norm.weight").get_shape()[0]
    in_proj = src.handle.get_slice("flow_lm.transformer.layers.0.self_attn.in_proj.weight").get_shape()
    kv_dim = (in_proj[0] - 2 * d_model) // 2
    if in_proj[0] != 2 * d_model + 2 * kv_dim or d_model % head_dim or kv_dim % head_dim:
        raise ConversionError("expected a gated-attention in_proj of [Q | gate | K | V]")
    linear1 = src.handle.get_slice("flow_lm.transformer.layers.0.linear1.weight").get_shape()
    for name in ("norm1_post.weight", "norm2_post.weight", "self_attn.k_norm.weight"):
        if f"flow_lm.transformer.layers.0.{name}" not in src.keys:
            raise ConversionError(f"expected the four-norm, QK-norm transformer (missing layers.0.{name})")
    if layers < 2 or "flow_lm.transformer.layers.1.self_attn.v_res_logit" not in src.keys:
        raise ConversionError("expected value-residual attention on layers > 0")
    if "flow_lm.bos_before_voice" not in src.keys:
        raise ConversionError("expected a prefix-LM checkpoint with bos_before_voice")
    flow_depth = 0
    while f"flow_lm.flow_net.res_blocks.{flow_depth}.in_ln.weight" in src.keys:
        flow_depth += 1
    flow_dim = src.handle.get_slice("flow_lm.flow_net.input_proj.weight").get_shape()[0]
    latent_dim = src.handle.get_slice("flow_lm.input_linear.weight").get_shape()[1]
    return {
        "d_model": d_model,
        "num_layers": layers,
        "num_heads": d_model // head_dim,
        "num_kv_heads": kv_dim // head_dim,
        "head_dim": head_dim,
        "dim_feedforward": linear1[0] // 2,
        "vocab_rows": embed[0],
        "latent_dim": latent_dim,
        "flow_dim": flow_dim,
        "flow_depth": flow_depth,
        "rope_theta": 10000.0,
        "norm_eps": 1e-6,
        "flow_eps": 1e-6,
    }


def build_backbone(src, arch):
    out = {}

    def put(name, upstream, shape=None):
        value = src.get(upstream)
        out[name] = np.ascontiguousarray(value.reshape(shape) if shape else value)

    put("embed.weight", "flow_lm.conditioner.embed.weight")
    put("bos_before_voice", "flow_lm.bos_before_voice", (1, arch["d_model"]))
    put("bos_emb", "flow_lm.bos_emb")
    put("emb_mean", "flow_lm.emb_mean")
    put("emb_std", "flow_lm.emb_std")
    put("speaker_proj.weight", "flow_lm.speaker_proj_weight")
    put("input_linear.weight", "flow_lm.input_linear.weight")
    put("out_norm.weight", "flow_lm.out_norm.weight")
    put("out_eos.weight", "flow_lm.out_eos.weight")
    put("out_eos.bias", "flow_lm.out_eos.bias")
    for i in range(arch["num_layers"]):
        up = f"flow_lm.transformer.layers.{i}"
        dst = f"layers.{i}"
        for name in ("norm1", "norm1_post", "norm2", "norm2_post"):
            put(f"{dst}.{name}.weight", f"{up}.{name}.weight")
        put(f"{dst}.attn.in_proj.weight", f"{up}.self_attn.in_proj.weight")
        put(f"{dst}.attn.out_proj.weight", f"{up}.self_attn.out_proj.weight")
        put(f"{dst}.attn.q_norm.weight", f"{up}.self_attn.q_norm.weight")
        put(f"{dst}.attn.k_norm.weight", f"{up}.self_attn.k_norm.weight")
        if i > 0:
            put(f"{dst}.attn.v_res_logit", f"{up}.self_attn.v_res_logit", (arch["num_kv_heads"],))
        put(f"{dst}.ffn.linear1.weight", f"{up}.linear1.weight")
        put(f"{dst}.ffn.linear2.weight", f"{up}.linear2.weight")
    # The flow head keeps pocket-tts names under flow.*, as the framework
    # TimedConditionedFlowMLP binding expects.
    for key in sorted(src.keys):
        if key.startswith("flow_lm.flow_net."):
            put("flow." + key[len("flow_lm.flow_net."):], key)
    unexpected = src.unconsumed(allowed_prefixes=("mimi.",))
    if unexpected:
        raise ConversionError("unrecognized tensor(s): " + ", ".join(unexpected[:8]))
    return out


def build_vocos(vocos_dir):
    config = json.loads((vocos_dir / "config.json").read_text())
    if config.get("arch") != "causal_vocos":
        raise ConversionError("expected pokka-vocos with arch causal_vocos")
    cfg = config["config"]
    src = Source(vocos_dir / "pokka-vocos.safetensors")
    out = {}
    for key in sorted(src.keys):
        if not key.startswith("vocos."):
            raise ConversionError(f"unexpected Vocos tensor: {key}")
        out[key[len("vocos."):]] = src.get(key)
    blocks = sum(1 for k in out if k.endswith(".dwconv.conv.weight"))
    if blocks != cfg["num_layers"] or len(cfg["block_right_pads"]) != blocks:
        raise ConversionError("Vocos block count does not match its config")
    return out, cfg


def build_voices(frontend_dir):
    index = json.loads((frontend_dir / "voices" / "voices.json").read_text())
    voices, kept = {}, []
    for voice in index["voices"]:
        if not voice["id"].startswith(ENGLISH_VOICE_PREFIX):
            continue
        path = frontend_dir / "voices" / voice["preset_file"]
        with safe_open(str(path), framework="np") as handle:
            latents = handle.get_tensor("voice_latents").astype(np.float32)
        if latents.ndim != 2 or latents.shape[1] != 32 or latents.shape[0] != voice["voice_frames"]:
            raise ConversionError(f"unexpected voice latents for {voice['id']}: {latents.shape}")
        voices[voice["id"]] = np.ascontiguousarray(latents)
        kept.append({k: voice[k] for k in ("id", "name", "lang", "variety", "gender", "license", "source",
                                           "voice_frames")})
    if not kept:
        raise ConversionError("no English voices found")
    defaults = {k: v for k, v in index.get("default_by_variety", {}).items() if v in voices}
    return voices, {"voices": kept, "default": index["default_by_lang"]["en"], "default_by_variety": defaults}


def write_sidecars(staging, frontend_dir, arch, vocos_cfg, voices_index, variant, sources):
    pin = json.loads((frontend_dir / "frontend-pin.json").read_text())
    tokenizer = frontend_dir / "tokenizer-v5.json"
    if sha256(tokenizer) != pin["tokenizer_sha256"]:
        raise ConversionError("tokenizer-v5.json does not match frontend-pin.json")
    shutil.copyfile(tokenizer, staging / "tokenizer-v5.json")
    (staging / "assets").mkdir()
    for key in ("en_us", "en_gb"):
        packed = frontend_dir / "assets" / pin["asset_files"][key]
        if sha256(packed) != pin["asset_sha256"][key]:
            raise ConversionError(f"{packed.name} does not match frontend-pin.json")
        # The runtime has no gzip reader; the lexicon is stored decompressed.
        (staging / "assets" / f"{key}.json").write_bytes(gzip.decompress(packed.read_bytes()))
    shutil.copyfile(frontend_dir / "assets" / "LICENSES.md", staging / "assets" / "LICENSES.md")
    (staging / "voices").mkdir()
    (staging / "voices" / "voices.json").write_text(json.dumps(voices_index, indent=2, ensure_ascii=False) + "\n")
    shutil.copyfile(frontend_dir / "voices" / "ATTRIBUTION.md", staging / "voices" / "ATTRIBUTION.md")
    english = {k: v for k, v in pin["phonetic_token_ids"].items() if k.startswith("<en:")}
    config = {
        "model_type": "pokka",
        "variant": variant,
        "arch": arch,
        "vocos": vocos_cfg,
        "defaults": {
            "temperature": 0.25,
            "seed": 470,
            "eos_threshold": -4.0,
            "min_steps_before_eos": 6,
            "steps_after_eos": 2,
            "max_tokens_per_chunk": 280,
            "chunk_pause_seconds": 0.22,
            "paragraph_pause_seconds": 0.45,
        },
        "frontend": {
            "normalizer_version": pin["normalizer_version"],
            "lang_token_ids": {"en": pin["lang_token_ids"]["en"]},
            "variety_token_ids": {k: v for k, v in pin["variety_token_ids"].items() if k.startswith("en-")},
            "en_phonetic_token_ids": english,
        },
        "sources": sources,
    }
    (staging / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")


def keep_type_rules(args_type, stores):
    """Per-tensor storage overrides for audiocpp_gguf (exact logical names)."""
    rules = []
    for namespace, store in stores.items():
        for name, value in store.items():
            logical = f"{namespace}/{name}"
            if name == "embed.weight":
                rules.append(f"{logical}=f16")
            elif args_type == "f32":
                continue  # --type orig already keeps every other tensor at F32
            elif value.ndim < 2 or namespace == "voices" or value.ndim == 3:
                rules.append(f"{logical}=orig")
            elif name in ("bos_before_voice", "speaker_proj.weight", "input_linear.weight", "out_eos.weight"):
                rules.append(f"{logical}=orig")
            elif args_type == "q8_0" and namespace == "vocos":
                rules.append(f"{logical}=f16")
    return rules


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="pokka-*-pytorch/model.safetensors")
    parser.add_argument("--vocos", type=Path, required=True, help="pokka-vocos/ directory")
    parser.add_argument("--frontend", type=Path, required=True,
                        help="bundle directory with tokenizer-v5.json, frontend-pin.json, assets/ and voices/")
    parser.add_argument("--variant", choices=["pokka-mini", "pokka"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--type", choices=["f32", "f16", "q8_0"], default="f16")
    parser.add_argument("--source-revision", default="", help="recorded in config.json, e.g. the HF commit")
    parser.add_argument("--converter", type=Path, default=ROOT / "build/debug/bin/audiocpp_gguf")
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for path in (args.checkpoint, args.vocos / "pokka-vocos.safetensors", args.vocos / "config.json",
                 args.frontend / "tokenizer-v5.json", args.frontend / "frontend-pin.json",
                 args.frontend / "voices" / "voices.json"):
        if not path.is_file():
            parser.error(f"missing input file: {path}")
    converter = args.converter.resolve()
    if not converter.exists() and Path(str(converter) + ".exe").exists():
        converter = Path(str(converter) + ".exe")

    try:
        src = Source(args.checkpoint)
        arch = infer_arch(src)
        backbone = build_backbone(src, arch)
        vocos, vocos_cfg = build_vocos(args.vocos)
        voices, voices_index = build_voices(args.frontend)
        if vocos_cfg["in_dim"] != arch["latent_dim"]:
            raise ConversionError("Vocos input width does not match the flow LM latent width")
        sources = {
            "repository": "bgub/pokka",
            "revision": args.source_revision,
            "checkpoint_sha256": sha256(args.checkpoint),
            "vocos_sha256": sha256(args.vocos / "pokka-vocos.safetensors"),
        }
        stores = {"backbone": backbone, "vocos": vocos, "voices": voices}
        with tempfile.TemporaryDirectory(prefix="pokka-tts-") as staging_name:
            staging = Path(staging_name)
            root = staging / "root"
            root.mkdir()
            write_sidecars(root, args.frontend, arch, vocos_cfg, voices_index, args.variant, sources)
            paths = {}
            for namespace, store in stores.items():
                paths[namespace] = staging / f"{namespace}.safetensors"
                save_file(store, str(paths[namespace]))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            command = [str(converter), "--root", str(root), "--family", "pokka_tts",
                       "--model-spec", str(ROOT / "model_specs/pokka_tts.json"),
                       "--type", "orig" if args.type == "f32" else args.type]
            for namespace, path in paths.items():
                command += ["--input", f"{namespace}={path}"]
            for rule in keep_type_rules(args.type, stores):
                command += ["--keep-type", rule]
            command += ["--output", str(args.output.resolve())]
            if args.overwrite:
                command.append("--overwrite")
            if args.log:
                args.log.parent.mkdir(parents=True, exist_ok=True)
                with args.log.open("w") as log:
                    log.write("command=" + repr(command) + "\n")
                    log.flush()
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            else:
                subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        suffix = " (see --log)" if args.log else ""
        print(f"error: audiocpp_gguf exited with status {exc.returncode}{suffix}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {args.output} ({args.type})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
