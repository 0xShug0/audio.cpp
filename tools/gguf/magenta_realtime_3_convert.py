#!/usr/bin/env python3
"""Convert official FP32 Magenta RealTime 3 weights to standalone native GGUF.

Uses the MR2 tensor layout and MusicCoCa exporter; no JAX, MLX, or BF16
intermediate. See docs/models/magenta_realtime_3.md for usage.
"""

import argparse
from fnmatch import fnmatchcase
import json
from pathlib import Path
import subprocess
import tempfile
import time

from safetensors import safe_open
from safetensors.numpy import save_file

from magenta_realtime_2_convert import checkpoint_tensors, musiccoca_tensors


# Authoritative definitions: magenta_rt/jax/model.py:MagentaRTA2A,
# config.py:XXL_SHALLOW_10, L_SHALLOW_TPU_OPTIMIZED_6, and token configs.
CONFIG = {
    "model_type": "magenta_realtime_3", "variant": "base",
    "sample_rate": 48000, "frame_rate": 25,
    "encoder_layers": 10, "encoder_dim": 3072, "encoder_heads": 24,
    "encoder_ffn_dim": 8192, "encoder_window": 50,
    "temporal_layers": 10, "temporal_dim": 3072, "temporal_heads": 24,
    "temporal_ffn_dim": 8192, "window": 50, "temporal_window": 50, "cross_window": 50,
    "condition_dim": 3072,
    "depth_layers": 6, "depth_dim": 1024, "depth_heads": 8,
    "depth_ffn_dim": 4096, "depth_window": 12,
    "head_dim": 128, "use_rope": True, "rope_theta": 10000,
    "num_attention_sink_embeddings": 0, "use_attention_sink_scalars": True,
    "depth_use_attention_sink_scalars": False, "attention_per_dim_scale": False,
    "attention_use_bias": False, "ffn_use_bias": True,
    "temporal_self_attention_dropout_prob": 0.999, "temporal_dropout_alpha": 0.9,
    "temporal_dropout_eval_weighting": True, "temporal_dropout_eval_renormalize": False,
    "ffn_gated": False, "ffn_activation": "gelu",
    "norm_type": "rms_normalization", "norm_policy": "primer_hybrid",
    "final_norm_type": "layer_normalization", "final_norm_epsilon": 1e-6,
    "soft_cap_logits": 30.0, "num_reserved_tokens": 6, "sos_id": 0,
    "codebook_size": 1024, "num_codebooks": 12, "vocab_size": 12294,
    "musiccoca_dim": 768, "musiccoca_codebooks": 12,
    "musiccoca_vocab_size": 1031, "input_audio_codebooks": 8,
    "input_channels": 24, "regular_channels": 12,
    "regular_vocab_sizes": [1031] * 8 + [14, 32, 27, 32],
    "regular_embedding_rows": 8448,
    "input_token_offset": 7, "cfg_token_offset": 6,
    "role_names": ["bass", "drums", "other", "bass+drums", "bass+other",
                   "drums+other", "bass+drums+other"],
    "musiccoca_guidance_min": -1.0, "musiccoca_guidance_step": 0.2,
    "audio_guidance_min": 0.0, "audio_guidance_step": 0.1,
    "role_guidance_min": -1.0, "role_guidance_step": 0.2,
}

# Embed the same complete contract used by the registered runtime and model manager.
PACKAGE = json.loads((Path(__file__).resolve().parents[2] / "model_specs" /
                           "magenta_realtime_3.json").read_text())

FP32_PATTERNS = ("codec.*", "*.bias", "*norm.weight", "*.encoder_ln.weight",
                 "*.final_ln.weight", "*.sink_scalars", "*.per_dim_scale")


def generator_tensors(path):
    # Check the original storage dtype before NumPy can coerce or reject it.
    with safe_open(path, framework="numpy") as source:
        for name in source.keys():
            dtype = source.get_slice(name).get_dtype()
            if dtype != "F32":
                raise ValueError(f"Expected original FP32 weights: {name} is {dtype}")
    weights = checkpoint_tensors(path)
    weights = {("encoder." + name.removeprefix("condition.transformer.")
                if name.startswith("condition.transformer.") else name): value
               for name, value in weights.items()}
    expected = {
        "token_embedding.weight": (12294, 3072),
        "condition.style.mulan_dequantizer.weight": (12372, 768),
        "condition.style.depth_input_adapter.weight": (3072, 768),
        "condition.controls.weight": (8448, 3072),
        "condition.encoder_ln.weight": (3072,),
        "condition.encoder_ln.bias": (3072,),
        "depth.depth_input_adapter.weight": (1024, 3072),
        "depth.final_ln.weight": (1024,), "depth.final_ln.bias": (1024,),
        "depth.to_logits.weight": (12294, 1024), "depth.to_logits.bias": (12294,),
    }
    for prefix, layers, dim, hidden in (("encoder", 10, 3072, 8192),
                                        ("temporal", 10, 3072, 8192),
                                        ("depth", 6, 1024, 4096)):
        for layer in range(layers):
            base = f"{prefix}.{layer}"
            for attention in (("self", "cross") if prefix == "temporal" else ("self",)):
                for projection in ("q", "k", "v", "o"):
                    expected[f"{base}.{attention}.{projection}.weight"] = (dim, dim)
                if prefix != "depth":
                    expected[f"{base}.{attention}.sink_scalars"] = (24,)
            for block in (("self", "cross", "ffn") if prefix == "temporal" else ("self", "ffn")):
                for norm in ("pre_norm", "post_norm"):
                    expected[f"{base}.{block}.{norm}.weight"] = (dim,)
            expected.update({f"{base}.ffn.up.weight": (hidden, dim),
                             f"{base}.ffn.up.bias": (hidden,),
                             f"{base}.ffn.down.weight": (dim, hidden),
                             f"{base}.ffn.down.bias": (dim,)})
    actual = {name for name in weights if not name.startswith("codec.")}
    if actual != expected.keys():
        raise ValueError(f"MR3 transformer tensor mismatch: missing={sorted(expected.keys() - actual)}, "
                         f"unexpected={sorted(actual - expected.keys())}")
    expected["codec.quantizer.weight"] = (12, 1024, 256)
    expected["codec.encoder.base_conv_first.weight"] = (32, 2, 7, 7)
    for name, shape in expected.items():
        if weights[name].shape != shape:
            raise ValueError(f"MR3 shape mismatch: {name}: {weights[name].shape} != {shape}")
    return weights


def convert(args):
    started = time.monotonic()
    checkpoint = args.source / "checkpoints/mrt3_base.safetensors"
    # Diagnose missing inputs before creating output or loading the large model.
    for path in [checkpoint, args.converter] + [
        args.source / "resources/musiccoca" / name for name in
        ("text_encoder.tflite", "mapper.tflite", "music_encoder.tflite",
         "audio_preprocessor.tflite", "pretrained_vector_quantizer.tflite", "spm.model")
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    targets = [output / f"magenta-rt3-base-{dtype}.gguf" for dtype in args.type]
    if not args.overwrite:
        for target in targets:
            if target.exists():
                raise FileExistsError(target)
    log = output / f"magenta-rt3-convert-{time.time_ns()}.log"
    with log.open("w") as saved_log:
        try:
            with tempfile.TemporaryDirectory(prefix="magenta-rt3-convert-", dir=output) as temporary:
                root = Path(temporary)
                (root / "config.json").write_text(json.dumps(CONFIG, indent=2) + "\n")
                (root / "model_spec.json").write_text(json.dumps(PACKAGE, indent=2) + "\n")
                weights = generator_tensors(checkpoint)
                sensitive = sorted(name for name in weights if any(
                    fnmatchcase(name, pattern) for pattern in FP32_PATTERNS))
                save_file(weights, root / "generator.safetensors")
                del weights
                save_file(musiccoca_tensors(args.source, root), root / "musiccoca.safetensors")
                for dtype, target in zip(args.type, targets):
                    command = [str(args.converter.resolve()),
                               "--input", f"generator={root / 'generator.safetensors'}",
                               "--input", f"musiccoca={root / 'musiccoca.safetensors'}",
                               "--root", str(root), "--model-spec", str(root / "model_spec.json"),
                               "--output", str(target), "--type", dtype, "--log",
                               "--keep-type", "musiccoca/*=f32"]
                    for name in sensitive:
                        command += ["--keep-type", f"generator/{name}=f32"]
                    if args.overwrite:
                        command.append("--overwrite")
                    saved_log.write(json.dumps({"command": command}) + "\n")
                    saved_log.flush()
                    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True) as process:
                        for line in process.stdout:
                            print(line, end="", flush=True)
                            saved_log.write(line)
                        if process.wait():
                            raise subprocess.CalledProcessError(process.returncode, command)
        except Exception as error:
            saved_log.write(f"{type(error).__name__}: {error}\n")
            raise
        finally:
            timing = json.dumps({"session.wall_ms": (time.monotonic() - started) * 1000})
            saved_log.write(timing + "\n")
            print(timing, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=Path("/media/leo/Share/models/magenta-realtime-3-source"))
    parser.add_argument("--output", type=Path,
                        default=Path("/media/leo/Share/models/audio.cpp-gguf/Magenta-RealTime-3-GGUF"))
    parser.add_argument("--type", choices=("orig", "f16", "q8_0"), nargs="+",
                        default=["f16", "q8_0"], help="orig preserves FP32; default emits F16 and Q8_0")
    parser.add_argument("--converter", type=Path, default=Path("build/debug/bin/audiocpp_gguf"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log", action="store_true", help="Logs are always enabled and saved")
    convert(parser.parse_args())
