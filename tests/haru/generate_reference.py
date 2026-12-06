"""Generate CPU reference vectors from Haru's official head or audio projectors."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch


def speech_head_name(name):
    name = name.removesuffix(".weight")
    if name.startswith("head.layers."):
        name = name.replace("head.layers.", "head.blk.", 1)
        name = name.replace(".ffn.gate_proj", ".ffn_gate")
        name = name.replace(".ffn.up_proj", ".ffn_up")
        name = name.replace(".ffn.down_proj", ".ffn_down")
    return name


def load_checkpoint_tensors(checkpoint, expected, tensor_files=()):
    if tensor_files:
        picked = {}
        for path in tensor_files:
            with safe_open(path, framework="pt", device="cpu") as shard:
                for key in expected.intersection(shard.keys()):
                    if key in picked:
                        raise ValueError(f"tensor found in multiple input files: {key}")
                    picked[key] = shard.get_tensor(key).float()
        if set(picked) != expected:
            raise ValueError(f"missing reference tensors: {sorted(expected - set(picked))}")
        return picked
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    else:
        files = dict.fromkeys(expected, "model.safetensors")
    weights = {}
    for name in sorted({files[key] for key in expected}):
        with safe_open(checkpoint / name, framework="pt", device="cpu") as shard:
            for key in sorted(expected):
                if files[key] == name:
                    weights[key] = shard.get_tensor(key).float()
    return weights


def read_gguf_tensors(reader, names):
    tensors = {tensor.name: tensor for tensor in reader.tensors if tensor.name in names.values()}
    weights = {}
    for key, name in names.items():
        tensor = tensors[name]
        if tensor.data.dtype not in (np.dtype("float16"), np.dtype("float32")):
            raise ValueError(f"unsupported GGUF storage for {tensor.name}: {tensor.data.dtype}")
        weights[key] = torch.from_numpy(np.array(tensor.data, dtype=np.float32, copy=True))
    return weights


def write_projections(checkpoint, output, config, gguf_path, tensor_files):
    from haru.models.haru import AudioProjector

    models = {name: AudioProjector(config.latent_dim, config.hidden_size).eval()
              for name in ("model_audio_proj", "user_audio_proj")}
    epsilon = models["model_audio_proj"].norm.eps
    if gguf_path:
        from gguf import GGUFReader

        reader = GGUFReader(gguf_path)
        names = {}
        for name, model in models.items():
            stream = name.removesuffix("_audio_proj")
            for key in model.state_dict():
                suffix = "norm" if key == "norm.weight" else key
                names[f"{name}.{key}"] = f"audio_in.{stream}.{suffix}"
        weights = read_gguf_tensors(reader, names)
        scale = float(reader.get_field("haru.latent_scale").contents())
        bias = float(reader.get_field("haru.latent_bias").contents())
        epsilon = float(reader.get_field("haru.audio_in.norm_eps").contents())
    else:
        expected = {"latent_scale", "latent_bias"}
        for name, model in models.items():
            expected.update(f"{name}.{key}" for key in model.state_dict())
        weights = load_checkpoint_tensors(checkpoint, expected, tensor_files)
        scale = weights.pop("latent_scale").item()
        bias = weights.pop("latent_bias").item()
        save_file(weights, output / "projections.safetensors")
    generator = torch.Generator().manual_seed(113)
    rows = torch.cat((torch.zeros(1, config.latent_dim),
                      torch.randn(3, config.latent_dim, generator=generator) * 0.2))
    with (output / "projections.txt").open("x", encoding="utf-8") as out, torch.inference_mode():
        fields = (config.latent_dim, config.hidden_size, scale, bias, epsilon, len(rows))
        out.write(" ".join(map(str, fields)) + "\n")
        for name, model in models.items():
            model.load_state_dict({key: weights[f"{name}.{key}"] for key in model.state_dict()}, strict=True)
            model.norm.eps = epsilon
        batch = (rows + bias) * scale
        for row, model_output, user_output in zip(rows, *(model(batch) for model in models.values())):
            for values in (row, model_output, user_output):
                out.write(" ".join(map(str, values.tolist())) + "\n")


def write_codec(checkpoint, output, config):
    from haru.models.vibevoice_codec import CodecStream, VibeVoiceCodec

    with torch.device("meta"):
        codec = VibeVoiceCodec(config).eval()
    names = {f"codec.{key}" for key in codec.state_dict()}
    weights = load_checkpoint_tensors(checkpoint, names)
    codec.load_state_dict({key.removeprefix("codec."): value for key, value in weights.items()}, assign=True)
    hop = config.frame_samples
    impulse = torch.zeros(2 * hop)
    impulse[hop - 1] = 0.7
    impulse[hop] = -0.6
    tone = torch.sin(torch.arange(2 * hop) * (2 * math.pi * 193 / 24000)) * 0.13
    generator = torch.Generator().manual_seed(119)
    examples = []
    for waveform in (impulse, tone):
        stream = CodecStream(codec)
        stream_mean = torch.cat([stream.encode(frame[None]) for frame in waveform.split(hop)], dim=1)
        latents = codec.sample(stream_mean, generator)
        stream_pcm = torch.cat([stream.decode(frame) for frame in latents.split(1, dim=1)], dim=1)
        torch.testing.assert_close(stream_mean, codec.encode(waveform), atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(stream_pcm, codec.decode(latents), atol=2e-4, rtol=2e-4)
        examples.append({"pcm_in": waveform.tolist(), "means": stream_mean[0].flatten().tolist(),
                         "latents": latents[0].flatten().tolist(), "pcm_out": stream_pcm[0].tolist()})
    partial = impulse[:hop + 1]
    reference = {"examples": examples, "partial_pcm": partial.tolist(),
                 "partial_means": codec.encode(partial)[0].flatten().tolist()}
    with (output / "codec.json").open("x", encoding="utf-8") as stream:
        json.dump(reference, stream, allow_nan=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--haru-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, help="Generate the oracle from this speech.cpp GGUF head")
    parser.add_argument("--tensor-file", type=Path, action="append", default=[],
                        help="Explicit original audio or codec Safetensors input")
    parser.add_argument("--storage", choices=("f32", "bf16"), default="f32")
    component = parser.add_mutually_exclusive_group()
    component.add_argument("--projections", action="store_true", help="generate audio projectors only")
    component.add_argument("--codec", action="store_true", help="generate acoustic codec fixtures from Safetensors")
    args = parser.parse_args()
    if args.projections and args.storage != "f32":
        parser.error("projection references use float32 arithmetic")
    if args.codec and (args.storage != "f32" or args.gguf or args.tensor_file):
        parser.error("codec references use float32 arithmetic with the original checkpoint")
    if args.gguf and args.tensor_file:
        parser.error("choose GGUF or original Safetensors for the oracle")
    sys.path.insert(0, str(args.haru_source))
    from haru.config import CodecConfig, HeadConfig
    from haru.models.meanflow_head import MeanFlowHead

    torch.set_num_threads(4)
    descriptor = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    if args.codec:
        args.output.mkdir(parents=True, exist_ok=False)
        write_codec(args.checkpoint, args.output, CodecConfig(**descriptor["codec"]))
        return
    config = HeadConfig(**descriptor["head"])
    if args.projections:
        args.output.mkdir(parents=True, exist_ok=False)
        write_projections(args.checkpoint, args.output, config, args.gguf, args.tensor_file)
        return
    if config.num_steps != 1:
        raise ValueError("the native probe supports one MeanFlow step")
    model = MeanFlowHead(config).eval()
    expected = {f"head.{key}" for key in model.state_dict()}
    weights = {}
    if args.gguf:
        from gguf import GGUFReader

        weights = read_gguf_tensors(GGUFReader(args.gguf), {key: speech_head_name(key) for key in expected})
    else:
        weights = load_checkpoint_tensors(args.checkpoint, expected, args.tensor_file)
    if args.storage == "bf16":
        if args.gguf:
            raise ValueError("--storage bf16 cannot be combined with --gguf")
        weights = {key: val.bfloat16() for key, val in weights.items()}
    model.load_state_dict({key.removeprefix("head."): val for key, val in weights.items()}, strict=True)

    args.output.mkdir(parents=True, exist_ok=False)
    if not args.gguf:
        save_file(weights, args.output / "head.safetensors")
    generator = torch.Generator().manual_seed(112)
    inputs = [(torch.randn((1, config.hidden_size), generator=generator) * 0.2,
               torch.randn((1, config.latent_dim), generator=generator)) for _ in range(3)]
    examples = [(inputs[0], 1.0), (inputs[1], 1.5), (inputs[2], 2.0), (inputs[0], 1.0)]
    with (args.output / "reference.txt").open("x", encoding="utf-8") as out:
        fields = (config.hidden_size, config.latent_dim, int(config.hidden_size * config.ffn_ratio),
                  config.num_layers, config.norm_eps, config.interval_embed,
                  *config.guidance_range, len(examples))
        out.write(" ".join(map(str, fields)) + "\n")
        for (hidden, noise), guidance in examples:
            latent = model.sample(hidden, noise, guidance=guidance, steps=1)
            groups = ([guidance], hidden.flatten().tolist(), noise.flatten().tolist(), latent.flatten().tolist())
            for values in groups:
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("nonfinite reference vector")
                out.write(" ".join(map(str, values)) + "\n")
    print(f"{args.checkpoint.name}: {len(weights)} real tensors, {len(examples)} fixed reference vectors")


if __name__ == "__main__":
    main()
