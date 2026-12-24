"""Run Mini 1's continuous voice encoder weights through Hugging Face's Python Mimi."""
import argparse
import json

import gguf
import soundfile
import torch
from transformers.models.mimi.modeling_mimi import MimiConfig, MimiEncoderModel


def load_encoder(path, config):
    cfg = MimiConfig(**json.loads(config.read_text())["encoder_config"])
    cfg._attn_implementation = "eager"
    model = MimiEncoderModel(cfg).eval()
    source = gguf.GGUFReader(str(path))
    tensors = {t.name: torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).copy())
               for t in source.tensors}
    weights = {}

    def conv(name, prefix):
        module = model.get_submodule(name)
        # GGUF packs each output filter in time-major order.
        w = tensors.pop(prefix + ".weight")
        weights[name + ".weight"] = w.reshape(module.out_channels, -1, module.in_channels).transpose(1, 2)
        if module.bias is not None:
            weights[name + ".bias"] = tensors.pop(prefix + ".bias")

    conv("encoder_seanet.layers.0.conv", "conv0")
    for i in range(len(cfg.upsampling_ratios)):
        base = f"encoder_seanet.layers.{3*i+1}.block"
        conv(base + ".1.conv", f"st{i}.res1")
        conv(base + ".3.conv", f"st{i}.res2")
        conv(f"encoder_seanet.layers.{3*i+3}.conv", f"st{i}.down")
    conv("encoder_seanet.layers.14.conv", "last")
    conv("downsample.conv", "down")
    for i in range(cfg.num_hidden_layers):
        dst = f"encoder_transformer.layers.{i}."
        src = f"tf.{i}."
        for key, w in zip("qkv", tensors.pop(src + "qkv").chunk(3)):
            weights[dst + f"self_attn.{key}_proj.weight"] = w
        for name, key in {
            "self_attn.o_proj.weight": "o",
            "mlp.fc1.weight": "fc1", "mlp.fc2.weight": "fc2",
            "input_layernorm.weight": "n1", "input_layernorm.bias": "n1b",
            "post_attention_layernorm.weight": "n2", "post_attention_layernorm.bias": "n2b",
            "self_attn_layer_scale.scale": "ls1", "mlp_layer_scale.scale": "ls2",
        }.items():
            weights[dst + name] = tensors.pop(src + key)
    assert not tensors, tensors.keys()
    model.load_state_dict(weights, strict=True)
    return model


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser()
    for name in ("encoder", "qwen_config", "audio", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    model = load_encoder(args.encoder, args.qwen_config)
    audio, rate = soundfile.read(args.audio, dtype="float32")
    assert rate == 24000 and audio.ndim == 1
    audio = torch.nn.functional.pad(torch.from_numpy(audio), (0, -len(audio) % 1920))
    with torch.inference_mode():
        frames = model(audio[None, None]).latents[0].T.contiguous()
    assert torch.isfinite(frames).all()
    frames.numpy().tofile(args.output)
    if args.log:
        print("frames", frames.shape, "std", frames.std().item())
