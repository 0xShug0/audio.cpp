"""Generate float32 PyTorch decoder references from an audio.cpp Haru-4B GGUF."""

import argparse
import json
from pathlib import Path
import sys

import gguf
import numpy as np
import torch
from tokenizers import Tokenizer


class PackageReader(gguf.GGUFReader):
    def _get_field_parts(self, offset, raw_type):
        kinds = gguf.GGUFValueType
        if raw_type == kinds.ARRAY:
            inner = self._get(offset, np.uint32)
            if inner[0] == kinds.UINT8:
                # Embedded resources can be megabytes. Map them as one byte array.
                length = self._get(offset + 4, np.uint64)
                count = int(length[0])
                return 12 + count, [inner, length, self._get(offset + 12, np.uint8, count)], [2], [kinds.ARRAY, kinds.UINT8]
        return super()._get_field_parts(offset, raw_type)


def model_from_package(config, package):
    from haru.models.haru import HaruModel

    reader = PackageReader(package)
    names = reader.get_field("audiocpp.tensor_names").contents()
    tensors = dict(zip(names, reader.tensors, strict=True))
    with torch.device("meta"):
        model = HaruModel(config).eval()
    model.lm.rotary_emb = type(model.lm.rotary_emb)(model.lm.config)
    weights = {}
    for name, parameter in model.state_dict().items():
        if name.startswith(("head.", "codec.")):
            continue
        tensor = tensors[name]
        if tensor.tensor_type == gguf.GGMLQuantizationType.F32:
            values = np.array(tensor.data, dtype=np.float32, copy=True)
        else:
            values = gguf.dequantize(tensor.data, tensor.tensor_type)
        weights[name] = torch.from_numpy(values.reshape(parameter.shape))
    missing, extra = model.load_state_dict(weights, strict=False, assign=True)
    if extra or any(not key.startswith(("head.", "codec.")) for key in missing):
        raise ValueError("Haru backbone and projector state differs")
    silent = torch.from_numpy(np.array(tensors["output_silent"].data, dtype=np.float32, copy=True))
    return model, silent


@torch.inference_mode()
def example(model, silence_rows, tokenizer, text, prefill, steps, seed):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if len(ids) < prefill + steps:
        raise ValueError("reference prompt does not have enough tokens")
    tokens = torch.tensor(ids[:prefill + steps]).unsqueeze(0)
    generator = torch.Generator().manual_seed(seed)
    model_latents = torch.randn((1, tokens.shape[1], model.config.latent_dim), generator=generator) * 0.2
    user_latents = torch.randn(model_latents.shape, generator=generator) * 0.2
    active = torch.arange(tokens.shape[1]).unsqueeze(0) >= prefill - 2
    embeddings = model.embed(tokens, model_latents, user_latents, active, active)
    cache = model.new_cache()
    parts = [model(embeddings[:, :prefill], cache)]
    parts.extend(model(embeddings[:, i:i + 1], cache) for i in range(prefill, tokens.shape[1]))
    hidden = torch.cat(parts, dim=1)[0]
    values, top_ids = torch.topk(model.logits(hidden[-1:])[0], 5)
    return {
        "prefill_steps": prefill,
        "tokens": tokens[0].tolist(),
        "first_embedding": embeddings[0, 0].tolist(),
        "model_latents": model_latents[0, prefill - 2:].tolist(),
        "user_latents": user_latents[0, prefill - 2:].tolist(),
        "hidden": hidden.tolist(),
        "silence_logits": (hidden @ silence_rows.T).tolist(),
        "top_tokens": top_ids.tolist(),
        "top_logits": values.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--haru-source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.haru_source))
    from haru.config import HaruConfig

    torch.set_num_threads(8)
    config = HaruConfig.from_file(args.checkpoint / "config.json")
    model, silence = model_from_package(config, args.gguf)
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    cases = [
        example(model, silence, tokenizer, "The speaker pauses and listens before answering. " * 6, 40, 3, 112),
        example(model, silence, tokenizer, "El audio entra en cuadros cortos y la voz responde.", 8, 3, 113),
    ]
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(cases, output, allow_nan=False)


if __name__ == "__main__":
    main()
