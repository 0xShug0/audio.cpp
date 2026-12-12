"""Generate a layer-zero FFN oracle from the official Haru IQ backbone shards."""

import argparse
import json
from pathlib import Path

import gguf
import numpy as np


def silu(value):
    return value / (1 + np.exp(-value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_shards", type=Path, nargs=2)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tensors = {}
    for path in args.official_shards:
        source = gguf.GGUFReader(path)
        for tensor in source.tensors:
            if tensor.name.startswith("blk.0."):
                name = tensor.name.removeprefix("blk.0.")
                if name in tensors:
                    raise ValueError(f"duplicate layer-zero tensor: {name}")
                tensors[name] = tensor

    def matrix(name, expert=None):
        tensor = tensors[name]
        data = tensor.data if expert is None else tensor.data[expert]
        return data if tensor.tensor_type == gguf.GGMLQuantizationType.F32 else gguf.dequantize(data, tensor.tensor_type)

    router = matrix("ffn_gate_inp.weight")
    bias = matrix("exp_probs_b.bias")
    hidden = np.random.default_rng(128).standard_normal((2, router.shape[1]), dtype=np.float32)
    examples = []
    for row in hidden:
        logits = router @ row
        ranked = np.argsort(-(logits + bias))
        chosen = ranked[:8]
        selected = logits[chosen]
        weights = np.exp(selected - selected.max())
        weights /= weights.sum()
        combined = np.zeros_like(row)
        for index, weight in zip(chosen, weights, strict=True):
            gate = matrix("ffn_gate_exps.weight", index) @ row
            up = matrix("ffn_up_exps.weight", index) @ row
            combined += weight * (matrix("ffn_down_exps.weight", index) @ (silu(gate) * up))
        shared_gate = matrix("ffn_gate_shexp.weight") @ row
        shared_up = matrix("ffn_up_shexp.weight") @ row
        shared_down = matrix("ffn_down_shexp.weight") @ (silu(shared_gate) * shared_up)
        shared_logit = (matrix("ffn_gate_inp_shexp.weight").reshape(-1) @ row).item()
        combined += (1 / (1 + np.exp(-shared_logit))) * shared_down
        examples.append({"input": row.tolist(), "output": combined.tolist(),
                         "experts": chosen.tolist(), "weights": weights.tolist()})
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(examples, stream, allow_nan=False)


if __name__ == "__main__":
    main()
