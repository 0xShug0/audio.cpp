#!/usr/bin/env python3
"""Convert a published TinyASR Zipformer2 pack to a standalone GGUF for the audio.cpp `tinyasr` family.

Inputs:

    --tzf        <pack>.tzf, unpacked from models/<pack>.tzf.gz; the packs are the ones in PACKS below. The other packs of
                 the repository have a Zapformer encoder, which this port does not run
    --vad        silero_vad.onnx, unpacked from models/silero_vad.onnx.gz. The segmentation was matched to this file;
                 other Silero releases cut the audio differently.
    --checkpoint optional checkpoints/float32/<pack>/model.safetensors: use its float32 tensors instead of the
                 4/8-bit values of the .tzf (tensors that only the .tzf holds still come from there)

All three are in https://huggingface.co/TelegramMessenger/TinyASR. The converter was written for revision
7a22af6ecb5b28aab96afb92be6b528b079a4d7d; it warns about files with other SHA-256 sums than those in PACKS and SHA256 below.

Output types:

    q4_0  the .tzf values repacked without requantization: every 64-element int4 group becomes two Q4_0 blocks with
          the same F16 scale (exact), int8 rows become Q8_0 blocks (scale rounded to F16), convolution kernels and
          other tensors whose rows are not a multiple of 32 are F16, biases and the VAD are F32
    q8_0  the same values, matrices quantized again to Q8_0 (rows that are not a multiple of 32: F16)
    f16   the same values dequantized to F16 matrices
    f32   the same values dequantized to F32 (exact)

The TinyASR weights are GPL-3.0-or-later and stay so in the GGUF; the Silero VAD weights are MIT. Both are recorded in
the metadata. The .tzf reader below was written from the model file alone.

Requirements: pip install numpy gguf onnx

    python tools/gguf/tinyasr_convert.py --tzf en-ru-uk.tzf --vad silero_vad.onnx --type q4_0 \\
        --output models/TinyASR-GGUF/tinyasr-en-ru-uk-q4_0.gguf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
from math import prod
from pathlib import Path

import gguf
import gguf.quants
import numpy as np

REPO = Path(__file__).resolve().parents[2]
F32, F16 = gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16
Q4_0, Q8_0 = gguf.GGMLQuantizationType.Q4_0, gguf.GGMLQuantizationType.Q8_0
MODEL_URL = "https://huggingface.co/TelegramMessenger/TinyASR"
MODEL_REVISION = "7a22af6ecb5b28aab96afb92be6b528b079a4d7d"
SHA256 = {
    "vad": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
    "checkpoint": "e5c47d158af0c31fe0dde7471876b967f6b0cadb99964caa9e2e3108dc72f461",  # of en-ru-uk
}
PACKS = {
    "9d7104277ee5cb5e6e2b66ad135ea1eea841ea43b1eb4108227e1ad47bcfaf41": "ar",
    "93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3": "en-es-it-pt",
    "35464d05b0f542c898a1194fb7d5abcb99f2743760abcf4dc48934e08a0583c8": "en-fa",
    "5ab914b9d8e694ebfbb97483e732b0988ba2921baf4d36ce65f75182ca8d92d1": "en-km",
    "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69": "en-ru-uk",
    "18d414e8063fc51930fde88790432d1072043f8a23962c494371471d3cdbb4dc": "fr-de",
    "8b936c34c4aa1857425c016e5e304db87419129d3509835fd539ade5ddd4a133": "hi-mr-ur",
    "6cf71c6dff66da4e56b82cba4aa1b2042674cd3da3ba599e84e9fdf9b3533b3b": "id-ms",
    "85fe86f3c4dd21c290d8e564def1b3c0b45c92590a39f17baf3205d16189ca84": "pl-cs-sk",
    "7026d94521e77c9a85daa14a24a5b255cb27fce9455de2bb4d1c92a3ff2cd3e6": "tr-az",
    "1d792a998e99f902e9fb5222efcbf9c0672bcd933f7b547f796dc5e29586058a": "uz",
    "77e634e6b16298862169df056b9f279dc9d4fd13f982eccc4f690c86a35e1bdd": "zh",
}
STACK_KEYS = {
    "num_encoder_layers": "num_encoder_layers",
    "downsampling_factors": "downsampling_factor",
    "encoder_dims": "encoder_dim",
    "feedforward_dims": "feedforward_dim",
    "num_heads": "num_heads",
    "query_head_dims": "query_head_dim",
    "value_head_dims": "value_head_dim",
    "pos_head_dims": "pos_head_dim",
    "cnn_module_kernels": "cnn_module_kernel",
}
# Silero module names -> names of engine::models::silero_vad.
VAD_NAMES = {
    "stft.forward_basis_buffer": "stft_conv.weight",
    **{f"encoder.{i}.reparam_conv.{p}": f"conv{i + 1}.{p}" for i in range(4) for p in ("weight", "bias")},
    **{f"decoder.rnn.{p}_{g}": f"lstm_cell.{p}_{g}" for p in ("weight", "bias") for g in ("ih", "hh")},
    "decoder.decoder.2.weight": "final_conv.weight",
    "decoder.decoder.2.bias": "final_conv.bias",
}


class Tensor:
    """bits 0: `values` holds floats. bits 4/8: integer codes [rows, cols] and one scale per `group` columns."""

    def __init__(self, shape, values=None, bits=0, codes=None, scales=None, group=0):
        self.shape, self.values, self.bits = tuple(shape), values, bits
        self.codes, self.scales, self.group = codes, scales, group

    def dequantize(self) -> np.ndarray:
        if self.bits == 0:
            return self.values.reshape(self.shape)
        scale = np.repeat(self.scales, self.group, axis=1)[:, : self.codes.shape[1]]
        return (self.codes.astype(np.float32) * scale.astype(np.float32)).reshape(self.shape)


class Tzf:
    """Little-endian: magic, u32-counted integer and string tables, tensors, vocabulary."""

    def __init__(self, path: Path):
        self.data, self.pos = path.read_bytes(), 4
        if self.data[:3] != b"TZF":
            raise ValueError(f"{path} is not a .tzf file")
        self.ints = {self.text(): self.unpack("<I") for _ in range(self.unpack("<I"))}
        if self.ints.get("arch"):
            supported = ", ".join(sorted(PACKS.values()))
            raise ValueError(f"{path} has no Zipformer2 encoder; supported packs: {supported}")
        self.strings = {self.text(): self.text() for _ in range(self.unpack("<I"))}
        self.tensors = dict(self.tensor() for _ in range(self.unpack("<I")))
        self.vocab = [self.text() for _ in range(self.unpack("<I"))]
        if self.pos != len(self.data):
            raise ValueError(f"{path}: {len(self.data) - self.pos} unparsed bytes")

    def unpack(self, fmt: str):
        (value,) = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += struct.calcsize(fmt)
        return value

    def text(self) -> str:
        size = self.unpack("<H")
        self.pos += size
        return self.data[self.pos - size : self.pos].decode()

    def array(self, dtype: str, count: int) -> np.ndarray:
        value = np.frombuffer(self.data, dtype, count, self.pos)
        self.pos += value.nbytes
        return value

    def tensor(self) -> tuple[str, Tensor]:
        name, dtype, rank = self.text(), self.unpack("<B"), self.unpack("<B")
        shape = [self.unpack("<I") for _ in range(rank)]
        if dtype == 0:
            self.pos = (self.pos + 3) & ~3
            return name, Tensor(shape, self.array("<f4", prod(shape)))
        if dtype != 1:
            raise ValueError(f"{name}: unknown tensor type {dtype}")
        bits, group, _ = self.unpack("<B"), self.unpack("<I"), self.unpack("<B")
        self.pos = (self.pos + 3) & ~3
        rows, cols = shape[0], prod(shape[1:])
        groups = -(-cols // group)
        if bits == 8:
            codes = self.array("<i1", rows * groups * group)
            scales = self.array("<f4", rows * groups)
        elif bits == 4:
            packed = self.array("<u1", rows * groups * group // 2)
            codes = np.stack([packed & 15, packed >> 4], axis=1).astype(np.int8) - 8
            scales = self.array("<f2", rows * groups)
        else:
            raise ValueError(f"{name}: unsupported {bits}-bit tensor")
        codes = codes.reshape(rows, groups * group)[:, :cols]
        return name, Tensor(shape, bits=bits, codes=codes, scales=scales.reshape(rows, groups), group=group)


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as file:
        (size,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
        begin, result = 8 + size, {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if info["dtype"] != "F32":
                raise ValueError(f"{path}: {name} is {info['dtype']}, expected F32")
            file.seek(begin + info["data_offsets"][0])
            size = info["data_offsets"][1] - info["data_offsets"][0]
            result[name] = np.frombuffer(file.read(size), "<f4").reshape(info["shape"])
        return result


def read_vad(path: Path) -> dict[str, np.ndarray]:
    """16 kHz branch of the Silero ONNX graph; its initializers keep the PyTorch names and layout."""
    import onnx

    found = {}

    def visit(graph):
        tensors = [(t.name, t) for t in graph.initializer]
        tensors += [(n.output[0], a.t) for n in graph.node if n.op_type == "Constant" for a in n.attribute
                    if a.name == "value"]
        for name, tensor in tensors:
            for suffix, target in VAD_NAMES.items():
                if name.endswith(suffix):
                    value = onnx.numpy_helper.to_array(tensor)
                    found.setdefault(target, []).append(value)
        for node in graph.node:
            for attribute in node.attribute:
                if attribute.type == onnx.AttributeProto.GRAPH:
                    visit(attribute.g)

    visit(onnx.load(str(path)).graph)
    # The 8 kHz branch has a 128-sample STFT and 65 frequency bins.
    shapes = {"stft_conv.weight": (258, 1, 256), "conv1.weight": (128, 129, 3)}
    is_16k = [v.shape == (258, 1, 256) for v in found.get("stft_conv.weight", [])]
    if sum(is_16k) != 1:
        raise ValueError(f"{path}: no 16 kHz Silero VAD branch")
    branch = is_16k.index(True)
    result = {name: values[branch] for name, values in found.items()}
    if set(result) != set(VAD_NAMES.values()) or any(result[n].shape != s for n, s in shapes.items()):
        raise ValueError(f"{path}: unexpected Silero VAD layout")
    return result


def output_name(name: str) -> str | None:
    """Short names: ggml allows 63 characters. None: not used for inference."""
    name = re.sub(r"^encoder\.encoders\.(\d)\.(?:encoder\.)?layers\.(\d)\.", r"encoder.\1.layer.\2.", name)
    name = re.sub(r"^encoder\.encoders\.(\d)\.", r"encoder.\1.", name)
    name = name.replace(".depthwise_conv.c", ".c")
    if re.fullmatch(r"encoder\.\d\.layer\.\d\.bypass_scale", name) or name.startswith(("simple_am_", "simple_lm_")):
        return None
    return name


def blocks(tensor: Tensor, bits: int) -> np.ndarray:
    """ggml Q4_0/Q8_0 blocks of 32 values: F16 scale, then codes."""
    rows, cols = tensor.codes.shape
    codes = tensor.codes.reshape(rows, cols // 32, 32)
    scales = np.repeat(tensor.scales, tensor.group, axis=1)[:, :cols:32].astype("<f2")
    if bits == 4:
        nibbles = (codes + 8).astype(np.uint8)
        packed = nibbles[..., :16] | (nibbles[..., 16:] << 4)
    else:
        packed = codes.view(np.uint8)
    data = np.concatenate([scales[..., None].view(np.uint8), packed], axis=-1)
    return data.reshape(rows, -1)


def encode(tensor: Tensor, kind: str) -> tuple[tuple[int, ...], np.ndarray, gguf.GGMLQuantizationType]:
    shape = tensor.shape or (1,)
    if len(shape) == 4 and shape[2:] == (1, 1):
        shape = shape[:2]  # pointwise convolution = linear projection
    is_matrix = len(shape) == 2
    quantized = tensor.bits != 0 and is_matrix and shape[1] % 32 == 0
    if kind == "q4_0" and quantized:
        return shape, blocks(tensor, tensor.bits), Q4_0 if tensor.bits == 4 else Q8_0
    values = np.ascontiguousarray(tensor.dequantize(), dtype="<f4").reshape(shape)
    if kind == "q8_0" and is_matrix and shape[1] % 32 == 0:
        return shape, gguf.quants.quantize(values, Q8_0), Q8_0
    half = (kind in ("f16", "q8_0") and is_matrix) or (kind == "q4_0" and tensor.bits == 4)
    return shape, values.astype("<f2") if half else values, F16 if half else F32


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tzf", type=Path, required=True)
    parser.add_argument("--vad", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--type", choices=("q4_0", "q8_0", "f16", "f32"), default="q4_0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-spec", type=Path, default=REPO / "model_specs/tinyasr.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} exists")
    inputs = {"tzf": args.tzf, "vad": args.vad, "checkpoint": args.checkpoint}
    digests = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in inputs.items() if path}
    pack = PACKS.get(digests["tzf"], args.tzf.stem)
    known = {**SHA256, "tzf": digests["tzf"] if digests["tzf"] in PACKS else None}
    for key, digest in digests.items():
        if digest != known[key]:
            print(f"warning: {inputs[key]} is not the file of revision {MODEL_REVISION[:8]} this converter was written for")

    model = Tzf(args.tzf)
    if args.checkpoint:
        if args.type == "q4_0":
            parser.error("--checkpoint has float weights: use --type q8_0, f16 or f32")
        for name, value in read_safetensors(args.checkpoint).items():
            if name in model.tensors:
                if value.shape != model.tensors[name].shape:
                    raise ValueError(f"{name}: checkpoint and .tzf shapes differ")
                model.tensors[name] = Tensor(value.shape, value)

    ints = model.ints
    config = {
        "model_type": "tinyasr_zipformer2_tdt",
        "languages": [model.strings[f"lang.{i}"] for i in range(ints["n_langs"])],
        **{key: float(model.strings[key]) for key in ("vad_on", "vad_off") if key in model.strings},
        "vocab_size": ints["vocab"],
        "shared_tokens": ints["shared"],
        "tokens_per_language": ints["lang_size"],
        "blank_id": ints["blank"],
        "context_size": ints["context"],
        "decoder_dim": ints["decoder_dim"],
        "joiner_dim": ints["joiner_dim"],
        "pos_dim": ints["pos_dim"],
        **{key: [ints[f"{source}.{i}"] for i in range(ints["n_stacks"])] for key, source in STACK_KEYS.items()},
    }
    origin = {
        "model": f"{MODEL_URL} ({pack}), GPL-3.0-or-later",
        "model_sha256": digests["tzf"],
        "vad": "https://github.com/snakers4/silero-vad, MIT",
        "vad_sha256": digests["vad"],
    }
    if args.checkpoint:
        origin["checkpoint_sha256"] = digests["checkpoint"]
    if all(digest == known[key] for key, digest in digests.items()):
        origin["model_revision"] = MODEL_REVISION
    files = {"config.json": config, "tokens.json": model.vocab, "origin.json": origin}
    files = {name: json.dumps(value, ensure_ascii=False).encode() for name, value in files.items()}

    outputs = []
    for name, tensor in model.tensors.items():
        if (target := output_name(name)) is not None:
            outputs.append((target, *encode(tensor, args.type)))
    for name, value in sorted(read_vad(args.vad).items()):
        outputs.append((f"vad/{name}", value.shape, np.ascontiguousarray(value, "<f4"), F32))
    for name, *_ in outputs:
        if len(name) > 63:
            raise ValueError(f"tensor name is too long for ggml: {name}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".part")
    writer = gguf.GGUFWriter(str(partial), "audiocpp")
    writer.add_name(f"TinyASR {pack}")
    writer.add_license("GPL-3.0-or-later")
    writer.add_license_link("https://www.gnu.org/licenses/gpl-3.0.html")
    writer.add_source_url(MODEL_URL)
    writer.add_languages(config["languages"])
    writer.add_description(f"TinyASR {pack} speech recognition weights (GPL-3.0-or-later) with Silero VAD weights (MIT)")
    spec = args.model_spec.read_text(encoding="utf-8")
    writer.add_uint32("audiocpp.model_spec.version", 1)
    writer.add_string("audiocpp.model_spec.family", json.loads(spec)["family"])
    writer.add_string("audiocpp.model_spec.json", spec)
    writer.add_string("audiocpp.weight_type", args.type)
    kinds, array = gguf.GGUFValueType, gguf.GGUFValueType.ARRAY
    writer.add_array("audiocpp.embedded_files.names", list(files))
    offsets = [0]
    for content in files.values():
        offsets.append(offsets[-1] + len(content))
    writer.add_key_value("audiocpp.embedded_files.offsets", offsets, array, kinds.UINT64)
    writer.add_key_value("audiocpp.embedded_files.data", list(b"".join(files.values())), array, kinds.UINT8)
    # ggml drops leading unit dimensions; the loader takes exact shapes from here.
    writer.add_array("audiocpp.tensor_names", [name for name, *_ in outputs])
    writer.add_key_value("audiocpp.tensor_ranks", [len(s) for _, s, *_ in outputs], array, kinds.INT32)
    writer.add_key_value("audiocpp.tensor_shapes", [int(d) for _, s, *_ in outputs for d in s], array, kinds.INT64)
    for name, shape, data, kind in outputs:
        if kind in (Q4_0, Q8_0):
            writer.add_tensor(name, data, raw_shape=data.shape, raw_dtype=kind)
        else:
            writer.add_tensor(name, data.reshape(shape), raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    os.replace(partial, args.output)
    print(f"wrote {args.output}: {len(outputs)} tensors, {args.output.stat().st_size} bytes")


if __name__ == "__main__":
    main()
