# /// script
# requires-python = ">=3.10"
# dependencies = ["gguf==0.19.0", "numpy>=1.26"]
# ///
"""Package the CSTR MT-Sidon Q8_0 GGUF without requantizing any tensors."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import numpy as np


# https://huggingface.co/cstr/MT-Sidon-GGUF/tree/1d4b0199b739201231ce5c099061bba22e3b2c37
Q8_SHA256 = "55417464e508b3266bb3749e05c9793e275f359accf8227f2200a72b53ff9ad7"
SPEC = Path(__file__).resolve().parents[2] / "model_specs/mt_sidon.json"


def pack(source, output):
    reader = gguf.GGUFReader(source)
    if hashlib.sha256(reader.data).hexdigest() != Q8_SHA256:
        raise ValueError("Expected the pinned CSTR mt-sidon-q8_0.gguf (see docs/models/mt_sidon.md)")
    writer = gguf.GGUFWriter(output, "mt_sidon", endianess=reader.endianess)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        writer.add_key_value(name, field.contents(), field.types[0])

    writer.add_uint32("audiocpp.model_spec.version", 1)
    writer.add_string("audiocpp.model_spec.family", "mt_sidon")
    writer.add_string("audiocpp.model_spec.json", SPEC.read_text(encoding="utf-8"))
    config = {k.removeprefix("mtsidon."): v.contents() for k, v in reader.fields.items()
              if k.startswith("mtsidon.")}
    writer.add_array("audiocpp.embedded_files.names", ["mt_sidon.json"])
    writer.add_array("audiocpp.embedded_files.contents", [json.dumps(config)])

    # Match the existing Wav2Vec2-BERT and DAC bindings. ggml drops outer
    # singleton axes, so preserve the logical shapes explicitly.
    names, ranks, shapes = [], [], []

    def add(name, values, kind, shape):
        writer.add_tensor(f"_audiocpp.{len(names)}", values, raw_dtype=kind,
                          tensor_endianess=reader.endianess)
        names.append("weights/" + name)
        ranks.append(len(shape))
        shapes.extend(shape)

    for t in reader.tensors:
        name = t.name.removeprefix("predictor.")
        shape = [int(x) for x in t.shape[::-1]]
        if name in ("latent.mean", "latent.std"):
            name = "latent_mean" if name == "latent.mean" else "latent_scale"
            shape = [1, *shape, 1]
        elif name == "decoder.model.6.weight" or name.endswith(".alpha"):
            shape = [1, *shape]
        add(name, t.data, t.tensor_type, shape)

    # Snake needs both alpha and its reciprocal. Append derived values after
    # all original tensors to keep the source payloads in the original order.
    for t in reader.tensors:
        if t.name.endswith(".alpha"):
            inverse = np.reciprocal(t.data + np.float32(1e-9))
            add(t.name.removesuffix(".alpha") + ".inv_alpha", inverse,
                gguf.GGMLQuantizationType.F32, [1, inverse.size, 1])

    writer.add_array("audiocpp.tensor_names", names)
    writer.add_key_value("audiocpp.tensor_ranks", ranks, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32)
    writer.add_key_value("audiocpp.tensor_shapes", shapes, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT64)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    packed = gguf.GGUFReader(output)
    if len(packed.tensors) != len(names) or packed.fields["audiocpp.tensor_names"].contents() != names:
        raise ValueError("Incorrect tensor mapping")
    for original, copy in zip(reader.tensors, packed.tensors):
        if (original.tensor_type != copy.tensor_type or not np.array_equal(original.shape, copy.shape)
                or not np.array_equal(original.data.view(np.uint8), copy.data.view(np.uint8))):
            raise ValueError(f"Payload mismatch for {original.name}")
    print(f"Verified {len(reader.tensors)} original tensors, {len(names)} total")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "packed.gguf"
        pack(args.source, staged)
        os.link(staged, args.output)


if __name__ == "__main__":
    main()
