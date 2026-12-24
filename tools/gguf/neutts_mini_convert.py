#!/usr/bin/env python3
"""Pack the official NeuTTS Mini 1 Q8_0 snapshot without requantizing tensors."""

import argparse
import json
import tempfile
from importlib.metadata import distribution
from pathlib import Path

from mandarin_japanese_resources import export_text_resources

from gguf import GGUFReader, GGUFValueType, GGUFWriter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ipadic", type=Path, required=True, help="MeCab IPADIC source directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", action="store_true", required=True)
    args = parser.parse_args()
    spec_path = Path(__file__).resolve().parents[2] / "model_specs/neutts_mini.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    sources = {
        "backbone": "neutts-backbone-q8_0.gguf",
        "decoder": "neutts-decoder-q8_0.gguf",
        "encoder": "neutts-voice-encoder-q8_0.gguf",
    }
    voices = json.loads((args.source / "voices/voices.json").read_text(encoding="utf-8"))
    if set(voices) != set(spec["ui"]["builtin_voices"]):
        raise ValueError("Voice catalog differs from the NeuTTS Mini model spec")
    files = ["LICENSE", "THIRD_PARTY_NOTICES.md", "licenses/Apache-2.0.txt", "voices/voices.json"]
    files.extend(f"voices/{voice}.mtv" for voice in voices)
    data = bytearray()
    offsets = [0]
    for name in files:
        data.extend((args.source / name).read_bytes())
        offsets.append(len(data))

    from pypinyin_dict.phrase_pinyin_data import large_pinyin
    large_pinyin.load()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "text"
        export_text_resources(directory, args.ipadic)
        package = distribution("pypinyin-dict")
        license_file = next(file for file in package.files if file.name == "LICENSE")
        (directory / "LICENSE.pypinyin-dict").write_bytes(license_file.read_binary())
        for path in sorted(directory.iterdir()):
            files.append(f"text/{path.name}")
            data.extend(path.read_bytes())
            offsets.append(len(data))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(args.output, "audiocpp")
    writer.add_name(spec["display_name"])
    writer.add_description("Repacked for audio.cpp from Neuphonic's three original GGUFs with embedded voices.")
    writer.add_string("audiocpp.source_model", "neuphonic/neutts-mini-1")
    writer.add_string("audiocpp.source_format", "packed")
    writer.add_string("audiocpp.tensor_name_format", "native")
    writer.add_string("audiocpp.weight_type", "q8_0")
    writer.add_uint32("audiocpp.model_spec.version", 1)
    writer.add_string("audiocpp.model_spec.family", spec["family"])
    writer.add_string("audiocpp.model_spec.json", json.dumps(spec, ensure_ascii=False))
    writer.add_array("audiocpp.tensor_sources.names", list(sources))
    writer.add_array("audiocpp.tensor_sources.paths", list(sources.values()))
    writer.add_array("audiocpp.embedded_files.names", files)
    writer.add_key_value("audiocpp.embedded_files.offsets", offsets, GGUFValueType.ARRAY, GGUFValueType.UINT64)
    writer.add_array("audiocpp.embedded_files.data", bytes(data))

    for component, filename in sources.items():
        reader = GGUFReader(args.source / filename)
        for key, field in reader.fields.items():
            if key.startswith("minitts."):
                writer.add_key_value(key, field.contents(), *field.types)
        for tensor in reader.tensors:
            writer.add_tensor(f"{component}/{tensor.name}", tensor.data, raw_dtype=tensor.tensor_type)
        print(f"{component}: {len(reader.tensors)} tensors")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Packed {len(voices)} voices into {args.output}")


if __name__ == "__main__":
    main()
