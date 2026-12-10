#!/usr/bin/env python3
"""Prepare a model-independent pronunciation dictionary for MandarinPinyinReader.

Requires pypinyin only during preparation. No downloads are performed. Package
the resulting TSV and license with the model; Python is not a runtime dependency.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def prepare(output_dir: Path) -> Path:
    from pypinyin import phrases_dict, pinyin_dict
    from pypinyin.contrib.tone_convert import to_tone3

    version = importlib.metadata.version("pypinyin")
    entries = {chr(cp): [value.split(",")[0]] for cp, value in pinyin_dict.pinyin_dict.items()}
    for word, readings in phrases_dict.phrases_dict.items():
        if word in entries:
            raise ValueError(f"Duplicate dictionary key: {word!r}")
        if len(word) != len(readings):
            raise ValueError(f"Dictionary alignment error: {word!r}")
        entries[word] = [reading[0] for reading in readings]

    lines = [f"# pypinyin {version}; lexical readings; no tone sandhi"]
    for text, readings in sorted(entries.items()):
        if not text or any(ch in text for ch in "\t\r\n"):
            raise ValueError(f"Dictionary key is not representable in TSV: {text!r}")
        numbered = [to_tone3(value, neutral_tone_with_five=True) for value in readings]
        if any(not value or any(ch.isspace() for ch in value) for value in numbered):
            raise ValueError(f"Invalid dictionary reading for {text!r}: {numbered!r}")
        lines.append(text + "\t" + " ".join(numbered))

    distribution = importlib.metadata.distribution("pypinyin")
    licenses = [path for path in distribution.files or [] if path.name == "LICENSE.txt"]
    if len(licenses) != 1:
        raise RuntimeError("Cannot identify pypinyin's installed license; install its complete distribution")
    license_text = distribution.locate_file(licenses[0]).read_text(encoding="utf-8")
    notices = (
        "Pronunciation data sources:\n"
        "https://github.com/mozillazg/python-pinyin\n"
        "https://github.com/mozillazg/pinyin-data\n"
        "https://github.com/mozillazg/phrase-pinyin-data\n\n"
        "pinyin-data: Copyright (c) 2016 mozillazg\n"
        "phrase-pinyin-data: Copyright (c) 2017 mozillazg\n\n"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "mandarin_pinyin.tsv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (output_dir / "mandarin_pinyin.LICENSE.txt").write_text(notices + license_text, encoding="utf-8", newline="\n")
    metadata = {"source": "pypinyin", "version": version, "entries": len(entries),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "tone_sandhi": False}
    (output_dir / "mandarin_pinyin.metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output_dir)


if __name__ == "__main__":
    main()
