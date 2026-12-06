#!/usr/bin/env python3
"""Dump the reference MTLTokenizer's token ids for the Chatterbox CJK parity probe.

The reference is resemble-ai/chatterbox's src/chatterbox/models/tokenizers/tokenizer.py
(pinned: bf169fe5f518760cb0b6c6a6eba3f885e10fa86f). It is loaded from its file with
torch and huggingface_hub stubbed, since neither is needed to tokenize, and reads
Cangjie5_TC.json from the directory of the tokenizer JSON instead of the Hub.

  python tests/chatterbox/chatterbox_reference_ids.py \
      --upstream /path/to/chatterbox/src/chatterbox/models/tokenizers/tokenizer.py \
      --tokenizer-json /path/to/grapheme_mtl_merged_expanded_v1.json \
      --cases tests/chatterbox/chatterbox_cjk_cases.tsv \
      --output /tmp/chatterbox/reference_ids.json

Dependencies: `tokenizers`; `pykakasi` for Japanese with kanji; `spacy-pkuseg` for
the reference's Chinese word segmentation. Without pkuseg the reference writes
Chinese without the spaces between words, which is what audio.cpp does; the
script records which of the two it ran (`zh_segmenter`). pykakasi's readings are
not IPAdic's: Japanese sentences with kanji are recorded with `"kanji": true` so
that the probe can report them apart (see docs/tts.md, Chatterbox).
"""
import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path


def load_reference(upstream: Path, cangjie_dir: Path):
    torch = types.ModuleType("torch")
    torch.Tensor = type("Tensor", (), {})
    sys.modules.setdefault("torch", torch)
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda repo_id, filename, cache_dir=None, **_: str(cangjie_dir / filename)
    sys.modules["huggingface_hub"] = hub
    spec = importlib.util.spec_from_file_location("chatterbox_reference_tokenizer", upstream)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True, help="lines of '<language>\t<text>'")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import logging
    logging.disable(logging.CRITICAL)
    module = load_reference(args.upstream, args.tokenizer_json.parent)
    tokenizer = module.MTLTokenizer(str(args.tokenizer_json))
    segmenter = "pkuseg" if tokenizer.cangjie_converter.segmenter is not None else "none"

    cases = []
    for line in args.cases.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        language, text = line.split("\t", 1)
        ids = tokenizer.encode(text, language_id=language)
        kanji = language == "ja" and any(module.is_kanji(c) for c in text)
        cases.append({"lang": language, "text": text, "ids": ids, "kanji": kanji})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"zh_segmenter": segmenter, "cases": cases}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {args.output} ({len(cases)} cases, zh_segmenter={segmenter})")


if __name__ == "__main__":
    main()
