"""Print the reference literals used by test_hf_unigram_tokenizer.cpp.

Each case is a small tokenizer.json encoded by Hugging Face `tokenizers`
(reference values from 0.22.2) with add_special_tokens=False. Needs only
`tokenizers`.

    python tests/unittests/hf_unigram_tokenizer_reference.py
"""

from __future__ import annotations

import json
import sys

from tokenizers import Tokenizer


def added(token_id: int, content: str, special: bool = True) -> dict:
    return {"id": token_id, "content": content, "single_word": False, "lstrip": False, "rstrip": False,
            "normalized": False, "special": special}


def metaspace(prepend_scheme: str, split: bool) -> dict:
    return {"type": "Metaspace", "replacement": "▁", "prepend_scheme": prepend_scheme, "split": split}


def tokenizer(vocab, added_tokens, pre_tokenizer, byte_fallback: bool) -> dict:
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": None,
        "decoder": None,
        "model": {"type": "Unigram", "unk_id": 0, "vocab": [list(item) for item in vocab],
                  "byte_fallback": byte_fallback},
    }


# Japanese pieces, byte pieces for U+00E9, and tag-like added tokens, one of
# them a prefix of another.
VOCAB_JA = [
    ("<unk>", 0.0), ("<s>", 0.0), ("</s>", 0.0), ("▁", -5.0), ("こ", -5.0), ("ん", -5.0),
    ("に", -5.0), ("ち", -5.0), ("は", -5.0), ("こんにちは", -6.0),
    ("<", -5.0), (">", -5.0), ("w", -5.0), ("h", -5.0), ("i", -5.0), ("s", -5.0), ("<w", -6.0),
    ("▁は", -5.5), ("<0xC3>", -7.0), ("<0xA9>", -7.0),
]
ADDED_JA = [added(0, "<unk>"), added(1, "<s>"), added(2, "</s>"), added(20, "<whisper>"),
            added(21, "</whisper>"), added(22, "<wh", special=False)]
CASES_JA = [
    "こんにちは",
    "<whisper>こんにちは</whisper>",
    "こん<whisper>にち</whisper>は",
    "<whispe>は",
    " は <s>こ",
    "ééxは",
    "xé",
    "",
]

# Equal-score paths, duplicate pieces and unknown runs without byte fallback.
VOCAB_TIES = [
    ("<unk>", 0.0), ("▁", -1.0), ("a", -1.0), ("b", -1.0), ("ab", -2.0), ("c", -1.0),
    ("bc", -2.0), ("abc", -3.0), ("▁a", -2.0), ("d", -4.0), ("d", -1.5), ("<0x7A>", -1.0),
]
ADDED_TIES = [added(12, "bcd"), added(13, "bc d", special=False), added(14, "ab")]
CASES_TIES = ["ab", "abc", "cab", "a b", "xyz a", "dd", "abcd", "zz", "a bc d", "bcab"]


def configurations():
    yield "kJapanese", tokenizer(VOCAB_JA, ADDED_JA, metaspace("never", False), True), CASES_JA
    yield "kAlwaysSplit", tokenizer(VOCAB_TIES, [], metaspace("always", True), False), CASES_TIES
    yield "kFirstSplit", tokenizer(VOCAB_TIES, ADDED_TIES, metaspace("first", True), True), CASES_TIES
    yield "kAlwaysWhole", tokenizer(VOCAB_TIES, ADDED_TIES, metaspace("always", False), False), CASES_TIES
    yield "kNoPreTokenizer", tokenizer(VOCAB_TIES, ADDED_TIES, None, False), CASES_TIES


def cpp_string(text: str) -> str:
    """A C++ string literal of the UTF-8 bytes of ``text``."""
    out = []
    escaped = False
    for byte in text.encode("utf-8"):
        char = chr(byte)
        if 0x20 <= byte < 0x7F and char not in '"\\?':
            if escaped and char in "0123456789abcdefABCDEF":
                out.append('""')
            out.append(char)
            escaped = False
        else:
            out.append(f"\\x{byte:02X}")
            escaped = True
    return '"' + "".join(out) + '"'


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for name, payload, cases in configurations():
        text = json.dumps(payload, ensure_ascii=True)
        encoder = Tokenizer.from_str(text)
        print(f'const char * const {name}Json = R"json({text})json";')
        print(f"const std::vector<EncodeCase> {name}Cases = {{")
        for case in cases:
            ids = encoder.encode(case, add_special_tokens=False).ids
            print(f"    {{{cpp_string(case)}, {{{', '.join(str(i) for i in ids)}}}}},")
        print("};")


if __name__ == "__main__":
    main()
