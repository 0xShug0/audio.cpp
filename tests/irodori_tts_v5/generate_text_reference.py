"""Print the reference literals used by test_text.cpp.

Mirrors Irodori-TTS 671c62b: normalize_text(text, preserve_tags=True) and
tag_dropout_text (irodori_tts/text_normalization.py), and the Hugging Face
encoding of a small Unigram tokenizer with added tokens, as
PretrainedTextTokenizer.encode does it (BOS, then the text without special
tokens). Needs the Irodori-TTS package and `tokenizers`; no checkpoint.

    python tests/irodori_tts_v5/generate_text_reference.py
"""

from __future__ import annotations

import json
import sys

from tokenizers import Tokenizer

from irodori_tts.text_normalization import normalize_text, tag_dropout_text

NORMALIZE_CASES = [
    "「こんにちは<whisper>…………さよなら</whisper>」",
    "テスト\t[笑い声]\u3000です？！",
    "A\u2010B\u2212C\u2015D\u301cE\uff5e\u2014\u2013",
    "[n]改行\\[n\\]です",
    "<laugh>ははは<a<b>",
    "１２３ＡＢＣ...と..と；;",
    "♥●◯〇▼①",
    "（<slow>ゆっくり</slow>）",
    "「a」「b」",
    "\ue000<soft>x</soft>",
]

DROPOUT_CASES = [
    "<whisper>こんにちは</whisper>",
    "[sigh] はい",
    "[sigh]",
    "<soft> </soft>",
    "タグなし",
    "a[b<c>d]e",
]

# Unigram vocab of the tokenizer test: (piece, score).
VOCAB = [
    ("<unk>", 0.0), ("<s>", 0.0), ("</s>", 0.0), ("<pad>", 0.0),
    ("\u2581", -5.0), ("こ", -5.0), ("ん", -5.0), ("に", -5.0), ("ち", -5.0), ("は", -5.0),
    ("こんにちは", -6.0), ("<", -5.0), (">", -5.0), ("/", -5.0), ("w", -5.0), ("h", -5.0),
    ("i", -5.0), ("s", -5.0), ("p", -5.0), ("e", -5.0), ("r", -5.0), ("o", -5.0), ("f", -5.0),
    ("t", -5.0), ("<w", -6.0), ("\u2581は", -5.5), ("[", -5.0), ("]", -5.0),
]
BASE_VOCAB_SIZE = len(VOCAB)
SPECIAL_TOKENS = ["<whisper>", "</whisper>", "<soft>", "</soft>"]

TOKENIZE_CASES = [
    "こんにちは",
    "<whisper>こんにちは</whisper>",
    "こん<whisper>にち</whisper>は",
    "<whisper><soft>こ</soft></whisper>",
    "<whispe>は",
    " は <s>こ",
    "<soft>",
]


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


def tokenizer_json() -> dict:
    added = [
        {"id": index, "content": piece, "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": True}
        for index, (piece, _) in enumerate(VOCAB[:4])
    ]
    added += [
        {"id": BASE_VOCAB_SIZE + index, "content": token, "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True}
        for index, token in enumerate(SPECIAL_TOKENS)
    ]
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "never",
                          "split": False},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "Unigram", "unk_id": 0, "vocab": [list(item) for item in VOCAB],
                  "byte_fallback": True},
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    print("// normalize_text(text, preserve_tags=True)")
    for text in NORMALIZE_CASES:
        print(f"    {{{cpp_string(text)}, {cpp_string(normalize_text(text, preserve_tags=True))}}},")
    print("// tag_dropout_text(text); nullptr: None")
    for text in DROPOUT_CASES:
        result = tag_dropout_text(text)
        expected = "nullptr" if result is None else cpp_string(result)
        print(f"    {{{cpp_string(text)}, {expected}}},")
    payload = tokenizer_json()
    print("// tokenizer.json")
    print(json.dumps(payload, ensure_ascii=True))
    tokenizer = Tokenizer.from_str(json.dumps(payload))
    print("// BOS + encode(text, add_special_tokens=False)")
    for text in TOKENIZE_CASES:
        ids = [1] + tokenizer.encode(text, add_special_tokens=False).ids
        print(f"    {{{cpp_string(text)}, {{{', '.join(str(i) for i in ids)}}}}},")


if __name__ == "__main__":
    main()
