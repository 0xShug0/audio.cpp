#!/usr/bin/env python3
"""Export independent pypinyin reference cases, without changing its algorithms.

Run tools/gguf/mandarin_pinyin_dictionary_prepare.py separately for the neutral dictionary.
The C++ reference test consumes these cases and that dictionary. Neither is a
checked-in asset; the pure unit test has no external dependencies.
"""

import argparse
import importlib.metadata
import json
import random
from pathlib import Path


def main() -> None:
    import jieba
    from pypinyin import Style, lazy_pinyin, phrases_dict, pinyin_dict
    from pypinyin.contrib.tone_convert import to_tone3

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    readings = []

    def add(text: str, mode: str) -> None:
        words = list(jieba.cut(text)) if mode == "segmented" else None
        source = words if words is not None else [text] if mode == "word" else text
        expected = "".join(lazy_pinyin(source, style=Style.TONE3, neutral_tone_with_five=True))
        case = {"text": text, "mode": mode, "expected": expected}
        if words is not None:
            case["words"] = words
        readings.append(case)

    # Exhaustive default-character and phrase lookup, not a selected demo corpus.
    for cp in sorted(pinyin_dict.pinyin_dict):
        add(chr(cp), "word")
    for text in sorted(phrases_dict.phrases_dict):
        add(text, "word")
        add(text, "longest")

    for text in ["清晨", "重庆银行的行长喜欢音乐。", "银行家", "长大衣", "女儿穿着绿色的衣服。",
                 "你好，世界！", "AI 工作室使用 Python3.12。", "ni3 hao3，今天 42%。", "你好👋\n重庆！",
                 "繁體中文與簡體中文", "一不一样", "什么事情", "123 abc", "", "你好\t世界"]:
        add(text, "longest")
        add(text, "segmented")

    random_source = random.Random(20261209)
    words = sorted(phrases_dict.phrases_dict)
    for _ in range(1000):
        text = random_source.choice(words) + random_source.choice(words)
        add(text, "longest")

    marked = {value for values in pinyin_dict.pinyin_dict.values() for value in values.split(",")}
    marked.update(value for values in phrases_dict.phrases_dict.values() for alternatives in values for value in alternatives)
    syllables = [{"input": value, "expected": to_tone3(value, neutral_tone_with_five=True)} for value in sorted(marked)]
    output = {"pypinyin_version": importlib.metadata.version("pypinyin"),
              "jieba_version": importlib.metadata.version("jieba"), "syllables": syllables, "readings": readings}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"pypinyin_version": output["pypinyin_version"], "syllables": len(syllables), "readings": len(readings)}))


if __name__ == "__main__":
    main()
