"""Export first readings from pypinyin 0.55.0 for MandarinPinyinReader."""
import argparse
from pathlib import Path

import pypinyin
from pypinyin.constants import PINYIN_DICT, PHRASES_DICT
from pypinyin.contrib.tone_convert import to_tone3


def export(directory):
    if pypinyin.__version__ != "0.55.0":
        raise RuntimeError("Install pypinyin==0.55.0 for reproducible dictionaries")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "pinyin_chars.tsv").open("w", encoding="utf-8") as output:
        for cp, readings in sorted(PINYIN_DICT.items()):
            syllable = to_tone3(readings.split(",")[0], neutral_tone_with_five=True)
            print(f"{cp:X}\t{syllable}", file=output)
    with (directory / "pinyin_phrases.tsv").open("w", encoding="utf-8") as output:
        for word, readings in sorted(PHRASES_DICT.items()):
            syllables = [to_tone3(x[0], neutral_tone_with_five=True) for x in readings]
            print(word, " ".join(syllables), sep="\t", file=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    export(parser.parse_args().directory)
