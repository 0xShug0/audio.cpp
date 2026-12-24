"""Build dictionaries for the framework Mandarin and Japanese readers."""

from pathlib import Path
import shutil
import subprocess
import sys


def export_text_resources(output, ipadic):
    import jieba
    from jieba.finalseg.prob_start import P as start
    from jieba.finalseg.prob_trans import P as transitions
    from jieba.finalseg.prob_emit import P as emissions
    from pypinyin.constants import PINYIN_DICT, PHRASES_DICT
    from pypinyin.contrib.tone_convert import to_tone3

    output.mkdir()

    def tone(value):
        return to_tone3(value, neutral_tone_with_five=True)

    with (output / 'pinyin-characters.tsv').open('w', encoding='utf-8') as out:
        for codepoint, readings in sorted(PINYIN_DICT.items()):
            out.write(f'{codepoint:X}\t{tone(readings.split(",")[0])}\n')
    with (output / 'pinyin-phrases.tsv').open('w', encoding='utf-8') as out:
        for phrase, readings in sorted(PHRASES_DICT.items()):
            if len(phrase) != len(readings):
                raise ValueError(f'pinyin phrase does not have one reading per character: {phrase}')
            out.write(phrase + '\t' + ' '.join(tone(reading[0]) for reading in readings) + '\n')
    shutil.copyfile(Path(jieba.__file__).parent / 'dict.txt', output / 'jieba.dict.utf8')
    states = 'BEMS'
    floor = -3.14e100
    with (output / 'jieba.hmm.utf8').open('w', encoding='utf-8') as out:
        out.write(' '.join(str(start.get(state, floor)) for state in states) + '\n')
        for state in states:
            out.write(' '.join(str(transitions[state].get(target, floor)) for target in states) + '\n')
        for state in states:
            out.write(','.join(f'{char}:{value}' for char, value in sorted(emissions[state].items())) + '\n')

    repo = Path(__file__).resolve().parents[2]
    shutil.copyfile(repo / "src/models/yingmusic_singer_plus/LICENSE.jieba", output / "LICENSE.jieba")
    shutil.copyfile(repo / "docs/framework/pypinyin-LICENSE.txt", output / "LICENSE.pypinyin")
    shutil.copyfile(repo / "tools/gguf/chatterbox/LICENSE.ipadic", output / "LICENSE.ipadic")
    subprocess.run([sys.executable, str(repo / "tools/gguf/chatterbox/chatterbox_ja_dict_prepare.py"),
                    "--analysis", "--ipadic", str(ipadic), "--output", str(output / "ipadic.dict")], check=True)
