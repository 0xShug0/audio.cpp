#!/usr/bin/env python3
"""Package VoXtream3, its Mimi codec and ReDimNet2 speaker encoder in one GGUF.

Download the original VoXtream3 model.safetensors, config.json and
phoneme_vocab.json. Supply the Mimi tokenizer-e351c8d8-checkpoint125.safetensors
and ReDimNet2 b3-vb2+vox2+cnc2_v0-lm.pt used by the upstream generator.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def export_text_resources(output):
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


def stage_checkpoint(source, mimi, speaker, espeak_data, staging):
    config = json.loads((source / "config.json").read_text())
    if (config["dep_former_head"] != "mog" or config["mog_ar_levels"] != 3
            or config["mog_input_codebooks"] != 28 or not config["mog_input_prompt"]):
        raise ValueError("expected the VoXtream3 continuous-latent MoG checkpoint")
    weight_map = {}
    for prefix, path, filename in (
        ("", source / "model.safetensors", "model.safetensors"),
        ("mimi/", mimi, "mimi.safetensors"),
    ):
        with safe_open(path, framework="pt", device="cpu") as tensors:
            if prefix:
                save_file({prefix + name: tensors.get_tensor(name).contiguous()
                           for name in tensors.keys()}, staging / filename)
            else:
                (staging / filename).symlink_to(path.resolve())
            weight_map.update({prefix + name: filename for name in tensors.keys()})
    # The official speaker checkpoint contains only a state_dict plus plain
    # configuration. weights_only prevents execution of checkpoint Python objects.
    encoder = torch.load(speaker, map_location="cpu", weights_only=True)
    speaker_weights = {"speaker/" + name: value.contiguous()
                       for name, value in encoder["state_dict"].items()}
    save_file(speaker_weights, staging / "speaker.safetensors")
    weight_map.update({name: "speaker.safetensors" for name in speaker_weights})
    (staging / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (staging / "config.json").write_text(json.dumps(config, ensure_ascii=False))
    (staging / "phoneme_vocab.json").write_bytes((source / "phoneme_vocab.json").read_bytes())
    shutil.copytree(espeak_data, staging / "espeak-ng-data")


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--mimi", type=Path, required=True)
    parser.add_argument("--speaker", type=Path, required=True)
    parser.add_argument("--espeak-data", type=Path, required=True,
                        help="espeak-ng-data directory to embed for standalone phonemization")
    parser.add_argument("--ipadic", type=Path, required=True, help="MeCab IPADIC source directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--type", choices=("native", "f32", "f16", "q8_0"), default="f16")
    parser.add_argument("--converter", type=Path, default=repo / "build/debug/bin/audiocpp_gguf")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="voxtream3-") as temporary:
        staging = Path(temporary)
        stage_checkpoint(args.model_dir, args.mimi, args.speaker, args.espeak_data, staging)
        export_text_resources(staging / "text")
        subprocess.run([sys.executable, str(repo / "tools/gguf/chatterbox/chatterbox_ja_dict_prepare.py"),
                        "--analysis", "--ipadic", str(args.ipadic), "--output", str(staging / "text/ipadic.dict")], check=True)
        command = [str(args.converter), "--input", str(staging / "model.safetensors.index.json"),
                   "--root", str(staging), "--output", str(args.output),
                   "--type", args.type, "--family", "voxtream3"]
        command.extend(["--model-spec", str(repo / "model_specs/voxtream3.json")])
        if args.overwrite:
            command.append("--overwrite")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
