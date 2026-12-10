#!/usr/bin/env python3
"""Package YingMusic-Singer-Plus inference weights and frontend resources as GGUF."""
import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
from safetensors.torch import load_file, save_file


def prepare_mandarin(upstream, staging):
    import onnx
    from onnx import numpy_helper
    import jieba
    from jieba.finalseg import prob_emit, prob_start, prob_trans
    from pypinyin import BOPOMOFO, lazy_pinyin
    root = upstream / 'src/YingMusicSinger/utils/f5_tts/g2p'
    model = onnx.load(root / 'sources/g2p_chinese_model/poly_bert_model.onnx')
    initializers = {tensor.name: numpy_helper.to_array(tensor) for tensor in model.graph.initializer}
    weights = {'g2p.' + name: torch.from_numpy(value.copy()) for name, value in initializers.items()
               if name.startswith(('bert.', 'classifier.'))}
    for node in model.graph.node:
        if node.op_type == 'MatMul' and node.input[1] in initializers:
            name = node.name.strip('/').removesuffix('/MatMul').replace('/', '.') + '.weight'
            weights['g2p.' + name] = torch.from_numpy(initializers[node.input[1]].T.copy())
    original_directory = Path.cwd()
    sys.path.insert(0, str(upstream))
    try:
        os.chdir(upstream)
        mandarin = importlib.import_module('src.YingMusicSinger.utils.f5_tts.g2p.g2p.mandarin')
        jieba.initialize()
        word_pinyin = dict(mandarin.word_pinyin_dict)
        # Correct two upstream dictionary typos before packaging Mandarin tones.
        for word in ('第六空', '第六个空'):
            word_pinyin[word] = ' '.join('liu4' if p == 'liu6' else p
                                       for p in word_pinyin[word].split())
        fallback = {}
        for word, pronunciations in word_pinyin.items():
            if any(p[:-1] not in mandarin.pinyin_2_bopomofo_dict or p[-1] not in mandarin.tone_dict
                   for p in pronunciations.split()):
                fallback[word] = lazy_pinyin(word, BOPOMOFO)
        with (root / 'sources/g2p_chinese_model/vocab.txt').open(encoding='utf-8') as vocabulary_file:
            bert_vocabulary = [line.rstrip('\n') for line in vocabulary_file]
        resources = {
            'word_pinyin': word_pinyin,
            'pinyin_bopomofo': mandarin.pinyin_2_bopomofo_dict,
            'poly_chars': sorted(mandarin.poly_dict),
            'fallback_bopomofo': fallback,
            'bopomofo_ipa': [(pattern.pattern, replacement) for pattern, replacement in mandarin._bopomofo_to_ipa],
            'pronunciations': mandarin.g2pw_poly_predict.pron_dict_id_2_pinyin,
            'bert_vocabulary': bert_vocabulary,
            'jieba_frequencies': {word: frequency for word, frequency in jieba.dt.FREQ.items() if frequency},
            'jieba_total': jieba.dt.total,
            'hmm_start': prob_start.P, 'hmm_trans': prob_trans.P, 'hmm_emit': prob_emit.P,
            'numeric_chars': ''.join(chr(c) for c in range(0x4e00, 0xa000) if chr(c).isnumeric()),
        }
        (staging / 'mandarin.json').write_text(json.dumps(resources, ensure_ascii=False, separators=(',', ':')) + '\n')
    finally:
        os.chdir(original_directory)
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Official Hugging Face checkpoint directory.')
    parser.add_argument('--upstream', type=Path, required=True, help='Unmodified upstream source checkout.')
    parser.add_argument('--staging', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--type', choices=['f32', 'f16', 'q8_0'], default='f16')
    parser.add_argument('--converter', type=Path, default=Path('build/debug/bin/audiocpp_gguf'))
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    args.upstream = args.upstream.resolve()
    args.staging = args.staging.resolve()
    if args.output.exists() and not args.overwrite:
        parser.error('output exists; pass --overwrite to replace it')
    args.staging.mkdir(parents=True, exist_ok=True)
    state = load_file(args.source / 'model.safetensors')
    # This inference configuration uses the pretrained teacher, not the student.
    # The final boundary-only head is also unused by melody conditioning.
    state = {name: value for name, value in state.items()
             if not name.startswith(('model.midi_extractor.', 'midi_teacher.midi_conform.att2.',
                                     'midi_teacher.midi_conform.cutheard.'))
             and not name.endswith('.num_batches_tracked')}
    for name in list(state):
        if not name.endswith('.weight_v'):
            continue
        prefix = name[:-len('.weight_v')]
        value = state.pop(name)
        gain = state.pop(prefix + '.weight_g')
        state[prefix + '.weight'] = torch._weight_norm(value, gain, 0).contiguous()
    state.update(prepare_mandarin(args.upstream, args.staging))
    save_file({name: value.contiguous() for name, value in state.items()}, args.staging / 'model.safetensors')
    vocabulary = json.loads((args.upstream / 'src/YingMusicSinger/utils/f5_tts/g2p/g2p/vocab.json').read_text())
    # Preserve Python's Unicode \w/\s cleaner semantics without a C++ locale or
    # a new runtime dependency. The checkpoint's phone IDs remain unchanged.
    word_ranges, whitespace = [], []
    start = None
    for codepoint in range(0x110001):
        word = codepoint < 0x110000 and (chr(codepoint).isalnum() or codepoint == 95)
        if word and start is None:
            start = codepoint
        elif not word and start is not None:
            word_ranges.append([start, codepoint - 1])
            start = None
        if codepoint < 0x110000 and chr(codepoint).isspace():
            whitespace.append(codepoint)
    vocabulary['word_ranges'] = word_ranges
    vocabulary['whitespace'] = whitespace
    (args.staging / 'phone_vocab.json').write_text(json.dumps(vocabulary, ensure_ascii=False) + '\n')
    for name in ['LICENSE', 'LICENSE-STABILITY']:
        shutil.copyfile(args.upstream / name, args.staging / name)
    license_root = Path(__file__).resolve().parents[2] / 'src/models/yingmusic_singer_plus'
    for name in ['LICENSE.amphion', 'LICENSE.jieba']:
        shutil.copyfile(license_root / name, args.staging / name)
    (args.staging / 'NOTICE').write_text(
        'YingMusic-Singer-Plus by ASLP-lab: https://github.com/ASLP-lab/YingMusic-Singer-Plus\n'
        'Checkpoint: https://huggingface.co/ASLP-lab/YingMusic-Singer-Plus\n'
        'Converted for audio.cpp. Unused student and boundary-head weights omitted; '
        'weight normalization folded offline. See LICENSE and LICENSE-STABILITY.\n'
        'The native lyric frontend includes Amphion pronunciation rules and Jieba dictionary/HMM data; '
        'see LICENSE.amphion and LICENSE.jieba.\n')
    spec = Path(__file__).resolve().parents[2] / 'model_specs/yingmusic_singer_plus.json'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(args.converter.resolve()), '--root', str(args.staging.resolve()),
               '--family', 'yingmusic_singer_plus', '--model-spec', str(spec), '--type', args.type,
               '--input', f'model={args.staging.resolve()}/model.safetensors',
               '--output', str(args.output.resolve()), '--log']
    # Preserve the teacher, codec, normalization and positional tables in FP32.
    for pattern in ['model/g2p.*', 'model/midi_teacher.*', 'model/vae.*', 'model/melody_spectrogram_extract.*',
                    'model/model.transformer.text_embed_p.*', 'model/model.transformer.time_embed.*',
                    'model/model.transformer.rotary_embed.*', 'model/model.transformer.norm_out.*',
                    'model/model.transformer.input_embed_with_midi.*']:
        command += ['--keep-type', pattern + '=f32']
    for name, tensor in state.items():
        if tensor.ndim < 2:
            command += ['--keep-type', f'model/{name}=f32']
    if args.overwrite:
        command.append('--overwrite')
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
