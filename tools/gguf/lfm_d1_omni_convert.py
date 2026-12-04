#!/usr/bin/env python3
"""Package a published d1-Omni GGUF pair as one self-contained audio.cpp GGUF.

Requires numpy and gguf. Uses audiocpp_gguf for tensor storage, namespaces,
embedded resources and the model spec. Tensor bytes and precision are retained;
vision tensors unused by audio.cpp's audio-decision family are excluded.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from gguf import GGUFReader


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--audio-projector', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True,
                        help='upstream calibration.json at 81222dae8bf8bdd7f903643b5b2a8803bf2e3176')
    parser.add_argument('--license', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--converter', type=Path, default=repo / 'build/debug/bin/audiocpp_gguf')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.audio_projector.name != 'mmproj-' + args.model.name:
        parser.error('expected the matching published main/mmproj GGUF pair')
    model = GGUFReader(args.model)
    audio = GGUFReader(args.audio_projector)
    m = {k: v.contents() for k, v in model.fields.items()}
    a = {k: v.contents() for k, v in audio.fields.items()}
    if (m['general.architecture'], m['lfm3.decision.type']) != ('lfm3', 'lfm3-d1-omni'):
        parser.error('expected the published d1-Omni backbone')
    if a['clip.audio.projector_type'] != 'lfm3a' or not a['clip.has_audio_encoder']:
        parser.error('expected the lfm3a audio encoder/projector')
    kv = m['lfm3.attention.head_count_kv']
    sliding = m['lfm3.attention.sliding_window_pattern']
    layers = ['conv' if n == 0 else 'sliding_attention' if window else 'full_attention'
              for n, window in zip(kv, sliding, strict=True)]
    factors = next(t.data.reshape(-1).tolist() for t in model.tensors if t.name == 'rope_freqs.weight')
    # Partial rotation is represented by the existing F32 rope_freqs tensor.
    active = next((i for i, value in enumerate(factors) if value != 1.0), len(factors))
    if any(value != float(np.float32(1e30)) for value in factors[active:]):
        parser.error('unsupported RoPE frequency-factor schedule')
    backbone = dict(hidden_size=m['lfm3.embedding_length'], intermediate_size=m['lfm3.feed_forward_length'],
                    num_attention_heads=m['lfm3.attention.head_count'], num_key_value_heads=next(n for n in kv if n),
                    head_dim=m['lfm3.attention.key_length'], conv_kernel_size=m['lfm3.shortconv.l_cache'],
                    norm_eps=m['lfm3.attention.layer_norm_rms_epsilon'], attention_gate=True, sandwich_norm=True,
                    rope_theta=m['lfm3.rope.freq_base'], sliding_rope_theta=m['lfm3.rope.freq_base_swa'],
                    rotary_dims=active * 2, layers=layers, context_length=m['lfm3.context_length'],
                    sliding_window=m['lfm3.attention.sliding_window'],
                    vocab_size=len(m['tokenizer.ggml.tokens']))
    names = {t.name: t for t in audio.tensors}
    audio_layers = ['conv' if f'a.blk.{i}.conv_dw.weight' in names else 'full_attention'
                    for i in range(a['clip.audio.block_count'])]
    kernel = next(int(t.shape[0]) for t in audio.tensors if t.name.endswith('conv_dw.weight') and t.name.startswith('a.'))
    audio_config = dict(hidden_size=a['clip.audio.embedding_length'], intermediate_size=a['clip.audio.feed_forward_length'],
                        num_attention_heads=a['clip.audio.attention.head_count'],
                        num_key_value_heads=a['clip.audio.attention.head_count_kv'],
                        head_dim=a['clip.audio.embedding_length'] // a['clip.audio.attention.head_count'],
                        conv_kernel_size=kernel, norm_eps=a['clip.audio.attention.layer_norm_epsilon'],
                        attention_gate=False, sandwich_norm=False, rope_theta=1000000.0,
                        sliding_rope_theta=1000000.0, rotary_dims=a['clip.audio.embedding_length'] // a['clip.audio.attention.head_count'],
                        layers=audio_layers, sliding_window=a['clip.audio.window_size'],
                        conv_channels=int(names['a.conv1d.0.weight'].shape[-1]), mel_bins=a['clip.audio.num_mel_bins'])
    if a['clip.audio.projection_dim'] != backbone['hidden_size'] or m['lfm3.attention.causal']:
        parser.error('unsupported projector size or causal backbone')
    temperatures = {'noul': m['lfm3.decision.temperature.noul']}
    temperatures.update({f'choice:{bucket}': m['lfm3.decision.temperature.choice'] for bucket in ['small', 'mid', 'large', 'inventory']})
    temperatures.update({f'score:{levels}': m['lfm3.decision.temperature.score'] for levels in range(2, 11)})
    tables = json.loads(args.calibration.read_text(encoding="utf-8"))['tables']
    calibration = dict(default=temperatures['noul'], temperatures=temperatures,
                       tables={name: tables[name] for name in ['estimate', 'multiple']},
                       checkpoint='LiquidAI/d1-Omni-2B', revision='81222dae8bf8bdd7f903643b5b2a8803bf2e3176')
    tokenizer = dict(tokens=m['tokenizer.ggml.tokens'], merges=m['tokenizer.ggml.merges'],
                     token_types=m['tokenizer.ggml.token_type'], ignore_merges=m.get('tokenizer.ggml.ignore_merges', True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='d1-omni-package-') as temporary:
        stage = Path(temporary)
        for name, content in [('config', dict(model_type='lfm_d1_omni', backbone=backbone, audio_encoder=audio_config)),
                              ('tokenizer', tokenizer), ('calibration', calibration)]:
            (stage / (name + '.json')).write_text(json.dumps(content, ensure_ascii=False) + '\n', encoding="utf-8")
        (stage / 'LICENSE').write_bytes(args.license.read_bytes())
        command = [str(args.converter.resolve()), '--input', f'backbone={args.model.resolve()}',
                   '--input', f'audio_encoder={args.audio_projector.resolve()}', '--root', str(stage),
                   '--family', 'lfm_d1_omni', '--model-spec', str(repo / 'model_specs/lfm_d1_omni.json'),
                   '--type', 'orig', '--output', str(args.output.resolve()), '--log']
        # Only the audio encoder/projector is consumed by this family.
        for tensor in audio.tensors:
            if not tensor.name.startswith(('a.', 'mm.a.')):
                command += ['--exclude-prefix', 'audio_encoder/' + tensor.name]
        if args.overwrite:
            command.append('--overwrite')
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
