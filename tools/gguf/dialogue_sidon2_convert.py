#!/usr/bin/env python3
"""Package DialogueSidon2's inference encoder, readout and DAC decoder as self-contained GGUF."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import torch
from safetensors.torch import load_file, save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--staging', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--type', choices=['f16', 'q8_0'], default='q8_0')
    parser.add_argument('--converter', type=Path, default=Path('build/debug/bin/audiocpp_gguf'))
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--log', action='store_true', required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    config = json.loads((args.source / 'config.json').read_text())
    if config['format'] != 'dialoguesidon2' or config['version'] != 1:
        raise ValueError('Expected a DialogueSidon2 version 1 release')
    raw = load_file(str(args.source / 'model.safetensors'))
    weights = {}
    for key, value in raw.items():
        if key.startswith('conditioner.'):
            weights[key.removeprefix('conditioner.')] = value
        elif key.startswith('readout.'):
            weights[key] = value
        elif key.startswith('vae.decoder.') and not key.endswith('.weight_g'):
            name = key.removeprefix('vae.')
            if key.endswith('.weight_v'):
                name = name.removesuffix('_v')
                value = torch._weight_norm(value, raw[key.removesuffix('_v') + '_g'], 0)
            weights[name] = value.contiguous()
            if key.endswith('.alpha'):
                weights[name.removesuffix('.alpha') + '.inv_alpha'] = (value + 1e-9).reciprocal()
    weights['latent_mean'] = raw['vae.mean'].reshape(1, -1, 1).contiguous()
    weights['latent_scale'] = (raw['vae.var'] + 1e-5).sqrt().reshape(1, -1, 1).contiguous()
    args.staging.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(args.staging / 'model.safetensors'))
    shutil.copyfile(args.source / 'config.json', args.staging / 'config.json')
    spec = Path(__file__).resolve().parents[2] / 'model_specs/dialogue_sidon2.json'
    command = [str(args.converter.resolve()), '--input', 'weights=' + str((args.staging / 'model.safetensors').resolve()),
               '--output', str(args.output.resolve()), '--root', str(args.staging.resolve()),
               '--family', 'dialogue_sidon2', '--model-spec', str(spec), '--type', args.type, '--log']
    patterns = ['weights/decoder.*', 'weights/latent_*']
    patterns += ['weights/' + name for name in weights if name.endswith('.bias') or 'norm' in name]
    for pattern in patterns:
        command += ['--keep-type', pattern + '=f32']
    if args.overwrite:
        command.append('--overwrite')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
