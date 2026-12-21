#!/usr/bin/env python3
"""Package an official DeFormer release checkpoint as a self-contained audio.cpp GGUF.

Reads a `torch.save` release file from facebook/DeFormer (`deformer_m.pt`, `deformer_s.pt`, ...),
whose dictionary is `{"format_version": 1, "config": {...}, "model": state_dict}`. The tensors
are stored in F32 or with F16 or BF16 projection weights under `weights/`; the architecture config is embedded as `config.json`
together with the model spec. Every tensor is verified byte for byte after packaging.

Dependencies: torch, numpy, safetensors, gguf (the `gguf` Python package) and a built
`audiocpp_gguf`. Tested with the facebook/DeFormer v1.0.0 release files.

    hf download facebook/DeFormer deformer_m.pt --local-dir models/DeFormer
    python tools/gguf/deformer_convert.py --checkpoint models/DeFormer/deformer_m.pt \
        --output models/DeFormer-GGUF/deformer-m-f32.gguf
"""
import argparse
import hashlib
import json
import logging
import subprocess
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ["drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
           "wind", "pitched_perc", "keys", "sitar", "sfx", "strings"]
# Fields the C++ port implements as constants; anything else is rejected here rather than at load time.
FIXED = {"sample_rate": 44100, "audio_channels": 2, "segment_samples": 176400, "nfft": 4096,
         "hop_size": 1024, "band_ratios": [0.175, 0.392, 0.433], "band_strides": [1, 4, 16],
         "band_kernels": [3, 4, 16], "conv_kernel": 3, "mlp_ratio": 4.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True, help='DeFormer release .pt file')
    parser.add_argument('--output', type=Path, required=True, help='GGUF file to write')
    parser.add_argument('--audiocpp-gguf', type=Path, default=ROOT / 'build/debug/bin/audiocpp_gguf')
    parser.add_argument('--type', choices=('f32', 'f16', 'bf16'), default='f32')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--log', type=Path, help='also write the log to this file')
    args = parser.parse_args()
    handlers = [logging.StreamHandler()]
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log))
    logging.basicConfig(level=logging.INFO, format='%(message)s', handlers=handlers)

    checkpoint = torch.load(str(args.checkpoint), map_location='cpu', weights_only=True)
    if int(checkpoint.get('format_version', 0)) != 1:
        raise ValueError('expected a DeFormer release checkpoint (format_version 1)')
    config = dict(checkpoint['config'])
    for key, value in FIXED.items():
        if config.get(key) != value:
            raise ValueError(f'unsupported DeFormer config {key}={config.get(key)!r} (expected {value!r})')
    if config.get('sources') != SOURCES:
        raise ValueError('expected the released twelve-stem source order')
    if len(config['dims']) != 3 or config['dims'][0] != 4:
        raise ValueError('expected a two-level stereo DeFormer (dims = [4, C1, C2])')
    state = {name: tensor.contiguous() for name, tensor in checkpoint['model'].items()}
    if any(tensor.dtype != torch.float32 for tensor in state.values()):
        raise ValueError('expected F32 release tensors')

    if args.type != 'f32':
        projection_dtype = torch.float16 if args.type == 'f16' else torch.bfloat16
        for name, tensor in state.items():
            # Conv1d taps are packed into linear projections at load time.
            if tensor.ndim >= 2 and name.endswith('.weight') and not name.endswith(('.merge.weight', '.depthwise.weight')):
                state[name] = tensor.to(projection_dtype)

    config.update(model_type='deformer',
                  variant=args.checkpoint.stem,
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='deformer-convert-') as temp:
        staging = Path(temp)
        save_file(state, str(staging / 'model.safetensors'))
        (staging / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        command = [str(args.audiocpp_gguf.resolve()), '--input', f'weights={staging / "model.safetensors"}',
                   '--output', str(args.output.resolve()), '--type', 'orig', '--family', 'deformer',
                   '--model-spec', str(ROOT / 'model_specs/deformer.json'), '--root', str(staging)]
        if args.overwrite:
            command.append('--overwrite')
        logging.info('command=%s', command)
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        logging.info('%s', result.stdout)
        result.check_returncode()

    expected = {f'weights/{name}': tensor for name, tensor in state.items()}
    reader = gguf.GGUFReader(str(args.output))
    names = reader.fields['audiocpp.tensor_names'].contents()
    if len(names) != len(reader.tensors) or set(names) != set(expected):
        raise ValueError('GGUF tensor inventory differs from the checkpoint')
    types = {torch.float32: gguf.GGMLQuantizationType.F32,
             torch.float16: gguf.GGMLQuantizationType.F16,
             torch.bfloat16: gguf.GGMLQuantizationType.BF16}
    for name, tensor in zip(names, reader.tensors):
        original = expected[name]
        dtype = types[original.dtype]
        if tensor.tensor_type != dtype or not np.array_equal(
                tensor.data.reshape(-1).view(np.uint8), original.reshape(-1).view(torch.uint8).numpy()):
            raise ValueError(f'GGUF changed checkpoint values: {name}')
    logging.info('verified %d tensors byte for byte (%s package)', len(expected), args.type)
    logging.info('output=%s checkpoint_sha256=%s', args.output, config['checkpoint_sha256'])


if __name__ == '__main__':
    main()
