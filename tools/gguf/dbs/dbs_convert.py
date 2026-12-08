#!/usr/bin/env python3
"""Package official DBS-BSRNN / DBS-TIGER checkpoints as self-contained audio.cpp GGUFs."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import tempfile

import gguf
import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--variant', choices=['bsrnn', 'tiger'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audiocpp-gguf', type=Path, default=ROOT / 'build/debug/bin/audiocpp_gguf')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--log', type=Path, required=True)
    args = parser.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(args.log), logging.StreamHandler()])
    source = args.model_dir / 'model.safetensors'
    config = json.loads((args.model_dir / 'config.json').read_text())
    state = load_file(str(source))
    # GGML rank starts at one; scalar parameters keep their exact F32 value.
    state = {name: tensor.reshape(1) if tensor.ndim == 0 else tensor for name, tensor in state.items()
             if not name.endswith('.num_batches_tracked')}
    if args.variant == 'tiger' and (config['use_fla'] or config['use_mixture_context']):
        raise ValueError('Expected the released mono DBS-TIGER DnR architecture')
    if args.variant == 'bsrnn' and (config['stereo'] or config['rnn_type'] != 'lstm' or config['use_mixture_context']):
        raise ValueError('Expected the released mono DBS-BSRNN DnR architecture')
    config.update(model_type='dbs', variant=args.variant,
                  checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  chunk_seconds=3.0 if args.variant == 'bsrnn' else 6.0,
                  hop_seconds=1.5 if args.variant == 'bsrnn' else 3.0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='dbs-convert-') as temp:
        staging = Path(temp)
        save_file(state, staging / 'model.safetensors')
        save_file({'window': torch.hann_window(2048)}, staging / 'frontend.safetensors')
        (staging / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        command = [str(args.audiocpp_gguf.resolve()), '--input', f'weights={staging / "model.safetensors"}',
                   '--input', f'frontend={staging / "frontend.safetensors"}', '--output', str(args.output.resolve()),
                   '--type', 'orig', '--family', 'dbs', '--model-spec', str(ROOT / 'model_specs/dbs.json'),
                   '--root', str(staging)]
        if args.overwrite:
            command.append('--overwrite')
        logging.info('command=%s', command)
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        logging.info('%s', result.stdout)
        result.check_returncode()
    expected = {f'weights/{name}': tensor.numpy() for name, tensor in state.items()}
    expected['frontend/window'] = torch.hann_window(2048).numpy()
    reader = gguf.GGUFReader(str(args.output))
    names = reader.fields['audiocpp.tensor_names'].contents()
    if len(names) != len(reader.tensors) or set(names) != set(expected):
        raise ValueError('GGUF tensor inventory differs from the checkpoint')
    for name, tensor in zip(names, reader.tensors):
        original = expected[name]
        if tensor.tensor_type != gguf.GGMLQuantizationType.F32 or not np.array_equal(
                tensor.data.reshape(-1).view(np.uint8), original.reshape(-1).view(np.uint8)):
            raise ValueError(f'GGUF changed checkpoint values: {name}')
    logging.info('verified %d F32 tensors byte-for-byte', len(expected))
    logging.info('output=%s checkpoint_sha256=%s', args.output, config['checkpoint_sha256'])


if __name__ == '__main__':
    main()
