#!/usr/bin/env python3
"""Run the original DBS model and its published chunked inference protocol.

Install the upstream Dynamic-Band-Splitting package first. No alternative routing,
windowing, precision changes, or ONNX runtime is used by this reference.
"""
import argparse
import json
import logging
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file
from dbs.engine import separate
from dbs.models import DBSBSRNN, DBSTIGER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--variant', required=True, choices=['bsrnn', 'tiger'])
    parser.add_argument('--audio', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--backend', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--log', required=True, type=Path)
    args = parser.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(args.log), logging.StreamHandler()])
    torch.set_num_threads(args.threads)
    # Explicit FP32 reference; do not permit TF32 to silently change matmul precision.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = json.loads((args.model_dir / 'config.json').read_text())
    model = (DBSTIGER if args.variant == 'tiger' else DBSBSRNN)(**config)
    model.load_state_dict(load_file(str(args.model_dir / 'model.safetensors')), strict=True)
    model = model.eval().to(args.backend)
    audio, rate = sf.read(args.audio, dtype='float32', always_2d=True)
    if rate != 44100:
        raise ValueError('Provide 44.1 kHz input for the matched reference')
    mixture = torch.from_numpy(audio.mean(axis=1)).view(1, 1, -1)
    protocol = dict(mode='chunked', chunk_seconds=6 if args.variant == 'tiger' else 3,
                    hop_seconds=3 if args.variant == 'tiger' else 1.5)
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    for index in range(args.repeat):
        if args.backend == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            output = separate(model, mixture.to(args.backend), protocol, sample_rate=rate)
            # Match the C++ session boundary: host input to host output.
            stems = output[0].cpu().numpy().reshape(3, -1)
            del output
        if args.backend == 'cuda':
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        logging.info('request=%d session.wall_ms=%.3f rtf=%.6f', index, elapsed,
                     elapsed / (audio.shape[0] / rate * 1000))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(stems).all():
        raise ValueError('Upstream returned nonfinite output')
    for name, samples in zip(['music', 'sfx', 'speech'], stems):
        sf.write(args.output_dir / f'{name}.wav', samples, rate, subtype='FLOAT')
    logging.info('session.wall_ms=%.3f', elapsed)
    logging.info('rtf=%.6f', elapsed / (audio.shape[0] / rate * 1000))
    if args.backend == 'cuda':
        logging.info('cuda.peak_allocated_bytes=%d cuda.retained_allocated_bytes=%d cuda.peak_reserved_bytes=%d',
                     torch.cuda.max_memory_allocated(), torch.cuda.memory_allocated(), torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main()
