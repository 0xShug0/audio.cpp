#!/usr/bin/env python3
"""Run the upstream DeFormer PyTorch Separator and write one WAV per stem.

This is the parity reference for audio.cpp's `deformer` family. It uses the official code from
https://github.com/facebookresearch/DeFormer (tested at commit 5adac7a) and a release checkpoint
from facebook/DeFormer. Dependencies: torch, torchaudio, soundfile, numpy.

    python tests/deformer/reference.py --deformer-src /path/to/DeFormer \
        --checkpoint deformer_m.pt --audio song.wav --out-dir ref/ [--overlap 0.5] [--device cpu]

Outputs are written as 32-bit float WAVs named after the stems, at the input sample rate and
length, so they can be compared with `audiocpp_cli --task sep --out-dir`.
"""
import argparse
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--deformer-src', type=Path, required=True, help='checkout of facebookresearch/DeFormer')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--overlap', type=float, default=0.5, help='window overlap fraction (upstream default 0.5)')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=0, help='torch CPU threads (0 keeps the default)')
    args = parser.parse_args()
    sys.path.insert(0, str(args.deformer_src.resolve()))
    import torch
    from deformer.inference import Separator, load_model, read_audio, write_audio

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint, device=args.device)
    wav, sample_rate = read_audio(args.audio)
    start = time.perf_counter()
    stems = Separator(model, overlap=args.overlap).separate(wav, sample_rate)
    elapsed = time.perf_counter() - start
    for name, signal in stems.items():
        write_audio(args.out_dir / f'{name}.wav', signal, sample_rate)
    seconds = wav.shape[-1] / sample_rate
    print(f'reference device={args.device} audio_sec={seconds:.2f} wall_sec={elapsed:.2f} rtf={elapsed / seconds:.3f}')


if __name__ == '__main__':
    main()
