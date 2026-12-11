#!/usr/bin/env python3
"""Run the official DialogueSidon2 inference path and save reproducible parity/timing artifacts."""
import argparse
import json
from pathlib import Path
import sys
import time
import soundfile as sf
import torch
from safetensors.torch import save_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--window-seconds', type=float, default=30)
    p.add_argument('--overlap-seconds', type=float, default=5)
    p.add_argument('--log', action='store_true', required=True)
    p.add_argument('--capture-only', action='store_true')
    p.add_argument('--save-boundaries', action='store_true')
    p.add_argument('--repeat', type=int, default=2)
    args = p.parse_args()
    sys.path.insert(0, str(args.upstream.resolve() / 'src'))
    from sidon.dialoguesidon2.release import load_model
    from sidon.dialoguesidon2.infer import separate, prepare
    from sidon.dialoguesidon2.audio import extract_features
    from sidon.model.dialoguesidon2.readout import split_speakers
    torch.set_num_threads(8)
    wave, rate = sf.read(args.audio, dtype='float32', always_2d=True)
    wave = torch.from_numpy(wave.T.copy())
    model = load_model(args.model, 'cuda')
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        if args.save_boundaries or args.capture_only:
            # Preserve the upstream-prepared input/features as independent frontend evidence.
            prepared = prepare(wave, rate)
            features, _ = extract_features(prepared, torch.tensor([prepared.size(-1)]), 24000)
            valid = int(features['attention_mask'].sum())
            hidden, _ = model.encode_condition({k: v.to('cuda') for k, v in features.items()})
            save_file({'prepared': prepared.contiguous(), 'features': features['input_features'][0, :valid].contiguous(),
                       'hidden': hidden[0].cpu().contiguous(),
                       'decoded': model.vae.decode(split_speakers(
                           model.readout(hidden)), torch.tensor([hidden.size(1)]), torch.tensor([prepared.size(-1)]))[0].cpu().contiguous()},
                      str(args.output / 'frontend.safetensors'))
            del features
            if args.capture_only:
                return
        records = []
        if args.repeat < 1:
            raise ValueError('--repeat must be positive')
        for index in range(args.repeat):
            phase = 'first' if index == 0 else 'warm' if index == 1 else f'repeat_{index}'
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            output = separate(model, wave, rate, args.window_seconds, args.overlap_seconds)
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - start) * 1000
            duration = output.size(-1) / 24000
            record = dict(phase=phase, session_wall_ms=wall_ms, audio_seconds=duration, rtf=wall_ms / 1000 / duration,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                          retained_allocated_bytes=torch.cuda.memory_allocated(), retained_reserved_bytes=torch.cuda.memory_reserved())
            print('session.wall_ms', wall_ms, flush=True)
            print(json.dumps(record), flush=True)
            records.append(record)
            for speaker in range(2):
                sf.write(args.output / f'{phase}_speaker_{speaker+1}.wav', output[speaker].numpy(), 24000, subtype='FLOAT')
            save_file({'audio': output.contiguous()}, str(args.output / f'{phase}.safetensors'))
        (args.output / 'metrics.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
