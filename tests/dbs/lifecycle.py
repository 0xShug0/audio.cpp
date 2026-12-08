#!/usr/bin/env python3
"""Check DBS repeated input, same-shape replacement, and short/long graph reuse.

Five requests cover distinct lifecycle transitions: A, A, B (same length),
long input, A. One fresh-session B request checks the same-shape replacement
against an independent session. All are ordinary HTTP requests.
"""
import argparse
import base64
import io
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
from server_test_utils import Server


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--server', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--variant', choices=['bsrnn', 'tiger'], required=True)
    p.add_argument('--audio', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--backend', default='cuda')
    args = p.parse_args()
    args.out = args.out.resolve()
    audio, rate = sf.read(args.audio, dtype='float32', always_2d=True)
    if rate != 44100:
        p.error('Use a 44.1 kHz recording')
    audio = audio.mean(axis=1)
    # Above half a window: upstream processes this length without right padding.
    count = int(rate * (4.2 if args.variant == 'tiger' else 2.1))
    if len(audio) < 2 * count:
        p.error('Recording is too short for both short excerpts')
    a = audio[len(audio) // 4:len(audio) // 4 + count]
    b = audio[len(audio) // 2:len(audio) // 2 + count]
    if min(float(np.std(a)), float(np.std(b))) < 1e-3 or np.array_equal(a, b):
        p.error("Choose a mixture with distinct, non-silent excerpts at one quarter and halfway")
    models = [{'id': 'dbs', 'family': 'dbs', 'task': 'sep', 'mode': 'offline', 'path': str(args.model.resolve())}]
    args.out.mkdir(parents=True, exist_ok=True)
    rows, first, reused_b, b_request = [], None, None, None
    with Server(args.server.resolve(), models, args.backend, 0, args.out, extra_args=['--log']) as server:
        (args.out / 'server-pid.txt').write_text(str(server.proc.pid))
        for name, samples in [('a-first', a), ('a-repeat', a), ('b-same-shape', b), ('long', audio), ('a-return', a)]:
            wav = io.BytesIO()
            sf.write(wav, samples, rate, format='WAV', subtype='FLOAT')
            body = {'audio_base64': base64.b64encode(wav.getvalue()).decode()}
            record, stems = server.run(body, name, model='dbs')
            if record['status'] != 200 or set(stems) != {'music', 'sfx', 'speech'}:
                raise RuntimeError(f'{name}: {record}')
            output = []
            for stem in ['music', 'sfx', 'speech']:
                values, output_rate = sf.read(io.BytesIO(stems[stem]), dtype='float32')
                if output_rate != rate or len(values) != len(samples) or not np.isfinite(values).all():
                    raise RuntimeError(f'{name}: invalid {stem} output')
                output.append(values)
            # WAV quantization permits a few PCM16 units in the reconstructed sum.
            error = float(np.max(np.abs(np.sum(output, axis=0) - samples)))
            if error > 2e-4:
                raise RuntimeError(f'{name}: mixture consistency error {error}')
            if name == 'a-first':
                first = stems
            elif name == 'b-same-shape':
                reused_b, b_request = stems, body
            elif name in ['a-repeat', 'a-return'] and stems != first:
                raise RuntimeError(f'{name}: retained session state changed the output')
            record['mixture_max_abs'] = error
            rows.append(record)
            (args.out / 'results.json').write_text(json.dumps(rows, indent=2))
            print(json.dumps(record), flush=True)
    with Server(args.server.resolve(), models, args.backend, 0, args.out / 'fresh-b', extra_args=['--log']) as server:
        record, stems = server.run(b_request, 'b-fresh', model='dbs')
        if record['status'] != 200 or stems != reused_b:
            raise RuntimeError(f'Same-shape replacement differs from a fresh session: {record}')
        rows.append(record)
        (args.out / 'results.json').write_text(json.dumps(rows, indent=2))
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
