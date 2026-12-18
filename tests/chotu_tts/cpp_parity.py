"""Export phoneme inputs, benchmark Python ORT, and compare the C++ reference.

Separate processes keep Misaki out of the synthesis-only memory measurements.
The saved final streaming states and chunk lengths must also match, not only WAVs.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time

STATE_SCHEMA = {
    'enc_kv': ('float32', [4, 2, 1, 4, 60, 24]),
    'dec_kv': ('float32', [4, 2, 1, 4, 122, 40]),
    'enc_pos': ('int64', [1]), 'dec_pos': ('int64', [1]),
    'stem_buf': ('float32', [1, 88, 3]), 'conv_buf': ('float32', [1, 120, 90]),
    'phase_state': ('float32', [1]), 'ola_tail': ('float32', [1, 212]),
    'noise_pos': ('int64', [1]),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_name(name):
    require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_-]+', name), 'Unsafe case ID')


def validate_cases(cases):
    require(isinstance(cases, list) and cases, 'Empty case list')
    seen = set()
    for item in cases:
        name, ids = item['id'], item['ids']
        valid_name(name)
        require(name not in seen, 'Duplicate case ID')
        seen.add(name)
        require(isinstance(ids, list) and len(ids) >= 2 and ids[0] == ids[-1] == 0, 'Missing BOS/EOS')
        require(all(type(v) is int and 0 <= v < 179 for v in ids), 'Invalid phoneme ID')


def ids_hash(ids):
    return hashlib.sha256(''.join(f'{v}\n' for v in ids).encode('ascii')).hexdigest()


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_array(path, dtype):
    import numpy as np
    require(path.stat().st_size % np.dtype(dtype).itemsize == 0, 'Truncated tensor file')
    return np.fromfile(path, dtype=dtype)


def export(args):
    from misaki import en
    vocab = json.loads((args.model_dir / 'vocab.json').read_text(encoding='utf-8'))
    g2p = en.G2P(trf=False, british=args.british)
    cases = []
    for item in json.loads(args.texts.read_text(encoding='utf-8')):
        name, text = item['id'], item['text']
        valid_name(name)
        phones, _ = g2p(text)
        cases.append({'id': name, 'text': text, 'phonemes': phones,
                      'unmapped': [c for c in phones if c not in vocab],
                      'ids': [0, *[vocab[c] for c in phones if c in vocab], 0]})
    require(cases and len(cases[0]['ids']) >= 9, 'First text must have at least nine phoneme IDs')
    ids = cases[0]['ids']
    for length in (8, 9):
        cases.append({'id': f'boundary_{length}', 'text': 'Phoneme boundary fixture', 'ids': ids[:length-1] + [0]})
    validate_cases(cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'revision': (args.model_dir / 'revision.txt').read_text().strip(), 'british': args.british, 'cases': cases}, indent=2), encoding='utf-8')


def run(args):
    import numpy as np
    import onnxruntime as ort
    import psutil
    import soundfile as sf
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'python.json').unlink(missing_ok=True)
    model_hash, voice_hash = file_hash(args.model), file_hash(args.voice)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    start = time.perf_counter()
    session = ort.InferenceSession(str(args.model), sess_options=opts, providers=['CPUExecutionProvider'])
    load_ms = (time.perf_counter() - start) * 1000
    state_inputs = [i for i in session.get_inputs() if i.name not in {'phoneme_chunk', 'voice_vec', 'commit_len'}]
    outputs = [o.name for o in session.get_outputs()]
    require(outputs[0] == 'audio_chunk', 'Invalid audio output')
    require({i.name for i in state_inputs} == set(STATE_SCHEMA), 'Invalid state schema')
    for i in state_inputs:
        dtype, shape = STATE_SCHEMA[i.name]
        require(i.shape == shape and i.type == ('tensor(float)' if dtype == 'float32' else 'tensor(int64)'), 'Invalid state shape/type')
    mapping = [outputs.index('new_' + i.name) for i in state_inputs]
    voice = np.fromfile(args.voice, dtype=np.float32).reshape(1, 224)
    require(np.isfinite(voice).all(), 'Non-finite voice')
    cases = json.loads(args.cases.read_text(encoding='utf-8'))['cases']
    validate_cases(cases)

    def generate(ids):
        start = time.perf_counter()
        states = {i.name: np.zeros(i.shape, dtype=np.int64 if 'int64' in i.type else np.float32) for i in state_inputs}
        chunks, first_ms, infer_ms = [], None, 0.0
        for pos in range(0, len(ids), args.chunk_size):
            commit = min(args.chunk_size, len(ids) - pos)
            feed = {'phoneme_chunk': np.array([ids[pos:pos+commit+args.lookahead]], dtype=np.int64), 'voice_vec': voice, 'commit_len': np.array([commit], dtype=np.int64), **states}
            tick = time.perf_counter()
            out = session.run(None, feed)
            infer_ms += (time.perf_counter() - tick) * 1000
            audio = out[0].reshape(-1)
            if audio.size and first_ms is None:
                first_ms = (time.perf_counter() - start) * 1000
            chunks.append(audio)
            states = {i.name: out[j] for i, j in zip(state_inputs, mapping)}
        wave = np.concatenate(chunks)
        request_ms = (time.perf_counter() - start) * 1000
        require(wave.size and np.isfinite(wave).all(), 'Empty or non-finite audio')
        return wave, states, [len(c) for c in chunks], {'request_ms': request_ms, 'inference_ms': infer_ms, 'ttfa_ms': first_ms, 'audio_s': len(wave)/24000}

    _, _, _, cold = generate(cases[0]['ids'])
    results = []
    for item in cases:
        name, runs = item['id'], []
        first_wave = None
        for repeat in range(args.repeats):
            wave, states, sizes, stats = generate(item['ids'])
            runs.append(stats)
            if repeat == 0:
                first_wave = wave.copy()
                wave.tofile(args.output / f'{name}.f32')
                sf.write(args.output / f'{name}.wav', wave, 24000, subtype='PCM_16')
                for key, value in states.items():
                    value.tofile(args.output / f'{name}_{key}.bin')
            else:
                require(np.array_equal(wave, first_wave), f'Repeated request changed output: {name}')
        results.append({'id': name, 'ids_sha256': ids_hash(item['ids']), 'runs': runs, 'chunk_samples': sizes})
        print(name, round(statistics.median(r['request_ms'] for r in runs), 3), 'ms', flush=True)
    mem = psutil.Process().memory_info()
    report = {'runtime': ort.__version__, 'model': str(args.model), 'sha256': model_hash, 'voice_sha256': voice_hash, 'voice': str(args.voice), 'threads': args.threads, 'chunk_size': args.chunk_size, 'lookahead': args.lookahead, 'load_ms': load_ms, 'peak_rss_mb': mem.peak_wset/1e6 if hasattr(mem, 'peak_wset') else None, 'cold_request': cold, 'cases': results}
    (args.output / 'python.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


def compare(args):
    import numpy as np
    args.output.unlink(missing_ok=True)
    cpp = json.loads((args.cpp / 'cpp.json').read_text(encoding='utf-8'))
    py = json.loads((args.python / 'python.json').read_text(encoding='utf-8'))
    require(all(math.isfinite(x) and x >= 0 for x in [args.atol, args.rtol]), 'Invalid tolerances')
    for key in ['threads', 'chunk_size', 'lookahead', 'runtime', 'sha256', 'voice_sha256']:
        require(cpp[key] == py[key], f'Different {key}')
    for key in ['sha256', 'voice_sha256']:
        require(re.fullmatch(r'[0-9a-f]{64}', cpp[key]), 'Invalid hash')
    require(cpp['cases'] and py['cases'], 'Empty report')
    require([v['id'] for v in cpp['cases']] == [v['id'] for v in py['cases']], 'Different case lists')
    require(len({v['id'] for v in cpp['cases']}) == len(cpp['cases']), 'Duplicate case IDs')
    results = []
    passed = True
    for c, p in zip(cpp['cases'], py['cases']):
        name = c['id']
        valid_name(name)
        require(c['ids_sha256'] == p['ids_sha256'] and re.fullmatch(r'[0-9a-f]{64}', c['ids_sha256']), 'Different input IDs')
        a = read_array(args.cpp / f'{name}.f32', '<f4')
        b = read_array(args.python / f'{name}.f32', '<f4')
        require(a.size and b.size, 'Empty audio files')
        for record, wave in [(c, a), (p, b)]:
            sizes = record['chunk_samples']
            require(sizes and all(type(n) is int and n >= 0 for n in sizes) and sum(sizes) == wave.size, 'Invalid chunk accounting')
            require(record['runs'], 'Empty run list')
            for run in record['runs']:
                require(all(math.isfinite(run[k]) and run[k] > 0 for k in ['request_ms', 'inference_ms', 'ttfa_ms', 'audio_s']), 'Invalid timing data')
                require(abs(run['audio_s'] * 24000 - wave.size) < 0.01, 'Duration does not match output')
        shape_ok = a.shape == b.shape and c['chunk_samples'] == p['chunk_samples']
        finite_audio = bool(np.isfinite(a).all() and np.isfinite(b).all())
        audio_ok = shape_ok and finite_audio and np.allclose(a, b, atol=args.atol, rtol=args.rtol)
        states_ok, state_errors = True, {}
        require(len(c['states']) == len(STATE_SCHEMA) and {s['name'] for s in c['states']} == set(STATE_SCHEMA), 'Missing or duplicate states')
        for state in c['states']:
            dtype, shape = STATE_SCHEMA[state['name']]
            require(state['dtype'] == dtype and state['shape'] == shape and state['file'] == f"{name}_{state['name']}.bin", 'Invalid state metadata')
            binary_type = '<f4' if dtype == 'float32' else '<i8'
            x = read_array(args.cpp / state['file'], binary_type)
            y = read_array(args.python / state['file'], binary_type)
            expected = int(np.prod(state['shape']))
            valid = x.size == y.size == expected
            ok = valid and (np.array_equal(x, y) if state['dtype'] == 'int64' else np.isfinite(x).all() and np.isfinite(y).all() and np.allclose(x, y, atol=args.atol, rtol=args.rtol))
            states_ok = states_ok and bool(ok)
            state_errors[state['name']] = float(np.max(np.abs(x.astype(np.float64)-y))) if valid and x.size and np.isfinite(x).all() and np.isfinite(y).all() else None
        pm = statistics.median(r['request_ms'] for r in p['runs'])
        cm = statistics.median(r['request_ms'] for r in c['runs'])
        row = {'id': name, 'passed': bool(audio_ok and states_ok), 'exact_audio': bool(finite_audio and shape_ok and np.array_equal(a,b)), 'samples': a.size, 'max_abs_error': float(np.max(np.abs(a-b))) if shape_ok and finite_audio else None, 'rms_error': float(np.sqrt(np.mean((a.astype(np.float64)-b)**2))) if shape_ok and finite_audio else None, 'state_max_abs_errors': state_errors, 'python_ms': pm, 'cpp_ms': cm, 'cpp_speedup': pm/cm, 'cpp_ttfa_ms': statistics.median(r['ttfa_ms'] for r in c['runs']), 'python_ttfa_ms': statistics.median(r['ttfa_ms'] for r in p['runs'])}
        results.append(row)
        passed = passed and row['passed']
        print(json.dumps({k:v for k,v in row.items() if k != 'state_max_abs_errors'}), flush=True)
    report = {'passed': bool(passed), 'atol': args.atol, 'rtol': args.rtol, 'sha256': py['sha256'], 'cpp_peak_rss_mb': cpp['peak_rss_mb'], 'python_peak_rss_mb': py['peak_rss_mb'], 'cpp_load_ms': cpp['load_ms'], 'python_load_ms': py['load_ms'], 'cases': results}
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('PASS' if passed else 'FAIL', 'RSS MB Python/C++', py['peak_rss_mb'], cpp['peak_rss_mb'])
    if not passed:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    e = sub.add_parser('export')
    e.add_argument('--model-dir', type=Path, required=True)
    e.add_argument('--output', type=Path, required=True)
    e.add_argument('--british', action='store_true')
    e.add_argument('--texts', type=Path, default=Path(__file__).with_name('texts.json'))
    r = sub.add_parser('run')
    for name in ['model', 'voice', 'cases', 'output']:
        r.add_argument('--'+name, type=Path, required=True)
    r.add_argument('--threads', type=int, default=1)
    r.add_argument('--repeats', type=int, default=5)
    r.add_argument('--chunk-size', type=int, default=8)
    r.add_argument('--lookahead', type=int, default=8)
    c = sub.add_parser('compare')
    for name in ['cpp', 'python', 'output']:
        c.add_argument('--'+name, type=Path, required=True)
    c.add_argument('--atol', type=float, default=1e-5)
    c.add_argument('--rtol', type=float, default=1e-4)
    args = p.parse_args()
    if args.command == 'run' and not (0 < args.repeats <= 100 and 0 < args.threads <= 128 and 0 < args.chunk_size <= 64 and 0 <= args.lookahead <= 64):
        p.error('Invalid benchmark settings')
    if args.command == 'compare' and not all(math.isfinite(x) and x >= 0 for x in [args.atol, args.rtol]):
        p.error('Tolerances must be finite and nonnegative')
    {'export': export, 'run': run, 'compare': compare}[args.command](args)


if __name__ == '__main__':
    main()
