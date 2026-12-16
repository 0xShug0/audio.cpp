"""Check failure detection by corrupting copies of real model-reference outputs.

Run after a successful C++/Python comparison. All mutations stay in --output;
source artifacts are never changed. Each comparator runs under Python -O.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
for name in ['cpp', 'python', 'output']:
    p.add_argument('--' + name, type=Path, required=True)
a = p.parse_args()
source_cpp = json.loads((a.cpp / 'cpp.json').read_text(encoding='utf-8'))
source_py = json.loads((a.python / 'python.json').read_text(encoding='utf-8'))
if not source_cpp['cases'] or source_cpp['cases'][0]['id'] != source_py['cases'][0]['id']:
    raise ValueError('Need matching nonempty reference reports')
if a.output.exists():
    raise ValueError('Choose a fresh output directory to avoid overwriting evidence')
a.output.mkdir(parents=True)
scenarios = ['control', 'empty', 'missing_state', 'different_voice', 'different_ids',
             'nonfinite_audio', 'nonfinite_state', 'truncated_dump', 'chunk_count',
             'infinite_tolerance']
results = []
for scenario in scenarios:
    root = a.output / scenario
    c, py = copy.deepcopy(source_cpp), copy.deepcopy(source_py)
    c['cases'], py['cases'] = c['cases'][:1], py['cases'][:1]
    name = c['cases'][0]['id']
    files = [name + '.f32'] + [s['file'] for s in c['cases'][0]['states']]
    for src, side in [(a.cpp, 'cpp'), (a.python, 'python')]:
        dest = root / side
        dest.mkdir(parents=True)
        for filename in files:
            if Path(filename).name != filename:
                raise ValueError('Unsafe artifact filename')
            shutil.copyfile(src / filename, dest / filename)
    if scenario == 'empty':
        c['cases'] = py['cases'] = []
    elif scenario == 'missing_state':
        c['cases'][0]['states'].pop()
    elif scenario == 'different_voice':
        c['voice_sha256'] = '0' * 64
    elif scenario == 'different_ids':
        c['cases'][0]['ids_sha256'] = '0' * 64
    elif scenario in ['nonfinite_audio', 'nonfinite_state']:
        filename = name + ('.f32' if scenario == 'nonfinite_audio' else '_enc_kv.bin')
        with (root / 'cpp' / filename).open('r+b') as stream:
            stream.write(struct.pack('<f', float('nan')))
    elif scenario == 'truncated_dump':
        with (root / 'cpp' / (name + '.f32')).open('ab') as stream:
            stream.write(b'x')
    elif scenario == 'chunk_count':
        c['cases'][0]['chunk_samples'][0] += 1
    (root / 'cpp/cpp.json').write_text(json.dumps(c), encoding='utf-8')
    (root / 'python/python.json').write_text(json.dumps(py), encoding='utf-8')
    cmd = [sys.executable, '-O', str(Path(__file__).with_name('cpp_parity.py')), 'compare',
           '--cpp', str(root / 'cpp'), '--python', str(root / 'python'),
           '--output', str(root / 'comparison.json')]
    if scenario == 'infinite_tolerance':
        cmd += ['--atol', 'inf']
    result = subprocess.run(cmd, capture_output=True, text=True)
    (root / 'log.txt').write_text(result.stdout + result.stderr, encoding='utf-8')
    ok = result.returncode == 0 if scenario == 'control' else result.returncode != 0
    results.append({'scenario': scenario, 'passed': ok, 'exit_code': result.returncode})
    print(scenario, 'PASS' if ok else 'FAIL')
(a.output / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
if not all(r['passed'] for r in results):
    raise SystemExit(1)
