"""Exercise native VoXtream3 HTTP output, warm replay, streaming and VRAM retention."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'server'))
from server_test_utils import Server

p = argparse.ArgumentParser(description=__doc__)
for name in ('server', 'model', 'reference', 'output'):
    p.add_argument('--' + name, type=Path, required=True)
p.add_argument('--backend', choices=('cuda', 'vulkan', 'cpu'), default='cuda')
p.add_argument('--text', required=True)
p.add_argument('--repeats', type=int, default=3)
p.add_argument('--log', action='store_true', required=True)
a = p.parse_args()
a.output = a.output.resolve()
a.output.mkdir(parents=True, exist_ok=True)
records = []
reference_pcm = None
for mode in ('offline', 'streaming'):
    model = dict(id='voxtream3', family='voxtream3', path=str(a.model.resolve()), task='clon', mode=mode,
                 default_voice_preset={'voice_ref': str(a.reference.resolve())})
    samples = []
    rss_samples = []
    stop = threading.Event()
    def monitor():
        while not stop.is_set():
            result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True)
            for line in result.stdout.splitlines():
                columns = line.split(',')
                if len(columns) == 2 and columns[0].strip() == str(server.proc.pid):
                    samples.append((time.perf_counter(), int(columns[1].strip())))
            status = Path(f'/proc/{server.proc.pid}/status')
            if status.exists():
                for line in status.read_text().splitlines():
                    if line.startswith('VmRSS:'):
                        rss_samples.append(int(line.split()[1]) / 1024)
            stop.wait(.02)
    with Server(a.server.resolve(), [model], a.backend, 0, a.output / mode, extra_args=('--log',)) as server:
        watcher = threading.Thread(target=monitor)
        watcher.start()
        try:
            for repeat in range(a.repeats + 1):
                body = dict(model='voxtream3', input=a.text, language='en', seed=104729,
                            options={'duration_sec': 240})
                if mode == 'streaming':
                    body.update(response_format='pcm', stream_format='sse')
                start = time.perf_counter()
                first = None
                payload = json.dumps(body).encode()
                request = urllib.request.Request(server.url + '/v1/audio/speech', data=payload,
                    headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(request, timeout=600) as response:
                    if mode == 'offline':
                        data = response.read()
                        with wave.open(io.BytesIO(data), 'rb') as wav:
                            assert wav.getframerate() == 24000 and wav.getnchannels() == 1
                            pcm = wav.readframes(wav.getnframes())
                    else:
                        chunks = []
                        done = False
                        for line in response:
                            if not line.startswith(b'data: '):
                                continue
                            raw = line[6:].strip()
                            if raw == b'[DONE]':
                                done = True
                                break
                            event = json.loads(raw)
                            if event.get('type') == 'error':
                                raise RuntimeError(event)
                            if event.get('type') == 'speech.audio.delta':
                                if first is None:
                                    first = time.perf_counter() - start
                                chunks.append(base64.b64decode(event['audio']))
                        assert done and first is not None and len(chunks) > 10
                        pcm = b''.join(chunks)
                wall = time.perf_counter() - start
                duration = len(pcm) / 2 / 24000
                assert duration > 5
                if reference_pcm is None:
                    reference_pcm = pcm
                assert pcm == reference_pcm, 'offline/stream/replay PCM changed'
                with wave.open(str(a.output / f'{mode}-{repeat}.wav'), 'wb') as wav:
                    wav.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
                    wav.writeframes(pcm)
                record = dict(mode=mode, repeat=repeat, warm=repeat > 0, wall_ms=wall*1000,
                              ttfa_ms=None if first is None else first*1000,
                              duration_sec=duration, rtf=wall/duration, sha256=hashlib.sha256(pcm).hexdigest())
                records.append(record)
                print(json.dumps(record), flush=True)
            time.sleep(.1)
        finally:
            stop.set()
            watcher.join()
        (a.output / mode / 'vram.json').write_text(json.dumps(dict(
            peak_mib=max((x[1] for x in samples), default=None),
            retained_mib=samples[-1][1] if samples else None, samples=samples,
            peak_rss_mib=max(rss_samples, default=None), retained_rss_mib=rss_samples[-1] if rss_samples else None), indent=2))
(a.output / 'results.json').write_text(json.dumps(records, indent=2))
