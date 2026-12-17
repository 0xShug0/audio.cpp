"""Measure single-utterance verification and latency on LibriSpeech test-clean."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf


def trials(root):
    # Same utterances for every duration and model. Keep the leading silence.
    paths = []
    for speaker in sorted(p for p in root.iterdir() if p.is_dir()):
        eligible = [p for p in sorted(speaker.glob('*/*.flac')) if sf.info(p).frames >= 64000]
        if len(eligible) < 4:
            raise ValueError(f'Insufficient speech for {speaker}')
        paths.extend(eligible[:4])
    if len(paths) != 160:
        raise ValueError('Expected test-clean with 40 speakers')
    return paths


def metrics(data, speakers):
    vectors = data[:, 1:]
    if len(vectors) != len(speakers) or not np.allclose(np.linalg.norm(vectors, axis=1), 1):
        raise ValueError('Invalid probe output')
    scores = vectors @ vectors.T
    i, j = np.triu_indices(len(scores), 1)
    positive = speakers[i] == speakers[j]
    # Group ties, then interpolate the two ROC points bracketing FAR = FRR.
    order = np.argsort(-scores[i, j])
    sorted_scores = scores[i, j][order]
    ends = np.r_[np.diff(sorted_scores) != 0, True]
    far = np.r_[0, np.cumsum(~positive[order])[ends] / (~positive).sum()]
    frr = np.r_[1, 1 - np.cumsum(positive[order])[ends] / positive.sum()]
    eer = np.interp(0, far - frr, far)
    np.fill_diagonal(scores, -np.inf)
    top1 = np.mean(speakers[scores.argmax(axis=1)] == speakers)
    p50, p95 = np.percentile(data[:, 0], [50, 95])
    return f'EER={eer:.3%} nearest={top1:.2%} p50={p50:.2f}ms p95={p95:.2f}ms'


def measure(probe, model, clips, output):
    # One fresh process per condition. Include the warmup in peak RSS only.
    with output.open('w') as stream:
        with subprocess.Popen([probe, model, clips[0], *clips], stdout=stream) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            if child.returncode:
                raise RuntimeError(f'{model} failed with code {child.returncode}')
    return usage.ru_maxrss / (1024**2 if sys.platform == 'darwin' else 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('probe', type=Path)
    parser.add_argument('test_clean', type=Path)
    parser.add_argument('models', nargs='+', type=Path)
    args = parser.parse_args()
    paths = trials(args.test_clean)
    speakers = np.array([p.parent.parent.name for p in paths])
    with tempfile.TemporaryDirectory() as tmp:
        for seconds in (1, 4):
            clips = []
            for path in paths:
                clip = Path(tmp) / (path.stem + '.wav')
                x, sr = sf.read(path, frames=seconds * 16000)
                if sr != 16000 or x.ndim != 1:
                    raise ValueError(path)
                sf.write(clip, x, sr, subtype='PCM_16')
                clips.append(clip)
            for model in args.models:
                output = Path(tmp) / 'probe.txt'
                rss = measure(args.probe, model, clips, output)
                result = metrics(np.loadtxt(output)[1:], speakers)
                print(f'{model.name} {seconds}s {result} peak RSS={rss:.1f}MiB', flush=True)


if __name__ == '__main__':
    main()
