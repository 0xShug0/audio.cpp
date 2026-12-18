"""Check normalized GGML embeddings against the original ONNX export on speech."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnxruntime as ort
import soundfile as sf


def fbank(x):
    # Independent Hamming/Kaldi reference for the features-only WeSpeaker export.
    frames = np.lib.stride_tricks.sliding_window_view(x * 32768, 400)[::160]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames -= 0.97 * np.pad(frames, ((0, 0), (1, 0)), mode='edge')[:, :-1]
    power = abs(np.fft.rfft(frames * np.hamming(400), 512))[:, :256] ** 2

    def mel(hz):
        return 1127 * np.log1p(hz / 700)

    edges = np.linspace(mel(20), mel(8000), 82)
    frequencies = mel(np.arange(256) * 16000 / 512)
    distance = abs(frequencies[:, None] - edges[None, 1:-1])
    bank = np.maximum(0, 1 - distance / (edges[1] - edges[0]))
    features = np.log(np.maximum(power @ bank, np.finfo('f').eps))
    return (features - features.mean(axis=0)).astype('f')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('probe', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('export', type=Path)
    parser.add_argument('speech', type=Path)
    args = parser.parse_args()
    session = ort.InferenceSession(str(args.export), providers=['CPUExecutionProvider'])
    audio, sr = sf.read(args.speech, dtype='float32')
    if sr != 16000 or audio.ndim != 1 or len(audio) < 64000:
        raise ValueError('Provide at least 4 seconds of mono 16 kHz speech')
    input_info = session.get_inputs()[0]
    with tempfile.TemporaryDirectory() as tmp:
        clips = []
        for i, size in enumerate((16000, 64000, 33791, 16000)):
            path = Path(tmp) / f'{i}.wav'
            sf.write(path, audio[:size], sr, subtype='PCM_16')
            clips.append(path)
        # One session, changing shape, then return to the original length.
        rows = subprocess.check_output([args.probe, args.model, *clips]).splitlines()
        actual = np.loadtxt(rows)[:, 1:]
        if len(actual) != len(clips) or not np.allclose(actual[0], actual[-1], atol=1e-5):
            raise AssertionError('Inconsistent repeated inference')
        for path, vector in zip(clips, actual):
            x = sf.read(path, dtype='float32')[0]
            features = x if len(input_info.shape) == 2 else fbank(x)
            ref = session.run(None, {input_info.name: features[None]})[0].flatten().astype(float)
            ref /= np.linalg.norm(ref)
            cosine = np.dot(vector, ref) / np.linalg.norm(vector)
            error = np.max(abs(vector - ref))
            print(f'{len(x)} samples cosine={cosine:.9f} max_abs={error:.6g}')
            if not (cosine > 0.9999 and error < 0.002):
                raise AssertionError('Embedding parity failure')
        # One sample beyond each inclusive boundary. The server maps only
        # InvalidRequestError (probe exit 2) to a client error for these clips.
        for samples in (1999, 480001):
            invalid = Path(tmp) / 'invalid.wav'
            sf.write(invalid, np.zeros(samples, dtype='float32'), sr)
            result = subprocess.run([args.probe, args.model, invalid], capture_output=True)
            if result.returncode != 2 or b'clip' not in result.stderr:
                raise AssertionError(f'Expected InvalidRequestError for {samples} samples')


if __name__ == '__main__':
    main()
