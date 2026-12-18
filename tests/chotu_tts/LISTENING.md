# Chotu listening comparison pack

This pack makes the Python/native comparison available for listening. The
generator performs numerical checks and produces labeled WAVs and a local HTML
player. It **does not assign a perceptual score or certify human listening**.

## Reproduce

Follow the pinned model/reference setup in [README.md](README.md) and build
the registered `chotu_session_probe` and runtime GGUF from [SESSION.md](SESSION.md).
Use the same native eSpeak library/data as the reference environment:

```powershell
$env:AUDIOCPP_ESPEAK_LIBRARY = (Resolve-Path .venv/Lib/site-packages/espeakng_loader/espeak-ng.dll).Path
$env:AUDIOCPP_ESPEAK_DATA = (Resolve-Path .venv/Lib/site-packages/espeakng_loader/espeak-ng-data).Path
.venv/Scripts/python.exe tests/chotu_tts/listening_review.py `
  --model-dir models/Chotu-TTS-v0.3 `
  --gguf .cache/chotu-session/chotu-f32.gguf `
  --native-probe build/windows-cpu-release/bin/chotu_session_probe.exe `
  --output .cache/chotu-listening
```

Use a fresh output directory and check the exit code. Open
`.cache/chotu-listening/index.html` in a browser. Each row has:

1. Python ONNX Runtime with the full Misaki English frontend.
2. The registered native C++ session with **exactly the same filtered phonemes**.
3. The registered native C++ session receiving the original **text**, using
   its eSpeak fallback frontend and framework text chunker.
4. An A/B file: Python, one second of silence, then the native same-phoneme result.

The source texts are `conversation`, `raw_numbers` and `long` from `texts.json`,
each spoken with `af_heart` and `bf_emma`. British references use British Misaki
phonemes, not American phonemes with a different voice vector. The script reuses
`cpp_parity.py` and the public session probe rather than adding an inference
implementation. Python runs in its own process. It is not a performance benchmark.

There is no gain adjustment, alignment or trimming. Listening WAVs are PCM16;
metrics use the original float samples. Check missing words, intelligibility,
voice consistency, clicks, pauses and endings. These are labeled examples,
not a blinded ABX test. Listen to the first two columns to assess the native
model port; the third column also changes frontend and text-chunk boundaries.

## Recorded numerical results

Windows x64 CPU, one thread, native implementation `09f5f335`, upstream revision
`1af3810a58e16ab40b0585a3601f8b1fe97d27fd`. Runtime GGUF SHA256:
`a5334e518551dd2cc2500ae1eea6f5d4563e274e342b9ceb0689569a93698c94`.

| Voice / case | Same-input duration (s) | Max PCM error | Signal/error ratio (dB) | Native text duration (s) |
|---|---:|---:|---:|---:|
| af_heart / conversation | 6.1375 | 0.000927 | 65.29 | 6.0500 |
| af_heart / raw_numbers | 7.7625 | 0.001379 | 63.74 | 7.5125 |
| af_heart / long | 39.2250 | 0.008234 | 55.55 | 39.9500 |
| bf_emma / conversation | 6.0625 | 0.000788 | 66.48 | 6.0000 |
| bf_emma / raw_numbers | 7.6625 | 0.000824 | 66.49 | 7.3000 |
| bf_emma / long | 38.0125 | 0.007658 | 54.66 | 38.6375 |

All six matched-phoneme pairs have exactly matching sample counts and pass
the existing vocoder PCM limits: maximum absolute error <= 0.01, RMS <= 0.001,
relative L2 <= 0.01. Observed maximum whole-request RMS is 0.000160 and relative
L2 is 0.001850. These metrics measure agreement, not perceived quality.
All 12 native requests also pass offline/streaming/event-concatenation equality,
and the probe's invalid-request and failed-stream recovery checks pass.

The native text results deliberately have no same-input PCM comparison. Full
Misaki and eSpeak fallback can choose different pronunciations and durations;
the long text also goes through the framework chunker with fresh state per
chunk. The upstream Python path filters an out-of-vocabulary U+2753 marker in
each `raw_numbers` fixture; the manifest records it, and the same-input native
request reconstructs the filtered token sequence exactly. The public native
phoneme API itself rejects unknown symbols instead of silently dropping them.

Per-case phonemes, filtered symbols, output durations, WAV paths and numeric
results are in `report.json`; native lifecycle checks are in `native/report.json`.
An informal contributor listening check of the `af_heart / conversation` A/B
sample reported no new problems in the native version. This is feedback on one
matched-phoneme pair, not a blinded test or a listening evaluation of every case.
No generated audio or reports are committed. Human listening feedback should
identify the sample and distinguish the matched-phoneme pair from the text
frontend comparison. A complete listening evaluation remains separate from
these passing numerical checks.
