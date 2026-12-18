# Chotu registered session validation

The subsequent maintainer cleanup and current `phonemes` list contract are
validated in [REVIEW.md](REVIEW.md). Recorded results below describe the initial
runtime milestone; current probes additionally exercise the list contract.

This completes the public CPU route on top of the
[native vocoder milestone](VOCODER.md). `community_models/chotu_tts` provides
the spec-backed loader factory beside the session. A single
`model_specs/chotu_tts.json` declares schema version 1. Runtime GGUF conversion
embeds that spec, config, vocabulary and all eight voices. No shared framework
behavior changes, separate loader boilerplate or ONNX inference fallback are
introduced. See the [usage guide](../../docs/models/chotu_tts.md).

## Reproduce

Use the pinned checkpoint and Python reference dependencies from [README.md](README.md)
and `requirements-native.txt`. First export `.cache/chotu-pr/cases.json` with
`cpp_parity.py export` as documented there, then the predictor/vocoder references
from [DECODER.md](DECODER.md) and [VOCODER.md](VOCODER.md). Python is needed for
fixture generation/comparison and one-time conversion, not native inference.

Include `chotu_tts` in `AUDIOCPP_MODELS` and enable `ENGINE_BUILD_MODEL_TESTS`.
For example, in a Visual Studio Developer PowerShell:

```powershell
cmake -S . -B build/chotu-session -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DENGINE_ENABLE_CUDA=OFF `
  -DENGINE_ENABLE_VULKAN=OFF -DAUDIOCPP_MODEL_SET=custom `
  -DAUDIOCPP_MODELS=chotu_tts -DENGINE_BUILD_MODEL_TESTS=ON
cmake --build build/chotu-session --target audiocpp_gguf audiocpp_cli audiocpp_server chotu_session_probe -j 12
$bin = 'build/chotu-session/bin'
```

The recorded run used the existing `build/windows-cpu-release` directory with
`chotu_tts,kokoro_tts,tiny_voca` selected, MSVC 19.43 and the repository's
`scripts/build_windows.ps1` helper with an explicit VS 2022 BuildTools path.
Native model tests do not require an ONNX Runtime SDK.

```powershell
.venv/Scripts/python.exe tools/gguf/chotu_tts_convert.py `
  --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
  --assets models/Chotu-TTS-v0.3 --output .cache/chotu-session/chotu-f32.gguf `
  --converter "$bin/audiocpp_gguf.exe"
.venv/Scripts/python.exe tests/chotu_tts/session_reference.py prepare `
  --phoneme-cases .cache/chotu-pr/cases.json `
  --vocab models/Chotu-TTS-v0.3/vocab.json `
  --longform-cases tools/audiocpp_cli/audiocpp_cli_longform_tts_clone_cases.json `
  --output .cache/chotu-session/cases.json
# These paths select the same native eSpeak build as the Python reference.
# A deployed runtime can use an ordinary native eSpeak installation instead.
$env:AUDIOCPP_ESPEAK_LIBRARY = (Resolve-Path .venv/Lib/site-packages/espeakng_loader/espeak-ng.dll).Path
$env:AUDIOCPP_ESPEAK_DATA = (Resolve-Path .venv/Lib/site-packages/espeakng_loader/espeak-ng-data).Path
& "$bin/chotu_session_probe.exe" .cache/chotu-session/chotu-f32.gguf `
  .cache/chotu-session/cases.json .cache/chotu-session/native-final
.venv/Scripts/python.exe tests/chotu_tts/session_reference.py compare `
  --cases .cache/chotu-session/cases.json --native .cache/chotu-session/native-final `
  --component-reference .cache/chotu-vocoder/reference-v3 `
  --component-native .cache/chotu-vocoder/native-v3 `
  --output .cache/chotu-session/comparison-final.json
```

Check each command's exit code. The native output directory must be fresh.
The comparator does not relax the earlier ONNX parity limits; it compares the
public session to the already validated native component output.

## Recorded results (Windows x64, 2026-12-17)

AMD Ryzen 9 3900XT, Release, CPU backend with one inference thread:

- 36 requests through each of two persistent sessions (offline and streaming).
  Eight voices, A/B/A voice changes, replay, boundaries, normal text, long-form
  text and 12 steady-state repetitions pass. Concatenated streaming events,
  final streaming results and offline PCM are byte-identical in every case.
- 17 comparable outputs match the previous native component PCM byte for byte.
  Six frontend cases agree exactly with independent Python Misaki eSpeak
  fallback output, including American/British pronunciation and punctuation.
- Eight malformed/unsupported requests are rejected as `InvalidRequestError`.
  Offline recovery and recovery after an intentionally throwing stream sink
  reproduce the original audio exactly.
- Worst measured request RTF: **0.0363**. The official English harbor text from
  `voxtral_tts_longform` produces **346.975 s** of audio in **12.193 s**,
  **RTF 0.0351**, using **24 framework text chunks** and **759 audio events**.
  Text SHA256: `130c632cf38c0e2f93f08f6ebd893ce20cbacb818ff67e862a7e4f7be946eff7`.
- After long-form warmup, private memory across 12 repeated requests is
  **32.258–32.359 MiB** (range **104 KiB**), working set **30.188–30.324 MiB**.
  This is the entire probe process with **two resident sessions**; it is not
  a single-session allocation or a direct Python-versus-C++ measurement.
- Peak working set is **151.84 MiB** while the probe simultaneously holds long
  offline audio, concatenated events and the final streaming result. Memory
  is measured again after those outputs are released. Public streaming still
  retains its final result, so memory is not constant with audio duration.
- Loading the model and creating/preparing both sessions takes **15.1 ms**.
  Request timing includes phonemization where applicable, text chunking,
  inference and audio assembly; it excludes load, file writes and comparisons.
  These are local observations, not cross-machine performance guarantees.

This is CPU-only validation: there is no GPU allocation and no measured VRAM
stability claim. No leak-hiding mem-saver behavior is used. Diagnostic trace
retention is disabled in public sessions and DSP scratch is frame-local.
The full diagnostic regression still produces **10,210 byte-identical F32/I64
artifacts across 271 cases** versus the preceding vocoder commit (`37ce0241`).
The numerical differences from upstream ONNX remain those in [VOCODER.md](VOCODER.md);
no new perceptual-quality claim is made.

## CLI and server checks

The runtime GGUF is **3,691,648 bytes**, including 232 tensors, two resource
sidecars and the embedded spec. A copy was loaded from a separate deployment
directory containing only the CLI executable, GGUF, native eSpeak DLL and data.
It generated British speech with no Python/ONNX process or source model files.
The corrupt-asset conversion check rejects a modified config and preserves the
pre-existing output file.

For HTTP validation, start the normal server with a config such as this, using
an absolute path to your converted GGUF:

```json
{
  "host":"127.0.0.1", "port":18435, "backend":"cpu", "threads":1,
  "models":[
    {"id":"chotu","family":"chotu_tts","path":"D:/path/chotu-f32.gguf","task":"tts","mode":"offline"},
    {"id":"chotu-stream","family":"chotu_tts","path":"D:/path/chotu-f32.gguf","task":"tts","mode":"streaming"}
  ]
}
```

```powershell
& "$bin/audiocpp_server.exe" --config .cache/chotu-session/server.json
# In another terminal:
.venv/Scripts/python.exe tests/chotu_tts/server_smoke.py --output .cache/chotu-session/http
```

The recorded check passes WAV generation, seven SSE PCM events matching the
WAV samples exactly, three HTTP 400 errors, recovery and British voice selection.
The harness buffers HTTP responses; incremental event delivery is independently
checked by `chotu_session_probe`'s callback. Loader/spec catalog sync also passes.

Local artifacts: `.cache/chotu-session/comparison-final.json`,
`native-final/report.json`, `vocoder-regression.json`, `http/report.json`,
`http/offline.wav`, `http/british.wav` and `deployment/standalone.wav`.
Generated assets/audio/logs are not committed. CI build success does not replace
these checkpoint-dependent tests. Other platforms, GPUs, browser builds,
quantization, full Misaki text parity and hosted GGUF distribution remain open.
The CPU FP32 integration is the scope of this contribution; GPU, browser and
quantized variants are optional extensions. See [LISTENING.md](LISTENING.md)
for reproducible same-phoneme and text-frontend audio comparisons.
