# Maintainer cleanup validation

Local CPU FP32 validation on Windows x64, 2026-12-18, against PR head
`1644adebcebf6fcf1eeaeb75adaad40b00a42d1f`. The upstream checkpoint remains
`1af3810a58e16ab40b0585a3601f8b1fe97d27fd`.

## Changes

- `phonemes` is a `string_list`, one entry per independently synthesized
  sentence. It takes precedence over text and bypasses G2P/text chunking.
  Native callers use `TaskRequest::option_arrays`; CLI/server callers transport
  the same list as JSON in the scalar option map, as in KittenTTS.
  The session also accepts phonemes without a text transcript. The former
  `input_type` option is rejected. Regenerate runtime GGUFs to embed the new spec.
- `LanguageMap` handles English names/codes and supported US/GB locales.
- Encoder/decoder normalization uses `LayerNormModule` and split-half rotation
  uses `SplitRoPEModule`. Heads are independent batches for the shared position
  table. Rotated K owns output storage so graph allocation cannot recycle its
  backing data before state readback.
- Decoder/vocoder FiLM uses `AdaptiveLayerNormModule` in `Affine` mode after
  the learned layer normalization, with zero-centered gamma. Vocoder pointwise
  blocks use `FeedForwardModule` with SiLU and FP32 accumulation.
- Linear and transformer norm weights use `binding::linear_from_source()` and
  `binding::norm_from_source()`. The transformer keeps its existing packed
  gate-first `GatedFeedForwardModule`. Duration/FiLM/output heads have unequal
  input/output widths (and the spectral head shares its intermediate output),
  so they retain explicit `LinearModule` composition. Shared framework code
  and backend behavior are unchanged.

## Results

- Native component probe: **271 cases, 10,210 F32/I64 artifacts byte-identical**
  to the retained pre-cleanup `.cache/chotu-session/vocoder-regression` outputs.
  These include recurrent states and complete encoder/decoder/vocoder audio.
- Registered sessions: **36 requests each offline and streaming**, with identical
  offline PCM, concatenated events and final streaming results. All 36 PCM files
  also match `.cache/chotu-session/native-final` byte for byte; the existing
  comparator passes all 17 component comparisons. Six independent frontend
  references, eight voices, session reuse and long-form remain covered.
- Added contract checks cover phonemes overriding conflicting text and chunk
  size, absent text, English aliases, two independently synthesized list entries,
  and rejecting an invalid later entry before emitting any streaming audio.
  **13 invalid requests** and failed-stream recovery pass.
- Fresh listening pack: **six Python/native same-phoneme pairs pass** the
  unchanged PCM limits; all **12 native requests** pass offline/streaming equality.
  This is numerical validation, not a new human listening evaluation.
- CLI accepts the JSON phoneme-list option. HTTP WAV/SSE PCM equality passes,
  including supplied phonemes and their precedence over conflicting text;
  **six HTTP 400 cases**, recovery and British voice selection pass.
- CLI/server/component/session builds, loader/spec catalog synchronization,
  its two self-tests and `git diff --check` pass. Tests ran alongside other
  local work; their timing is not a controlled performance comparison.

Local reports/artifacts are under `.cache/chotu-review/`: `tensor-regression.json`,
`comparison-final.json`, `native-v4/report.json`, `listening/report.json`, and
`http-final/report.json`. They are generated evidence, not repository fixtures.
The regenerated runtime GGUF is 3,691,648 bytes, SHA256
`0d99610252c3f4a46e4ca758e3d87ed17ff2f0ae69a767a7d52b11e7c10ca317`.
Its changed hash reflects the embedded option contract; the 232 weights remain
lossless. This exact file is now published at
[estebanstifli/Chotu-TTS-v0.3-GGUF](https://huggingface.co/estebanstifli/Chotu-TTS-v0.3-GGUF),
with the `audio.cpp` tag, license, attribution and checksum. The model-manager
package `chotu_tts_v0_3_f32` pins revision
`4bac501eaae9134ea196d81b868121ca2e665a93`. Its public download hash was verified.
Installation through `tools/model_manager_v2.py install chotu_tts_v0_3_f32`
passes; the installed GGUF produces byte-identical CLI phoneme-input WAV output
to the validated local artifact.
Catalog download metadata was added after this artifact was created; rebuilding
with the current spec embeds that metadata too and changes the container hash,
but not the weights or request contract. The published file remains unchanged.

## Reproduce

Use the checkpoint/dependencies and reference preparation in [SESSION.md](SESSION.md)
and [VOCODER.md](VOCODER.md). Choose fresh output directories. With an initialized
Visual Studio Developer PowerShell and the same configured CPU build:

```powershell
cmake --build build/windows-cpu-release --clean-first --target audiocpp_gguf audiocpp_cli audiocpp_server chotu_session_probe chotu_vocoder_parity -j 8
.venv/Scripts/python.exe tools/gguf/chotu_tts_convert.py --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx --assets models/Chotu-TTS-v0.3 --output .cache/chotu-review/chotu-f32.gguf --converter build/windows-cpu-release/bin/audiocpp_gguf.exe
.venv/Scripts/python.exe tests/chotu_tts/session_reference.py prepare --phoneme-cases .cache/chotu-pr/cases.json --vocab models/Chotu-TTS-v0.3/vocab.json --longform-cases tools/audiocpp_cli/audiocpp_cli_longform_tts_clone_cases.json --output .cache/chotu-review/cases.json
$env:AUDIOCPP_ESPEAK_LIBRARY = (Resolve-Path .venv/Lib/site-packages/espeakng_loader/espeak-ng.dll).Path
$env:AUDIOCPP_ESPEAK_DATA = (Resolve-Path .venv/Lib/site-packages/espeakng_loader/espeak-ng-data).Path
build/windows-cpu-release/bin/chotu_session_probe.exe .cache/chotu-review/chotu-f32.gguf .cache/chotu-review/cases.json .cache/chotu-review/native-v4
.venv/Scripts/python.exe tests/chotu_tts/session_reference.py compare --cases .cache/chotu-review/cases.json --native .cache/chotu-review/native-v4 --component-reference .cache/chotu-vocoder/reference-v3 --component-native .cache/chotu-vocoder/native-v3 --output .cache/chotu-review/comparison-final.json
build/windows-cpu-release/bin/chotu_vocoder_parity.exe .cache/chotu-vocoder/chotu-f32.gguf .cache/chotu-vocoder/reference-v3 .cache/chotu-review/components-v3
.venv/Scripts/python.exe tests/chotu_tts/listening_review.py --model-dir models/Chotu-TTS-v0.3 --gguf .cache/chotu-review/chotu-f32.gguf --native-probe build/windows-cpu-release/bin/chotu_session_probe.exe --output .cache/chotu-review/listening
```

Check every exit code. For HTTP, use the CPU server setup in [SESSION.md](SESSION.md)
with the regenerated GGUF, then run `server_smoke.py` against that server.
Build all three native components after header changes: stale incremental objects
from another build environment can otherwise mix incompatible inline definitions.
