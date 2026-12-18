# Chotu native vocoder and streaming audio validation

This checkpoint-dependent milestone produces 24 kHz PCM with the native
encoder, decoder and vocoder. This page covers the **component probe**; the
registered CLI/server model is covered in [SESSION.md](SESSION.md).
Python and ONNX Runtime generate/compare references offline;
the native executable links neither of them.

## Implementation and state contract

`Vocoder` consumes the decoder's raw `[frames,88]` features, the 224-value voice
vector and a committed **frame** count. Encoder/decoder commit counts instead
refer to phonemes. The implementation uses:

- LF0 clipping/denormalization, voiced probability, 48 mel-cepstral channels,
  five band aperiodicities, 32 latent channels and explicit energy.
- A five-tap stem with three past frames and one lookahead frame. Only committed
  frames update history; missing EOS lookahead is a zero feature vector.
- Four causal depthwise ConvNeXt blocks, dilations 1/2/4/8, channel normalization,
  speaker FiLM and SiLU pointwise projections. The output head uses exact-erf GELU.
- Periodic excitation, the checkpoint's deterministic noise/creak banks,
  cepstral magnitude/minimum-phase filtering, a 512-point real FFT/IFFT and
  windowed overlap-add with hop 300. Output clips at +/-0.99.

State is explicit: stem `[88,3]`, convolution `[120,90]` (histories 6/12/24/48),
phase `[1]`, noise position `[1]` and overlap-add tail `[212]`. The returned tail
belongs to the next call; the probe does not append it after the last committed
chunk. This matches the upstream graph. Equal committed-frame counts reuse a
prepared graph and rewrite all inputs. `reset()` invalidates the prepared graph;
starting a new request additionally uses a fresh `VocoderState`.

The neural path reuses framework tensor sources, weight stores, prepared graphs,
linear and depthwise-convolution modules. DSP reuses `audio::RealFFTPlan`.
The generic non-causal ConvNeXt helper does not express this model's per-block
FiLM and explicit dilated histories, so the composition remains model-local.
No framework/backend code changes or ONNX fallback are introduced.

The diagnostic API retains intermediate tensors for comparison by default and
accepts up to 2,048 raw frames. Public sessions disable trace retention and use
frame-local DSP scratch buffers; use those sessions for runtime measurements.

## Reproduce

Checkpoint revision `1af3810a58e16ab40b0585a3601f8b1fe97d27fd`,
FP32 ONNX SHA256 `6b58e02fed437fca06aa0d98881608af10d6367e9b412aac77c6e65ff6009f4f`.
Use the download/dependencies in [README.md](README.md) and
`requirements-native.txt`. First export predictor fixtures as described in
[DECODER.md](DECODER.md); `--predictor-reference` points at that directory.
The full-pipeline reference re-executes the original ONNX operations and
propagates its own states; native chained cases run all three native components
and propagate their own states, without injecting reference hidden features.

All checkpoint targets are gated by `ENGINE_BUILD_MODEL_TESTS` in
`cmake/tests/models.cmake`. Enable that option and build `chotu_vocoder_parity`
and `audiocpp_gguf`. Example Windows build (choose your installed VS path):

```powershell
scripts/build_windows.ps1 -Preset windows-cpu-release -ModelSet custom `
  -Models 'tiny_voca,kokoro_tts' -Target chotu_vocoder_parity -Jobs 12 `
  -VsInstall 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
```

The converter now emits `chotu-onnx-archive-v4`, naming/transposing the vocoder
linear matrices for framework loading. Regenerate older archives. All 232
initializers remain lossless, including unused FFT constants retained for the
round-trip inventory. This is still a non-runtime archive without model spec.

```powershell
.venv/Scripts/python.exe tools/gguf/chotu_tts_convert.py `
  --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
  --output .cache/chotu-vocoder/chotu-f32.gguf `
  --converter build/windows-cpu-release/bin/audiocpp_gguf.exe
.venv/Scripts/python.exe tests/chotu_tts/vocoder_reference.py export `
  --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
  --predictor-reference .cache/chotu-decoder/reference-v2 `
  --output .cache/chotu-vocoder/reference-v3
build/windows-cpu-release/bin/chotu_vocoder_parity.exe `
  .cache/chotu-vocoder/chotu-f32.gguf .cache/chotu-vocoder/reference-v3 `
  .cache/chotu-vocoder/native-v3
.venv/Scripts/python.exe -O tests/chotu_tts/vocoder_reference.py compare `
  --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
  --reference .cache/chotu-vocoder/reference-v3 --native .cache/chotu-vocoder/native-v3 `
  --output .cache/chotu-vocoder/comparison-final.json
.venv/Scripts/python.exe tests/chotu_tts/vocoder_reference.py diagnose `
  --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
  --reference .cache/chotu-vocoder/reference-v3 --native .cache/chotu-vocoder/native-v3 `
  --output .cache/chotu-vocoder/diagnostic-final.json
.venv/Scripts/python.exe tests/chotu_tts/check_encoder_validation.py --vocoder `
  --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
  --reference .cache/chotu-vocoder/reference-v3 --native .cache/chotu-vocoder/native-v3 `
  --converter build/windows-cpu-release/bin/audiocpp_gguf.exe `
  --output .cache/chotu-vocoder/validation
```

Choose fresh output directories for export/native/failure checks. A successful
comparison writes per-request WAVs into both reference/native directories,
including `stream_conversation.wav`, `stream_long.wav` and seven additional
voice recordings. Waveforms are concatenations of committed chunks, with no
alignment, gain correction or trimming. Reports compare the original float PCM;
WAV previews use 16-bit PCM. No artifacts are committed.

## Results and numerical limits

Windows x64, Ryzen 9 3900XT, MSVC 19.43 Release, one CPU thread;
Python 3.12.9 / ONNX Runtime 1.32.0. **271 cases / 9,961 F32 comparisons**:
22 isolated cases and 249 fully native streaming steps, 14 complete requests,
all eight voices, 119.625 seconds total. The 673-token long case spans 85 chunks
and produces 39.225 seconds. Tests include nonzero histories, noise-bank wrapping,
EOS/lookahead boundaries, same-input replay, A/B/A voice changes, reset/reprepare,
12 rejected native inputs and corrupted-report failure detection.

Durations, committed/expanded frame counts, sample counts, encoder/decoder
positions and noise positions match exactly. All 232 GGUF initializer tensors
round-trip with exact shapes, dtypes and bytes; the archive is 3,645,696 bytes.
The previous encoder's 5,536 and predictor's 7,049 F32/I64 artifacts remain
byte-identical to commit `c6eaa948` after the shared probe-helper extraction and
new archive mapping. Native executable imports contain Windows/MSVC/OpenMP
runtimes and no ONNX/Python library.

| Compared quantity | Maximum observed |
|---|---:|
| Final PCM absolute sample error | 0.008234 |
| Final PCM RMS error per chunk | 0.0005421 |
| Final PCM relative L2 per chunk | 0.006788 |
| Complete-request signal/error ratio | 50.05–67.06 dB |
| Long-request signal/error ratio | 55.55 dB |
| Committed phase absolute error | 0.001771 radians |
| Convolution-state absolute error | 5.830e-5 |
| Same-input vocoder PCM absolute error | 0.0009512 |
| Same-input DSP PCM absolute error | 0.0009511 |
| Same-excitation FFT/filter/OLA PCM absolute error | 2.087e-7 |

**This is bounded numerical agreement, not bit-identical audio or a perceptual
quality test.** F32 predictor/pitch differences and periodic-excitation math
accumulate small phase differences. The initial uniform `atol=1e-4` audio test
failed. `diagnose` holds native inputs/state fixed when replaying the ONNX
vocoder, then holds neural outputs fixed for DSP, then also fixes excitation.
The latter reduces maximum PCM error to 2.087e-7. Feeding the native predictor
through the ONNX vocoder with its own propagated state still produces maximum
PCM error 0.009400 against the full ONNX reference. This separates accumulated
predictor/phase sensitivity from FFT or state-layout errors.

Validation uses explicit, stage-specific bounds, not a single relaxed tolerance:

| Stage | Absolute / relative-to-element bound | Additional bounds |
|---|---|---|
| Neural/features/history | 3e-4 + 1e-5 * abs(reference) | Relative L2 <= 1e-5 |
| Phase | 0.002 radians | — |
| PCM, windowed frames, tail | 0.01 | RMS <= 0.001, relative L2 <= 0.01 |
| Diagnostic periodic excitation | 0.5 | RMS <= 0.03, relative L2 <= 0.05 |
| Diagnostic complex spectrum | 0.25 | RMS <= 0.015, relative L2 <= 0.015 |

The excitation bounds were widened from the exploratory 0.3/0.02/0.03 limits
after adding complete speech in `af_nicole`; the final PCM criteria were
unchanged. Sharp unfiltered harmonic pulses are more sensitive to phase than
the filtered PCM. Both `compare` **and** the independent `diagnose` controls
must pass: same-input vocoder/DSP PCM requires absolute/relative L2 <= 0.001,
same-excitation PCM requires absolute <= 1e-6 and relative L2 <= 1e-5,
and same-input phase requires absolute <= 1e-4. Earlier encoder/decoder checks
retain their original tighter thresholds.

## Public runtime and follow-ups

Model Spec v1, loader/session registration, voice/text handling, CLI/server
routes, framework text chunking and repeated-session memory/performance checks
are now implemented and documented in [SESSION.md](SESSION.md). Labeled Python
and native audio examples are reproducible with [LISTENING.md](LISTENING.md).

This contribution targets CPU FP32. GPU, browser/WASM and quantized inference
are optional future extensions. Cross-platform inference and a complete human
listening evaluation remain unverified. CI builds alone do not run the
checkpoint-dependent probes. The earlier ONNX RAM figures must not be attributed
to the native implementation.
