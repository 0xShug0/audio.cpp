# Chotu native duration expansion and decoder

This milestone extends the [native encoder](NATIVE.md) through duration
expansion, voice conditioning, all four decoder iterations and the raw
88-channel acoustic head. The executable runs C++/GGML without Python or ONNX
Runtime. This component probe produces acoustic features. See [VOCODER.md](VOCODER.md)
for PCM synthesis and [SESSION.md](SESSION.md) for registered CLI/server sessions.

The encoder and decoder share `src/community_models/chotu_tts/looped_transformer.h`:
model-local composition of the existing Linear, explicit attention and gated
FFN modules, including split-half RoPE and XSA. Their independent weights,
iteration embeddings/sinks, shapes, lookahead and streaming states remain
explicit. No shared framework/backend behavior changes are required.

## Decoder contract

`DecoderInput` supplies `[C,96]` encoder features, C integer durations, the
224-value voice vector, four `[2,4,122,40]` decoder K/V states, an absolute
**frame** position and a **phoneme** commit count. Input duration is 1..90;
the current diagnostic runtime rejects more than 2,048 expanded frames before
graph allocation. This is a resource bound of the probe, not a model limit.

For every frame of a phoneme, expansion repeats its 96 features and appends:

1. Relative position `t / (duration - 1)`, or 0.5 for a one-frame phoneme.
2. The square of that position.
3. `min(t,10) / 10`.
4. `min(duration-1-t,10) / 10`.
5. `log(duration)`.
6. `tanh((absolute_frame_position + local_frame_index) / 300)`.

The resulting 102 features project to 160 dimensions. The last 128 voice
values supply an additive speaker projection and a 128 -> 16 -> 1280 SiLU
FiLM network. The latter is laid out `[4,2,160]`: per iteration, apply
`norm1 * (1 + gamma) + beta` before QKV projection. Norm2 is not FiLM-modulated.

Each decoder iteration uses four 40-dimensional heads, two learned sinks,
a 122-frame window and four-frame lookahead. XSA and packed gate-first SiLU
FFN follow the encoder's mathematical contract. A final 160 -> 88 linear
projection produces raw features for **all** expanded frames, including halo.
Only the sum of durations in the committed phoneme prefix advances position
and updates K/V; halo frames are never committed. The four state pairs stay
independent. K is rotated; V is unnormalized; slots are oldest-first.

Graphs are cached by total expanded frame count. Voice, segmentation,
features, masks, positions and caches are rewritten on every call. Thus equal
frame counts with different duration distributions reuse the graph safely.

## Reproduce

Use the pinned checkpoint, reference dependencies and exported phoneme cases
from [README.md](README.md) and [NATIVE.md](NATIVE.md). Converter archive
format is now `chotu-onnx-archive-v4`: regenerate older archives. All 232
initializers remain lossless; six additional decoder/head matrices and all
decoder iteration embeddings/sinks/frequencies now have semantic names.
The generated F32 archive is 3,645,536 bytes. It is not a quantized package.

From an initialized Visual Studio Developer PowerShell, using the native build
directory configured in NATIVE.md:

```powershell
cmake --build build/chotu-native --target chotu_encoder_parity chotu_decoder_parity audiocpp_gguf -j 12
$bin = 'build/chotu-native/bin'
.venv/Scripts/python.exe tools/gguf/chotu_tts_convert.py `
    --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
    --output .cache/chotu-decoder/chotu-f32.gguf --converter "$bin/audiocpp_gguf.exe"
if ($LASTEXITCODE -ne 0) { throw 'Conversion failed' }
.venv/Scripts/python.exe tests/chotu_tts/decoder_reference.py export `
    --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
    --voices models/Chotu-TTS-v0.3/voices --cases .cache/chotu-pr/cases.json `
    --output .cache/chotu-decoder/reference-v2
if ($LASTEXITCODE -ne 0) { throw 'Reference failed' }
& "$bin/chotu_decoder_parity.exe" .cache/chotu-decoder/chotu-f32.gguf `
    .cache/chotu-decoder/reference-v2 .cache/chotu-decoder/native-v2
if ($LASTEXITCODE -ne 0) { throw 'Native predictor failed' }
.venv/Scripts/python.exe -O tests/chotu_tts/decoder_reference.py compare `
    --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
    --reference .cache/chotu-decoder/reference-v2 --native .cache/chotu-decoder/native-v2 `
    --output .cache/chotu-decoder/comparison-final.json
if ($LASTEXITCODE -ne 0) { throw 'Parity failed' }
.venv/Scripts/python.exe tests/chotu_tts/decoder_reference.py diagnose-head `
    --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
    --reference .cache/chotu-decoder/reference-v2 --native .cache/chotu-decoder/native-v2 `
    --output .cache/chotu-decoder/head-precision-final.json
.venv/Scripts/python.exe tests/chotu_tts/check_encoder_validation.py --decoder `
    --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
    --reference .cache/chotu-decoder/reference-v2 --native .cache/chotu-decoder/native-v2 `
    --converter "$bin/audiocpp_gguf.exe" --output .cache/chotu-decoder/validation-final
if ($LASTEXITCODE -ne 0) { throw 'Failure detection checks failed' }
```

Choose fresh reference/native/validation directories. Generated artifacts are
ignored and uncommitted. The native probe reads `*.encoder_input_kv.f32` for
input history and writes `*.encoder_kv.f32` for output history; these are distinct.

## Measured validation: 2026-12-16

Baseline `695a550a`, checkpoint revision
`1af3810a58e16ab40b0585a3601f8b1fe97d27fd`, Windows x64, Ryzen 9 3900XT,
MSVC 19.43 Release, one CPU thread, ONNX Runtime 1.32.0 reference. This host
reused `build/windows-cpu-release/` and `scripts/build_windows.ps1` with the
same flags documented in NATIVE.md, targeting each probe separately.

- **173 cases / 6,876 F32 comparisons passed**. Twenty-two isolated decoder
  cases exercise expansion, all eight voices, nonzero histories, duration 1
  and 90, large positions and commit boundaries 121/122/123/180 frames.
- **151 chained predictor steps** use native encoder outputs and native
  predicted durations as decoder inputs, then propagate both native K/V
  histories. These cover all seven text inputs, including the 673-token long
  input over 85 chunks. Reference hidden states are not injected into this path.
- Integer durations, expanded/committed frame counts and next positions match
  the ONNX reference exactly. K/V error is at most 7.63e-6.
- A -> B -> A uses equal total frame counts with different segmentations and
  voices; graph build counts start `[1,1,1,2]`, including explicit reset. Replay
  and reset/reprepare produce bit-identical native outputs. There are 157
  graph builds over all 173 cases; frame counts vary across speech chunks.
- Eleven invalid decoder inputs are rejected, including nonfinite data,
  invalid durations and excess expanded length. A subsequent valid replay is
  unchanged. Positive control, nine corrupted-artifact checks under `-O` and
  two converter rejection checks pass (12 checks).
- All 232 GGUF payloads/shapes/dtypes match the ONNX source. The encoder
  regression passes its 173 cases / 5,363 F32 comparisons; all **5,536** native
  F32/I64 artifacts are byte-identical to the previous implementation.
- The Windows dependency table contains neither Python nor ONNX Runtime.
  Both native probes are exclusively under `ENGINE_BUILD_MODEL_TESTS`.

### Numerical bounds and diagnostic evidence

Intermediates and states retain per-element `atol=1e-5, rtol=1e-5`.
The raw 88-channel head uses `atol=1e-4, rtol=1e-5` **and** relative L2 <= 1e-5.
Integer outputs must match exactly. These are feature-space checks, not audio
quality thresholds or proof of waveform parity.

| Check | Observed maximum |
|---|---:|
| Final 88-channel output absolute error | 2.814e-5 |
| Final output relative L2 | 3.097e-6 |
| Intermediate/state absolute error | 2.003e-5 (passes combined absolute/relative bounds) |
| Committed decoder K/V absolute error | 7.630e-6 |
| Same-input final projection: GGML versus ONNX | 1.526e-5 |
| Native hidden states through ONNX head versus full ONNX reference | 2.718e-5 |

The initial uniform `1e-5` absolute bound missed six output elements in four
chained cases. `diagnose-head` feeds the **same native hidden states** through
the extracted ONNX head, separating final-projection arithmetic from propagated
FP32 error. Even this identical-input control exceeds 1e-5. The final head's
explicitly wider absolute bound therefore comes with the independent relative
L2 guard; intermediate/state bounds have not been relaxed. Turning ORT graph
optimization off did not change those four reference outputs.

## Remaining work

Acoustic postprocessing, the vocoder and full native streaming audio comparison
are now covered in [VOCODER.md](VOCODER.md). Framework session/long-form
behavior still needs validation. Model spec, loader, package/license
metadata and public CLI/server wiring still await a complete native TTS route.
No native end-to-end memory/speed, browser, GPU or perceptual-quality claim is
made by this milestone.
