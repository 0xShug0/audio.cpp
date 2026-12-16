# Chotu native milestone: GGUF and first encoder iteration

This milestone extracts the pinned FP32 checkpoint to GGUF and executes the
**first complete encoder iteration** using C++ and GGML. It produces encoder
features and K/V state, not audio. Python and ONNX Runtime are used only for
offline preparation and independent reference checks. The native executable
links neither. It is not a registered CLI/server family or a finished package.

The implementation is under `src/community_models/chotu_tts/`. It reuses
`TensorSource`, `BackendWeightStore`, `PreparedGraph`, `LinearModule`, explicit
`ScaledDotProductAttentionModule` and `GatedFeedForwardModule`. No shared
runtime/backend behavior changes are required.

## Source and archive contract

Source: [KingNish/Chotu-TTS-v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3/tree/1af3810a58e16ab40b0585a3601f8b1fe97d27fd),
Apache-2.0, revision `1af3810a58e16ab40b0585a3601f8b1fe97d27fd`.
Only `chotu_tts_v0_3_fp32.onnx`, SHA256
`6b58e02fed437fca06aa0d98881608af10d6367e9b412aac77c6e65ff6009f4f`, is accepted.
Quantized ONNX graphs and different revisions are rejected before conversion.

`tools/gguf/chotu_tts_convert.py` extracts **all 232 initializers**, including
integer constants. Four first-encoder linear matrices are transposed from ONNX
`[in,out]` to the framework's `[out,in]` convention. The first iteration's loop
embedding, sink K/V and rotary frequencies receive semantic names. Remaining
initializers retain their source names. The embedded `chotu_conversion.json`
records every original name, shape, dtype, transformation and payload hash.

The script calls the existing `audiocpp_gguf` converter with `--type orig` and
`--allow-missing-model-spec`, intentionally producing a **non-runtime tensor
archive**. No invented spec advertises unsupported inference. Conversion is
lossless, not a quantization or compression improvement; this F32 archive is
3,644,704 bytes. Output replacement occurs only after successful conversion.
The archive layout is experimental until the complete model is implemented.

## Mathematical and state contract

The checkpoint unrolls four encoder iterations with shared projection/norm/FFN
weights and separate learned iteration embeddings, attention sinks and caches.
This milestone implements iteration zero:

1. Gather 96-dimensional phoneme embeddings and add the first 96 voice values.
2. Add the iteration embedding for the attention normalization only. LayerNorm
   epsilon is `1e-5`; the residual uses the original voice-conditioned embedding.
3. Project packed Q/K/V into four heads of 24 values. Apply split-half RoPE to
   Q/K using the checkpoint's frequencies and the absolute token position.
4. Attend over two learned sinks, 60 cached tokens and the current chunk.
   Preserve the 60-token window, two-token lookahead, and invalid-history mask.
5. Apply XSA: subtract the attention result's projection onto the normalized
   current V. The squared-norm floor is `1e-12`; cached V remains unnormalized.
6. Apply output projection/residual, second LayerNorm and packed gate-first
   SiLU feed-forward block (192 hidden features), then the final residual.
7. Commit only the requested prefix of rotated K/raw V and retain the newest
   60 slots. Halo tokens are not committed. Advance position by commit length.

Inputs are valid IDs `0..178`, 224 voice floats, `[2,4,60,24]` K/V,
`1..1024` chunk length, `1..chunk_length` commit and position `0..1,000,000`.
The native component rejects invalid IDs rather than relying on ONNX's Clip.
The caller owns streaming state and keeps the execution context alive longer
than the component. Graphs are reused for equal chunk lengths, with every input
rewritten; changing length rebuilds one graph. `reset()` drops the prepared
graph while retaining weights. Trace buffers are retained for parity debugging;
this is not the eventual optimized inference memory profile.

## Reproduce

First download the pinned checkpoint/voices and export `cases.json` following
[README.md](README.md). Install the additional offline tools:

```powershell
.venv/Scripts/python.exe -m pip install -r tests/chotu_tts/requirements-native.txt
```

In a Visual Studio Developer PowerShell, configure a fresh native build. No
ONNX Runtime SDK is supplied or required for these targets:

```powershell
cmake -S . -B build/chotu-native -G Ninja `
    -DCMAKE_BUILD_TYPE=Release -DENGINE_ENABLE_CUDA=OFF `
    -DENGINE_ENABLE_VULKAN=OFF -DAUDIOCPP_MODEL_SET=custom `
    -DAUDIOCPP_MODELS=kokoro_tts -DENGINE_BUILD_MODEL_TESTS=ON
cmake --build build/chotu-native --target audiocpp_gguf chotu_encoder_parity -j 12
$bin = 'build/chotu-native/bin'
```

All fixture/native/validation directories below must be fresh. This avoids
mistaking files from previous runs for successful current output.

```powershell
.venv/Scripts/python.exe tools/gguf/chotu_tts_convert.py `
    --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
    --output .cache/chotu-native/chotu-f32.gguf --converter "$bin/audiocpp_gguf.exe"
if ($LASTEXITCODE -ne 0) { throw 'Conversion failed' }
.venv/Scripts/python.exe tests/chotu_tts/encoder_reference.py export `
    --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
    --voices models/Chotu-TTS-v0.3/voices --cases .cache/chotu-pr/cases.json `
    --output .cache/chotu-native/reference
if ($LASTEXITCODE -ne 0) { throw 'Reference export failed' }
& "$bin/chotu_encoder_parity.exe" .cache/chotu-native/chotu-f32.gguf `
    .cache/chotu-native/reference .cache/chotu-native/native-final
if ($LASTEXITCODE -ne 0) { throw 'Native inference failed' }
.venv/Scripts/python.exe -O tests/chotu_tts/encoder_reference.py compare `
    --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
    --reference .cache/chotu-native/reference --native .cache/chotu-native/native-final `
    --output .cache/chotu-native/comparison-final.json
if ($LASTEXITCODE -ne 0) { throw 'Parity failed' }
.venv/Scripts/python.exe tests/chotu_tts/check_encoder_validation.py `
    --onnx models/Chotu-TTS-v0.3/chotu_tts_v0_3_fp32.onnx `
    --reference .cache/chotu-native/reference --native .cache/chotu-native/native-final `
    --converter "$bin/audiocpp_gguf.exe" --output .cache/chotu-native/validation-final
if ($LASTEXITCODE -ne 0) { throw 'Failure detection checks failed' }
```

## Measured validation: 2026-12-16

Windows x64, Ryzen 9 3900XT, MSVC 19.43 Release, one CPU thread; ONNX Runtime
1.32.0 reference. Source baseline: `28fb2fd1` (reference contribution), upstream
`76364fe9`. This machine reused `build/windows-cpu-release/` and the repository
build helper, targeting `audiocpp_gguf` and `chotu_encoder_parity` separately:

```powershell
scripts/build_windows.ps1 -Preset windows-cpu-release -ModelSet custom `
    -Models 'tiny_voca,kokoro_tts' -Target chotu_encoder_parity -Jobs 12 `
    -VsInstall 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
```

The reference executes the actual extracted 143-node ONNX subgraph, not a
NumPy reimplementation of the native code. The comparison passed:

- **232/232 initializer payloads:** exact native GGUF readback, original shapes
  and dtypes (170 F32, 60 I64, two I32).
- **173 cases, 1,557 tensor comparisons:** every element meets
  `abs(error) <= 1e-5 + 1e-5 * abs(reference)`, including all propagated states.
- Eight voices; window positions 59/60/61; nonzero synthetic histories;
  position 100,000; commits of 1, 8, 16, 60 and 65; chunk lengths through 65.
- All seven reference inputs streamed in eight-token commits with halo;
  the 673-token long input covers 85 successive native-state transitions.
- A -> B -> A and explicit release/reprepare return bit-identical native
  outputs. First four graph build counts are `[1,1,1,2]`; 25 builds total.
- Nine malformed native inputs are rejected without changing subsequent replay.
- Comparator positive control plus eight corrupt-artifact cases pass under
  Python `-O`; two converter rejection/preservation checks pass (11 total).
- Windows import table contains neither ONNX Runtime nor Python. Loader/catalog
  synchronization passes. The target is exclusively in the model-test gate.

| Tensor | Maximum absolute error |
|---|---:|
| Voice-conditioned embedding | 0 |
| First LayerNorm | 3.58e-7 |
| Packed QKV / rotated Q / rotated K | 1.91e-6 |
| V | 1.43e-6 |
| Attention after XSA | 2.50e-6 |
| First iteration output | 3.22e-6 |
| Committed K/V state | 1.91e-6 |

Generated outputs are local and ignored under `.cache/chotu-native/`:
`chotu-f32.gguf`, `reference/`, `native-final/`, `comparison-final.json`,
`validation-final/results.json`. No weights, tensors or binaries are committed.

## Remaining work

Implement the remaining three encoder iterations, duration prediction and
expansion, speaker conditioning/FiLM, four decoder iterations and vocoder
(ConvNeXt, spectral synthesis, phase/noise/overlap-add state). Then validate
end-to-end audio, session reuse and framework text chunking; add spec v1,
loader/session, package/license metadata and public CLI/server support.

There is no full-model GGML audio, quantized GGUF validation, GPU/browser result
or native end-to-end RAM/speed claim yet. The earlier ONNX C++ memory figures
must not be attributed to this partial GGML implementation.
