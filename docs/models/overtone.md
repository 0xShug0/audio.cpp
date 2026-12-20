# Overtone

Overtone restores compressed or band-limited stereo audio to full 48 kHz
bandwidth: low-bitrate MP3/AAC/OGG/Opus encodes, lowpass-filtered tracks and
similar material. It runs two flow-matching steps in a cubic-compressed
Mid/Side complex STFT space, with a 2D convolutional U-Net wrapped around an
axial DiT bottleneck (frequency attention without RoPE, time attention with
1D RoPE, SwiGLU FFN and AdaLN-Zero conditioning).

Upstream: [fakerybakery/overtone](https://github.com/fakerybakery/overtone),
weights [mrfakename/overtone](https://huggingface.co/mrfakename/overtone).
The code and weights are Apache-2.0; see [model licenses](../model_licenses.md).

| Variant | Parameters | Notes |
|---|---|---|
| `base` | 30.8M | Dual-scale bottleneck (0–9 kHz folds by 2, 9–24 kHz by 8), gated residual output |
| `small` | 18.7M | Uniform 32-token bottleneck, ungated residual output |

The released checkpoints are FP16; the GGUF `f32` and `f16` packages hold the
same values at different storage widths.

## Convert

Download the [Base or Small F16 GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/main/Overtone-GGUF)
or convert the release checkpoints locally:

```bash
hf download mrfakename/overtone overtone-base.safetensors overtone-base.json \
  overtone-small.safetensors overtone-small.json --local-dir models/overtone

python tools/gguf/overtone_convert.py \
  --source models/overtone/overtone-base.safetensors \
  --config models/overtone/overtone-base.json \
  --output models/Overtone-GGUF/overtone-base-f16.gguf --type f16
```

The converter embeds the model spec and the release config JSON, so the GGUF
is self-describing. For direct safetensors loading, keep the matching release
JSON beside the checkpoint, e.g. `overtone-small.json` with `overtone-small.safetensors`.

## Run

Select the `s2s` task. Output is 48 kHz stereo. The runtime accepts mono,
stereo and standard 3.0, 4.0, 5.0, 5.1, 6.1 and 7.1 channel order. It mixes
center and surround channels into stereo and omits LFE. The input buffer
does not carry a channel mask, so downmix other layouts such as quad to
stereo before inference.

```bash
build/vulkan/bin/audiocpp_cli --task s2s --family overtone \
  --model models/Overtone-GGUF/overtone-base-f16.gguf \
  --backend vulkan --audio compressed.wav --out restored.wav --metrics
```

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `steps` | 2 | Flow-solver steps; the model is designed for 2 |
| `solver` | `euler` | `euler` (one network call per step) or `midpoint` (two) |
| `seed` | 42 | Prior-noise seed; chunk *i* draws with `seed + i` |
| `audio_chunk_duration_sec` | 2.72 | Overlap-add window for long inputs |
| `audio_chunk_overlap_sec` | quarter of the window | Crossfade overlap in seconds, raised cosine; must be smaller than the window |

## Session Options (use with `--session-option`)

`overtone.weight_type` (`native`, `f32`, `f16`, `bf16`) selects weight
storage; `native` prefers BF16 on AVX512-BF16 CPUs and F32 elsewhere.

## Validation

`tests/overtone/` builds two tests when `ENGINE_BUILD_MODEL_TESTS=ON` and
`overtone` is enabled. `overtone_domain_test` needs no checkpoint. The
reference test regenerates its fixtures from the Python release package with
`tests/overtone/make_fixtures.py` (see [its README](../../tests/overtone/README.md));
the prior noise is captured from the reference and injected into the C++ run,
so parity does not depend on RNG stream compatibility across frameworks.

Measured on an AMD Ryzen 7 5800X (8 threads, CPU) and an AMD Radeon RX 7900
XTX (Vulkan/RADV), 14 s of input, base variant, FP16 weights:

| Backend | RTF | Parity vs PyTorch reference |
|---|---|---|
| Vulkan (RX 7900 XTX) | 0.21 (small: 0.12) | max sample diff 2.6e-4 |
| CPU (F32 weights) | 6.3 (small: 2.7) | max sample diff 4.2e-7 |

Repeated requests in one session keep RTF within ±1% and RSS stable (237 MB
peak for the whole sequence, including a 120 s long-form request).

## Limitations

- CPU real-time factor is above 1 for both variants; this model is compute
  heavy on CPU (the PyTorch reference measures RTF 5.0/1.7 on the same
  hardware, so the gap is the model, not the port). Use a GPU backend for
  interactive work.
- Offline only: there is no streaming mode.
- The output is deterministic given `seed`, but bit parity with the Python
  reference is not expected across frameworks; the tolerance above is what
  the parity test enforces.
