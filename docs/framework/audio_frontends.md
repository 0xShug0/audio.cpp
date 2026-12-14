# Audio frontends

## Purpose and boundary

Reuse a frontend only when its waveform-to-feature mathematics matches the checkpoint. Shared mel extraction, normalization and resampling reduce duplicate host code; they do not make all audio preprocessors interchangeable.

## Public API

- [MelSpectrogramFrontend](../../include/engine/framework/audio/mel_spectrogram_frontend.h): explicit generic mel configuration and cached immutable frontend objects.
- [NeMo mel frontend](../../include/engine/framework/audio/nemo_mel_frontend.h): NeMo-specific extraction contracts.
- [Reference audio frontend](../../include/engine/framework/audio/reference_audio_frontend.h)
- [Resampling](../../include/engine/framework/audio/resampling.h): SOXR, linear and sinc-Hann APIs.
- [Loudness](../../include/engine/framework/audio/loudness.h): audiotools-compatible BS.1770 integrated loudness and loudness normalization.

`audiotools_loudness()` measures mono audio at any sample rate the way
audiotools does on the CPU: K-weighting in float32 as torchaudio's `lfilter`
runs it, gating blocks that cover the whole clip with a zero-padded last block,
and clips shorter than 0.5 s padded to 0.5 s. Use it where a reference normalizes
audio with audiotools (`AudioSignal.normalize`, then `ensure_max_of_audio`, which
`audiotools_normalize_loudness()` reproduces); a float64 BS.1770 meter differs by
up to about 0.1 LU on speech because the high-pass pole lies close to 1. The
caller chooses when to normalize and to which target.

## Integration example

Use the model's verified configuration, not arbitrary FFT defaults. `extract_audio()` accepts interleaved waveform samples and the actual input rate/channel count.

```cpp
#include "engine/framework/audio/mel_spectrogram_frontend.h"

engine::audio::MelSpectrogramFeatures features(
    const engine::audio::MelSpectrogramFrontendConfig & config,
    const std::vector<float> & interleaved, int rate, int channels) {
    auto frontend = engine::audio::get_cached_mel_spectrogram_frontend(config);
    return frontend->extract_audio(interleaved, rate, channels);
}
```

## Ownership and lifecycle

Frontend objects retain reusable filterbanks; output feature vectors belong to the caller. Cache immutable configuration-dependent data, not request-specific waveforms. The sinc resampler exposes a kernel-cache budget; this bounds retained kernels, not the size of input/output audio vectors.

## Data and mathematical contracts

Check channel mixing, sample rate, window periodicity, centering/padding, FFT size, hop, magnitude versus power, filterbank normalization, projection precision, logarithm floor and output layout. Reflection and singleton handling differ. Normalization/clipping order and resampled length can change encoder frames and timestamps. Padding to a frame multiple is not equivalent to adding source audio. NeMo configuration separately selects waveform scaling, dither, mel normalization and valid-frame calculation. Preserve valid versus padded frame counts: streaming timestamps and normalization may use only the valid region. When window/filterbank values come from the checkpoint, use the frontend's explicit supplied-value modes rather than regenerating approximate arrays.

## Configuration and backends

| `MelSpectrogramFrontendConfig` group | Important fields |
|---|---|
| Time/frequency dimensions | `sample_rate`, `n_fft`, `hop_length`, `win_length`, `n_mels`, `mel_fmin`, `mel_fmax` |
| Window/boundaries | `window`, `stft_center`, `stft_pad_mode`, `waveform_padding`, `minimum_samples` |
| Spectrum/filterbank | `spectrum_mode`, `magnitude_epsilon`, `filterbank_projection`, `filterbank_normalization` |
| Log/compression | `value_transform`, `log_floor`, `log_precision`, `log_dynamic_range`, `log_shift`, `log_divisor` |
| Output framing | `layout`, `drop_last_frames`, `max_frames`, `frame_multiple`, `frame_pad_value` |
| Input acceptance | `resample_mode`, `require_mono` |

`extract_mono()` takes samples already matching the configured rate; `extract_planar()` receives channel-major samples; `extract_audio()` receives interleaved samples with explicit rate/channels. Results expose `values`, `channels`, `frames`, `mel_bins`; interpret `values` using configured layout rather than guessing from vector length.

For reusable resampling calls, SOXR output-length/quality settings, streaming flush and choosing linear versus sinc fallback, see [shared helpers](shared_helpers.md#resampling).

`resample_mono_soxr_or_linear()` and `resample_mono_soxr_or_sinc()` prefer SOXR and warn when fallback is used. Select fallback based on upstream math/quality, not backend branding. These are host preprocessing operations, independent of CUDA/Vulkan inference. SOXR requires a runtime library; sinc/linear fallback does not provide identical output. Explicit output-length policy is part of the resampling contract.

## Errors and limitations

Fallback can produce numerical/quality drift; do not silently describe it as parity-safe. Strict preprocessing should use the required algorithm and propagate errors. `MelResampleMode::RequireMatch` expects the configured sample rate rather than resampling. Invalid or very short inputs need a documented model-level policy; generic padding must not invent audio semantics.

## Callers and validation

Examples include [ROSVOT](../../src/models/rosvot), [Parakeet](../../src/community_models/parakeet_tdt) and [SoulX-Singer](../../src/models/soulx_singer). [Mel frontend tests](../../tests/unittests/test_mel_spectrogram_frontend.cpp) provide focused coverage. [Loudness tests](../../tests/unittests/test_audiotools_loudness.cpp) compare loudness, gain and peak with [audiotools](../../tests/unittests/audiotools_loudness_reference.py) at 48, 44.1 and 16 kHz. Compare feature arrays against an independent upstream implementation before end-to-end ASR or waveform checks; a matching transcript alone cannot prove frontend math.
