#include "engine/community_models/overtone/spectral.h"

#include "engine/framework/audio/chunking.h"
#include "engine/framework/audio/dsp.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine::models::overtone::spectral {
namespace {

constexpr float kSqrt2Inv = 0.7071067811865476F;

audio::STFTConfig stft_config() {
    return {kNfft, kHopLength, kNfft, true, audio::STFTPadMode::Reflect, audio::STFTFamily::PeriodicF32};
}

const std::vector<float> & window() {
    return audio::get_cached_stft_window(stft_config());
}

}  // namespace

float rms_normalize(std::vector<float> & wav, float target_rms, float eps) {
    if (wav.empty()) {
        throw std::runtime_error("Overtone needs a nonempty waveform");
    }
    double sum = 0.0;
    for (const float value : wav) {
        sum += static_cast<double>(value) * value;
    }
    const float rms = std::max(static_cast<float>(std::sqrt(sum / wav.size())), eps);
    const float gain = target_rms / rms;
    for (float & value : wav) {
        value *= gain;
    }
    return gain;
}

std::vector<float> sigma_envelope() {
    // sigma(f) = 0.08 + (0.28 - 0.08) * (1 - f / f_nyquist)^1.5 over the kept bins.
    std::vector<float> envelope(static_cast<size_t>(kFreqBins));
    for (int64_t bin = 0; bin < kFreqBins; ++bin) {
        const double frac = static_cast<double>(bin) / static_cast<double>(kFreqBins - 1);
        const double decay = std::pow(1.0 - std::min(1.0, std::max(0.0, frac)), 1.5);
        envelope[static_cast<size_t>(bin)] = static_cast<float>(0.08 + 0.20 * decay);
    }
    return envelope;
}

std::vector<float> encode(const std::vector<float> & wav_stereo, int64_t & frames) {
    const int64_t samples = static_cast<int64_t>(wav_stereo.size()) / 2;
    if (wav_stereo.size() % 2 != 0) {
        throw std::runtime_error("Overtone encode needs interleaved stereo samples");
    }
    // Mid/Side mix: [2][samples].
    std::vector<float> ms(static_cast<size_t>(2 * samples));
    for (int64_t i = 0; i < samples; ++i) {
        const float left = wav_stereo[static_cast<size_t>(2 * i)];
        const float right = wav_stereo[static_cast<size_t>(2 * i + 1)];
        ms[static_cast<size_t>(i)] = (left + right) * kSqrt2Inv;
        ms[static_cast<size_t>(samples + i)] = (left - right) * kSqrt2Inv;
    }
    // [2][1025][frames][2]; the Nyquist bin (index 1024) is dropped.
    const auto spectra = audio::STFT().compute_complex(ms, window(), 2, samples, stft_config());
    const int64_t full_bins = kNfft / 2 + 1;
    frames = spectra.shape[2];
    std::vector<float> out(static_cast<size_t>(4 * kFreqBins * frames));
    for (int64_t channel = 0; channel < 2; ++channel) {
        for (int64_t bin = 0; bin < kFreqBins; ++bin) {
            for (int64_t t = 0; t < frames; ++t) {
                const auto base = static_cast<size_t>((((channel * full_bins) + bin) * frames + t) * 2);
                const float re = spectra.values[base];
                const float im = spectra.values[base + 1];
                // Z_c = Z * (|Z| + eps)^(-2/3): the compressed magnitude is |Z|^(1/3).
                const float mag = std::sqrt(re * re + im * im);
                const float scale = std::pow(mag + kCubicEps, -2.0F / 3.0F);
                const size_t dst = static_cast<size_t>(
                    (((channel * 2) * kFreqBins + bin) * frames + t));
                out[dst] = re * scale;
                out[dst + static_cast<size_t>(kFreqBins * frames)] = im * scale;
            }
        }
    }
    return out;
}

std::vector<float> decode(const std::vector<float> & spec, int64_t frames, int64_t length) {
    if (length <= 0) {
        throw std::runtime_error("Overtone decode needs a positive output length");
    }
    const size_t spec_size = static_cast<size_t>(4 * kFreqBins * frames);
    if (spec.size() != spec_size) {
        throw std::runtime_error("Overtone decode spec size mismatch");
    }
    // Undo the compression (Z = Z_c * |Z_c|^2), clamp like the reference, and
    // rebuild the full-bins complex STFT with a zero Nyquist row.
    const int64_t full_bins = kNfft / 2 + 1;
    std::vector<float> stft(static_cast<size_t>(2 * full_bins * frames * 2), 0.0F);
    for (int64_t channel = 0; channel < 2; ++channel) {
        for (int64_t bin = 0; bin < kFreqBins; ++bin) {
            for (int64_t t = 0; t < frames; ++t) {
                const size_t re_src = static_cast<size_t>((channel * 2 * kFreqBins + bin) * frames + t);
                const size_t im_src = re_src + static_cast<size_t>(kFreqBins * frames);
                float re = std::clamp(spec[re_src], -kSpecClamp, kSpecClamp);
                float im = std::clamp(spec[im_src], -kSpecClamp, kSpecClamp);
                const float mag_sq = re * re + im * im;
                re *= mag_sq;
                im *= mag_sq;
                const size_t dst = static_cast<size_t>((((channel * full_bins) + bin) * frames + t) * 2);
                stft[dst] = re;
                stft[dst + 1] = im;
            }
        }
    }
    const auto ms = audio::ISTFT().compute(stft, window(), 2, full_bins, frames, length, stft_config());
    std::vector<float> out(static_cast<size_t>(2 * length));
    for (int64_t i = 0; i < length; ++i) {
        const float mid = ms.values[static_cast<size_t>(i)];
        const float side = ms.values[static_cast<size_t>(length + i)];
        out[static_cast<size_t>(2 * i)] = (mid + side) * kSqrt2Inv;
        out[static_cast<size_t>(2 * i + 1)] = (mid - side) * kSqrt2Inv;
    }
    return out;
}

}  // namespace engine::models::overtone::spectral