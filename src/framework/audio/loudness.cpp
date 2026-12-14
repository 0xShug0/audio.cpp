#include "engine/framework/audio/loudness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

// audiotools runs the K-weighting biquads through torchaudio's lfilter in
// float32. The high-pass pole lies close to 1, so float32 rounding moves the
// result by up to about 0.1 LU on speech; the filter therefore keeps
// torchaudio's float32 arithmetic and order, the FIR part
// (b2*x[n-2] + b1*x[n-1]) + b0*x[n] and then the recursion
// (fir - a2*y[n-2]) - a1*y[n-1], each operation rounded on its own. This file
// is built without floating-point contraction for the same reason.

namespace engine::audio {
namespace {

struct Biquad {
    float b0, b1, b2, a1, a2;
};

// pyloudnorm's IIRfilter.generate_coefficients in float64, normalized by a0,
// then stored in float32 as audiotools hands them to torchaudio.
Biquad high_shelf(double gain_db, double q, double frequency, double rate) {
    const double a = std::pow(10.0, gain_db / 40.0);
    const double w0 = 2.0 * 3.141592653589793 * (frequency / rate);
    const double alpha = std::sin(w0) / (2.0 * q);
    const double c = std::cos(w0);
    const double s = std::sqrt(a);
    const double b0 = a * ((a + 1) + (a - 1) * c + 2 * s * alpha);
    const double b1 = -2 * a * ((a - 1) + (a + 1) * c);
    const double b2 = a * ((a + 1) + (a - 1) * c - 2 * s * alpha);
    const double a0 = (a + 1) - (a - 1) * c + 2 * s * alpha;
    const double a1 = 2 * ((a - 1) - (a + 1) * c);
    const double a2 = (a + 1) - (a - 1) * c - 2 * s * alpha;
    return {static_cast<float>(b0 / a0), static_cast<float>(b1 / a0), static_cast<float>(b2 / a0),
            static_cast<float>(a1 / a0), static_cast<float>(a2 / a0)};
}

Biquad high_pass(double q, double frequency, double rate) {
    const double w0 = 2.0 * 3.141592653589793 * (frequency / rate);
    const double alpha = std::sin(w0) / (2.0 * q);
    const double c = std::cos(w0);
    const double b0 = (1 + c) / 2;
    const double b1 = -(1 + c);
    const double b2 = (1 + c) / 2;
    const double a0 = 1 + alpha;
    const double a1 = -2 * c;
    const double a2 = 1 - alpha;
    return {static_cast<float>(b0 / a0), static_cast<float>(b1 / a0), static_cast<float>(b2 / a0),
            static_cast<float>(a1 / a0), static_cast<float>(a2 / a0)};
}

void lfilter(std::vector<float> & samples, const Biquad & f) {
    float x1 = 0.0F;
    float x2 = 0.0F;
    float y1 = 0.0F;
    float y2 = 0.0F;
    for (float & sample : samples) {
        const float x0 = sample;
        float fir = f.b2 * x2;
        const float t1 = f.b1 * x1;
        fir = fir + t1;
        const float t0 = f.b0 * x0;
        fir = fir + t0;
        const float r2 = y2 * f.a2;
        float y0 = fir - r2;
        const float r1 = y1 * f.a1;
        y0 = y0 - r1;
        sample = y0;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
    }
}

float block_loudness(float energy) {
    const float log = std::log10(energy);
    const float scaled = 10.0F * log;
    return -0.691F + scaled;
}

}  // namespace

float audiotools_loudness(const std::vector<float> & mono, int sample_rate) {
    if (sample_rate <= 0) {
        throw std::invalid_argument("audiotools_loudness needs a positive sample rate");
    }
    constexpr double kBlockSeconds = 0.4;
    constexpr float kAbsoluteGate = -70.0F;
    const double rate = static_cast<double>(sample_rate);
    const auto block = static_cast<int64_t>(kBlockSeconds * rate);
    const auto stride = static_cast<int64_t>(kBlockSeconds * rate * 0.25);
    if (block <= 0 || stride <= 0) {
        throw std::invalid_argument("audiotools_loudness sample rate is too low");
    }
    std::vector<float> working = mono;
    const double duration = static_cast<double>(working.size()) / rate;
    if (duration < 0.5) {
        working.resize(working.size() + static_cast<size_t>((0.5 - duration) * rate), 0.0F);
    }
    // pyloudnorm's K-weighting stages; their passband gain is 1.
    lfilter(working, high_shelf(4.0, 1.0 / std::sqrt(2.0), 1500.0, rate));
    lfilter(working, high_pass(0.5, 38.0, rate));

    // Blocks cover every sample; the last one is zero-padded (julius.unfold).
    const int64_t length = static_cast<int64_t>(working.size());
    const int64_t block_count = (std::max(length, block) - block + stride - 1) / stride + 1;
    working.resize(static_cast<size_t>((block_count - 1) * stride + block), 0.0F);
    const float inverse_block = static_cast<float>(1.0 / (kBlockSeconds * rate));
    std::vector<float> energy(static_cast<size_t>(block_count));
#ifdef _OPENMP
#pragma omp parallel for if (block_count >= 8)
#endif
    for (int64_t b = 0; b < block_count; ++b) {
        const int64_t start = b * stride;
        double sum_sq = 0.0;
        for (int64_t i = 0; i < block; ++i) {
            const double sample = working[static_cast<size_t>(start + i)];
            sum_sq += sample * sample;
        }
        energy[static_cast<size_t>(b)] = inverse_block * static_cast<float>(sum_sq);
    }
    std::vector<float> loudness(energy.size());
    for (size_t i = 0; i < energy.size(); ++i) {
        loudness[i] = block_loudness(energy[i]);
    }
    auto gated_mean = [&](float relative_gate) {
        double sum = 0.0;
        int64_t count = 0;
        for (size_t i = 0; i < energy.size(); ++i) {
            if (loudness[i] > kAbsoluteGate && loudness[i] > relative_gate) {
                sum += energy[i];
                ++count;
            }
        }
        // No block above the gates gives NaN in audiotools, which it maps to 0.
        return count == 0 ? 0.0F : static_cast<float>(sum) / static_cast<float>(count);
    };
    const float relative_gate = block_loudness(gated_mean(-std::numeric_limits<float>::infinity())) - 10.0F;
    const float integrated = block_loudness(gated_mean(relative_gate));
    return std::isnan(integrated) ? kAbsoluteGate : std::max(integrated, kAbsoluteGate);
}

void audiotools_normalize_loudness(std::vector<float> & mono, int sample_rate, float target_lufs) {
    const float difference = target_lufs - audiotools_loudness(mono, sample_rate);
    const float exponent = difference * static_cast<float>(0.11512925464970229);  // ln(10) / 20
    const float gain = std::exp(exponent);
    const int64_t samples = static_cast<int64_t>(mono.size());
#ifdef _OPENMP
#pragma omp parallel for if (samples >= 4096)
#endif
    for (int64_t i = 0; i < samples; ++i) {
        mono[static_cast<size_t>(i)] *= gain;
    }
    float peak = 0.0F;
    for (const float sample : mono) {
        peak = std::max(peak, std::abs(sample));
    }
    if (std::isfinite(peak) && peak > 1.0F) {
        const float peak_gain = 1.0F / peak;
#ifdef _OPENMP
#pragma omp parallel for if (samples >= 4096)
#endif
        for (int64_t i = 0; i < samples; ++i) {
            mono[static_cast<size_t>(i)] *= peak_gain;
        }
    }
}

}  // namespace engine::audio
