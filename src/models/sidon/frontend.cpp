#include "engine/models/sidon/frontend.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine::models::sidon {

std::vector<float> prepare_audio(const runtime::AudioBuffer & audio) {
    if (audio.sample_rate <= 0 || audio.channels <= 0 || audio.samples.empty())
        throw std::runtime_error("Sidon requires non-empty audio with a valid sample rate and channel count");
    float peak = 0;
    for (float value : audio.samples) peak = std::max(peak, std::abs(value));
    if (peak == 0) throw std::runtime_error("Sidon peak normalization requires non-silent input");
    auto normalized = audio.samples;
    for (float & value : normalized) value = float(0.9 * (double(value) / peak));
    auto mono = audio::mixdown_interleaved_to_mono_average(normalized, audio.channels);

    // The released demo applies torchaudio's 50 Hz high-pass biquad before resampling.
    const float omega = 2.0f * 3.14159265358979323846f * 50.0f / audio.sample_rate;
    const float cosine = std::cos(omega);
    const float alpha = std::sin(omega) / (2.0f * 0.707f);
    const float a0 = 1.0f + alpha;
    const float b0 = (1.0f + cosine) / 2.0f / a0;
    const float b1 = -(1.0f + cosine) / a0;
    const float a1 = -2.0f * cosine / a0;
    const float a2 = (1.0f - alpha) / a0;
    float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (float & sample : mono) {
        const float x = sample;
        const float y = b0 * x + b1 * x1 + b0 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x;
        y2 = y1;
        y1 = y;
        sample = std::clamp(y, -1.0f, 1.0f);
    }
    if (audio.sample_rate != 16000)
        mono = audio::resample_mono_torchaudio_sinc_hann(mono, audio.sample_rate, 16000);
    mono.resize(mono.size() + 24000, 0.0f);
    return mono;
}

}  // namespace engine::models::sidon
