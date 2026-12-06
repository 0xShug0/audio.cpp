#include "engine/framework/audio/output_processing.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace engine::audio {

void AudioOutputOptions::validate() const {
    if (!std::isfinite(output_gain_db) || !std::isfinite(std::pow(10.0F, output_gain_db / 20.0F))) {
        throw std::runtime_error("output_gain_db must produce a finite gain");
    }
    if (!std::isfinite(ceiling_dbfs) || ceiling_dbfs > 0.0F ||
        !(std::pow(10.0F, ceiling_dbfs / 20.0F) > 0.0F)) {
        throw std::runtime_error("ceiling_dbfs must produce a positive ceiling at or below 0 dBFS");
    }
    if (peak_policy != WavPeakPolicy::HardClip && peak_policy != WavPeakPolicy::LookaheadLimit) {
        throw std::runtime_error("unsupported audio output peak policy");
    }
}

WavPeakPolicy parse_wav_peak_policy(std::string_view value) {
    if (value == "hard_clip") return WavPeakPolicy::HardClip;
    if (value == "lookahead") return WavPeakPolicy::LookaheadLimit;
    throw std::runtime_error("peak_policy must be hard_clip or lookahead: " + std::string(value));
}

void process_audio_output_in_place(std::vector<float> & samples, int channels, int sample_rate,
                                   const AudioOutputOptions & options) {
    if (!options.enabled()) return;
    options.validate();
    if (options.output_gain_db != 0.0F) {
        const float gain = std::pow(10.0F, options.output_gain_db / 20.0F);
        for (auto & sample : samples) sample *= gain;
    }
    if (options.peak_policy == WavPeakPolicy::LookaheadLimit) {
        LookaheadLimiterOptions limiter;
        limiter.ceiling = std::pow(10.0F, options.ceiling_dbfs / 20.0F);
        apply_lookahead_limiter_in_place(samples, channels, sample_rate, limiter);
    }
}

}  // namespace engine::audio
