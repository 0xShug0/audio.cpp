#pragma once

#include "engine/framework/audio/wav_writer.h"

#include <string_view>
#include <vector>

namespace engine::audio {

// Playback/output policy, independent of model generation and WAV encoding.
struct AudioOutputOptions {
    float output_gain_db = 0.0F;
    WavPeakPolicy peak_policy = WavPeakPolicy::HardClip;
    float ceiling_dbfs = -1.0F;

    bool enabled() const {
        return output_gain_db != 0.0F || peak_policy != WavPeakPolicy::HardClip;
    }
    void validate() const;
};

WavPeakPolicy parse_wav_peak_policy(std::string_view value);

void process_audio_output_in_place(std::vector<float> & samples, int channels, int sample_rate,
                                   const AudioOutputOptions & options);

}  // namespace engine::audio
