#pragma once

#include "engine/models/irodori_tts/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace engine::models::irodori_tts {

struct IrodoriOutputLength {
    int64_t latent_steps = 0;
    int64_t target_samples = 0;
};

// Output length for one request. predicted_frames is the duration predictor's
// frame count and is read only when use_duration_predictor is set and the
// request gives no duration.
IrodoriOutputLength resolve_irodori_output_length(
    const IrodoriGenerationOptions & generation,
    bool use_duration_predictor,
    float predicted_frames,
    int64_t sample_rate,
    int64_t hop_length);

std::vector<float> build_irodori_duration_features(
    const std::string & text,
    int64_t token_count,
    int64_t max_text_len,
    bool has_speaker);

}  // namespace engine::models::irodori_tts
