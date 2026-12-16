#pragma once

#include "engine/framework/runtime/session.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace engine::models::fish_drama3 {

struct Drama3PostprocessOptions {
  bool postprocess_output = true;
  std::optional<float> duration_seconds = std::nullopt;
};

// Applies optional edge-silence trimming and fades, then fits the complete take
// to duration_seconds if requested. Longer takes are pitch-preservingly
// time-compressed; shorter takes are padded with silence. Speech is never
// truncated mid-utterance.
runtime::AudioBuffer
postprocess_drama3_audio(const runtime::AudioBuffer &audio,
                         const Drama3PostprocessOptions &options);

// Pitch-preserving WSOLA time-scaling to exactly target_samples. When
// target_samples > input.size(), trailing silence is appended.
std::vector<float> time_stretch_wsola(const std::vector<float> &input,
                                      int sample_rate, int64_t target_samples);

} // namespace engine::models::fish_drama3
