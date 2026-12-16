#pragma once

#include "engine/framework/runtime/session.h"

#include <optional>

namespace engine::models::fish_drama3 {

struct Drama3PostprocessOptions {
  bool postprocess_output = false;
  std::optional<float> duration_seconds = std::nullopt;
};

// Applies optional edge-silence trimming and fades, then fits the complete take
// to duration_seconds if requested. Longer takes are pitch-preservingly
// time-compressed by the shared WSOLA helper; shorter takes are padded with
// silence. Speech is never truncated mid-utterance. A target that requires more
// than the shared maximum compression ratio throws InvalidRequestError.
runtime::AudioBuffer
postprocess_drama3_audio(const runtime::AudioBuffer &audio,
                         const Drama3PostprocessOptions &options);

} // namespace engine::models::fish_drama3
