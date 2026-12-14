#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/models/irodori_tts_v5/assets.h"
#include "engine/models/irodori_tts_v5/condition_encoder.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace engine::models::irodori_tts_v5 {

// How the tokens of a transcript add up to its duration (Python's
// duration_units.py). Scope tags (<slow>...</slow>) add no frames and scale
// the tokens they enclose; the tokens of a closed [...] span are pooled into
// one unit that predicts one frame count.
struct IrodoriV5DurationLayout {
  // Per token: adds no frames on its own (a scope tag or a bracket unit member).
  std::vector<uint8_t> silent;
  // Per token: its bracket unit, -1 outside every unit.
  std::vector<int64_t> unit;
  // Per token and scope pair (tokens x pairs, row-major): the token index of
  // the opening tag of the innermost enclosing scope of that kind, -1 if none.
  std::vector<int64_t> scope_source;
  int64_t pairs = 0;
};

// (opening id, closing id) of every <name> special token that has a </name>.
std::vector<std::pair<int32_t, int32_t>> irodori_v5_scope_pairs(const std::vector<std::string> &special_tokens,
                                                                 int64_t base_vocab_size);

// The layout of one row of token ids. `bracket_codes` holds the bracket flags
// of every vocabulary id.
IrodoriV5DurationLayout build_irodori_v5_duration_layout(const std::vector<int32_t> &ids,
                                                         const std::vector<int8_t> &bracket_codes,
                                                         const std::vector<std::pair<int32_t, int32_t>> &scope_pairs);

// The frames of a row from the per-token outputs of the predictor network:
// token logits, scope rate logits (alpha) and the bracket unit logit of each
// unit. Returns log1p(frames), as the Python predictor does.
float irodori_v5_duration_log_frames(const IrodoriV5DurationLayout &layout, const std::vector<float> &token_logits,
                                     const std::vector<float> &alpha, const std::vector<float> &unit_logits);

// Generated length of a v5 request (Python's InferenceRuntime target length).
struct IrodoriV5Length {
  int64_t frames = 0;
  int64_t samples = 0;
};

// Length bounds of a request; max_seconds is already capped by the clip length.
struct IrodoriV5LengthBounds {
  std::optional<double> manual_seconds;
  double duration_scale = 1.0;
  double min_seconds = 0.5;
  double max_seconds = 60.0;
};

IrodoriV5Length resolve_irodori_v5_length(const IrodoriV5LengthBounds &bounds, double predicted_frames,
                                          int64_t sample_rate, int64_t hop_length);

// The Duration Predictor of v5 checkpoints.
class IrodoriV5DurationPredictor {
public:
  IrodoriV5DurationPredictor(std::shared_ptr<const IrodoriV5Assets> assets,
                             core::ExecutionContext &execution_context, size_t graph_arena_bytes,
                             size_t weight_context_bytes, assets::TensorStorageType weight_storage_type);
  ~IrodoriV5DurationPredictor();

  // Predicted frames (expm1 of the log1p output, in float as Python) of the
  // transcript `ids` with its encoded states; speaker is the speaker
  // condition (summary token first) or empty, voice and style the caption
  // states or empty.
  float predict_frames(const std::vector<int32_t> &ids, const IrodoriV5States &text,
                       const IrodoriV5States &speaker, const IrodoriV5States &voice, const IrodoriV5States &style);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::irodori_tts_v5
