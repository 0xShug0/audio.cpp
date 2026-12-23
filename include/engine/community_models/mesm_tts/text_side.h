#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::mesm_tts {

// mesm-tts text side: token embedding, three shared-weight transformer layers,
// the MLP/projection split, the four-block WaveNet duration stack and the
// length regulator. On v2f/v2f_lite the regulator gathers to frames and runs a
// bidirectional LSTM; on v2g there is no LSTM and the decoder gathers the
// token-level outputs itself. Widths are inferred from the weight shapes, so one
// build serves every Heart variant. This component does not implement a TTS
// session or register a model family.
struct TextSideInput {
    std::vector<int32_t> ids; // 0..177, zero at both ends; at most 512 entries.
    float speed = 1.0F;       // Finite, positive; scales the predicted durations.
};

struct TextSideResult {
    // Frame-level tensors in row-major [frames, channels] layout.
    std::vector<float> features; // Length-regulated 512-dim MLP features.
    std::vector<float> hidden;   // Concatenated forward|reverse 96+96 LSTM output.
    std::vector<int64_t> durations; // Per-token frame counts (rounded, minimum one).
    int64_t frames = 0;
    // Intermediate activations as flat row-major tensors, for parity validation.
    std::map<std::string, std::vector<float>> traces;
};

class TextSide {
  public:
    TextSide(const assets::TensorSource & source, const core::ExecutionContext & execution,
             bool retain_traces = true);
    ~TextSide();
    TextSide(const TextSide &) = delete;
    TextSide & operator=(const TextSide &) = delete;

    TextSideResult run(const TextSideInput & input);
    void reset(); // Drop prepared graphs; retain immutable weights.
    size_t graph_builds() const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::mesm_tts